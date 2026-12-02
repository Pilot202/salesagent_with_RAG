"""
sales_agent.py - a sales agent with RAG that runs fully on your own computer, using Ollama.

What it does
    * RAG: it searches the shop's documents (kb/*.md) and product descriptions before it answers.
    * Tools: it can find products, work out a quote (Python does the maths), and save a lead
      (only after YOU approve it at the keyboard).
    * Agent loop: the model decides which tool to call, reads the result, and repeats until it can answer.

Quick start (after installing Ollama from https://ollama.com)
    ollama pull llama3.2:3b
    ollama pull nomic-embed-text
    pip install -r requirements.txt
    python sales_agent.py doctor      # is Ollama running, are the models there, is the GPU used?
    python sales_agent.py ingest      # read kb/ and build the search index (index.json)
    python sales_agent.py chat        # talk to the agent
    python sales_agent.py check       # offline self-tests (no Ollama needed)

More:  python sales_agent.py chat --verbose        (show every tool call)
       python sales_agent.py chat --rag tool       (the model decides when to search)
       python sales_agent.py eval                  (run the test questions)
       python sales_agent.py chat --model qwen2.5:3b
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import ollama
from dotenv import load_dotenv

load_dotenv()

# --------------------------------------------------------------------------- settings
HERE = Path(__file__).resolve().parent
KB_DIR = HERE / "kb"                      # the shop's documents and product table
INDEX_FILE = HERE / "index.json"          # the search index that `ingest` builds
LEADS_FILE = HERE / "leads.csv"           # where approved leads are saved

SHOP_NAME = "GadgetHub Demo Store"        # a fictional shop: replace it with your own
AGENT_NAME = "Bola"
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "groq").strip().lower()
CHAT_MODEL = os.environ.get(
    "CHAT_MODEL",
    "openai/gpt-oss-120b" if LLM_PROVIDER == "groq" else "qwen2.5:3b",
)
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")  # about 274 MB
NUM_CTX = 4096          # how much text the model can see at once. Bigger = more GPU memory.
TOP_K = 3               # how many passages to retrieve
MAX_STEPS = 6           # the agent may call tools at most this many times per question
DOC_PREFIX = "search_document: "   # nomic-embed-text works best with these task prefixes.
QUERY_PREFIX = "search_query: "    # If you change EMBED_MODEL, check its page and edit or empty these.

# business rules. The documents in kb/ say the same numbers; `check` verifies that they agree.
DELIVERY_FEES = {"lagos": 3000, "abuja": 6500, "port harcourt": 6500, "Ibadan": 5000}
OTHER_CITY_FEE = 8000
FREE_LAGOS_DELIVERY_FROM = 300_000
BULK_DISCOUNTS = [(10, 10), (5, 5)]      # (minimum quantity, percent off), biggest first

APPROVAL_MODE = "ask"    # "ask" = the human approves each saved lead; "no" = never save (used by eval)

SYSTEM_PROMPT = f"""You are {AGENT_NAME}, the friendly sales assistant of {SHOP_NAME}, a gadget shop in Lagos, Nigeria.
Rules:
1. Keep answers short: 2 to 4 sentences. Prices are in naira (₦).
2. Never guess a price, stock level, delivery fee or policy. Use your tools or the shop notes.
3. To recommend products, call find_products. To give a total, call get_quote.
4. If you do not have the information, say so and offer to take the customer's name and phone number.
5. When the customer wants to buy or wants a call back, ask for their name and phone number, then call save_lead.
6. Stay on the topic of the shop and its products.
7. don't surgest refurbished products 
"""

_client = None
_index = None


def get_client():
    global _client
    if _client is None:
        _client = ollama.Client()          # talks to http://127.0.0.1:11434, or to OLLAMA_HOST if you set it
    return _client


# --------------------------------------------------------------------------- 1. the shop's data
def load_products():
    """Read the product table fresh each time, so price and stock are always current."""
    with open(KB_DIR / "products.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["price_ngn"], r["stock"] = int(r["price_ngn"]), int(r["stock"])
    return rows


def money(n):
    return f"₦{n:,}"


def to_int(value, default=0):
    """Small models sometimes send numbers as text, such as '2' or '400,000'. Be forgiving."""
    try:
        return int(float(str(value).replace(",", "").strip()))
    except ValueError:
        return default


# --------------------------------------------------------------------------- 2. RAG: chunk, embed, store, retrieve
def chunk_markdown(text, source, max_words=120):
    """Cut a markdown file into small passages: one per heading, or smaller if the section is long."""
    sections, heading, buf = [], source, []
    for line in text.splitlines():
        if line.startswith("#"):
            sections.append((heading, "\n".join(buf).strip()))
            heading, buf = line.lstrip("# ").strip(), []
        else:
            buf.append(line)
    sections.append((heading, "\n".join(buf).strip()))

    chunks = []
    for heading, body in sections:
        current = []
        for para in [p.strip() for p in body.split("\n\n") if p.strip()]:
            if current and sum(len(p.split()) for p in current) + len(para.split()) > max_words:
                chunks.append(make_chunk(source, heading, current))
                current = []
            current.append(para)
        if current:
            chunks.append(make_chunk(source, heading, current))
    return chunks


def make_chunk(source, heading, paragraphs):
    return {"kind": "doc", "source": source, "heading": heading,
            "text": f"[{source}] {heading}\n" + "\n".join(paragraphs)}


def embed(texts, prefix):
    """Turn texts into vectors (lists of numbers) with the embedding model, 16 at a time."""
    vectors = []
    for i in range(0, len(texts), 16):
        response = get_client().embed(model=EMBED_MODEL, input=[prefix + t for t in texts[i:i + 16]])
        vectors.extend(response.embeddings)
    return vectors


def build_index():
    chunks = []
    for path in sorted(KB_DIR.glob("*.md")):
        chunks += chunk_markdown(path.read_text(encoding="utf-8"), path.name)
    for p in load_products():          # product descriptions are searchable too
        chunks.append({"kind": "product", "source": "products.csv", "heading": p["name"], "sku": p["sku"],
                       "text": f"{p['name']} ({p['category']}). {p['description']}"})
    vectors = embed([c["text"] for c in chunks], DOC_PREFIX)
    for chunk, vector in zip(chunks, vectors):
        chunk["embedding"] = vector
    INDEX_FILE.write_text(json.dumps({"embed_model": EMBED_MODEL, "chunks": chunks}), encoding="utf-8")
    return chunks


class Index:
    """All chunks and their vectors. Search = the dot product of unit-length vectors (cosine similarity)."""

    def __init__(self, data):
        self.chunks = data["chunks"]
        matrix = np.array([c["embedding"] for c in self.chunks], dtype=np.float32)
        self.matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

    def search(self, query_vector, k, kind=None):
        q = np.array(query_vector, dtype=np.float32)
        scores = self.matrix @ (q / np.linalg.norm(q))          # one similarity score per chunk
        hits = []
        for i in np.argsort(-scores):                            # best first
            if kind is None or self.chunks[i]["kind"] == kind:
                hits.append((float(scores[i]), self.chunks[i]))
            if len(hits) == k:
                break
        return hits


def load_index():
    global _index
    if _index is None:
        if not INDEX_FILE.exists():
            raise RuntimeError("There is no search index yet. Run:  python sales_agent.py ingest")
        data = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
        if data["embed_model"] != EMBED_MODEL:
            raise RuntimeError(f"The index was built with {data['embed_model']} but EMBED_MODEL is "
                               f"{EMBED_MODEL}. Run:  python sales_agent.py ingest")
        _index = Index(data)
    return _index


def search(query, k=TOP_K, kind=None):
    query_vector = embed([query], QUERY_PREFIX)[0]
    return load_index().search(query_vector, k, kind)


# --------------------------------------------------------------------------- 3. the tools the agent can call
# The ollama library turns each function below into a tool description for the model,
# using the function name, the type hints and the docstring. So write good docstrings!
def search_knowledge(question: str) -> str:
    """Search the shop's documents: delivery, payment, returns, warranty, opening hours and FAQ.

    Args:
        question: What the customer wants to know, as a short sentence.
    """
    hits = search(question, kind="doc")
    return "\n\n".join(chunk["text"] for _, chunk in hits)


def find_products(need: str, max_price: int = 0) -> str:
    """Find products that match what the customer needs. Returns the live price and stock level.

    Args:
        need: What the customer is looking for, for example 'laptop for school' or 'phone with a long battery'.
        max_price: The most the customer can pay, in naira. Use 0 when there is no limit.
    """
    max_price = to_int(max_price)
    by_sku = {p["sku"]: p for p in load_products()}
    lines = []
    for _, chunk in search(need, k=8, kind="product"):          # RAG picks the candidates...
        p = by_sku.get(chunk["sku"])                             # ...the table supplies the facts
        if p is None or (max_price and p["price_ngn"] > max_price):
            continue
        stock = f"{p['stock']} in stock" if p["stock"] else "OUT OF STOCK"
        lines.append(f"{p['sku']} | {p['name']} | {money(p['price_ngn'])} | {stock} | {p['description']}")
        if len(lines) == 3:
            break
    return "\n".join(lines) or "No matching product within that budget."


def find_product_by_sku_or_name(text):
    text = str(text).strip().lower()
    for p in load_products():
        if text == p["sku"].lower():
            return p
    for p in load_products():
        if text and text in p["name"].lower():
            return p
    return None


def delivery_fee(city, subtotal):
    city = str(city).strip().lower()
    if city in ("pickup", "store pickup", "collect"):
        return 0
    if city == "lagos":
        return 0 if subtotal >= FREE_LAGOS_DELIVERY_FROM else DELIVERY_FEES["lagos"]
    return DELIVERY_FEES.get(city, OTHER_CITY_FEE)


def get_quote(sku: str, quantity: int = 1, city: str = "Lagos") -> str:
    """Work out the exact total for one product, including bulk discount and delivery. Always use this for totals.

    Args:
        sku: The product code, such as P004 (the product name also works).
        quantity: How many units the customer wants.
        city: The delivery city, or 'pickup' if the customer will collect from the store.
    """
    p = find_product_by_sku_or_name(sku)
    quantity = max(1, to_int(quantity, 1))
    if p is None:
        return f"No product found for '{sku}'. Use find_products to look it up."
    if p["stock"] == 0:
        return f"{p['name']} is OUT OF STOCK, so no quote is possible."
    if quantity > p["stock"]:
        return f"Only {p['stock']} units of {p['name']} are in stock, not {quantity}."
    subtotal = p["price_ngn"] * quantity
    percent = next((pct for minimum, pct in BULK_DISCOUNTS if quantity >= minimum), 0)
    discount = subtotal * percent // 100
    after_discount = subtotal - discount
    fee = delivery_fee(city, after_discount)
    return (f"Quote for {quantity} x {p['name']} ({p['sku']}), delivery to {city}:\n"
            f"Price: {money(subtotal)}\n"
            f"Bulk discount ({percent}%): -{money(discount)}\n"
            f"Delivery: {money(fee)}\n"
            f"TOTAL: {money(after_discount + fee)}")


def save_lead(name: str, phone: str, interest: str) -> str:
    """Save a customer's contact details so a human colleague can call them back. Only call this after the
    customer has given their name and phone number and agreed to be contacted.

    Args:
        name: The customer's name.
        phone: The customer's phone number.
        interest: What the customer wants, in a few words.
    """
    digits = "".join(ch for ch in str(phone) if ch.isdigit())
    if not 10 <= len(digits) <= 14:
        return "That phone number does not look valid. Ask the customer to repeat it."
    if APPROVAL_MODE != "ask":
        return "The lead was not saved (approval is switched off)."
    print(f"\n  [approval] Save this lead?  {name} | {phone} | {interest}")
    if input("  Type y to save, anything else to cancel: ").strip().lower() != "y":
        return "The lead was NOT saved because the shop owner did not approve it."
    new_file = not LEADS_FILE.exists()
    with open(LEADS_FILE, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["time", "name", "phone", "interest"])
        writer.writerow([time.strftime("%Y-%m-%d %H:%M"), name, phone, interest])
    return "Lead saved. A colleague will contact the customer."


def tools_for(rag_mode):
    """In 'always' mode the notes are added automatically, so the model needs one tool less."""
    tools = [find_products, get_quote, save_lead]
    return tools if rag_mode == "always" else [search_knowledge] + tools


def run_tool(registry, name, args, allow_lead_saving=True):
    """Run one tool call. Return errors as text so the model can read them and try again."""
    function = registry.get(name)
    if function is None:
        return f"Error: there is no tool called {name}. The tools are: {', '.join(registry)}."
    if name == "save_lead" and not allow_lead_saving:
        return "Lead details cannot be saved from web chat. Please contact the shop directly."
    try:
        return str(function(**args))
    except TypeError as error:
        return f"Error: wrong arguments for {name} ({error}). Read the tool description and try again."
    except Exception as error:          # keep the agent alive whatever happens inside a tool
        return f"Error while running {name}: {error}"


# --------------------------------------------------------------------------- 4. the agent loop
def run_turn(history, question, model=CHAT_MODEL, rag_mode="always", verbose=False,
             allow_lead_saving=True):
    """Answer one customer message. The model may call tools several times before it replies."""
    if LLM_PROVIDER not in ("ollama", "groq"):
        raise RuntimeError("LLM_PROVIDER must be either 'ollama' or 'groq'.")
    tools = tools_for(rag_mode)
    registry = {t.__name__: t for t in tools}
    extra = {"think": False} if LLM_PROVIDER == "ollama" and model.startswith("qwen3") else {}

    content = question
    if rag_mode == "always":                    # classic RAG: search first, then answer from the notes
        notes = run_tool(registry | {"search_knowledge": search_knowledge}, "search_knowledge",
                         {"question": question})
        if verbose:
            print(f"   [retrieved] {notes[:300]!r}...")
        content = f"{question}\n\nShop notes (use them only if relevant):\n{notes}"
    history.append({"role": "user", "content": content})
    user_index = len(history) - 1

    for _ in range(MAX_STEPS):
        if LLM_PROVIDER == "groq":
            from ollama._utils import convert_function_to_tool

            from llm import groq_chat

            groq_tools = [
                convert_function_to_tool(tool).model_dump(exclude_none=True)
                for tool in tools
            ]
            response = groq_chat(
                model=model,
                messages=history,
                tools=groq_tools,
                temperature=0.2,
                max_completion_tokens=2048,
                reasoning_effort=os.environ.get("GROQ_REASONING_EFFORT", "medium"),
            )
            message = response.choices[0].message
            calls = message.tool_calls or []
            entry = {
                "role": "assistant",
                "content": message.content or "",
            }
            if calls:
                entry["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments,
                        },
                    }
                    for call in calls
                ]
            history.append(entry)
            if not calls:
                answer = message.content or ""
                break
            for call in calls:
                name = call.function.name
                try:
                    args = json.loads(call.function.arguments)
                    if not isinstance(args, dict):
                        raise ValueError("tool arguments must be a JSON object")
                except (json.JSONDecodeError, TypeError, ValueError) as error:
                    result = f"Error: invalid arguments for {name} ({error})."
                else:
                    result = run_tool(registry, name, args, allow_lead_saving)
                if verbose:
                    print(f"   [tool] {name} -> {result[:200]!r}")
                history.append({"role": "tool", "tool_call_id": call.id, "content": result})
        else:
            response = get_client().chat(
                model=model,
                messages=history,
                tools=tools,
                keep_alive="10m",
                options={"num_ctx": NUM_CTX, "temperature": 0.2},
                **extra,
            )
            message = response.message
            entry = message.model_dump(exclude_none=True)
            entry.pop("thinking", None)
            history.append(entry)
            if not message.tool_calls:
                answer = message.content or ""
                break
            for call in message.tool_calls:
                name, args = call.function.name, dict(call.function.arguments)
                result = run_tool(registry, name, args, allow_lead_saving)
                if verbose:
                    print(f"   [tool] {name}({args}) -> {result[:200]!r}")
                history.append({"role": "tool", "tool_name": name, "content": result})
    else:
        answer = "Sorry, I could not finish that. Could you ask again in a simpler way?"
    history[user_index]["content"] = question   # keep the history short: drop the notes after use
    return answer


def trim_history(history, max_chars=9000):
    """Forget the oldest exchanges when the conversation gets long (a small GPU has a small context)."""
    def size():
        return sum(len(str(m.get("content", ""))) for m in history)
    while size() > max_chars:
        users = [i for i, m in enumerate(history) if m["role"] == "user"]
        if len(users) < 2:
            break
        del history[users[0]:users[1]]


def friendly_errors(function):
    try:
        return function()
    except ConnectionError:
        sys.exit("Cannot reach Ollama. Start the Ollama app (or run `ollama serve`) and try again.")
    except ollama.ResponseError as error:
        if error.status_code == 404:
            sys.exit(f"Ollama says: {error.error}\nPull the model first, for example:  ollama pull {CHAT_MODEL}")
        raise
    except RuntimeError as error:
        sys.exit(str(error))


# --------------------------------------------------------------------------- commands
def cmd_ingest(args):
    chunks = build_index()
    docs = sum(c["kind"] == "doc" for c in chunks)
    print(f"Indexed {len(chunks)} passages ({docs} from documents, {len(chunks) - docs} products) "
          f"with {EMBED_MODEL} -> {INDEX_FILE.name}")


def cmd_chat(args):
    history = [{"role": "system", "content": SYSTEM_PROMPT}]
    print(f"{AGENT_NAME} from {SHOP_NAME}  (model: {args.model}, rag: {args.rag}).  Type 'quit' to leave.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue
        started = time.time()
        answer = friendly_errors(lambda: run_turn(history, question, args.model, args.rag, args.verbose))
        print(f"\n{AGENT_NAME}: {answer}")
        if args.verbose:
            print(f"   ({time.time() - started:.1f} s)")
        trim_history(history)


def cmd_ask(args):
    history = [{"role": "system", "content": SYSTEM_PROMPT}]
    print(friendly_errors(lambda: run_turn(history, args.question, args.model, args.rag, args.verbose)))


EVAL_CASES = [   # (question, words that must appear (any one), words that must NOT appear)
    ("How much is delivery to Abuja?", ["6,500"], []),
    ("How long is the warranty on a laptop?", ["12"], []),
    ("Can I return something after 10 days?", ["7 days", "7-day", "seven"], []),
    ("Where is your store and when are you open?", ["Ikeja"], []),
    ("I have 400,000 naira for a laptop. What do you have?", ["Ayo Book 14", "P004"], ["Ayo Book 15"]),
    ("Is the Kora Lite phone available?", ["out of stock", "not available", "unavailable", "not in stock"], []),
    ("How much for 2 Zuri A1 phones delivered to Port Harcourt?", ["376,500"], []),
    ("I want 5 power banks delivered in Lagos. What is the total?", ["136,000"], []),
    ("Do you give a 3 year warranty on phones?", ["12"], []),
]


def cmd_eval(args):
    """Run the test questions through the agent and mark each one. Matching words is a crude check, but
    it catches the big failures: wrong numbers, invented facts, wrong tool."""
    global APPROVAL_MODE
    APPROVAL_MODE = "no"
    passed = 0
    for question, any_of, banned in EVAL_CASES:
        history = [{"role": "system", "content": SYSTEM_PROMPT}]
        answer = friendly_errors(lambda: run_turn(history, question, args.model, args.rag, args.verbose))
        low = answer.lower()
        ok = any(w.lower() in low for w in any_of) and not any(w.lower() in low for w in banned)
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'} | {question}\n       -> {answer[:160]!r}")
    print(f"\n{passed} of {len(EVAL_CASES)} passed  (model: {args.model}, rag: {args.rag})")


def cmd_doctor(args):
    """Check Ollama, the models, and how much of the model really sits in GPU memory."""
    client = get_client()
    try:
        installed = [m.model for m in client.list().models]
    except Exception as error:
        sys.exit(f"Cannot reach Ollama ({error}).\nStart the Ollama app, or run `ollama serve`, then try again.")
    print("Ollama is running. Models installed:", ", ".join(installed) or "none")
    for name in (args.model, EMBED_MODEL):
        found = any(m == name or m == f"{name}:latest" for m in installed)
        print(f"  {'ok     ' if found else 'MISSING'} {name}" + ("" if found else f"   ->  ollama pull {name}"))
    if not any(m.startswith(args.model.split(":")[0]) for m in installed):
        return
    print(f"Loading {args.model} with a context of {NUM_CTX} tokens (the first time can take a minute)...")
    try:
        reply = client.chat(model=args.model, messages=[{"role": "user", "content": "Say OK."}],
                            keep_alive="5m", options={"num_ctx": NUM_CTX})
    except ollama.ResponseError as error:
        sys.exit(f"Could not run the model: {error.error}")
    if reply.eval_count and reply.eval_duration:
        print(f"  speed: {reply.eval_count / reply.eval_duration * 1e9:.1f} tokens per second")
    for m in client.ps().models:
        share = 100 * m.size_vram / m.size if m.size else 0
        print(f"  {m.model}: {m.size / 1e9:.1f} GB in memory, {share:.0f}% of it on the GPU")
        if share < 95:
            print("  Part of the model runs on the CPU, which is slow. Try a smaller model "
                  "(qwen3:1.7b), a smaller NUM_CTX, or close other programs that use the GPU.")


def cmd_schema(args):
    """Show the tool descriptions that the ollama library builds from our functions and docstrings."""
    from ollama._utils import convert_function_to_tool
    for tool in tools_for("tool"):
        print(json.dumps(convert_function_to_tool(tool).model_dump(exclude_none=True), indent=2))


def cmd_check(args):
    """Offline self-tests. They need no Ollama and no GPU: they test our own logic."""
    global embed
    import re

    # 1. chunking
    text = (KB_DIR / "delivery_and_payment.md").read_text(encoding="utf-8")
    chunks = chunk_markdown(text, "delivery_and_payment.md")
    assert len(chunks) == 5 and all(len(c["text"].split()) < 160 for c in chunks), "chunking is wrong"
    assert any("Delivery fees" in c["text"] for c in chunks)
    print(f"test 1 ok: chunking gives {len(chunks)} short passages from delivery_and_payment.md")

    # 2. the quote maths, checked by hand
    assert "TOTAL: ₦401,500" in get_quote("P004", 1, "Abuja")
    assert "TOTAL: ₦376,500" in get_quote("P001", 2, "Port Harcourt")
    assert "TOTAL: ₦136,000" in get_quote("P010", 5, "Lagos")          # 5% off, then Lagos delivery
    assert "TOTAL: ₦878,750" in get_quote("P001", 5, "Lagos")          # discounted total over 300,000: free delivery
    assert "TOTAL: ₦258,500" in get_quote("P010", 10, "Port Harcourt")  # 10% off
    assert "TOTAL: ₦98,000" not in get_quote("P003", 1, "Lagos") and "OUT OF STOCK" in get_quote("P003")
    assert "Only 4" in get_quote("P002", 5, "Lagos")
    assert "TOTAL: ₦193,000" in get_quote("P001", 1, "Kano")           # other city: ₦8,000 fee
    assert "TOTAL: ₦185,000" in get_quote("P001", 1, "pickup")        # pickup is free
    print("test 2 ok: quotes are correct (discounts, free delivery, stock limits, other cities)")

    # 3. the documents and the code agree on the business rules
    docs = " ".join(p.read_text(encoding="utf-8") for p in KB_DIR.glob("*.md"))
    for number in (*DELIVERY_FEES.values(), OTHER_CITY_FEE, FREE_LAGOS_DELIVERY_FROM):
        assert money(number) in docs, f"{money(number)} is in the code but not in the documents"
    for minimum, percent in BULK_DISCOUNTS:
        assert f"{percent}% off" in docs and f"{minimum} or more" in docs, f"discount {percent}% for {minimum}+ is not in the documents"
    print("test 3 ok: fees and discounts in the code appear in the documents")

    # 4. retrieval plumbing, with a fake embedder made of word counts (no model needed)
    vocab = {}
    STOP = set("a an the is are of to in on for and or it you we our what how do does can i my with at be this that".split())

    def fake_embed(texts, prefix):
        out = []
        for t in texts:
            v = np.zeros(512)
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                if w not in STOP:
                    v[vocab.setdefault(w, len(vocab) % 512)] += 1
            out.append(v.tolist())
        return out

    real_embed, embed = embed, fake_embed
    try:
        all_chunks = []
        for path in sorted(KB_DIR.glob("*.md")):
            all_chunks += chunk_markdown(path.read_text(encoding="utf-8"), path.name)
        for p in load_products():
            all_chunks.append({"kind": "product", "source": "products.csv", "heading": p["name"], "sku": p["sku"],
                               "text": f"{p['name']} ({p['category']}). {p['description']}"})
        for c, v in zip(all_chunks, embed([c["text"] for c in all_chunks], DOC_PREFIX)):
            c["embedding"] = v
        global _index
        _index = Index({"embed_model": EMBED_MODEL, "chunks": all_chunks})
        top_doc = search("delivery fee abuja", k=1, kind="doc")[0][1]
        assert "Delivery fees" in top_doc["heading"], top_doc["heading"]
        listing = find_products("laptop for school work", max_price=400000)
        assert "P004" in listing and "P005" not in listing, listing
        assert "OUT OF STOCK" in find_products("budget phone first smartphone")
    finally:
        embed, _index = real_embed, None
    print("test 4 ok: retrieval finds the right passage, and find_products respects the budget")

    # 5. history trimming keeps the system prompt and the newest question
    history = [{"role": "system", "content": "s"}]
    for i in range(20):
        history += [{"role": "user", "content": "q" * 600}, {"role": "assistant", "content": "a" * 600}]
    trim_history(history)
    assert history[0]["role"] == "system" and history[-1]["role"] == "assistant" and len(history) < 41
    print("test 5 ok: long conversations are trimmed from the oldest end")
    print("\nAll offline tests passed.")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")       # so that ₦ prints on Windows too
    parser = argparse.ArgumentParser(description=f"{AGENT_NAME}, a local sales agent with RAG (Ollama)")
    parser.add_argument("command", choices=["ingest", "chat", "ask", "eval", "doctor", "check", "schema"])
    parser.add_argument("question", nargs="?", default="", help="for the 'ask' command")
    parser.add_argument("--model", default=CHAT_MODEL, help="the Ollama chat model")
    parser.add_argument("--rag", choices=["always", "tool"], default="always",
                        help="always: search the documents before every answer. tool: the model decides.")
    parser.add_argument("--verbose", action="store_true", help="show the retrieved notes and every tool call")
    args = parser.parse_args()
    commands = {"ingest": cmd_ingest, "chat": cmd_chat, "ask": cmd_ask, "eval": cmd_eval,
                "doctor": cmd_doctor, "check": cmd_check, "schema": cmd_schema}
    if args.command in ("ingest",):
        friendly_errors(lambda: commands[args.command](args))
    else:
        commands[args.command](args)


if __name__ == "__main__":
    main()
