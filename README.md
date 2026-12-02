# Bola: AI Sales Assistant with RAG

Bola is a conversational sales assistant for GadgetHub Demo Store, a fictional
gadget shop in Lagos, Nigeria. Customers can ask about products, current prices
and stock, delivery, returns, warranties, and store policies. The project
combines retrieval-augmented generation (RAG) with agent tools for product
search and accurate quote calculations.

The chat model can run locally with Ollama or use Groq. Ollama provides document
embeddings and semantic search in either setup.

## Features

- Retrieves relevant product and policy information from a searchable knowledge
  base.
- Reads current product prices and stock directly from `kb/products.csv`.
- Calculates totals, bulk discounts, and delivery fees with Python tools.
- Supports Ollama and Groq chat models.
- Provides a command-line interface, a FastAPI service, and a Streamlit chat
  frontend.
- Requires interactive shop-owner approval before saving leads through the CLI.
- Includes offline self-checks and a nine-question evaluation command.

## Requirements

- Python 3.10 or newer
- [Ollama](https://ollama.com/) for embeddings and semantic search
- A Groq API key if using Groq for chat

## Setup

### 1. Install Ollama models

Install and start Ollama, then download the embedding model:

```shell
ollama pull nomic-embed-text
```

If you want Ollama to handle chat as well, download a chat model:

```shell
ollama pull qwen2.5:3b
```

### 2. Install Python dependencies

Create and activate a virtual environment, then install the dependencies:

```shell
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```shell
source .venv/bin/activate
```

Install packages:

```shell
pip install -r requirements.txt
```

### 3. Configure the chat provider

The default provider is Groq, using `openai/gpt-oss-120b`. Create a local `.env`
file in the project directory and add your key:

```dotenv
LLM_PROVIDER=groq
GROQ_API_KEY=your-groq-api-key
```

To use Ollama for chat instead, configure:

```dotenv
LLM_PROVIDER=ollama
CHAT_MODEL=qwen2.5:3b
```

The `.env` file is ignored by Git. Never commit API keys or other credentials.
You can also configure these values as environment variables. `CHAT_MODEL`
overrides the provider's default model, and `GROQ_REASONING_EFFORT` sets Groq's
reasoning effort.

### 4. Build the search index

With Ollama running and `nomic-embed-text` installed, create the local index:

```shell
python sales_agent.py ingest
```

Re-run ingestion after changing any Markdown knowledge-base files or product
descriptions.

## Run the application

### Command line

```shell
python sales_agent.py chat
```

Available commands:

```shell
python sales_agent.py check                 # Offline logic checks; no model required
python sales_agent.py doctor --model qwen2.5:3b  # Check Ollama and a local chat model
python sales_agent.py ingest                # Build the semantic search index
python sales_agent.py chat --verbose        # Chat and print retrieved content/tool calls
python sales_agent.py chat --rag tool        # Let the model decide when to search
python sales_agent.py ask "How much is delivery to Abuja?"
python sales_agent.py eval                  # Run the nine-question evaluation
python sales_agent.py schema                # Show agent tool definitions
```

The default RAG mode (`always`) retrieves relevant shop notes before answering.
Use `--rag tool` to let the model decide when to call the knowledge-search tool.
Use `--model MODEL_NAME` to select a different chat model.

### Web application

Start the API and Streamlit frontend in separate terminals:

```shell
uvicorn main:app --host 0.0.0.0 --port 8000
```

```shell
streamlit run app.py
```

Open the Streamlit URL printed in the terminal, typically
`http://localhost:8501`. The frontend connects to `http://localhost:8000` by
default; set `SALES_AGENT_API_URL` if the API is hosted at another address.

The API also exposes:

- `GET /health` — health check
- `POST /chat` — chat endpoint accepting a question and optional conversation
  history

Web chat does not save leads. Lead capture requires interactive approval, which
is available only in the command-line application.

### Docker

Build and run the API container:

```shell
docker build -t bola-sales-agent .
docker run --rm -p 8000:8000 \
  -e OLLAMA_HOST=http://host.docker.internal:11434 \
  --env-file .env \
  bola-sales-agent
```

Ollama must be running on the host with `nomic-embed-text` installed. Run the
Streamlit frontend separately with `streamlit run app.py`.

## Knowledge base and generated files

- `kb/products.csv` — product catalogue and current prices/stock
- `kb/*.md` — store FAQ, delivery/payment, return, and warranty information
- `sales_agent.py` — retrieval, tools, agent loop, and command-line interface
- `llm.py` — Groq chat client
- `main.py` — FastAPI application
- `app.py` — Streamlit frontend
- `index.json` — generated semantic search index; created by `ingest`
- `leads.csv` — created when an approved CLI lead is saved

The demo store and its contact details are fictional. Replace the files in
`kb/` with your own store information before adapting the application for real
customers.

## Validation and limitations

Run `python sales_agent.py check` for offline checks of document chunking,
quote calculations, business-rule consistency, and retrieval plumbing. Run
`python sales_agent.py eval` to test nine example questions against the selected
chat model. The evaluation uses simple expected-word checks; it is a smoke test,
not a comprehensive measure of answer quality.

Local model speed depends on your hardware. A smaller model can help on systems
with limited memory. When using Groq for chat, embeddings and document retrieval
still depend on a running local Ollama service.
