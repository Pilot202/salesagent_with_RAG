# Ada, a local sales agent with RAG (Ollama)

Runs fully on your laptop. Designed for a 4 GB NVIDIA GPU. The shop (GadgetHub Demo Store) is fictional: replace the files in `kb/` with your own.

## Setup
1. Install Ollama from https://ollama.com
2. `ollama pull llama3.2:3b` and `ollama pull nomic-embed-text`
3. `pip install -r requirements.txt`
4. `python sales_agent.py ingest`

## Run
    python sales_agent.py check      # offline self-tests, no Ollama needed
    python sales_agent.py doctor     # Ollama running? models present? how much is on the GPU?
    python sales_agent.py ingest     # build the search index from kb/  (re-run after editing kb/)
    python sales_agent.py chat       # talk to Ada   (add --verbose to see tool calls)
    python sales_agent.py eval       # 9 test questions with a crude pass/fail
    python sales_agent.py schema     # show the tool descriptions the model receives

## Web app
Start the API and Streamlit frontend in separate terminals:

    uvicorn main:app --host 0.0.0.0 --port 8000
    streamlit run app.py

Open the Streamlit URL shown in the terminal (usually http://localhost:8501).
The frontend sends chat requests to `http://localhost:8000` by default; set
`SALES_AGENT_API_URL` if the API is hosted elsewhere. Ollama is the default chat
provider; set `LLM_PROVIDER=groq` to use the Groq model instead. Set
`GROQ_API_KEY` in your environment or a local `.env` file; the Groq model defaults
to `openai/gpt-oss-120b`. Set `CHAT_MODEL` to override the selected provider's
model, or `GROQ_REASONING_EFFORT` to change Groq's reasoning effort.

For example, add these entries to `.env` to select Groq:

    LLM_PROVIDER=groq
    GROQ_API_KEY=your-groq-api-key

Ollama is still used for document embeddings and search, including when Groq
handles chat, so keep Ollama running and ingest the knowledge base as usual.
Lead details are not saved through web chat because lead approval requires an
interactive shop-owner confirmation.

To run the API in Docker, build the image and publish port 8000. When Ollama is
running on the Docker host, configure the container with
`OLLAMA_HOST=http://host.docker.internal:11434`. Run Streamlit separately with
`streamlit run app.py`.

Options: `--model qwen3:1.7b` (smaller, faster), `--rag tool` (the model decides when to search).

## Files
- `kb/products.csv` - live prices and stock (read by the tools, never memorised by the model)
- `kb/*.md` - policies and FAQ (chunked, embedded, searched = RAG)
- `sales_agent.py` - everything else; read it top to bottom
- `index.json`, `leads.csv` - created when you run `ingest` / approve a lead

## Notes
- Check `doctor` says ~100% on GPU. If not, use a smaller model or lower `NUM_CTX`.
- If your Quadro is old (compute capability below 5.0, e.g. Kepler), Ollama falls back to the CPU: it still works, just slower.
- Tested here against a fake Ollama server (client code, tools, quote maths, approval step). Answer quality and speed with the real models depend on your machine: run `eval` and look.
