"""HTTP API for the local sales agent."""
from typing import Literal

import httpx
import ollama
from groq import APIConnectionError, APIStatusError
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import sales_agent


app = FastAPI(title="Sales Agent API", version="1.0.0")


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=30)


class ChatResponse(BaseModel):
    answer: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question must not be blank.")
    if not sales_agent.INDEX_FILE.exists():
        raise HTTPException(
            status_code=503,
            detail="Search index is missing. Run `python sales_agent.py ingest` first.",
        )

    history = [{"role": "system", "content": sales_agent.SYSTEM_PROMPT}]
    history.extend(
        {"role": message.role, "content": message.content}
        for message in request.history
    )
    sales_agent.trim_history(history)

    try:
        answer = sales_agent.run_turn(
            history,
            question,
            model=sales_agent.CHAT_MODEL,
            rag_mode="always",
            allow_lead_saving=False,
        )
    except httpx.HTTPError as error:
        raise HTTPException(
            status_code=503,
            detail="Cannot reach Ollama. Start Ollama and check OLLAMA_HOST.",
        ) from error
    except ollama.ResponseError as error:
        detail = error.error
        if error.status_code == 404:
            detail = f"{detail}. Pull the configured model with `ollama pull {sales_agent.CHAT_MODEL}`."
        raise HTTPException(status_code=503, detail=detail) from error
    except APIConnectionError as error:
        raise HTTPException(
            status_code=503,
            detail="Cannot reach Groq. Check the network connection and GROQ_API_KEY.",
        ) from error
    except APIStatusError as error:
        raise HTTPException(
            status_code=503,
            detail=f"Groq request failed (HTTP {error.status_code}): {error.message}",
        ) from error
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=503,
            detail="A required agent file is missing. Check the kb/ folder and search index.",
        ) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    return ChatResponse(answer=answer)
