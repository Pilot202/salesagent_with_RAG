import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()


_client = None


def _get_client():
    global _client
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set")
    if _client is None:
        _client = Groq(api_key=api_key)
    return _client


def groq_chat(
    model: str,
    messages: list[dict],
    tools: list[dict],
    temperature: float = 0.2,
    max_completion_tokens: int = 2048,
    reasoning_effort: str = "medium",
):
    return _get_client().chat.completions.create(
        model=model,
        messages=messages,
        tools=tools,
        tool_choice="auto",
        temperature=temperature,
        max_completion_tokens=max_completion_tokens,
        reasoning_effort=reasoning_effort,
        stream=False,
    )


def groq_model(
    prompt: str,
    model: str = "openai/gpt-oss-120b",
    temperature: float = 1.3,
    max_completion_tokens: int = 2048,
    top_p: float = 1,
    reasoning_effort: str = "medium",
    stop=None,
) -> str:
    completion = _get_client().chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=temperature,
        max_completion_tokens=max_completion_tokens,
        top_p=top_p,
        reasoning_effort=reasoning_effort,
        stream=False,
        stop=stop
    )

    return completion.choices[0].message.content or ""