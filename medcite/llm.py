"""Minimal client for any OpenAI-compatible chat endpoint (Ollama, llama.cpp, vLLM...)."""

import httpx

from .config import settings


class LLMUnavailable(RuntimeError):
    """The model could not be reached or returned something unusable."""


class ChatClient:
    def __init__(self, url: str = settings.llm_url, model: str = settings.llm_model):
        self.url = url.rstrip("/")
        self.model = model
        headers = (
            {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}
        )
        self.http = httpx.Client(timeout=settings.llm_timeout_s, headers=headers)

    def complete(self, system: str, user: str, max_tokens: int = 220) -> str:
        try:
            body = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0,
                "max_tokens": max_tokens,
            }
            if settings.llm_reasoning:
                body["reasoning_effort"] = settings.llm_reasoning
            response = self.http.post(f"{self.url}/chat/completions", json=body)
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"].strip()
        except (httpx.HTTPError, KeyError, IndexError, ValueError, AttributeError) as error:
            raise LLMUnavailable(str(error)) from error
