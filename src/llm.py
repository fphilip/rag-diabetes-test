from typing import Any

import httpx


class LLMNotConfiguredError(RuntimeError):
    pass


class LLMClient:
    def generate(self, prompt: str) -> str:
        raise NotImplementedError


class DisabledLLMClient(LLMClient):
    def generate(self, prompt: str) -> str:
        raise LLMNotConfiguredError("No LLM provider is configured.")


class HTTPLLMClient(LLMClient):
    def __init__(
        self,
        api_url: str,
        api_key: str | None = None,
        model: str | None = None,
        provider: str = "generic",
        timeout_seconds: int = 30,
    ):
        self.api_url = api_url
        self.api_key = api_key
        self.model = model
        self.provider = provider
        self.timeout_seconds = timeout_seconds

    def generate(self, prompt: str) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: dict[str, Any] = {"prompt": prompt}
        if self.model:
            payload["model"] = self.model
        if self.provider == "ollama":
            payload["stream"] = False

        response = httpx.post(
            self.api_url,
            json=payload,
            headers=headers,
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        data = response.json()

        if isinstance(data, dict):
            for key in ("answer", "text", "content", "response"):
                value = data.get(key)
                if isinstance(value, str):
                    return value

            choices = data.get("choices")
            if isinstance(choices, list) and choices:
                message = choices[0].get("message") if isinstance(choices[0], dict) else None
                if isinstance(message, dict) and isinstance(message.get("content"), str):
                    return message["content"]

        raise ValueError("LLM response did not include a supported text field.")


def build_llm_client(
    api_url: str | None,
    api_key: str | None,
    model: str | None,
    provider: str,
    timeout_seconds: int,
) -> LLMClient:
    if not api_url:
        return DisabledLLMClient()
    return HTTPLLMClient(api_url, api_key, model, provider, timeout_seconds)
