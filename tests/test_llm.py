import httpx

from src.llm import HTTPLLMClient


def test_ollama_provider_disables_streaming_and_reads_response(monkeypatch):
    captured = {}

    def fake_post(url, json, headers, timeout):
        captured["url"] = url
        captured["json"] = json
        captured["headers"] = headers
        captured["timeout"] = timeout
        request = httpx.Request("POST", url)
        return httpx.Response(200, json={"response": "Ollama answer"}, request=request)

    monkeypatch.setattr("src.llm.httpx.post", fake_post)

    client = HTTPLLMClient(
        api_url="http://127.0.0.1:11434/api/generate",
        model="llama3.2",
        provider="ollama",
        timeout_seconds=60,
    )

    assert client.generate("Prompt") == "Ollama answer"
    assert captured["json"] == {
        "prompt": "Prompt",
        "model": "llama3.2",
        "stream": False,
    }


def test_generic_provider_does_not_add_ollama_stream_flag(monkeypatch):
    captured = {}

    def fake_post(url, json, headers, timeout):
        captured["json"] = json
        request = httpx.Request("POST", url)
        return httpx.Response(200, json={"answer": "Generic answer"}, request=request)

    monkeypatch.setattr("src.llm.httpx.post", fake_post)

    client = HTTPLLMClient(
        api_url="http://example.test/generate",
        model="example-model",
        provider="generic",
    )

    assert client.generate("Prompt") == "Generic answer"
    assert captured["json"] == {
        "prompt": "Prompt",
        "model": "example-model",
    }
