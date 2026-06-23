from fastapi.testclient import TestClient

from src.main import app


client = TestClient(app)


def test_health_check_reports_ada_corpus():
    response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["sources"] == 1
    assert payload["ada_sources"] >= 1
    assert payload["documents"] >= 1
    assert payload["retriever"] in {"tfidf", "chroma"}


def test_cors_allows_file_based_conversation_test_page():
    response = client.options(
        "/sessions",
        headers={
            "Origin": "null",
            "Access-Control-Request-Method": "POST",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "null"


def test_query_returns_ada_citations():
    response = client.post(
        "/query",
        json={"question": "What are common diabetes symptoms?", "top_k": 3},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["citations"]
    assert all(citation["source_id"] == "ada" for citation in payload["citations"])


def test_retrieve_returns_a1c_context_with_topic_filter():
    response = client.post(
        "/retrieve",
        json={"question": "What A1C level diagnoses diabetes?", "top_k": 3, "topic": "a1c"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["citations"]
    assert all(citation["topic"] == "a1c" for citation in payload["citations"])
    assert any("6.5%" in citation["excerpt"] for citation in payload["citations"])


def test_retrieve_uses_conversation_history_for_follow_up():
    response = client.post(
        "/retrieve",
        json={
            "question": "What number means diabetes?",
            "conversation_history": [{"role": "user", "content": "We are discussing A1C results."}],
            "top_k": 3,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert "A1C" in payload["retrieval_query"]
    assert payload["citations"]


def test_sessions_and_chat_dry_run_store_user_message():
    session_response = client.post("/sessions")
    assert session_response.status_code == 201
    session_id = session_response.json()["session_id"]

    chat_response = client.post(
        "/chat",
        json={
            "session_id": session_id,
            "message": "What are common symptoms of diabetes?",
            "top_k": 2,
            "dry_run": True,
        },
    )

    assert chat_response.status_code == 200
    chat_payload = chat_response.json()
    assert chat_payload["dry_run"] is True
    assert chat_payload["prompt"]
    assert chat_payload["citations"]

    stored_response = client.get(f"/sessions/{session_id}")
    assert stored_response.status_code == 200
    stored_payload = stored_response.json()
    assert stored_payload["messages"]
    assert stored_payload["messages"][0]["role"] == "user"

    delete_response = client.delete(f"/sessions/{session_id}")
    assert delete_response.status_code == 204


def test_chat_without_llm_returns_503_when_not_dry_run():
    response = client.post(
        "/chat",
        json={"message": "What is A1C?", "top_k": 2},
    )

    assert response.status_code == 503
