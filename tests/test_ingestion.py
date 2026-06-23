import pytest

from scripts.ingest_ada import build_records, chunk_text, validate_ada_url


def test_validate_ada_url_rejects_external_domains():
    with pytest.raises(ValueError):
        validate_ada_url("https://example.com/about-diabetes")


def test_chunk_text_preserves_content_in_bounded_chunks():
    chunks = chunk_text("A1C diagnosis\n" + ("diabetes " * 200), max_chars=120)

    assert chunks
    assert all(len(chunk) <= 120 for chunk in chunks)
    assert "A1C diagnosis" in chunks[0]


def test_build_records_adds_required_metadata(monkeypatch):
    def fake_fetch_html(url: str) -> str:
        return "<main><h1>A1C</h1><p>Diabetes is diagnosed at an A1C of 6.5% or higher.</p></main>"

    monkeypatch.setattr("scripts.ingest_ada.fetch_html", fake_fetch_html)

    records = build_records(
        [
            {
                "id": "ada-a1c",
                "title": "Understanding A1C",
                "url": "https://diabetes.org/about-diabetes/a1c",
                "topic": "a1c",
                "language": "en",
            }
        ]
    )

    assert records
    record = records[0]
    assert record["source_id"] == "ada"
    assert record["topic"] == "a1c"
    assert record["language"] == "en"
    assert record["url"].startswith("https://diabetes.org/")
    assert "6.5%" in record["text"]
