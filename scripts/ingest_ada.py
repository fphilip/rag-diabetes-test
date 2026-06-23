import argparse
import json
import re
from pathlib import Path
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup


DEFAULT_SOURCES_PATH = Path("data/ada_sources.json")
DEFAULT_OUTPUT_PATH = Path("data/documents/ada_documents.jsonl")
DEFAULT_CHROMA_PATH = Path("data/index/chroma")
DEFAULT_COLLECTION = "ada_diabetes"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
ALLOWED_DOMAIN = "diabetes.org"
SKIP_LINES = {
    "give today",
    "give today and change lives!",
    "learn more",
    "read more",
    "find out more",
    "take the test",
    "get started",
    "start cooking",
}
SKIP_PREFIXES = (
    "with your support, the american diabetes association",
    "your go-to location for free diabetes-friendly recipes",
)


def validate_ada_url(url: str) -> None:
    hostname = urlparse(url).hostname or ""
    if hostname != ALLOWED_DOMAIN:
        raise ValueError(f"Only {ALLOWED_DOMAIN} URLs are allowed: {url}")


def fetch_html(url: str, timeout: int = 20) -> str:
    response = requests.get(
        url,
        timeout=timeout,
        headers={
            "User-Agent": "diabetes-rag-api/0.2 educational corpus builder",
            "Accept": "text/html,application/xhtml+xml",
        },
    )
    response.raise_for_status()
    return response.text


def extract_main_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "noscript", "svg", "form"]):
        tag.decompose()

    main = soup.find("main") or soup.find(attrs={"role": "main"}) or soup.body or soup
    raw_lines = [line.strip() for line in main.get_text("\n").splitlines()]
    lines = []
    for line in raw_lines:
        normalized = line.lower()
        if not line or normalized.startswith("image"):
            continue
        if normalized in SKIP_LINES:
            continue
        if any(normalized.startswith(prefix) for prefix in SKIP_PREFIXES):
            continue
        lines.append(line)

    return "\n".join(lines)


def chunk_text(text: str, max_chars: int = 900) -> list[str]:
    paragraphs = [paragraph.strip() for paragraph in text.splitlines() if paragraph.strip()]
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        if len(current) + len(paragraph) + 2 <= max_chars:
            current = f"{current}\n{paragraph}".strip()
            continue

        if current:
            chunks.append(current)
        current = paragraph[:max_chars]

    if current:
        chunks.append(current)

    return chunks


def load_sources(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as file:
        return [source for source in json.load(file) if source.get("enabled", True)]


def write_jsonl(records: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=True) + "\n")


def upsert_chroma(
    records: list[dict],
    persist_path: Path,
    collection_name: str,
    embedding_model: str,
) -> int:
    import chromadb
    from sentence_transformers import SentenceTransformer

    persist_path.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(embedding_model)
    client = chromadb.PersistentClient(path=str(persist_path))
    collection = client.get_or_create_collection(collection_name)

    documents = [record["text"] for record in records]
    embeddings = model.encode(documents, show_progress_bar=True).tolist()
    metadatas = [
        {
            "source_id": record["source_id"],
            "title": record["title"],
            "url": record["url"],
            "topic": record.get("topic"),
            "language": record.get("language", "en"),
        }
        for record in records
    ]

    collection.upsert(
        ids=[record["id"] for record in records],
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    return collection.count()


def build_records(sources: list[dict]) -> list[dict]:
    records: list[dict] = []

    for source in sources:
        validate_ada_url(source["url"])
        text = extract_main_text(fetch_html(source["url"]))
        for index, chunk in enumerate(chunk_text(text), start=1):
            records.append(
                {
                    "id": f"{source['id']}-{index:03d}",
                    "source_id": "ada",
                    "title": source["title"],
                    "url": source["url"],
                    "topic": source["topic"],
                    "language": source.get("language", "en"),
                    "text": chunk,
                }
            )

    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a local ADA corpus and Chroma index for the RAG API.")
    parser.add_argument("--sources", type=Path, default=DEFAULT_SOURCES_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--chroma-path", type=Path, default=DEFAULT_CHROMA_PATH)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--skip-chroma", action="store_true")
    parser.add_argument("--require-chroma", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = build_records(load_sources(args.sources))
    write_jsonl(records, args.output)
    print(f"Wrote {len(records)} ADA chunks to {args.output}")

    if args.skip_chroma:
        return

    try:
        count = upsert_chroma(records, args.chroma_path, args.collection, args.embedding_model)
    except ImportError as exc:
        message = (
            "Skipped Chroma upsert because chromadb and sentence-transformers are not installed. "
            "Install requirements or rerun with --skip-chroma."
        )
        if args.require_chroma:
            raise RuntimeError(message) from exc
        print(message)
        return

    print(f"Upserted {len(records)} chunks into Chroma collection '{args.collection}' ({count} total).")


if __name__ == "__main__":
    main()
