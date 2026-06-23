import json
from pathlib import Path

from src.schemas import AdaSource, Document, Source


def load_sources(path: Path) -> list[Source]:
    with path.open("r", encoding="utf-8") as file:
        return [Source(**source) for source in json.load(file)]


def load_ada_sources(path: Path) -> list[AdaSource]:
    with path.open("r", encoding="utf-8") as file:
        return [AdaSource(**source) for source in json.load(file)]


def load_documents(path: Path) -> list[Document]:
    documents: list[Document] = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                documents.append(Document(**json.loads(line)))

    return documents
