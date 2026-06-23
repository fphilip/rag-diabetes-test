from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.schemas import Citation, ConversationMessage, Document


class TfidfRetriever:
    def __init__(self, documents: list[Document]):
        if not documents:
            raise ValueError("At least one document is required to build the retriever.")

        self.documents = documents
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            stop_words=None,
        )
        self.document_matrix = self.vectorizer.fit_transform(
            [self._searchable_text(document) for document in documents]
        )

    def search(self, question: str, top_k: int, topic: str | None = None) -> list[Citation]:
        query_vector = self.vectorizer.transform([question])
        similarities = cosine_similarity(query_vector, self.document_matrix).flatten()
        ranked_indexes = similarities.argsort()[::-1]

        citations: list[Citation] = []
        for index in ranked_indexes:
            document = self.documents[index]
            if topic and document.topic != topic:
                continue

            score = float(similarities[index])
            if score <= 0:
                continue

            citations.append(document_to_citation(document, round(score, 4)))
            if len(citations) >= top_k:
                break

        return citations

    @staticmethod
    def _searchable_text(document: Document) -> str:
        return f"{document.title}\n{document.topic or ''}\n{document.text}"


class ChromaRetriever:
    def __init__(self, persist_path: Path, collection_name: str, embedding_model: str):
        try:
            import chromadb
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("chromadb and sentence-transformers are required.") from exc

        self._model = SentenceTransformer(embedding_model)
        client = chromadb.PersistentClient(path=str(persist_path))
        self._collection = client.get_or_create_collection(collection_name)

    def search(self, question: str, top_k: int, topic: str | None = None) -> list[Citation]:
        where = {"topic": topic} if topic else None
        results = self._collection.query(
            query_embeddings=[self._model.encode(question).tolist()],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        citations: list[Citation] = []
        ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for document_id, text, metadata, distance in zip(ids, documents, metadatas, distances):
            score = max(0.0, 1.0 - float(distance))
            citations.append(
                Citation(
                    document_id=document_id,
                    source_id=str(metadata.get("source_id", "")),
                    title=str(metadata.get("title", "")),
                    url=str(metadata.get("url", "")),
                    score=round(score, 4),
                    excerpt=excerpt(text),
                    topic=metadata.get("topic"),
                    language=str(metadata.get("language", "en")),
                )
            )

        return citations


class ConversationalRetriever:
    def __init__(
        self,
        documents: list[Document],
        chroma_path: Path,
        collection_name: str,
        embedding_model: str,
    ):
        self.backend = "tfidf"
        self._retriever: TfidfRetriever | ChromaRetriever = TfidfRetriever(documents)

        try:
            chroma = ChromaRetriever(chroma_path, collection_name, embedding_model)
            if chroma.search("diabetes", 1):
                self._retriever = chroma
                self.backend = "chroma"
        except RuntimeError:
            pass
        except Exception:
            pass

    def search(
        self,
        question: str,
        top_k: int,
        conversation_history: list[ConversationMessage] | None = None,
        topic: str | None = None,
    ) -> tuple[str, list[Citation]]:
        retrieval_query = build_retrieval_query(question, conversation_history or [])
        return retrieval_query, self._retriever.search(retrieval_query, top_k, topic)


def build_retrieval_query(question: str, history: list[ConversationMessage], max_messages: int = 6) -> str:
    if not history:
        return question

    recent = history[-max_messages:]
    summary = " ".join(f"{message.role}: {message.content}" for message in recent)
    return f"Conversation summary: {summary}\nLatest question: {question}"


def document_to_citation(document: Document, score: float) -> Citation:
    return Citation(
        document_id=document.id,
        source_id=document.source_id,
        title=document.title,
        url=document.url,
        score=score,
        excerpt=excerpt(document.text),
        topic=document.topic,
        language=document.language,
    )


def excerpt(text: str, max_chars: int = 900) -> str:
    if len(text) <= max_chars:
        return text

    return text[: max_chars - 3].rsplit(" ", 1)[0] + "..."


def build_extractive_answer(question: str, citations: list[Citation]) -> str:
    if not citations:
        return (
            "No encontre informacion suficiente en las fuentes cargadas para responder "
            "con citas. Prueba reformular la pregunta o anadir documentos al corpus."
        )

    context = " ".join(citation.excerpt for citation in citations[:3])
    return (
        f"Segun las fuentes recuperadas para la pregunta '{question}', {context} "
        "Esta respuesta es informativa y debe verificarse con un profesional sanitario."
    )
