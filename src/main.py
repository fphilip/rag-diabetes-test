from fastapi import FastAPI, HTTPException, Response, status
from fastapi.middleware.cors import CORSMiddleware

from src.config import settings
from src.conversation import ConversationStore, SAFETY_NOTE, build_chat_prompt
from src.llm import LLMNotConfiguredError, build_llm_client
from src.rag.documents import load_ada_sources, load_documents, load_sources
from src.rag.retriever import ConversationalRetriever, build_extractive_answer
from src.schemas import (
    AdaSource,
    ChatRequest,
    ChatResponse,
    CorpusStats,
    Document,
    QueryRequest,
    QueryResponse,
    RetrieveRequest,
    RetrieveResponse,
    SessionCreateResponse,
    SessionResponse,
    Source,
)

sources = load_sources(settings.sources_path)
ada_sources = load_ada_sources(settings.ada_sources_path)
documents = load_documents(settings.documents_path)
retriever = ConversationalRetriever(
    documents=documents,
    chroma_path=settings.chroma_path,
    collection_name=settings.chroma_collection,
    embedding_model=settings.embedding_model,
)
conversation_store = ConversationStore(settings.conversations_path)
llm_client = build_llm_client(
    settings.llm_api_url,
    settings.llm_api_key,
    settings.llm_model,
    settings.llm_provider,
    settings.llm_timeout_seconds,
)

app = FastAPI(
    title=settings.app_name,
    description=(
        "API RAG para consultar informacion sobre diabetes desde fuentes "
        "prestigiosas con citas trazables."
    ),
    version=settings.app_version,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "null",
        "http://127.0.0.1:8601",
        "http://localhost:8601",
        "http://127.0.0.1:8000",
        "http://localhost:8000",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def read_root() -> dict[str, str]:
    return {
        "message": "Diabetes RAG API is running. Go to /docs for documentation.",
        "version": settings.app_version,
    }


@app.get("/health")
def health_check() -> dict[str, int | str]:
    return {
        "status": "ok",
        "documents": len(documents),
        "sources": len(sources),
        "ada_sources": len(ada_sources),
        "retriever": retriever.backend,
    }


@app.get("/sources", response_model=list[Source])
def list_sources() -> list[Source]:
    return sources


@app.get("/sources/ada", response_model=list[AdaSource])
def list_ada_sources() -> list[AdaSource]:
    return ada_sources


@app.get("/corpus", response_model=CorpusStats)
def corpus_stats() -> CorpusStats:
    return CorpusStats(
        documents=len(documents),
        sources=len(sources),
        ada_sources=len(ada_sources),
        enabled_ada_sources=sum(1 for source in ada_sources if source.enabled),
        vector_store=retriever.backend,
    )


@app.get("/documents", response_model=list[Document])
def list_documents() -> list[Document]:
    return documents


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    _, citations = retriever.search(request.question, request.top_k)
    answer = build_extractive_answer(request.question, citations)

    return QueryResponse(
        question=request.question,
        answer=answer,
        citations=citations,
        safety_note=f"{SAFETY_NOTE} Endpoint legacy: usa /retrieve o /chat para nuevas integraciones.",
    )


@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve(request: RetrieveRequest) -> RetrieveResponse:
    retrieval_query, citations = retriever.search(
        question=request.question,
        top_k=request.top_k,
        conversation_history=request.conversation_history,
        topic=request.topic,
    )
    return RetrieveResponse(
        question=request.question,
        retrieval_query=retrieval_query,
        citations=citations,
    )


@app.post("/sessions", response_model=SessionCreateResponse, status_code=status.HTTP_201_CREATED)
def create_session() -> SessionCreateResponse:
    return SessionCreateResponse(session_id=conversation_store.create_session())


@app.get("/sessions/{session_id}", response_model=SessionResponse)
def get_session(session_id: str) -> SessionResponse:
    session = conversation_store.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    return session


@app.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_session(session_id: str) -> Response:
    deleted = conversation_store.delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found.")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    session_id = conversation_store.ensure_session(request.session_id)
    history = conversation_store.get_history(session_id)
    retrieval_query, citations = retriever.search(
        question=request.message,
        top_k=request.top_k,
        conversation_history=history,
    )
    prompt = build_chat_prompt(request.message, history, citations)

    conversation_store.add_message(session_id, "user", request.message)

    if request.dry_run:
        return ChatResponse(
            session_id=session_id,
            answer="Dry run: LLM call skipped.",
            citations=citations,
            prompt=prompt,
            dry_run=True,
            safety_note=SAFETY_NOTE,
        )

    if not citations:
        answer = (
            "No encontre contexto suficiente en las fuentes ADA recuperadas para responder "
            "con seguridad. Consulta con un profesional sanitario para orientacion clinica."
        )
        conversation_store.add_message(session_id, "assistant", answer)
        return ChatResponse(
            session_id=session_id,
            answer=answer,
            citations=[],
            dry_run=False,
            safety_note=SAFETY_NOTE,
        )

    try:
        answer = llm_client.generate(prompt)
    except LLMNotConfiguredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No LLM provider configured. Use dry_run=true to inspect prompt and context.",
        ) from exc

    conversation_store.add_message(session_id, "assistant", answer)
    return ChatResponse(
        session_id=session_id,
        answer=answer,
        citations=citations,
        dry_run=False,
        safety_note=SAFETY_NOTE,
    )
