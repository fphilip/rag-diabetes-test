from pydantic import BaseModel, Field


class Source(BaseModel):
    id: str
    name: str
    url: str
    type: str
    notes: str


class AdaSource(BaseModel):
    id: str
    title: str
    url: str
    topic: str
    language: str = "en"
    enabled: bool = True


class Document(BaseModel):
    id: str
    source_id: str
    title: str
    url: str
    text: str
    topic: str | None = None
    language: str = "en"


class Citation(BaseModel):
    document_id: str
    source_id: str
    title: str
    url: str
    score: float
    excerpt: str
    topic: str | None = None
    language: str = "en"


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    top_k: int = Field(default=4, ge=1, le=10)

    model_config = {
        "json_schema_extra": {
            "example": {
                "question": "Cuales son los sintomas comunes de la diabetes?",
                "top_k": 3,
            }
        }
    }


class QueryResponse(BaseModel):
    question: str
    answer: str
    citations: list[Citation]
    safety_note: str


class ConversationMessage(BaseModel):
    role: str = Field(..., pattern="^(user|assistant|system)$")
    content: str = Field(..., min_length=1, max_length=5000)


class RetrieveRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    conversation_history: list[ConversationMessage] = Field(default_factory=list)
    top_k: int = Field(default=4, ge=1, le=10)
    topic: str | None = Field(default=None, min_length=1, max_length=100)

    model_config = {
        "json_schema_extra": {
            "example": {
                "question": "What A1C level is used to diagnose diabetes?",
                "conversation_history": [],
                "top_k": 4,
                "topic": "a1c",
            }
        }
    }


class RetrieveResponse(BaseModel):
    question: str
    retrieval_query: str
    citations: list[Citation]


class SessionCreateResponse(BaseModel):
    session_id: str


class StoredMessage(BaseModel):
    id: int
    role: str
    content: str
    created_at: str


class SessionResponse(BaseModel):
    session_id: str
    created_at: str
    messages: list[StoredMessage]


class ChatRequest(BaseModel):
    session_id: str | None = Field(default=None, min_length=1, max_length=100)
    message: str = Field(..., min_length=3, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=10)
    dry_run: bool = False


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    citations: list[Citation]
    prompt: str | None = None
    dry_run: bool = False
    safety_note: str


class CorpusStats(BaseModel):
    documents: int
    sources: int
    ada_sources: int
    enabled_ada_sources: int
    vector_store: str
