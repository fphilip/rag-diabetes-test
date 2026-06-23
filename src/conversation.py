import sqlite3
import uuid
from pathlib import Path

from src.schemas import Citation, ConversationMessage, SessionResponse, StoredMessage


SAFETY_NOTE = (
    "Informacion educativa basada en fuentes ADA recuperadas. No sustituye diagnostico, "
    "tratamiento ni seguimiento por profesionales sanitarios."
)


SYSTEM_PROMPT = """You are an educational diabetes assistant grounded only in retrieved American Diabetes Association context.

Rules:
- Answer only with the retrieved context. If the context is insufficient, say that clearly.
- Cite the provided sources in the answer using their citation numbers.
- Do not diagnose, prescribe, change medication, or replace a clinician.
- Escalate to a healthcare professional for severe symptoms, emergencies, pregnancy, hypoglycemia, hyperglycemia, or therapy decisions.
- Keep the answer concise and educational."""


class ConversationStore:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def create_session(self) -> str:
        session_id = str(uuid.uuid4())
        with self._connect() as connection:
            connection.execute("insert into sessions (id) values (?)", (session_id,))
        return session_id

    def ensure_session(self, session_id: str | None) -> str:
        if not session_id:
            return self.create_session()

        with self._connect() as connection:
            row = connection.execute("select id from sessions where id = ?", (session_id,)).fetchone()
            if row:
                return session_id
            connection.execute("insert into sessions (id) values (?)", (session_id,))
        return session_id

    def add_message(self, session_id: str, role: str, content: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "insert into messages (session_id, role, content) values (?, ?, ?)",
                (session_id, role, content),
            )

    def get_history(self, session_id: str, limit: int = 12) -> list[ConversationMessage]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                select role, content
                from messages
                where session_id = ?
                order by id desc
                limit ?
                """,
                (session_id, limit),
            ).fetchall()

        return [ConversationMessage(role=row["role"], content=row["content"]) for row in reversed(rows)]

    def get_session(self, session_id: str) -> SessionResponse | None:
        with self._connect() as connection:
            session = connection.execute(
                "select id, created_at from sessions where id = ?",
                (session_id,),
            ).fetchone()
            if not session:
                return None

            messages = connection.execute(
                """
                select id, role, content, created_at
                from messages
                where session_id = ?
                order by id asc
                """,
                (session_id,),
            ).fetchall()

        return SessionResponse(
            session_id=session["id"],
            created_at=session["created_at"],
            messages=[
                StoredMessage(
                    id=message["id"],
                    role=message["role"],
                    content=message["content"],
                    created_at=message["created_at"],
                )
                for message in messages
            ],
        )

    def delete_session(self, session_id: str) -> bool:
        with self._connect() as connection:
            connection.execute("delete from messages where session_id = ?", (session_id,))
            cursor = connection.execute("delete from sessions where id = ?", (session_id,))
        return cursor.rowcount > 0

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def _init_db(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                create table if not exists sessions (
                    id text primary key,
                    created_at text not null default current_timestamp
                );

                create table if not exists messages (
                    id integer primary key autoincrement,
                    session_id text not null references sessions(id) on delete cascade,
                    role text not null check (role in ('user', 'assistant', 'system')),
                    content text not null,
                    created_at text not null default current_timestamp
                );

                create index if not exists idx_messages_session_id
                on messages(session_id, id);
                """
            )


def build_chat_prompt(
    message: str,
    history: list[ConversationMessage],
    citations: list[Citation],
) -> str:
    history_text = "\n".join(f"{item.role}: {item.content}" for item in history[-8:]) or "No prior messages."
    context_text = "\n\n".join(
        (
            f"[{index}] {citation.title}\n"
            f"URL: {citation.url}\n"
            f"Topic: {citation.topic or 'unknown'}\n"
            f"Excerpt: {citation.excerpt}"
        )
        for index, citation in enumerate(citations, start=1)
    )
    if not context_text:
        context_text = "No retrieved ADA context."

    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Conversation history:\n{history_text}\n\n"
        f"Retrieved ADA context:\n{context_text}\n\n"
        f"User message:\n{message}\n\n"
        "Answer:"
    )
