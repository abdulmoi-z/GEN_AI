import os
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

import psycopg
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage
from langchain_postgres import PostgresChatMessageHistory

load_dotenv()

MESSAGE_TABLE = "chat_message_store"
SESSIONS_TABLE = "chat_sessions"


def get_postgres_url() -> str:
    url = os.getenv("POSTGRES_URL")
    if not url:
        raise ValueError("POSTGRES_URL is not set in .env")
    return url


def get_demo_user_id() -> str:
    return os.getenv("DEMO_USER_ID", "demo_user_1")


def init_db() -> None:
    """Create the LangChain message table and user-scoped session metadata table."""
    conn_str = get_postgres_url()
    with psycopg.connect(conn_str) as conn:
        PostgresChatMessageHistory.create_tables(conn, MESSAGE_TABLE)
        with conn.cursor() as cur:
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {SESSIONS_TABLE} (
                    session_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                f"""
                CREATE INDEX IF NOT EXISTS idx_{SESSIONS_TABLE}_user_id
                ON {SESSIONS_TABLE} (user_id, updated_at DESC);
                """
            )
        conn.commit()


@contextmanager
def open_session_history(session_id: str) -> Iterator[PostgresChatMessageHistory]:
    """Keep the psycopg connection open inside the with-block, then close it cleanly."""
    conn = psycopg.connect(get_postgres_url())
    try:
        yield PostgresChatMessageHistory(
            MESSAGE_TABLE,
            session_id,
            sync_connection=conn,
        )
    finally:
        conn.close()


def upsert_session_metadata(
    session_id: str,
    title: str | None = None,
    user_id: str | None = None,
) -> None:
    """Register or update a session belonging to user_id."""
    uid = user_id or get_demo_user_id()
    clean_title = (title or "New Conversation").strip()[:80]
    now = datetime.now(timezone.utc)

    with psycopg.connect(get_postgres_url()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                INSERT INTO {SESSIONS_TABLE} (session_id, user_id, title, created_at, updated_at)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (session_id) DO UPDATE
                SET updated_at = EXCLUDED.updated_at,
                    title = CASE
                        WHEN {SESSIONS_TABLE}.title = 'New Conversation' AND EXCLUDED.title <> 'New Conversation'
                        THEN EXCLUDED.title
                        ELSE {SESSIONS_TABLE}.title
                    END;
                """,
                (session_id, uid, clean_title, now, now),
            )
        conn.commit()


def list_conversations_for_user(user_id: str | None = None) -> list[dict[str, Any]]:
    """Return all saved conversations for a user ordered by most recent update."""
    uid = user_id or get_demo_user_id()
    with psycopg.connect(get_postgres_url()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT session_id, title, created_at, updated_at
                FROM {SESSIONS_TABLE}
                WHERE user_id = %s
                ORDER BY updated_at DESC;
                """,
                (uid,),
            )
            rows = cur.fetchall()

    return [
        {
            "session_id": r[0],
            "title": r[1],
            "created_at": r[2].isoformat() if r[2] else "",
            "updated_at": r[3].isoformat() if r[3] else "",
        }
        for r in rows
    ]


def search_user_messages(query: str, user_id: str | None = None, limit: int = 8) -> list[dict[str, Any]]:
    """Search past message content across all sessions belonging to user_id."""
    uid = user_id or get_demo_user_id()
    pattern = f"%{query.strip()}%"
    with psycopg.connect(get_postgres_url()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT m.session_id, s.title, m.message->>'type' AS role, m.message->'data'->>'content' AS content, m.created_at
                FROM {MESSAGE_TABLE} m
                JOIN {SESSIONS_TABLE} s ON m.session_id::text = s.session_id
                WHERE s.user_id = %s
                  AND COALESCE(m.message->'data'->>'content', '') ILIKE %s
                ORDER BY m.created_at DESC
                LIMIT %s;
                """,
                (uid, pattern, limit),
            )
            rows = cur.fetchall()

    return [
        {
            "session_id": r[0],
            "title": r[1],
            "role": r[2],
            "content": r[3],
            "created_at": r[4].isoformat() if r[4] else "",
        }
        for r in rows
    ]


def delete_session_for_user(session_id: str, user_id: str | None = None) -> bool:
    """Delete messages and session metadata if the session belongs to user_id."""
    uid = user_id or get_demo_user_id()
    with psycopg.connect(get_postgres_url()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT 1 FROM {SESSIONS_TABLE} WHERE session_id = %s AND user_id = %s;",
                (session_id, uid),
            )
            if not cur.fetchone():
                return False

            cur.execute(f"DELETE FROM {MESSAGE_TABLE} WHERE session_id::text = %s;", (session_id,))
            cur.execute(
                f"DELETE FROM {SESSIONS_TABLE} WHERE session_id = %s AND user_id = %s;",
                (session_id, uid),
            )
        conn.commit()
    return True


def get_bounded_messages(session_id: str, max_messages: int = 12) -> list[BaseMessage]:
    """Fetch recent messages for prompt context windowing."""
    with open_session_history(session_id) as history:
        messages = history.messages
    return messages[-max_messages:]


if __name__ == "__main__":
    init_db()
    print("PostgreSQL tables initialized successfully.")