from functools import lru_cache
from typing import Any

from langchain_core.tools import tool

from memory import (
    delete_session_for_user,
    list_conversations_for_user,
    search_user_messages,
)
from retriever import build_hybrid_retriever


@lru_cache(maxsize=1)
def get_cached_retriever():
    """Cache the hybrid retriever so Chroma and BM25 load once per process."""
    return build_hybrid_retriever(top_k=6)


def retrieve_report_chunks(query: str, max_chunks: int = 6) -> list[dict[str, Any]]:
    """Run hybrid retrieval and return structured chunk dictionaries for both LLM and UI."""
    retriever = get_cached_retriever()
    docs = retriever.invoke(query)[:max_chunks]

    results: list[dict[str, Any]] = []
    for doc in docs:
        meta = doc.metadata or {}
        results.append(
            {
                "page": meta.get("page", "Unknown"),
                "chapter": meta.get("chapter", "Unknown Chapter"),
                "chunk_type": meta.get("chunk_type", "text"),
                "source": meta.get("source", "hies_2024_25_social_report.pdf"),
                "needs_review": bool(meta.get("needs_review", False)),
                "content": doc.page_content.strip(),
            }
        )
    return results


@tool
def search_report(query: str) -> str:
    """Search the PBS HIES 2024-25 Social Indicators Report for statistics, tables, chapters, and household indicators."""
    chunks = retrieve_report_chunks(query=query, max_chunks=6)
    if not chunks:
        return "NO_REPORT_EVIDENCE_FOUND: No matching passages or tables were found in the HIES 2024-25 report."

    formatted_blocks: list[str] = []
    for idx, item in enumerate(chunks, start=1):
        review_note = " | table_needs_review=True" if item["needs_review"] else ""
        header = (
            f"[Result {idx} | Page {item['page']} | Chapter: {item['chapter']} | "
            f"Type: {item['chunk_type']}{review_note}]"
        )
        formatted_blocks.append(f"{header}\n{item['content']}")

    return "\n\n---\n\n".join(formatted_blocks)


@tool
def search_chat_history(query: str) -> str:
    """Search the current user's saved past chat messages in PostgreSQL for a keyword or topic."""
    matches = search_user_messages(query=query, limit=8)
    if not matches:
        return f"NO_CHAT_HISTORY_FOUND: No saved messages matched '{query}'."

    lines: list[str] = []
    for idx, m in enumerate(matches, start=1):
        snippet = (m.get("content") or "").replace("\n", " ").strip()
        if len(snippet) > 300:
            snippet = snippet[:297] + "..."
        lines.append(
            f"{idx}. [Session: {m['session_id']} | Title: {m['title']} | Role: {m['role']} | Time: {m['created_at']}]\n"
            f"   {snippet}"
        )
    return "\n".join(lines)


@tool
def list_user_conversations() -> str:
    """List all saved conversations (session_id, title, created_at, updated_at) for the current user."""
    sessions = list_conversations_for_user()
    if not sessions:
        return "NO_CONVERSATIONS_FOUND: The user has no saved conversations yet."

    lines: list[str] = []
    for idx, s in enumerate(sessions, start=1):
        lines.append(
            f"{idx}. session_id={s['session_id']} | title={s['title']!r} | "
            f"created={s['created_at']} | updated={s['updated_at']}"
        )
    return "\n".join(lines)


@tool
def delete_conversation(session_id: str, confirm: bool = False) -> str:
    """Delete a saved conversation and its messages from PostgreSQL by session_id.
    Only set confirm=True after the user has explicitly confirmed they want to delete that specific conversation.
    """
    if not confirm:
        return (
            f"CONFIRMATION_REQUIRED: Deletion of session '{session_id}' was not executed because confirm=False. "
            "Ask the user to explicitly confirm before calling delete_conversation with confirm=True."
        )

    deleted = delete_session_for_user(session_id=session_id.strip())
    if not deleted:
        return f"DELETE_FAILED: Conversation '{session_id}' was not found for the current user."

    return f"DELETED: Conversation '{session_id}' and all its messages were permanently removed."


ALL_TOOLS = [
    search_report,
    search_chat_history,
    list_user_conversations,
    delete_conversation,
]

TOOL_MAP = {t.name: t for t in ALL_TOOLS}


if __name__ == "__main__":
    print("Registered tools:", list(TOOL_MAP.keys()))
    print("\n--- Testing search_report ---")
    print(search_report.invoke({"query": "net enrolment rate primary"})[:500])