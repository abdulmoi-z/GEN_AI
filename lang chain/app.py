import uuid
from typing import Any

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from agent import run_agent_turn
from memory import (
    delete_session_for_user,
    init_db,
    list_conversations_for_user,
    open_session_history,
)

st.set_page_config(
    page_title="Pakistan Household Insights Assistant",
    page_icon="📊",
    layout="wide",
)


def load_messages_from_db(session_id: str) -> list[dict[str, Any]]:
    """Load persisted user and assistant messages from PostgreSQL for display."""
    with open_session_history(session_id) as history:
        raw_messages = history.messages

    ui_messages: list[dict[str, Any]] = []
    for msg in raw_messages:
        if isinstance(msg, HumanMessage):
            ui_messages.append({"role": "user", "content": str(msg.content)})
        elif isinstance(msg, AIMessage) and msg.content:
            ui_messages.append({"role": "assistant", "content": str(msg.content)})
    return ui_messages


def start_new_chat() -> None:
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.messages = []
    st.session_state.confirm_delete_id = None


def switch_conversation(session_id: str) -> None:
    st.session_state.session_id = session_id
    st.session_state.messages = load_messages_from_db(session_id)
    st.session_state.confirm_delete_id = None


def render_citations(citations: list[dict[str, Any]], tool_trace: list[dict[str, Any]] | None = None) -> None:
    """Render page/chapter citations and optional chunk/tool details under an answer."""
    if not citations and not tool_trace:
        return

    if citations:
        unique_refs = []
        seen = set()
        for c in citations:
            ref = f"Page {c.get('page')} ({c.get('chapter')})"
            if ref not in seen:
                seen.add(ref)
                unique_refs.append(ref)
        st.caption("Sources: " + " • ".join(unique_refs))

    with st.expander("View retrieved report chunks & tool calls"):
        if tool_trace:
            st.markdown("**Tools executed:**")
            for t in tool_trace:
                st.code(f"{t.get('tool')}({t.get('args')})", language="python")
        if citations:
            st.markdown("**Retrieved HIES 2024–25 chunks:**")
            for idx, ch in enumerate(citations, start=1):
                st.markdown(
                    f"**[{idx}] Page {ch.get('page')} | {ch.get('chapter')} | Type: `{ch.get('chunk_type')}`**"
                )
                st.text(ch.get("content", ""))


def main() -> None:
    init_db()

    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "confirm_delete_id" not in st.session_state:
        st.session_state.confirm_delete_id = None

    # --- Sidebar: New Chat, Reopen Conversations, Confirmation-Gated Delete ---
    with st.sidebar:
        st.header("Conversations")
        if st.button("+ New Chat", use_container_width=True, type="primary"):
            start_new_chat()
            st.rerun()

        st.divider()
        conversations = list_conversations_for_user()

        if not conversations:
            st.info("No saved conversations yet. Ask a question to start one.")
        else:
            for conv in conversations:
                sid = conv["session_id"]
                title = conv["title"] or "Untitled Chat"
                is_active = sid == st.session_state.session_id
                label = f"▶ {title}" if is_active else title

                col_open, col_del = st.columns([4, 1])
                with col_open:
                    if st.button(label, key=f"open_{sid}", use_container_width=True):
                        switch_conversation(sid)
                        st.rerun()
                with col_del:
                    if st.button("🗑️", key=f"del_{sid}", help="Delete conversation"):
                        st.session_state.confirm_delete_id = sid
                        st.rerun()

                if st.session_state.confirm_delete_id == sid:
                    st.warning(f"Delete '{title[:40]}' permanently?")
                    c_yes, c_no = st.columns(2)
                    with c_yes:
                        if st.button("Confirm", key=f"yes_{sid}", type="primary", use_container_width=True):
                            delete_session_for_user(sid)
                            if st.session_state.session_id == sid:
                                start_new_chat()
                            else:
                                st.session_state.confirm_delete_id = None
                            st.rerun()
                    with c_no:
                        if st.button("Cancel", key=f"no_{sid}", use_container_width=True):
                            st.session_state.confirm_delete_id = None
                            st.rerun()

    # --- Main Single-Page Chat Area ---
    st.title("📊 Pakistan Household Insights Assistant")
    st.caption(
        "Grounded Q&A over the Pakistan Bureau of Statistics (PBS) HIES 2024–25 Social Indicators Report, "
        "powered by Hybrid RAG (Chroma + BM25), LangChain Tool Calling, and PostgreSQL."
    )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_citations(msg.get("citations", []), msg.get("tool_trace"))

    if prompt := st.chat_input("Ask about HIES 2024–25 indicators (e.g., literacy, enrolment, water, housing)..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching HIES 2024–25 report and generating grounded answer..."):
                result = run_agent_turn(
                    user_input=prompt,
                    session_id=st.session_state.session_id,
                )
            st.markdown(result["answer"])
            render_citations(result.get("citations", []), result.get("tool_trace"))

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result["answer"],
                "citations": result.get("citations", []),
                "tool_trace": result.get("tool_trace", []),
            }
        )
        st.rerun()


if __name__ == "__main__":
    main()