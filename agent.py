import json
import os
import uuid
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_openai import ChatOpenAI

from memory import (
    get_bounded_messages,
    init_db,
    open_session_history,
    upsert_session_metadata,
)
from tools import ALL_TOOLS, TOOL_MAP, retrieve_report_chunks

load_dotenv()

SYSTEM_PROMPT = """You are the Pakistan Household Insights Assistant, an analyst grounded strictly in the Pakistan Bureau of Statistics (PBS) HIES 2024-25 Social Indicators Report.

Follow these strict rules on every turn:
1. Evidence First: For any question about household statistics, indicators, provinces, urban/rural comparisons, education, health, housing, water/sanitation, or report contents, call `search_report` before answering.
2. Strict Citations: Cite exact PDF page numbers and chapter names (e.g., [Page 24, Chapter 2: Education]) for every statistic or claim taken from the report.
3. Separate Facts from Interpretation: Clearly distinguish direct report evidence from any brief analytical explanation you add.
4. Zero Fabrication: Never guess or invent statistics, table values, or page numbers. If `search_report` returns no supporting evidence, explicitly state that the HIES 2024-25 report chunks did not provide that information.
5. Chat History Tools: Use `search_chat_history` when the user asks about earlier conversations or previously discussed topics, and `list_user_conversations` when asked to list saved chats.
6. Safe Deletion: Before calling `delete_conversation` with `confirm=True`, you MUST ask the user to explicitly confirm deletion of that specific conversation title and session_id. Never delete without explicit user confirmation in the conversation.
"""


def get_llm_with_tools():
    """Initialize OpenRouter chat model via ChatOpenAI and bind the 4 LangChain tools."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY is missing in .env")

    model_name = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
    llm = ChatOpenAI(
        model=model_name,
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        temperature=0.1,
    )
    return llm.bind_tools(ALL_TOOLS)


def run_agent_turn(
    user_input: str,
    session_id: str | None = None,
    max_history_messages: int = 12,
    max_tool_iterations: int = 5,
) -> dict[str, Any]:
    """Execute one user turn using a manual LangChain tool-calling loop and PostgreSQL persistence."""
    init_db()
    active_session_id = session_id or str(uuid.uuid4())

    # Register session with first user prompt as initial title
    upsert_session_metadata(session_id=active_session_id, title=user_input[:70])

    # Load bounded prior history from PostgreSQL to prevent context overflow
    prior_messages: list[BaseMessage] = get_bounded_messages(
        session_id=active_session_id,
        max_messages=max_history_messages,
    )

    user_msg = HumanMessage(content=user_input)
    working_messages: list[BaseMessage] = [
        SystemMessage(content=SYSTEM_PROMPT),
        *prior_messages,
        user_msg,
    ]

    llm_with_tools = get_llm_with_tools()
    retrieved_chunks: list[dict[str, Any]] = []
    tool_trace: list[dict[str, Any]] = []
    final_ai_message: AIMessage | None = None

    for _ in range(max_tool_iterations):
        response: AIMessage = llm_with_tools.invoke(working_messages)
        working_messages.append(response)

        if not response.tool_calls:
            final_ai_message = response
            break

        for tool_call in response.tool_calls:
            tool_name = tool_call.get("name", "")
            tool_args = tool_call.get("args") or {}
            tool_call_id = tool_call.get("id", str(uuid.uuid4()))

            if tool_name not in TOOL_MAP:
                tool_output = f"ERROR: Unknown tool '{tool_name}'."
            else:
                try:
                    tool_output = str(TOOL_MAP[tool_name].invoke(tool_args))
                except Exception as exc:
                    tool_output = f"TOOL_EXECUTION_ERROR ({tool_name}): {exc}"

            if tool_name == "search_report" and isinstance(tool_args, dict) and tool_args.get("query"):
                retrieved_chunks.extend(retrieve_report_chunks(query=str(tool_args["query"]), max_chunks=6))

            tool_trace.append(
                {
                    "tool": tool_name,
                    "args": tool_args,
                    "output_preview": tool_output[:300],
                }
            )

            working_messages.append(
                ToolMessage(
                    content=tool_output,
                    tool_call_id=tool_call_id,
                )
            )
    else:
        final_ai_message = AIMessage(
            content="I reached the maximum number of tool calls while checking the report. Please try narrowing your question."
        )

    answer_text = (
        final_ai_message.content
        if isinstance(final_ai_message.content, str)
        else json.dumps(final_ai_message.content)
    )

    # Persist the user prompt and final assistant answer in PostgreSQL
    with open_session_history(active_session_id) as history:
        history.add_messages([user_msg, AIMessage(content=answer_text)])
    upsert_session_metadata(session_id=active_session_id, title=user_input[:70])

    # Deduplicate retrieved chunks by (page, content[:80]) for clean UI citations
    unique_chunks: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, str]] = set()
    for ch in retrieved_chunks:
        key = (ch.get("page"), ch.get("content", "")[:80])
        if key not in seen_keys:
            seen_keys.add(key)
            unique_chunks.append(ch)

    return {
        "session_id": active_session_id,
        "answer": answer_text,
        "citations": unique_chunks,
        "tool_trace": tool_trace,
    }


if __name__ == "__main__":
    result = run_agent_turn("What does the report say about literacy rate in Pakistan?")
    print("Session ID:", result["session_id"])
    print("Tools used:", [t["tool"] for t in result["tool_trace"]])
    print("\n--- Answer ---\n", result["answer"])