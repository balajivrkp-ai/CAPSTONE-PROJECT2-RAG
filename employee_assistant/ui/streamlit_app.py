import html
import re
import uuid
import warnings

import streamlit as st
from dotenv import load_dotenv
from langchain_core.chat_history import InMemoryChatMessageHistory

from employee_assistant.application.logic import (
    build_rag,
    is_greeting,
    resolve_followup_query,
    reset_active_faiss_index,
    run_hybrid_reranked,
    trim_chat_history,
)
from employee_assistant.generation.citations import run_citation

warnings.filterwarnings("ignore")
load_dotenv()


@st.cache_resource
def initialize_rag():
    return build_rag()


def render_assistant_message(answer: str):
    source_marker = re.search(
        r"(?im)(?:\n+|^)\s*(?:\*{0,2})sources(?:\*{0,2})\s*:?",
        answer,
    )
    if source_marker:
        answer_text = answer[:source_marker.start()].strip()
        sources_text = answer[source_marker.end():]
        sources_marker = True
    else:
        answer_text = answer.strip()
        sources_text = ""
        sources_marker = False
    uncertain_answer = answer_text.strip().lower()
    is_uncertain_answer = (
        uncertain_answer.startswith("i don't know")
        or uncertain_answer.startswith("i couldn't find this information")
    )

    if sources_marker:
        if is_uncertain_answer:
            st.markdown(
                f'<div style="color:#d32f2f;font-weight:600;">{html.escape(answer_text)}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(answer_text)

        source_names = re.findall(
            r"[A-Za-z0-9_.-]+\.(?:txt|pdf|docx|md)",
            sources_text,
            flags=re.IGNORECASE,
        )
        unique_source_names = list(dict.fromkeys(source_names))
        source_items = "".join(
            f"<div>- {html.escape(source_name)}</div>"
            for source_name in unique_source_names
        )
        st.markdown(
            f'<div style="color:#d32f2f;"><strong>Sources:</strong>{source_items}</div>',
            unsafe_allow_html=True,
        )
    elif is_uncertain_answer:
        st.markdown(
            f'<div style="color:#d32f2f;font-weight:600;">{html.escape(answer)}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(answer)


def main():
    st.set_page_config(page_title="Employee Knowledge Assistant ", page_icon="📘", layout="wide")
    st.markdown(
        """
        <style>
        :root {
            --canvas: #f1ecff;
            --sidebar: #39257f;
            --sidebar-soft: #4a3294;
            --purple: #673de5;
            --purple-dark: #4d2bb1;
            --teal: #12b8a6;
            --ink: #282344;
            --muted: #716b8a;
        }

        [data-testid="stAppViewContainer"] {
            background: linear-gradient(135deg, #f8f5ff 0%, var(--canvas) 100%);
            color: var(--ink);
        }

        [data-testid="stMain"] {
            background: linear-gradient(135deg, #f8f5ff 0%, var(--canvas) 100%);
        }

        [data-testid="stBottom"] {
            background: var(--canvas) !important;
            z-index: 100 !important;
            pointer-events: auto !important;
        }

        [data-testid="stBottom"] > div {
            background: transparent !important;
        }

        [data-testid="stMainBlockContainer"] {
            max-width: 100%;
            padding: 1.25rem 1.5rem 5.5rem;
        }

        [data-testid="stHeader"] {
            background: transparent;
        }

        section[data-testid="stSidebar"] {
            background: var(--sidebar);
            min-width: 280px !important;
            max-width: 280px !important;
        }

        [data-testid="stSidebar"] > div:first-child {
            background: var(--sidebar);
        }

        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
            color: #fff;
        }

        [data-testid="stSidebar"] [data-baseweb="select"] > div {
            background: var(--sidebar-soft);
            border-color: #8d78d4;
            color: #fff !important;
        }

        [data-testid="stSidebar"] [data-baseweb="select"] * {
            color: #fff !important;
        }

        [data-testid="stSidebar"] button {
            background: var(--sidebar-soft);
            border: 1px solid #8e7bd1;
            border-radius: 8px;
            color: #fff;
            font-size: 0.68rem;
            padding-left: 0.2rem;
            padding-right: 0.2rem;
            white-space: nowrap;
        }

        [data-testid="stSidebar"] button:hover {
            background: var(--purple);
            border-color: #c1b2ff;
            color: #fff;
        }

        h1 {
            color: var(--purple-dark) !important;
            font-size: 1.6rem !important;
            line-height: 1.2 !important;
            margin-bottom: 0.25rem !important;
        }

        [data-testid="stCaptionContainer"] {
            color: var(--muted);
        }

        div[data-testid="stChatMessage"] {
            border-radius: 14px;
            padding: 0.65rem 0.85rem;
            margin: 0.55rem 0;
        }

        div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
            background: var(--purple);
            border: 1px solid #7e5af0;
            color: #fff;
        }

        div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) [data-testid="stMarkdownContainer"],
        div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) p {
            color: #fff;
        }

        div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
            background: #fff;
            border: 1px solid #ded5ff;
            border-left: 4px solid var(--teal);
            color: var(--ink);
        }

        [data-testid="stChatInput"] {
            position: relative;
            z-index: 101;
            background: #fff;
            border: 1px solid #c7b8ff !important;
            border-radius: 12px;
            pointer-events: auto !important;
        }

        [data-testid="stChatInput"] [data-baseweb="textarea"] {
            border: 0 !important;
            box-shadow: none !important;
            background: transparent !important;
        }

        [data-testid="stChatInput"] textarea {
            color: var(--ink) !important;
            caret-color: var(--purple);
            cursor: text;
            pointer-events: auto !important;
            user-select: text !important;
        }

        [data-testid="stChatInput"]:focus-within {
            border-color: var(--purple) !important;
            box-shadow: 0 0 0 2px rgb(103 61 229 / 18%) !important;
        }

        [data-testid="stChatInput"] button {
            background: var(--purple);
            border-radius: 8px;
            color: #fff;
        }

        [data-testid="stChatInput"] button:hover {
            background: var(--purple-dark);
            color: #fff;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("Employee Knowledge Assistant ")
    st.caption("Grounded answers from employee policy documents")

    if "chat_sessions" not in st.session_state:
        session_id = str(uuid.uuid4())
        st.session_state.chat_sessions = {
            session_id: {
                "name": "Chat 1",
                "memory_enabled": True,
                "messages": [],
                "chat_history": InMemoryChatMessageHistory(),
            }
        }
        st.session_state.active_session = session_id
        st.session_state.active_chat_session_selector = session_id

    st.sidebar.header("Chat Settings")
    if st.sidebar.button("New Chat"):
        session_id = str(uuid.uuid4())
        st.session_state.chat_sessions[session_id] = {
            "name": f"Chat {len(st.session_state.chat_sessions) + 1}",
            "memory_enabled": True,
            "messages": [],
            "chat_history": InMemoryChatMessageHistory(),
        }
        st.session_state.active_session = session_id
        st.session_state.active_chat_session_selector = session_id

    session_header, clear_column = st.sidebar.columns([1, 1.35])
    session_header.markdown("**Active Chat Session**")
    if clear_column.button(
        "Clear chat list",
        key="clear_chat_sessions",
        help="Clear all chats and start a new one",
        use_container_width=True,
    ):
        session_id = str(uuid.uuid4())
        st.session_state.chat_sessions = {
            session_id: {
                "name": "Chat 1",
                "memory_enabled": True,
                "messages": [],
                "chat_history": InMemoryChatMessageHistory(),
            }
        }
        st.session_state.active_session = session_id
        st.session_state.active_chat_session_selector = session_id
        st.rerun()

    if "active_chat_session_selector" not in st.session_state:
        st.session_state.active_chat_session_selector = st.session_state.active_session
    session_ids = list(st.session_state.chat_sessions)
    st.session_state.active_session = st.sidebar.selectbox(
        "Active Chat Session",
        options=session_ids,
        key="active_chat_session_selector",
        label_visibility="collapsed",
        format_func=lambda session_id: st.session_state.chat_sessions[session_id]["name"],
    )
    active_id = st.session_state.active_session
    current_session = st.session_state.chat_sessions[active_id]
    st.sidebar.caption(f"Session ID: {active_id}")

    current_session["memory_enabled"] = st.sidebar.toggle(
        "Enable Memory",
        value=current_session["memory_enabled"],
        key=f"memory_{active_id}",
    )

    if st.sidebar.button("Reset chat"):
        current_session["chat_history"] = InMemoryChatMessageHistory()
        current_session["messages"] = []
        st.rerun()

    if st.sidebar.button("Reset FAISS index"):
        reset_active_faiss_index()
        st.cache_resource.clear()
        st.rerun()

    try:
        rag = initialize_rag()
    except Exception as exc:
        st.sidebar.error("Unable to initialize the knowledge assistant.")
        st.error(
            f"Configuration or document setup error: {exc}. "
            "Check API credentials, policy documents, and the FAISS index."
        )
        st.stop()

    st.sidebar.markdown(f"**Provider:** {rag['provider'].upper()}")
    st.sidebar.markdown(f"**FAISS index:** `{rag['index_path']}`")

    for message in current_session["messages"]:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                render_assistant_message(message["content"])
            else:
                st.markdown(message["content"])

    query = st.chat_input("Ask a question about employee policies")
    if not query:
        return

    chat_history = current_session["chat_history"]
    memory_history = chat_history if current_session["memory_enabled"] else None

    if is_greeting(query):
        greeting_answer = "Hello! How can I help you with employee policies today?"
        reranked_answer = greeting_answer
        final_docs = []
    else:
        try:
            search_query = (
                resolve_followup_query(rag["llm"], chat_history, query)
                if current_session["memory_enabled"]
                else query
            )
        except Exception as exc:
            st.warning(f"Memory/query processing failed: {exc}")
            search_query = query

    config = rag["config"]
    initial_k = max(int(config["reranking"]["initial_k"]), 1)
    final_k = max(int(config["reranking"]["final_k"]), 1)

    current_session["messages"].append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        if is_greeting(query):
            cited_answer = reranked_answer
        else:
            with st.spinner("Retrieving and generating an answer..."):
                try:
                    reranked_answer, final_docs = run_hybrid_reranked(
                        search_query,
                        rag["hybrid_retriever"],
                        rag["reranker"],
                        rag["llm"],
                        initial_k=initial_k,
                        final_k=final_k,
                        chat_history=memory_history,
                    )
                    cited_answer = run_citation(reranked_answer, final_docs)
                except Exception as exc:
                    cited_answer = (
                        "Unable to generate an answer because retrieval or the "
                        f"LLM service encountered an error: {exc}"
                    )

        if cited_answer and cited_answer.strip():
            render_assistant_message(cited_answer)
        else:
            st.warning("No answer could be generated from the reranked documents.")

    final_answer = cited_answer if cited_answer and cited_answer.strip() else "No answer could be generated."
    current_session["messages"].append({"role": "assistant", "content": final_answer})
    if current_session["memory_enabled"]:
        chat_history.add_user_message(query)
        chat_history.add_ai_message(final_answer)
        trim_chat_history(chat_history)


if __name__ == "__main__":
    main()
