from langchain_core.documents import Document
from langchain_core.chat_history import InMemoryChatMessageHistory

from employee_assistant.application.logic import (
    answer_with_context,
    is_greeting,
    make_context,
    trim_chat_history,
    unify_docs,
)


def test_unify_docs_accepts_documents_and_pairs():
    doc = Document(page_content="Policy")

    assert unify_docs([doc]) == [doc]
    assert unify_docs([(doc, 0.9)]) == [doc]
    assert unify_docs([]) == []


def test_make_context_separates_documents_and_respects_limit():
    docs = [
        Document(page_content="First policy"),
        Document(page_content="Second policy"),
    ]

    assert make_context(docs) == "First policy\n\n---\n\nSecond policy"
    assert make_context(docs, max_chars=11) == "First polic"


def test_answer_prompt_requests_document_not_found_message():
    class CapturingLLM:
        def __init__(self):
            self.prompt = None

        def invoke(self, prompt):
            self.prompt = prompt
            return type("Response", (), {"content": "I couldn't find this information in the available documents."})()

    llm = CapturingLLM()
    answer = answer_with_context(llm, "No relevant context", "Unknown policy question")

    system_message = llm.prompt[0][1]
    assert "I couldn't find this information in the available documents." in system_message
    assert answer == "I couldn't find this information in the available documents."


def test_greeting_detection_accepts_standalone_greetings():
    assert is_greeting("Hi")
    assert is_greeting("Hello!")
    assert is_greeting("Good morning")
    assert not is_greeting("Hi, what is the leave policy?")


def test_answer_with_context_replies_to_greeting_without_llm_call():
    class UnexpectedLLMCall:
        def invoke(self, prompt):
            raise AssertionError("Greeting should not call the LLM")

    answer = answer_with_context(UnexpectedLLMCall(), "", "Hello")

    assert answer == "Hello! How can I help you with employee policies today?"


def test_trim_chat_history_keeps_latest_messages():
    history = InMemoryChatMessageHistory()
    for index in range(8):
        history.add_user_message(str(index))

    trim_chat_history(history, max_messages=3)

    assert [message.content for message in history.messages] == ["5", "6", "7"]
