from langchain_core.documents import Document

from employee_assistant.generation.citations import CitationEngine


def test_citation_engine_splits_only_complete_sentences():
    engine = CitationEngine()

    sentences = engine._split_sentences(
        "The policy allows remote work. Hi. Employees receive paid leave."
    )

    assert sentences == ["The policy allows remote work.", "Employees receive paid leave."]


def test_citation_engine_adds_matching_source():
    engine = CitationEngine(top_k=1)
    docs = [
        Document(
            page_content="Employees receive 20 days of annual leave each year.",
            metadata={"source": "/policies/leave.txt"},
        )
    ]

    result = engine.generate_citations(
        "Employees receive 20 days of annual leave each year.",
        docs,
    )

    assert "[leave.txt]" not in result
    assert "Sources:\n- leave.txt" in result


def test_citation_engine_does_not_add_sources_to_not_found_answer():
    engine = CitationEngine(top_k=1)
    docs = [
        Document(
            page_content="Employees receive annual leave.",
            metadata={"source": "/policies/leave_policy.txt"},
        )
    ]

    result = engine.generate_citations(
        "I couldn't find this information in the available documents.",
        docs,
    )

    assert result == "I couldn't find this information in the available documents."
    assert "Sources:" not in result


def test_citation_engine_does_not_add_sources_to_not_found_answer_with_leave_policy_content():
    engine = CitationEngine(top_k=1)
    docs = [
        Document(
            page_content="Leave policies explain annual leave, sick leave, and available leave documents for employees.",
            metadata={"source": "/policies/leave_policy.txt"},
        )
    ]

    result = engine.generate_citations(
        "I couldn't find this information in the available documents.",
        docs,
    )

    assert result == "I couldn't find this information in the available documents."
    assert "Sources:" not in result


def test_citation_engine_does_not_add_sources_to_conversational_greeting():
    engine = CitationEngine(top_k=2)
    docs = [
        Document(
            page_content="Benefits include health coverage and documentation.",
            metadata={"source": "/policies/benefits_documentation.txt"},
        ),
        Document(
            page_content="Frequently asked questions about company policy.",
            metadata={"source": "/policies/company_faqs.txt"},
        ),
    ]

    result = engine.generate_citations(
        "Good morning! How can I assist you today? If you have questions about technical support, equipment requests, benefits, or anything else, feel free to ask!",
        docs,
    )

    assert result == "Good morning! How can I assist you today? If you have questions about technical support, equipment requests, benefits, or anything else, feel free to ask!"
    assert "Sources:" not in result


def test_citation_engine_replaces_existing_sources_instead_of_duplicating():
    engine = CitationEngine(top_k=1)
    docs = [
        Document(
            page_content="Employees may request annual leave.",
            metadata={"source": "/policies/leave_policy.txt"},
        )
    ]

    result = engine.generate_citations(
        "Employees may request annual leave.\n\n**Sources:**- hr_handbook.txt\n- Sources:\n- hr_handbook.txt",
        docs,
    )

    assert result.count("Sources:") == 1
    assert result.count("leave_policy.txt") == 1
    assert "hr_handbook.txt" not in result


def test_citation_engine_does_not_add_sources_to_greeting():
    engine = CitationEngine(top_k=1)
    docs = [
        Document(
            page_content="Employees receive annual leave.",
            metadata={"source": "/policies/leave_policy.txt"},
        )
    ]

    result = engine.generate_citations(
        "Hello! How can I help you with employee policies today?",
        docs,
    )

    assert result == "Hello! How can I help you with employee policies today?"
    assert "Sources:" not in result


def test_citation_engine_preserves_txt_and_pdf_extensions():
    engine = CitationEngine(top_k=2)
    docs = [
        Document(
            page_content="The employee handbook explains company leave rules.",
            metadata={"source": "/policies/hr_handbook.txt"},
        ),
        Document(
            page_content="The handbook explains company leave rules in detail.",
            metadata={"source": "/policies/employee_handbook.pdf"},
        ),
    ]

    result = engine.generate_citations(
        "The employee handbook explains company leave rules.",
        docs,
    )

    assert "Sources:\n- hr_handbook.txt" in result
    assert "- employee_handbook.pdf" in result


def test_citation_engine_handles_no_retrieved_documents():
    engine = CitationEngine(top_k=2)

    result = engine.generate_citations(
        "I couldn't find this information in the available documents.",
        [],
    )

    assert result == "I couldn't find this information in the available documents."
