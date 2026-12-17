from employee_assistant.evaluation import evaluate_retrieval
from employee_assistant.ingestion.document_loader import load_and_chunk_docs
from employee_assistant.retrieval.bm25 import BM25Retriever


def test_bm25_retrieval_evaluation_reports_relevant_policy_sources():
    chunks = load_and_chunk_docs("data/raw/employee_policies")
    retriever = BM25Retriever(
        chunks,
        config={
            "bm25": {
                "k1": 1.5,
                "b": 0.75,
            }
        },
    )

    test_cases = [
        {
            "query": "How many annual leave days do employees receive?",
            "expected_sources": ["leave_policy.txt", "hr_handbook.txt"],
        },
        {
            "query": "What is the remote work policy?",
            "expected_sources": ["hr_handbook.txt", "it_policies.txt"],
        },
        {
            "query": "How do employees submit a travel reimbursement claim?",
            "expected_sources": ["travel_policy.pdf"],
        },
    ]

    metrics = evaluate_retrieval(
        retriever.retrieve,
        test_cases,
        k=5,
    )

    assert metrics["total_cases"] == 3.0
    assert metrics["recall_at_k"] >= 0.80
    assert metrics["hit_rate"] >= 1.0
