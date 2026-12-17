import numpy as np
from langchain_core.documents import Document

from employee_assistant.retrieval.bm25 import BM25Retriever, normalize_token, tokenize
from employee_assistant.retrieval.hybrid import normalize_scores


def test_bm25_token_normalization():
    assert normalize_token("Policies!") == "polic"
    assert tokenize("Medical policies 123") == ["medical", "polic", "123"]


def test_bm25_retriever_ranks_matching_document():
    config = {"bm25": {"k1": 1.5, "b": 0.75}}
    documents = [
        Document(page_content="Medical insurance policy"),
    ]

    retriever = BM25Retriever(documents, config=config)
    results = retriever.retrieve("medical insurance", top_k=1)

    assert results[0][0].page_content == "Medical insurance policy"


def test_normalize_scores_handles_values_and_equal_values():
    normalized = normalize_scores([1.0, 0.5, 0.0])
    equal = normalize_scores([2.0, 2.0])

    np.testing.assert_allclose(normalized, [1.0, 0.5, 0.0])
    np.testing.assert_allclose(equal, [1.0, 1.0])
