from pathlib import Path
from typing import Dict, Iterable, List

from langchain_core.documents import Document


def source_name(document: Document) -> str:
    source = document.metadata.get("source", "")
    return Path(str(source).replace("\\", "/")).name


def evaluate_retrieval(
    retrieve,
    test_cases: Iterable[Dict[str, object]],
    k: int = 5,
) -> Dict[str, float]:
    cases = list(test_cases)
    if not cases:
        return {"recall_at_k": 0.0, "hit_rate": 0.0, "total_cases": 0.0}

    hits = 0
    recall_values = []

    for case in cases:
        query = str(case["query"])
        expected = {
            str(name).lower()
            for name in case["expected_sources"]
        }
        results = retrieve(query, top_k=k)
        documents = [
            result[0] if isinstance(result, tuple) else result
            for result in results
        ]
        returned = {source_name(document).lower() for document in documents}

        matched = len(expected.intersection(returned))
        recall_values.append(matched / len(expected) if expected else 1.0)
        if matched:
            hits += 1

    return {
        "recall_at_k": sum(recall_values) / len(recall_values),
        "hit_rate": hits / len(cases),
        "total_cases": float(len(cases)),
    }
