# employee_assistant/retrieval/bm25.py
import re
from typing import List, Tuple

from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
import yaml

def load_config(path="config.yaml"):
    return yaml.safe_load(open(path, "r"))


def normalize_token(token: str) -> str:
    token = re.sub(r"[^a-z0-9]+", "", token.lower())
    if len(token) > 5:
        for suffix in ("ies", "ing", "ed", "es", "s"):
            if token.endswith(suffix):
                stem = token[:-len(suffix)]
                if len(stem) >= 3:
                    return stem
                break
    return token


def tokenize(text: str) -> List[str]:
    return [normalize_token(token) for token in re.findall(r"[a-zA-Z0-9]+", text.lower()) if normalize_token(token)]

class BM25Retriever:
    def __init__(self, documents: List[Document], config=None):
        self.config = config or load_config()

        # Extract plain text for BM25
        self.docs = documents
        corpus = [doc.page_content for doc in documents]

        # Tokenize and normalize common word endings.
        self.tokenized_corpus = [tokenize(doc) for doc in corpus]

        # Initialize BM25
        self.bm25 = BM25Okapi(
            self.tokenized_corpus,
            k1=self.config["bm25"]["k1"],
            b=self.config["bm25"]["b"]
        )

    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[Document, float]]:
        tokenized_query = tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        # Sort and select top-k
        scored_docs = sorted(
            zip(self.docs, scores),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]

        return scored_docs
