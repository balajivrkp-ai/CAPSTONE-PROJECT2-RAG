# employee_assistant/retrieval/hybrid.py

import numpy as np
import yaml

from employee_assistant.retrieval.faiss import get_retriever as get_faiss_retriever
from employee_assistant.retrieval.bm25 import BM25Retriever
from langchain_core.documents import Document


# ---------------------------
# Config Loader
# ---------------------------
def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


# ---------------------------
# Score Normalization Utility
# ---------------------------
def normalize_scores(scores):
    """
    Normalizes a list/array of scores into the range [0, 1].
    Handles edge cases where all scores are equal.
    """

    # Convert input to a NumPy array of floats
    scores = np.array(scores, dtype=float)

    # Find the minimum and maximum values in the array
    min_s, max_s = scores.min(), scores.max()

    # Check if all values are the same (to avoid division by zero)
    if max_s - min_s == 0:
        return np.ones_like(scores)

    # This maps the smallest value to 0, the largest to 1, and others proportionally in between.
    return (scores - min_s) / (max_s - min_s)


# ---------------------------
# Hybrid Retriever Class
# ---------------------------
class HybridRetriever:
    def __init__(self, chunks, config_path="config.yaml", config=None):
        self.config = config if config is not None else load_config(config_path)

        # Dense retriever (OpenAI or Gemini depending on config)
        self.faiss_vectorstore = get_faiss_retriever(self.config, chunks_if_needed=chunks)

        # Sparse retriever (BM25)
        self.bm25_retriever = BM25Retriever(chunks, config=self.config)

        # Settings
        self.k_semantic = self.config["hybrid"]["k_semantic"]
        self.k_sparse = self.config["hybrid"]["k_sparse"]
        self.weights = self.config["hybrid"]["weights"]  # [semantic_weight, sparse_weight]
        self.normalize = self.config["hybrid"]["normalize"]


    # ---------------------------
    # Main Hybrid Retrieval Logic
    # ---------------------------
    def retrieve(self, query, top_k=5):
        # --- 1. Dense FAISS Retrieval ---
        dense_docs = self.faiss_vectorstore.invoke(
            query,
            k=self.k_semantic,
        )
        dense_scores = np.linspace(1, 0.1, len(dense_docs))

        '''
        np.linspace(1, 0.1, len(dense_docs)) creates a list of numbers starting at 1 and ending at 0.1, with as many values as there are items in dense_docs.
        '''

        # --- 2. Sparse BM25 Retrieval ---
        sparse_results = self.bm25_retriever.retrieve(query, top_k=self.k_sparse)
        sparse_docs = [doc for doc, score in sparse_results]
        sparse_scores = [score for doc, score in sparse_results]

        # --- 3. Normalize scores ---
        if self.normalize:
            dense_scores = normalize_scores(dense_scores)
            sparse_scores = normalize_scores(sparse_scores)

        # --- 4. Combine and deduplicate results ---
        combined_docs = []
        combined_scores = []
        dense_by_content = {}
        sparse_by_content = {}

        for doc, score in zip(dense_docs, dense_scores):
            dense_by_content[doc.page_content] = float(score)

        for doc, score in zip(sparse_docs, sparse_scores):
            sparse_by_content[doc.page_content] = float(score)

        all_docs = {doc.page_content: doc for doc in dense_docs + sparse_docs}

        for content, doc in all_docs.items():
            combined_docs.append(doc)
            dense_score = dense_by_content.get(content, 0.0)
            sparse_score = sparse_by_content.get(content, 0.0)
            combined_scores.append(
                self.weights[0] * dense_score + self.weights[1] * sparse_score
            )

        combined_scores = np.array(combined_scores, dtype=float)
        # 0.6 * [0.8, 0.6, 0.0, 0.0] + 0.4 * [0.0, 0.0, 0.7, 0.5] 
        # = [0.48, 0.36, 0.28, 0.20]

        # --- 5. Rank final results ---
        idx_sorted = np.argsort(combined_scores)[::-1][:top_k]

        ranked_results = []
        for idx in idx_sorted:
            ranked_results.append((combined_docs[idx], float(combined_scores[idx])))

        return ranked_results
