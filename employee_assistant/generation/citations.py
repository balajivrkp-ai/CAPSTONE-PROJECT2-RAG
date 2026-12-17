# employee_assistant/generation/citations.py

import re
import numpy as np
from typing import List, Tuple, Dict
from langchain_core.documents import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class CitationEngine:
    """
    Matches factual sentences to their source documents and
    appends a document-level Sources section.
    """

    def __init__(self, top_k: int = 2):
        self.top_k = top_k
        self.vectorizer = TfidfVectorizer(stop_words="english")

    # -----------------------------------------------------
    # Sentence splitter
    # -----------------------------------------------------
    def _split_sentences(self, text: str) -> List[str]:
        # Splits the input text into sentences using punctuation (., !, ?) as boundaries,
        # then returns only those sentences that have more than 3 words.
        sents = re.split(r'(?<=[.!?])\s+', text.strip())
        return [s for s in sents if len(s.split()) > 3]

    # -----------------------------------------------------
    # Build TF-IDF embedding for source docs
    # -----------------------------------------------------
    def _build_source_matrix(self, docs: List[Document]):
        # Converts the content of each document into a list (corpus),
        # then creates a TF-IDF matrix (X) representing the importance of each word in each document.
        # Returns both the matrix and the original text list.
        corpus = [d.page_content for d in docs]
        X = self.vectorizer.fit_transform(corpus)
        return X, corpus

    # -----------------------------------------------------
    # Match sentences → source docs
    # -----------------------------------------------------
    @staticmethod
    def _format_source_name(filename: str) -> str:
        return filename

    @staticmethod
    def _strip_existing_sources(summary: str) -> str:
        match = re.search(
            r"(?im)(?:\n+|^)\s*(?:\*{0,2})sources(?:\*{0,2})\s*:?",
            summary,
        )
        if match:
            return summary[:match.start()].strip()
        return summary.strip()

    def generate_citations(self, summary: str, docs: List[Document]) -> str:
        summary = self._strip_existing_sources(summary)
        if not docs:
            return summary.strip()
        normalized = re.sub(r"[^a-z0-9]+", " ", summary.lower()).strip()
        unavailable_message = re.sub(
            r"[^a-z0-9]+",
            " ",
            "I couldn't find this information in the available documents".lower(),
        ).strip()
        if normalized.startswith(unavailable_message):
            return summary.strip()

        greeting_phrases = {
            "hi",
            "hello",
            "hey",
            "greetings",
            "good morning",
            "good afternoon",
            "good evening",
            "hi there",
            "hello there",
            "hey there",
            "hello how can i help you with employee policies today",
        }
        conversational_greeting = (
            normalized.startswith(tuple(greeting_phrases))
            and (
                "how can i assist" in normalized
                or "how can i help" in normalized
                or "feel free to ask" in normalized
            )
        )
        if normalized in greeting_phrases or conversational_greeting:
            return summary.strip()

        sentences = self._split_sentences(summary)
        if not sentences:
            return summary.strip()

        X, _ = self._build_source_matrix(docs)
        matched_sources = []

        for sent in sentences:
            q_vec = self.vectorizer.transform([sent])
            sims = cosine_similarity(q_vec, X).flatten()
            top_indices = np.argsort(sims)[::-1][:self.top_k]

            for index in top_indices:
                if sims[index] <= 0.05:
                    continue
                source = docs[index].metadata.get("source", "unknown")
                filename = source.replace("\\", "/").rsplit("/", 1)[-1]
                display_name = self._format_source_name(filename)
                if display_name not in matched_sources:
                    matched_sources.append(display_name)

        if not matched_sources:
            return summary.strip()

        source_lines = "\n".join(f"- {source}" for source in matched_sources)
        return f"{summary.strip()}\n\nSources:\n{source_lines}"


def run_citation(summary, docs):
    print("\n📚 Adding Source Citations...")
    cited = CitationEngine(top_k=2).generate_citations(summary, docs)
    print("\n--- Cited Summary ---\n")
    print(cited)
    return cited
