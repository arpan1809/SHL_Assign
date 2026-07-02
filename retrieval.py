"""BM25 lexical retrieval over the SHL catalog."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

from rank_bm25 import BM25Okapi

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "as", "is", "was", "are", "were", "be", "been", "being", "have", "has",
    "had", "do", "does", "did", "will", "would", "could", "should", "may", "might", "must",
    "shall", "can", "need", "we", "re", "you", "your", "our", "their", "they", "them", "it",
    "its", "this", "that", "these", "those", "i", "my", "me", "what", "which", "who", "whom",
    "how", "when", "where", "why", "all", "each", "every", "both", "few", "more", "most",
    "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too",
    "very", "just", "also", "now", "here", "there", "then", "about", "into", "through",
    "during", "before", "after", "above", "below", "between", "under", "again", "further",
    "hiring", "hire", "recommend", "assessment", "assessments", "test", "tests", "using",
    "want", "like", "get", "going", "absolute", "top", "never", "always", "please", "help",
}


def tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9\+#\.-]+", text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 2]


def item_document(item: Dict[str, Any]) -> str:
    name = str(item.get("name", ""))
    keys = " ".join(item.get("keys", []))
    jobs = " ".join(item.get("job_levels", []))
    desc = str(item.get("description", ""))
    # Repeat name/keys so title matches outweigh generic description terms (e.g. "reliability").
    return f"{name} {name} {name} {keys} {keys} {jobs} {desc}"


class CatalogRetriever:
    def __init__(self, items: List[Dict[str, Any]] | None = None) -> None:
        self.items: List[Dict[str, Any]] = []
        self._bm25: BM25Okapi | None = None
        self._corpus_tokens: List[List[str]] = []
        if items:
            self.fit(items)

    def fit(self, items: List[Dict[str, Any]]) -> None:
        self.items = list(items)
        self._corpus_tokens = [tokenize(item_document(item)) for item in self.items]
        self._bm25 = BM25Okapi(self._corpus_tokens) if self._corpus_tokens else None

    def search_with_scores(
        self,
        query: str,
        k: int = 30,
        *,
        min_relative_score: float = 0.68,
    ) -> List[Tuple[float, Dict[str, Any]]]:
        if not self.items or not self._bm25:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        ranked: List[Tuple[float, Dict[str, Any]]] = list(zip(scores, self.items))
        ranked.sort(key=lambda x: x[0], reverse=True)

        top_score = ranked[0][0] if ranked else 0.0
        if top_score <= 0:
            return []

        cutoff = top_score * min_relative_score
        query_token_set = set(query_tokens)
        passing: List[Tuple[float, Dict[str, Any]]] = []
        for score, item in ranked:
            if score < cutoff:
                break
            name_overlap = len(set(tokenize(item.get("name", ""))) & query_token_set)
            adjusted = score + name_overlap * 1.5
            passing.append((adjusted, item))

        passing.sort(key=lambda x: x[0], reverse=True)
        return passing[:k]

    def search(
        self,
        query: str,
        k: int = 30,
        *,
        min_relative_score: float = 0.68,
    ) -> List[Dict[str, Any]]:
        return [item for _, item in self.search_with_scores(query, k, min_relative_score=min_relative_score)]

    def format_candidates(self, candidates: List[Dict[str, Any]]) -> str:
        lines: List[str] = []
        for idx, item in enumerate(candidates):
            keys = ", ".join(item.get("keys", [])[:3])
            jobs = ", ".join(item.get("job_levels", [])[:3])
            desc = item.get("description", "")[:180]
            lines.append(
                f"{idx}: name={item['name']} | test_type={item['test_type']} | "
                f"keys={keys} | job_levels={jobs} | duration={item.get('duration', '')} | "
                f"desc={desc}"
            )
        return "\n".join(lines)
