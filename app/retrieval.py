from __future__ import annotations

import math
import re
from collections import Counter

from app.catalog import Assessment, Catalog

TOKEN_RE = re.compile(r"[a-z0-9+#.]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class Retriever:
    def __init__(self, catalog: Catalog) -> None:
        self.catalog = catalog
        self._docs: list[list[str]] = [tokenize(item.search_text) for item in catalog.items]
        self._df: Counter[str] = Counter()
        for doc in self._docs:
            for term in set(doc):
                self._df[term] += 1
        n = len(self._docs) or 1
        self._idf = {t: math.log((n + 1) / (df + 1)) + 1.0 for t, df in self._df.items()}
        self._avgdl = sum(len(d) for d in self._docs) / n
        self._doc_lens = [len(d) for d in self._docs]

    def _bm25(self, query_tokens: list[str], doc_idx: int, k1: float = 1.5, b: float = 0.75) -> float:
        doc = self._docs[doc_idx]
        if not doc:
            return 0.0
        dl = self._doc_lens[doc_idx]
        tf = Counter(doc)
        score = 0.0
        for term in set(query_tokens):
            if term not in tf:
                continue
            idf = self._idf.get(term, 0.0)
            freq = tf[term]
            denom = freq + k1 * (1 - b + b * dl / self._avgdl)
            score += idf * (freq * (k1 + 1)) / denom
        return score

    def search(self, query: str, top_k: int = 25) -> list[Assessment]:
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        scored: list[tuple[float, int]] = []
        for idx in range(len(self.catalog.items)):
            s = self._bm25(q_tokens, idx)
            name = self.catalog.items[idx].name.lower()
            for tok in q_tokens:
                if tok in name:
                    s += 3.0
            scored.append((s, idx))
        scored.sort(reverse=True)
        return [self.catalog.items[i] for _, i in scored[:top_k]]

    def search_with_boosts(
        self,
        query: str,
        *,
        must_include: list[str] | None = None,
        exclude_names: list[str] | None = None,
        top_k: int = 15,
    ) -> list[Assessment]:
        base = self.search(query, top_k=50)
        exclude = {n.lower() for n in (exclude_names or [])}
        must = [m.lower() for m in (must_include or [])]
        boosted: list[tuple[float, Assessment]] = []
        for item in base:
            if item.name.lower() in exclude:
                continue
            score = 1.0
            text = item.search_text
            for term in must:
                if term in text or term in item.name.lower():
                    score += 5.0
            boosted.append((score, item))
        boosted.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in boosted[:top_k]]
