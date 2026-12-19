"""Vietnamese-aware Okapi BM25, Reciprocal Rank Fusion, and deterministic query routing."""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_QA_PREFIXES = ("bao nhiêu", "khi nào", "ai ", "ở đâu", "tại sao", "như thế nào", "có phải", "so sánh", "tăng hay giảm")
_VIDEO_HINTS = ("video", "clip", "đoạn", "cảnh", "đang chạy", "đang nấu", "đang đi", "thứ hai")


def tokenize_vi(text: str) -> list[str]:
    """Syllable-level Vietnamese tokenization preserving Unicode NFC diacritics."""
    nfc = unicodedata.normalize("NFC", text).lower()
    return _TOKEN_RE.findall(nfc)


class VietnameseBM25Index:
    """Exact in-memory Okapi BM25 index preserving Vietnamese diacritics."""

    def __init__(self, doc_ids: list[str], texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        if len(doc_ids) != len(texts):
            raise ValueError("doc_ids and texts length mismatch")
        self.doc_ids = doc_ids
        self.k1 = k1
        self.b = b
        self._tfs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        df: Counter[str] = Counter()

        for text in texts:
            toks = tokenize_vi(text)
            tf = Counter(toks)
            self._tfs.append(tf)
            self._doc_lens.append(len(toks))
            for tok in tf:
                df[tok] += 1

        n = len(doc_ids)
        self._avgdl = sum(self._doc_lens) / max(n, 1)
        self._idf = {tok: math.log((n - freq + 0.5) / (freq + 0.5) + 1.0) for tok, freq in df.items()}

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        q_toks = tokenize_vi(query)
        scores: list[tuple[str, float]] = []
        for idx, doc_id in enumerate(self.doc_ids):
            tf = self._tfs[idx]
            dl = self._doc_lens[idx]
            score = 0.0
            for tok in q_toks:
                if tok not in tf:
                    continue
                freq = tf[tok]
                idf = self._idf.get(tok, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / max(self._avgdl, 1e-6))
                score += idf * (freq * (self.k1 + 1.0)) / max(denom, 1e-6)
            scores.append((doc_id, round(score, 6)))
        scores.sort(key=lambda x: (-x[1], x[0]))
        return scores[: max(1, min(top_k, len(self.doc_ids)))]


def rrf_fuse_rankings(rankings: list[list[str]], k: int = 60, top_n: int = 10) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion over multiple ranked document-ID lists."""
    fused: dict[str, float] = {}
    for ranked_list in rankings:
        for rank, doc_id in enumerate(ranked_list, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    out = sorted(fused.items(), key=lambda x: (-x[1], x[0]))
    return [(doc_id, round(score, 6)) for doc_id, score in out[:top_n]]


def route_query(query_vi: str, has_query_image: bool = False) -> str:
    """Deterministic query router returning 'image_to_media' | 'grounded_qa' | 'video_search' | 'image_search'."""
    if has_query_image:
        return "image_to_media"
    q = unicodedata.normalize("NFC", query_vi).lower().strip()
    if q.endswith("?") or any(p in q for p in _QA_PREFIXES):
        return "grounded_qa"
    if any(h in q for h in _VIDEO_HINTS):
        return "video_search"
    return "image_search"
