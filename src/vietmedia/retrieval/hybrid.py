"""Vietnamese-aware inverted-index Okapi BM25, RRF fusion, parent-asset dedup, and query routing."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Any

# Preserve Vietnamese diacritics, numeric decimals (10,5 / 10.5), percentages (10,5%), and ratios/units (km/h).
_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)+%?(?:/[^\s,;()]+)?|\d+%|\w+(?:/\w+)*", re.UNICODE)
_DECIMAL_COMMA_RE = re.compile(r"(\d),(\d)")
_QA_PREFIXES = ("bao nhiêu", "khi nào", "ai ", "ở đâu", "tại sao", "như thế nào", "có phải", "so sánh", "tăng hay giảm")
_VIDEO_HINTS = ("video", "clip", "đoạn", "cảnh", "đang chạy", "đang nấu", "đang đi", "thứ hai")


def tokenize_vi(text: str) -> list[str]:
    """Syllable-level Vietnamese tokenization preserving diacritics, numbers, decimals, %, and units."""
    nfc = unicodedata.normalize("NFC", text).lower()
    nfc = _DECIMAL_COMMA_RE.sub(r"\1.\2", nfc)
    return _TOKEN_RE.findall(nfc)


class VietnameseBM25Index:
    """Exact Okapi BM25 with an inverted postings index preserving Vietnamese diacritics."""

    def __init__(self, doc_ids: list[str], texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        if len(doc_ids) != len(texts):
            raise ValueError("doc_ids and texts length mismatch")
        self.doc_ids = doc_ids
        self.k1 = k1
        self.b = b
        self._doc_lens: list[int] = []
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

        for doc_idx, text in enumerate(texts):
            toks = tokenize_vi(text)
            self._doc_lens.append(len(toks))
            tf = Counter(toks)
            for tok, freq in tf.items():
                self._postings[tok].append((doc_idx, freq))

        n = len(doc_ids)
        self._avgdl = sum(self._doc_lens) / max(n, 1)
        self._idf = {
            tok: math.log((n - len(postings) + 0.5) / (len(postings) + 0.5) + 1.0)
            for tok, postings in self._postings.items()
        }

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        scores: dict[int, float] = defaultdict(float)
        for tok in tokenize_vi(query):
            postings = self._postings.get(tok)
            if not postings:
                continue
            idf = self._idf[tok]
            for doc_idx, freq in postings:
                dl = self._doc_lens[doc_idx]
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / max(self._avgdl, 1e-6))
                scores[doc_idx] += idf * (freq * (self.k1 + 1.0)) / max(denom, 1e-6)
        ranked = sorted(((self.doc_ids[i], round(s, 6)) for i, s in scores.items()), key=lambda x: (-x[1], x[0]))
        return ranked[: max(1, min(top_k, len(self.doc_ids)))]


def deduplicate_by_parent_asset(
    ranked_items: list[tuple[str, float]],
    parent_map: dict[str, str],
    top_k: int = 10,
) -> list[tuple[str, float]]:
    """Aggregate segment/keyframe hits to unique parent media IDs keeping highest score."""
    best: dict[str, float] = {}
    for item_id, score in ranked_items:
        parent_id = parent_map.get(item_id, item_id)
        if parent_id not in best or score > best[parent_id]:
            best[parent_id] = score
    out = sorted(best.items(), key=lambda x: (-x[1], x[0]))
    return out[:top_k]


def deduplicate_hits_by_parent_asset(
    ranked_hits: list[dict[str, Any]],
    *,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Deduplicate scored segment hit dicts by asset_id while keeping the exact highest-ranked hit."""
    best: dict[str, dict[str, Any]] = {}
    for hit in ranked_hits:
        aid = str(hit.get("asset_id") or "")
        if not aid:
            continue
        score = float(hit.get("score", 0.0))
        prev = best.get(aid)
        if prev is None or score > float(prev.get("score", 0.0)):
            best[aid] = hit
    out = sorted(best.values(), key=lambda x: (-float(x.get("score", 0.0)), str(x.get("asset_id", ""))))
    return out[:top_k]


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
