"""Vietnamese-to-English acoustic query translation preserving multi-event and negation cues."""

from __future__ import annotations

import unicodedata
from typing import Any

_VI_EN_ACOUSTIC_TERMS: tuple[tuple[str, str], ...] = (
    ("tiếng chó sủa", "dog barking"),
    ("chó sủa", "dog barking"),
    ("chó đang sủa", "dog barking"),
    ("cún sủa", "dog barking"),
    ("tiếng mèo kêu", "cat meowing"),
    ("mèo kêu", "cat meowing"),
    ("tiếng mưa", "rain falling"),
    ("mưa rơi", "rain falling"),
    ("trời mưa", "rain falling"),
    ("tiếng sấm", "thunder"),
    ("sấm sét", "thunder"),
    ("tiếng gió", "wind blowing"),
    ("gió thổi", "wind blowing"),
    ("tiếng còi xe", "car horn"),
    ("còi xe", "car horn"),
    ("bấm còi", "car horn"),
    ("tiếng vỗ tay", "clapping hands"),
    ("vỗ tay", "clapping hands"),
    ("tiếng cười", "laughter"),
    ("cười lớn", "laughter"),
    ("em bé khóc", "crying baby"),
    ("tiếng khóc", "crying baby"),
    ("trẻ khóc", "crying baby"),
    ("tiếng nước chảy", "water flowing"),
    ("nước chảy", "water flowing"),
    ("tiếng sóng biển", "ocean waves"),
    ("sóng biển", "ocean waves"),
    ("tiếng chim hót", "chirping birds"),
    ("chim hót", "chirping birds"),
    ("tiếng đồng hồ", "clock tick"),
    ("tiếng bước chân", "footsteps"),
    ("bước chân", "footsteps"),
    ("tiếng gõ cửa", "door wood knock"),
    ("gõ cửa", "door wood knock"),
    ("tiếng còi báo động", "siren"),
    ("còi báo động", "siren"),
    ("xe cứu thương", "siren"),
    ("xe cảnh sát", "siren"),
    ("tiếng máy bay", "airplane"),
    ("máy bay", "airplane"),
    ("tiếng tàu hỏa", "train"),
    ("tàu hỏa", "train"),
    ("tiếng nhạc", "music"),
    ("tiếng ho", "coughing"),
    ("tiếng hắt hơi", "sneezing"),
    ("tiếng pháo hoa", "fireworks"),
)

_VI_NEGATION_PREFIXES = (
    "không có ",
    "khong co ",
    "không phải ",
    "khong phai ",
    "chưa có ",
    "chua co ",
    "chẳng có ",
    "chang co ",
    "without ",
    "no ",
)


def strip_vi_diacritics(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _match_acoustic_phrases(text: str, *, fold: bool = False) -> list[tuple[int, int, str]]:
    hay = strip_vi_diacritics(text) if fold else text
    ordered = sorted(_VI_EN_ACOUSTIC_TERMS, key=lambda pair: -len(pair[0]))
    occupied = [False] * len(hay)
    found: list[tuple[int, int, str]] = []
    for vi_phrase, en_phrase in ordered:
        needle = strip_vi_diacritics(vi_phrase) if fold else vi_phrase
        start = hay.find(needle)
        while start != -1:
            end = start + len(needle)
            if not any(occupied[start:end]):
                for i in range(start, end):
                    occupied[i] = True
                found.append((start, end, en_phrase))
            start = hay.find(needle, end)
    found.sort(key=lambda item: item[0])
    return found


def _format_acoustic_matches(norm: str, matches: list[tuple[int, int, str]]) -> str:
    deduped: list[str] = []
    for start, _end, en_phrase in matches:
        window = norm[max(0, start - 14) : start]
        negated = any(window.endswith(pfx) or f" {pfx}" in window for pfx in _VI_NEGATION_PREFIXES)
        term = f"without {en_phrase}" if negated else en_phrase
        if term not in deduped:
            deduped.append(term)
    return " and ".join(deduped)


def translate_acoustic_query_vi_to_en(query_vi: str, *, translator: Any = None) -> str:
    """Map Vietnamese sound-event queries to English preserving multiple events and negation."""
    norm = " ".join(unicodedata.normalize("NFC", query_vi).lower().split())
    if translator is not None:
        return str(translator(norm)).strip() or norm
    matches = _match_acoustic_phrases(norm, fold=False) or _match_acoustic_phrases(norm, fold=True)
    return _format_acoustic_matches(norm, matches) if matches else norm
