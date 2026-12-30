"""Compact Vietnamese/English quantity and SI-unit parser with explicit unsupported-unit tracking."""

from __future__ import annotations

import re

Quantity = tuple[float, str, float]

_SCALE_FACTORS: dict[str, float] = {
    "nghìn": 1e3,
    "ngàn": 1e3,
    "triệu": 1e6,
    "tỷ": 1e9,
    "tỉ": 1e9,
}

# Small canonical set of exact SI/currency/percent units (no speculative ontology or FX conversion).
_SUPPORTED_UNITS: dict[str, tuple[str, float]] = {
    "%": ("percent", 1.0),
    "mg": ("mass", 1e-6),
    "g": ("mass", 1e-3),
    "gam": ("mass", 1e-3),
    "kg": ("mass", 1.0),
    "yến": ("mass", 10.0),
    "tạ": ("mass", 100.0),
    "tấn": ("mass", 1000.0),
    "mm": ("length", 1e-3),
    "cm": ("length", 1e-2),
    "m": ("length", 1.0),
    "mét": ("length", 1.0),
    "km": ("length", 1e3),
    "ml": ("volume", 1e-3),
    "l": ("volume", 1.0),
    "lít": ("volume", 1.0),
    "s": ("time", 1.0),
    "giây": ("time", 1.0),
    "phút": ("time", 60.0),
    "h": ("time", 3600.0),
    "giờ": ("time", 3600.0),
    "ngày": ("time", 86400.0),
    "đ": ("currency_vnd", 1.0),
    "đồng": ("currency_vnd", 1.0),
    "vnd": ("currency_vnd", 1.0),
    "vnđ": ("currency_vnd", 1.0),
    "usd": ("currency_usd", 1.0),
}

# Grammatical connectors/markers that commonly follow bare numbers without denoting a unit.
_NON_UNIT_WORDS = frozenset(
    {
        "là",
        "và",
        "hay",
        "hoặc",
        "nhưng",
        "mà",
        "thì",
        "nếu",
        "khi",
        "lúc",
        "tại",
        "ở",
        "trong",
        "ngoài",
        "trên",
        "dưới",
        "từ",
        "đến",
        "tới",
        "về",
        "với",
        "cho",
        "của",
        "theo",
        "sau",
        "trước",
        "giữa",
        "cùng",
        "đã",
        "đang",
        "sẽ",
        "vẫn",
        "có",
        "không",
        "chưa",
        "bị",
        "được",
        "làm",
        "nói",
        "tăng",
        "giảm",
        "đạt",
        "vượt",
        "gần",
        "hơn",
        "kém",
        "bằng",
        "khoảng",
        "này",
        "đó",
        "kia",
        "ấy",
        "các",
        "những",
        "mọi",
        "còn",
        "ra",
        "vào",
        "lên",
        "xuống",
        "đi",
        "lại",
        "rồi",
        "nhất",
        "năm",
        "tháng",
        "quý",
        "lần",
        "the",
        "and",
        "or",
        "of",
        "in",
        "is",
        "to",
        "for",
        "by",
        "at",
        "on",
        "as",
        "was",
        "are",
        "with",
    }
)

_NUM_PAT = r"(\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?)"
_SCALE_PAT = r"(nghìn|ngàn|triệu|tỷ|tỉ)"
_UNIT_PAT = r"(%|°[cfCF]|[A-Za-zÀ-ỹĐđ²³]+)"

QTY_RE = re.compile(
    rf"(?<![\w])([-+])?{_NUM_PAT}(?:\s+{_SCALE_PAT}(?![\w]))?(?:\s*{_UNIT_PAT}(?![\w/]))?(?!\d|[.,]\d)",
    re.IGNORECASE,
)


def _is_thousands_grouped(raw: str, sep: str) -> bool:
    if raw.count(sep) > 1:
        return True
    if raw.count(sep) != 1:
        return False
    int_part, frac_part = raw.split(sep, 1)
    clean_int = int_part.lstrip("+-")
    return len(frac_part) == 3 and 1 <= len(clean_int) <= 3 and clean_int != "0"


def _normalize_numeric_raw(raw: str) -> str:
    if "." in raw and "," in raw:
        return raw.replace(".", "").replace(",", ".") if raw.rfind(",") > raw.rfind(".") else raw.replace(",", "")
    if _is_thousands_grouped(raw, "."):
        return raw.replace(".", "")
    if _is_thousands_grouped(raw, ","):
        return raw.replace(",", "")
    return raw.replace(",", ".")


def _is_range_hyphen(text: str, sign_idx: int) -> bool:
    """True when '-' joins two numeric/date bounds (e.g. '0,5%-1%', '26/7 -11/8') rather than negating."""
    j = sign_idx - 1
    while j >= 0 and text[j].isspace():
        j -= 1
    return j >= 0 and (text[j].isdigit() or text[j] in "%°")


def is_unsupported_group(group: str) -> bool:
    return group.startswith("unsupported:")


def _resolve_scale_and_unit(raw_scale: str, raw_unit: str) -> tuple[str, float]:
    s_low = raw_scale.lower()
    u_low = raw_unit.lower()
    # Handle attached scale word when whitespace was absent (e.g. not expected, but safe).
    if not s_low and u_low in _SCALE_FACTORS:
        return "mag", _SCALE_FACTORS[u_low]
    scale_mult = _SCALE_FACTORS.get(s_low, 1.0)
    if not u_low or u_low in _NON_UNIT_WORDS:
        return ("mag", scale_mult) if s_low else ("scalar", 1.0)
    if u_low in _SUPPORTED_UNITS:
        grp, u_mult = _SUPPORTED_UNITS[u_low]
        return grp, scale_mult * u_mult
    return f"unsupported:{u_low}", scale_mult


def _trailing_unit_is_date_slash(src: str, unit_end: int) -> bool:
    return unit_end < len(src) and src[unit_end] == "/"


def _is_attached_or_unit_token(src: str, match: re.Match[str], raw_unit: str) -> bool:
    if not raw_unit or _trailing_unit_is_date_slash(src, match.end(4)):
        return False
    return raw_unit.lower() not in _NON_UNIT_WORDS


def parse_quantities(text: str) -> list[Quantity]:
    """Return (scaled_value, unit_group, raw_value) preserving locale decimals, units, and ranges."""
    src = str(text or "")
    out: list[Quantity] = []
    for m in QTY_RE.finditer(src):
        sign, num, raw_scale, raw_unit = m.group(1) or "", m.group(2), m.group(3) or "", m.group(4) or ""
        if sign == "-" and _is_range_hyphen(src, m.start(1)):
            sign = ""
        try:
            rv = float(_normalize_numeric_raw(f"{sign}{num}"))
        except ValueError:
            continue
        use_unit = raw_unit if _is_attached_or_unit_token(src, m, raw_unit) else ""
        grp, mult = _resolve_scale_and_unit(raw_scale, use_unit)
        out.append((rv * mult, grp, rv))
    return out


def parse_numeric_values(text: str) -> list[float]:
    """Parse Vietnamese/English numeric literals preserving thousands grouping and decimals."""
    return [rv for _sv, _grp, rv in parse_quantities(text)]
