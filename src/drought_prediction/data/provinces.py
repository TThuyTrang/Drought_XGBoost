"""Canonical Mekong Delta province names and normalization utilities (R6)."""

from __future__ import annotations

import math
import re
import unicodedata

STANDARD_PROVINCES: tuple[str, ...] = (
    "An Giang",
    "Bạc Liêu",
    "Bến Tre",
    "Cà Mau",
    "Cần Thơ",
    "Đồng Tháp",
    "Hậu Giang",
    "Kiên Giang",
    "Long An",
    "Sóc Trăng",
    "Tiền Giang",
    "Trà Vinh",
    "Vĩnh Long",
)

PROVINCES: tuple[str, ...] = STANDARD_PROVINCES

COASTAL_PROVINCES: frozenset[str] = frozenset(
    {
        "Bạc Liêu",
        "Bến Tre",
        "Cà Mau",
        "Kiên Giang",
        "Sóc Trăng",
        "Tiền Giang",
        "Trà Vinh",
    }
)

INLAND_PROVINCES: frozenset[str] = frozenset(STANDARD_PROVINCES) - COASTAL_PROVINCES

_PREFIX_RE = re.compile(
    r"^(?:tỉnh|tinh|thành\s*phố|thanh\s*pho|tp\.?)\s+",
    flags=re.IGNORECASE,
)


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return stripped.replace("đ", "d").replace("Đ", "D")


def _compact_key(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFC", text)).lower()


_EXACT_LOOKUP: dict[str, str] = {
    _compact_key(prov): prov for prov in STANDARD_PROVINCES
}
_ASCII_LOOKUP: dict[str, str] = {
    _compact_key(_strip_accents(prov)): prov for prov in STANDARD_PROVINCES
}


def normalize_province(name: object) -> str | None:
    """Normalize any Mekong Delta province name variant to its canonical spaced form.

    Handles concatenated forms (e.g. ``"CàMau"``, ``"BếnTre"``), extra whitespace,
    case differences, Unicode NFD/NFC, optional administrative prefixes, and
    accent-stripped variants. Returns ``None`` when unrecognized or empty.
    """
    if name is None:
        return None
    if isinstance(name, float) and math.isnan(name):
        return None
    if not isinstance(name, str):
        return None

    cleaned = unicodedata.normalize("NFC", name).strip()
    if not cleaned or cleaned.lower() in {"nan", "none", "null", "na"}:
        return None

    cleaned = _PREFIX_RE.sub("", cleaned).strip()
    if not cleaned:
        return None

    exact_key = _compact_key(cleaned)
    if exact_key in _EXACT_LOOKUP:
        return _EXACT_LOOKUP[exact_key]

    ascii_key = _compact_key(_strip_accents(cleaned))
    return _ASCII_LOOKUP.get(ascii_key)
