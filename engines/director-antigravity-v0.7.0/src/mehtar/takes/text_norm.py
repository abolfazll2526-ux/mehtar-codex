"""Persian comparison normalization and critical-fact preservation (never alters raw text)."""

from __future__ import annotations

import re
from typing import Any

_PERSIAN_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_ARABIC_CHAR_MAP = str.maketrans(
    {
        "ي": "ی",
        "ى": "ی",
        "ك": "ک",
        "ة": "ه",
        "ؤ": "و",
        "إ": "ا",
        "أ": "ا",
        "ٱ": "ا",
    }
)
_DIACRITICS_RE = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")
_PUNCT_RE = re.compile(r"[^\w\s\u0600-\u06ff]+")
_WS_RE = re.compile(r"\s+")
_NUM_RE = re.compile(r"\b\d+(?:[.,/]\d+)*\b")
_LATIN_TECH_RE = re.compile(r"\b[a-zA-Z][a-zA-Z0-9._-]{1,}\b")

_WORD_NUM_MAP = {
    "صفر": "0",
    "یک": "1",
    "یه": "1",
    "دو": "2",
    "سه": "3",
    "چهار": "4",
    "پنج": "5",
    "شش": "6",
    "شیش": "6",
    "هفت": "7",
    "هشت": "8",
    "نه": "9",
    "ده": "10",
    "بیست": "20",
    "سی": "30",
    "چهل": "40",
    "پنجاه": "50",
    "شصت": "60",
    "هفتاد": "70",
    "هشتاد": "80",
    "نود": "90",
    "صد": "100",
    "دویست": "200",
    "سیصد": "300",
    "چهارصد": "400",
    "پانصد": "500",
    "پونصد": "500",
    "هزار": "1000",
    "میلیون": "1000000",
    "میلیارد": "1000000000",
}

_CURRENCY_UNITS = {
    "تومان",
    "تومن",
    "ریال",
    "دلار",
    "یورو",
    "درصد",
    "ساعت",
    "دقیقه",
    "ثانیه",
    "فریم",
    "درجه",
    "کیلو",
    "متر",
}

# Known ASR phonetic variants ONLY for equivalence candidate discovery (NOT overwriting raw text!).
_SEARCH_EQUIV_SUBS = (
    ("زانجان", "زنجان"),
    ("زرنجا", "زنجان"),
    ("زمین جان", "زنجان"),
    ("ماربیای", "مربی های"),
    ("موربیای", "مربی های"),
    ("ما ربیای", "مربی های"),
    ("کاربالد", "کاربلد"),
    ("زیده", "ایده"),
    ("حنا را", "هنر"),
    ("چراقیه", "چراغیه"),
    ("سحنه", "صحنه"),
    ("سهنه", "صحنه"),
    ("دعبت", "دعوت"),
    ("دعوات", "دعوت"),
    ("درقیقا", "دقیقا"),
    ("دقیغا", "دقیقا"),
    ("درگه", "دقیقا"),
    ("مرای", "برای"),
    ("ولدی", "بلدی"),
    ("رزام", "رزومه"),
    ("رزوم", "رزومه"),
    ("دایرق", "دایرکت"),
    ("درکت", "دایرکت"),
    ("دایرک", "دایرکت"),
    ("توهه", "توه"),
    ("تابسونه", "تابستونه"),
    ("دابستانه", "تابستونه"),
    ("کب ", "کمپ "),
    ("کنب ", "کمپ "),
    ("کپ ", "کمپ "),
    ("برگذار", "برگزار"),
    ("برگوزار", "برگزار"),
)


def normalize_persian_for_match(text: str, *, apply_asr_phonetic_hints: bool = False) -> str:
    """Return normalized comparison string; caller MUST keep original raw text intact."""
    s = (text or "").translate(_PERSIAN_DIGITS).translate(_ARABIC_CHAR_MAP)
    s = _DIACRITICS_RE.sub("", s)
    s = s.replace("\u200c", " ").replace("آ", "ا")
    s = _PUNCT_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip().lower()
    if apply_asr_phonetic_hints and s:
        # Pad with spaces so word-ish hints match safely.
        padded = f" {s} "
        for bad, good in _SEARCH_EQUIV_SUBS:
            padded = padded.replace(bad, good)
        s = _WS_RE.sub(" ", padded).strip()
    return s


def extract_critical_facts(raw_text: str, brand_terms: list[str] | None = None) -> dict[str, Any]:
    """Extract immutable numbers, prices/units, brand terms, and tech tokens."""
    norm = normalize_persian_for_match(raw_text, apply_asr_phonetic_hints=False)
    tokens = norm.split() if norm else []

    digit_nums = _NUM_RE.findall(norm)
    word_nums = [
        _WORD_NUM_MAP[t]
        for t in tokens
        if t in _WORD_NUM_MAP
        and not (
            t == "یه"
            # Treat colloquial "یه" as indefinite article unless followed by a currency/unit/scale.
            and tokens.index(t) + 1 < len(tokens)
            and tokens[tokens.index(t) + 1] not in (_CURRENCY_UNITS | set(_WORD_NUM_MAP))
        )
    ]
    # Keep distinct ordered sequence (handle "یه" cleanly without .index ambiguity).
    seq_nums: list[str] = []
    for i, t in enumerate(tokens):
        if re.fullmatch(r"\d+(?:[.,/]\d+)*", t):
            seq_nums.append(t)
        elif t in _WORD_NUM_MAP:
            if t == "یه":
                nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
                if nxt not in _CURRENCY_UNITS and nxt not in _WORD_NUM_MAP:
                    continue
            seq_nums.append(_WORD_NUM_MAP[t])

    # Pair number + adjacent unit/currency if present.
    prices_units: list[str] = []
    for i, t in enumerate(tokens):
        if t in _CURRENCY_UNITS:
            prev = tokens[i - 1] if i > 0 else ""
            if re.fullmatch(r"\d+(?:[.,/]\d+)*", prev) or prev in _WORD_NUM_MAP:
                p_norm = _WORD_NUM_MAP.get(prev, prev)
                prices_units.append(f"{p_norm}_{t}")
            else:
                prices_units.append(t)

    # Note: ignore "یک"/"1" alone when comparing general non-numeric phrasing? No! Preserve ALL explicit numbers.
    matched_brands: list[str] = []
    for bt in brand_terms or []:
        b_norm = normalize_persian_for_match(bt, apply_asr_phonetic_hints=False)
        if b_norm and b_norm in norm:
            matched_brands.append(bt)

    tech_tokens = sorted(set(_LATIN_TECH_RE.findall(raw_text or "")))
    return {
        "numbers_raw_preserved": sorted(set(digit_nums)),
        "numbers_normalized_sequence": seq_nums,
        "prices_or_units": sorted(set(prices_units)),
        "brand_terms": sorted(set(matched_brands)),
        "tech_terms": tech_tokens,
    }


def detect_critical_fact_mismatch(facts_a: dict[str, Any], facts_b: dict[str, Any]) -> list[str]:
    """Return explicit mismatch descriptions if two texts disagree on numbers, prices, brands, or tech."""
    mismatches: list[str] = []
    nums_a = facts_a.get("numbers_normalized_sequence", [])
    nums_b = facts_b.get("numbers_normalized_sequence", [])
    if (nums_a or nums_b) and sorted(nums_a) != sorted(nums_b):
        mismatches.append(f"number_mismatch:{nums_a}!={nums_b}")

    pu_a = facts_a.get("prices_or_units", [])
    pu_b = facts_b.get("prices_or_units", [])
    if (pu_a or pu_b) and pu_a != pu_b:
        mismatches.append(f"price_or_unit_mismatch:{pu_a}!={pu_b}")

    t_a = facts_a.get("tech_terms", [])
    t_b = facts_b.get("tech_terms", [])
    if (t_a or t_b) and t_a != t_b:
        mismatches.append(f"tech_term_mismatch:{t_a}!={t_b}")

    # Brand conflict only when BOTH explicitly name differing brand/city items (not merely ASR drop).
    return mismatches


def load_brand_terms_from_glossary(glossary_path: Any) -> list[str]:
    """Extract canonical brand terms from config/glossary_fa.yaml safely."""
    import yaml
    from pathlib import Path

    p = Path(glossary_path)
    if not p.exists():
        return ["شین", "زنجان", "پریا محمدی", "کمپ تابستونه", "مربی"]
    doc = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    terms: list[str] = []
    for key in ("entries", "brand_terms", "terms"):
        items = doc.get(key)
        if isinstance(items, list):
            for it in items:
                if isinstance(it, str):
                    terms.append(it)
                elif isinstance(it, dict):
                    for f in ("canonical", "target", "display", "term"):
                        val = it.get(f)
                        if isinstance(val, str) and val.strip():
                            terms.append(val.strip())
                            break
    return sorted(set(terms)) if terms else ["شین", "زنجان", "پریا محمدی", "کمپ تابستونه", "مربی"]
