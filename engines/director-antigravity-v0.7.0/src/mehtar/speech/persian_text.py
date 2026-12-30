"""Persian raw/display text handling, entity flags, and WER/CER metrics.

Crucial invariant:
- `raw_text` NEVER deletes words, fills stutters, or alters spoken colloquial meaning.
- `display_text` produces typography-friendly Persian (normalized Yeh/Kaf, ZWNJ,
  clean punctuation, optional Persian digits) in a separate field.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable

ZWNJ = "\u200c"

_ARABIC_TO_PERSIAN = str.maketrans(
    {
        "\u064a": "\u06cc",  # ي -> ی
        "\u0649": "\u06cc",  # ى -> ی
        "\u0643": "\u06a9",  # ك -> ک
        "\u0629": "\u0647",  # ة -> ه
        "\u06c0": "\u0647\u200c\u06cc",  # ۀ -> ه‌ی
        "\u0660": "۰",
        "\u0661": "۱",
        "\u0662": "۲",
        "\u0663": "۳",
        "\u0664": "۴",
        "\u0665": "۵",
        "\u0666": "۶",
        "\u0667": "۷",
        "\u0668": "۸",
        "\u0669": "۹",
    }
)

_ASCII_TO_FA_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
_FA_TO_ASCII_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")

# Zero-width formatting characters stripped only when normalizing for WER/CER.
_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670\u0640]")
_PUNCT_RE = re.compile(r"[^\w\s\u0600-\u06ff\u200c]", flags=re.UNICODE)
_MULTISPACE_RE = re.compile(r"\s+")

# Conservative Persian verb-stem/suffix allowlist for joining 'می'/'نمی' with ZWNJ.
# Prevents false joins on ASR artifacts such as 'می سفره' -> 'می‌سفره'.
_PERSIAN_MI_VERB_STEMS = (
    "خوام", "خوای", "خوایم", "خواه", "خواد", "خوان", "خواست",
    "شه", "شیم", "شین", "شن", "شید", "شود", "شوم", "شوید", "شوند", "شد",
    "ره", "رم", "ری", "ریم", "رین", "رن", "رود", "روم", "رویم", "روید", "روند",
    "رسه", "رسم", "رسی", "رسیم", "رسن", "رسد", "رسید",
    "گن", "گم", "گی", "گیم", "گید", "گه", "گوید", "گویم", "گوییم", "گویند",
    "ده", "دم", "دی", "دیم", "دین", "دن", "دهد", "دهم", "دهیم", "دهند",
    "دونم", "دونی", "دونه", "دونیم", "دونن", "دانم", "داند", "دانیم", "دانند",
    "تونم", "تونی", "تونه", "تونیم", "تونن", "توانم", "تواند", "توانیم",
    "بینم", "بینی", "بینه", "بینیم", "بینن", "بیند",
    "کنم", "کنی", "کنه", "کنیم", "کنین", "کنن", "کند",
    "زنم", "زنی", "زنه", "زنیم", "زنن", "زند",
    "گیرم", "گیری", "گیره", "گیریم", "گیرن", "گیرد",
    "دارم", "داری", "داره", "داریم", "دارن", "دارد",
    "ساز", "بر", "آد", "یاد", "آی", "ارز", "خور", "مون", "ماند", "فهم",
    "کش", "نویس", "فرست", "شناس", "پذیر", "پرس", "چین", "پاش",
)
_MI_VERB_ALT = "|".join(_PERSIAN_MI_VERB_STEMS)
_MI_PREFIX_RE = re.compile(
    rf"(^|\s)(ن?می)\s+((?:{_MI_VERB_ALT})[آابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی]*)\b"
)
_HA_SUFFIX_RE = re.compile(r"([آابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی]{2,})\s+(ها(?:ی|یی|یم|یت|یش|ی[متش]ان)?)\b")
_TAR_SUFFIX_RE = re.compile(r"([آابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی]{2,})\s+(تر|ترین)\b")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([،؛؟!.:])")

# Persian lexical flags (conservative candidates for review — never ground truth).
PERSIAN_FILLERS = {
    "ام", "اِم", "امم", "آ", "آآ", "اه", "اِ", "مم", "خب", "یعنی", "مثلا", "مثلاً", "ببین", "چیز", "چیزه",
}
COUNTDOWN_WORDS = {
    "یک", "دو", "سه", "چهار", "پنج", "1", "2", "3", "۱", "۲", "۳",
    "اکشن", "بریم", "برو", "شروع", "حاضر", "آماده", "رکورد", "صدا", "دوربین",
}
DOMAIN_OR_PROPER_TERMS = {
    "زنجان", "شین", "مهتر", "مربی", "مربی‌ها", "مربیهای", "مربی‌های", "بچه‌ها", "بچهها", "خانه", "بازی", "تدوین",
}


def normalize_persian_display(text: str, use_persian_digits: bool = True) -> str:
    """Produce typography-ready Persian display text without deleting words."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text).translate(_ARABIC_TO_PERSIAN)
    # Remove stray tatweel and collapse whitespace.
    s = s.replace("\u0640", "")
    # Normalize Persian comma/question mark when mixed with ASCII inside Persian text.
    s = s.replace(",", "،").replace("?", "؟").replace(";", "؛")
    s = _MULTISPACE_RE.sub(" ", s).strip()
    s = _MI_PREFIX_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{ZWNJ}{m.group(3)}", s)
    s = _HA_SUFFIX_RE.sub(lambda m: f"{m.group(1)}{ZWNJ}{m.group(2)}", s)
    s = _TAR_SUFFIX_RE.sub(lambda m: f"{m.group(1)}{ZWNJ}{m.group(2)}", s)
    s = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", s)
    if use_persian_digits:
        s = s.translate(_ASCII_TO_FA_DIGITS)
    return s.strip()


def normalize_for_metric(text: str) -> str:
    """Normalize Persian text solely for fair WER/CER/similarity comparisons."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text).translate(_ARABIC_TO_PERSIAN).translate(_FA_TO_ASCII_DIGITS)
    s = _DIACRITICS_RE.sub("", s)
    s = s.replace(ZWNJ, " ")
    s = _PUNCT_RE.sub(" ", s)
    s = _MULTISPACE_RE.sub(" ", s).strip().lower()
    return s


def classify_word_flags(word_raw: str) -> list[str]:
    """Tag numbers, potential proper nouns/brand terms, fillers, and countdown cues."""
    flags: list[str] = []
    norm = normalize_for_metric(word_raw)
    if not norm:
        return flags
    if re.search(r"\d", norm):
        flags.append("contains_number")
    if norm in {normalize_for_metric(t) for t in COUNTDOWN_WORDS}:
        flags.append("countdown_or_number_cue")
    if norm in {normalize_for_metric(t) for t in PERSIAN_FILLERS}:
        flags.append("possible_filler")
    if norm in {normalize_for_metric(t) for t in DOMAIN_OR_PROPER_TERMS}:
        flags.append("important_name_or_claim_term")
    return flags


def _levenshtein(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        a_i = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if a_i == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m]


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute Persian word error rate after fair orthographic normalization."""
    ref_tokens = normalize_for_metric(reference).split()
    hyp_tokens = normalize_for_metric(hypothesis).split()
    if not ref_tokens:
        return 0.0 if not hyp_tokens else 1.0
    return round(_levenshtein(ref_tokens, hyp_tokens) / len(ref_tokens), 6)


def compute_cer(reference: str, hypothesis: str) -> float:
    """Compute Persian character error rate (spaces collapsed) after normalization."""
    ref_chars = normalize_for_metric(reference).replace(" ", "")
    hyp_chars = normalize_for_metric(hypothesis).replace(" ", "")
    if not ref_chars:
        return 0.0 if not hyp_chars else 1.0
    return round(_levenshtein(ref_chars, hyp_chars) / len(ref_chars), 6)


def count_token_differences(words_a: Iterable[str], words_b: Iterable[str]) -> dict[str, int]:
    """Compare two hypothesis word streams (e.g., Small vs Medium) without claiming truth."""
    def _tok(w: str) -> str:
        return normalize_for_metric(w.replace(ZWNJ, "")).replace(" ", "")

    a = [_tok(w) for w in words_a if _tok(w)]
    b = [_tok(w) for w in words_b if _tok(w)]
    dist = _levenshtein(a, b)
    return {
        "count_a": len(a),
        "count_b": len(b),
        "token_delta_b_minus_a": len(b) - len(a),
        "edit_distance": dist,
    }
