from mehtar.speech.persian_text import (
    ZWNJ,
    classify_word_flags,
    compute_cer,
    compute_wer,
    count_token_differences,
    normalize_persian_display,
)


def test_persian_display_normalizes_without_dropping_words() -> None:
    raw = "خيلي از مربي هاي زنجان مي گن بچه ها 12 سال"
    disp = normalize_persian_display(raw, use_persian_digits=True)
    assert "ي" not in disp and "ك" not in disp
    assert f"می{ZWNJ}گن" in disp
    assert f"مربی{ZWNJ}های" in disp
    assert f"بچه{ZWNJ}ها" in disp
    assert "۱۲" in disp
    # Verify raw string remains completely untouched.
    assert "12" in raw and "مي" in raw


def test_persian_wer_cer_exact_and_errors() -> None:
    assert compute_wer("خیلی از مربی‌ها", "خيلي از مربي ها") == 0.0
    assert compute_cer("خیلی از مربی‌ها", "خيلي از مربي ها") == 0.0
    assert compute_wer("یک دو سه چهار", "یک دو سه پنج") == 0.25
    assert compute_cer("شین", "سین") > 0.0


def test_classify_word_flags_catches_numbers_names_fillers_countdown() -> None:
    assert "contains_number" in classify_word_flags("۱۲")
    assert "countdown_or_number_cue" in classify_word_flags("سه")
    assert "possible_filler" in classify_word_flags("ام")
    assert "important_name_or_claim_term" in classify_word_flags("زنجان")


def test_count_token_differences() -> None:
    d = count_token_differences(["من", "می‌رم", "خانه"], ["من", "میرم", "زنجان"])
    assert d["count_a"] == 3
    assert d["count_b"] == 3
    assert d["edit_distance"] == 1
