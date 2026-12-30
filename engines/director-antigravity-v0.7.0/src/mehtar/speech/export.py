"""Exporters for Phase 2 Persian speech intelligence artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds as SRT HH:MM:SS,mmm."""
    total_ms = max(0, int(round(seconds * 1000.0)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def build_srt(segments: list[dict[str, Any]], use_display: bool = False) -> str:
    """Build UTF-8 SRT grouped by source rush with explicit [source_id] marker."""
    blocks: list[str] = []
    idx = 1
    for seg in segments:
        text = (seg.get("text_display") if use_display else seg.get("text_raw")) or ""
        text = text.strip()
        if not text:
            continue
        start_ts = format_srt_timestamp(float(seg["start_sec"]))
        end_ts = format_srt_timestamp(max(float(seg["end_sec"]), float(seg["start_sec"]) + 0.04))
        blocks.append(f"{idx}\n{start_ts} --> {end_ts}\n[{seg['source_id']}] {text}\n")
        idx += 1
    return "\n".join(blocks).rstrip() + ("\n" if blocks else "")


def write_transcript_txt(
    segments: list[dict[str, Any]],
    out_path: Path,
    field: str,
) -> None:
    lines: list[str] = []
    current_src = None
    for seg in segments:
        src = seg["source_id"]
        if src != current_src:
            if lines:
                lines.append("")
            lines.append(f"=== {src} (fps={seg.get('fps_rational')}, tb={seg.get('time_base')}) ===")
            current_src = src
        text = (seg.get(field) or "").strip()
        lines.append(
            f"[{seg['start_sec']:06.3f}s -> {seg['end_sec']:06.3f}s | "
            f"f{seg['start_frame']:04d}-f{seg['end_frame_exclusive']:04d} | "
            f"pts {seg['start_pts']}-{seg['end_pts']}] {text}"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_ground_truth_review_csv(
    segments: list[dict[str, Any]],
    events: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Create blank-verified CSV template for independent human review (UTF-8 with BOM)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "review_id",
        "source_id",
        "item_type",
        "start_sec",
        "end_sec",
        "start_frame",
        "end_frame_exclusive",
        "start_pts",
        "end_pts",
        "asr_text_raw",
        "asr_text_display",
        "event_type",
        "evidence_id",
        "human_text_verified",
        "human_start_ms_verified",
        "human_end_ms_verified",
        "human_speaker_label",
        "human_verdict",
        "notes",
    ]
    with out_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        idx = 1
        for seg in segments:
            writer.writerow(
                {
                    "review_id": f"REV_{idx:04d}",
                    "source_id": seg["source_id"],
                    "item_type": "speech_segment",
                    "start_sec": seg["start_sec"],
                    "end_sec": seg["end_sec"],
                    "start_frame": seg["start_frame"],
                    "end_frame_exclusive": seg["end_frame_exclusive"],
                    "start_pts": seg["start_pts"],
                    "end_pts": seg["end_pts"],
                    "asr_text_raw": seg.get("text_raw") or "",
                    "asr_text_display": seg.get("text_display") or "",
                    "event_type": seg.get("event_type") or "speech_segment",
                    "evidence_id": seg.get("evidence_id") or "",
                    "human_text_verified": "",
                    "human_start_ms_verified": "",
                    "human_end_ms_verified": "",
                    "human_speaker_label": "",
                    "human_verdict": "",
                    "notes": "",
                }
            )
            idx += 1
        for ev in events:
            if ev["event_type"] == "unaligned_word_timing":
                continue
            writer.writerow(
                {
                    "review_id": f"REV_{idx:04d}",
                    "source_id": ev["source_id"],
                    "item_type": "speech_event",
                    "start_sec": ev["start_sec"],
                    "end_sec": ev["end_sec"],
                    "start_frame": ev["start_frame"],
                    "end_frame_exclusive": ev["end_frame_exclusive"],
                    "start_pts": ev["start_pts"],
                    "end_pts": ev["end_pts"],
                    "asr_text_raw": ev.get("text_raw") or "",
                    "asr_text_display": ev.get("text_display") or "",
                    "event_type": ev["event_type"],
                    "evidence_id": ev.get("evidence_id") or "",
                    "human_text_verified": "",
                    "human_start_ms_verified": "",
                    "human_end_ms_verified": "",
                    "human_speaker_label": "",
                    "human_verdict": "",
                    "notes": "",
                }
            )
            idx += 1


def write_json(data: Any, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def render_phase2_report_fa(
    benchmark: dict[str, Any],
    words: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    events: list[dict[str, Any]],
    speaker_candidates: list[dict[str, Any]],
    test_summary: dict[str, Any] | None = None,
) -> str:
    hp = benchmark["host_profile"]
    lines: list[str] = [
        "# گزارش واقعی فاز ۲ — MEHTAR Persian Speech Intelligence Engine v0.2.0",
        "",
        f"- **تاریخ تولید (UTC):** `{benchmark['generated_at_utc']}`",
        f"- **حالت اجرا:** `CPU_ONLY` (`{hp.get('cpu_model')}`, {hp.get('cpu_count_logical')} هسته, RAM کل `{hp.get('mem_total_mb')} MB`)",
        f"- **Pyannote / مدل‌های gated / HF_TOKEN:** `DISABLED` (استفاده نشده)",
        f"- **گزارش Gemini به‌عنوان مرجع:** `DISABLED` (`DEFERRED_TO_PHASE_8`)",
        f"- **مدل منتخب خروجی اصلی:** `{benchmark['selected_export_model']}` با `WhisperX` ({benchmark['alignment_model']['model_name']})",
        f"- **مجموع مدت صوت ۴ راش:** `{benchmark['total_audio_duration_sec']} s`",
        "",
        "## ۱. مقایسه واقعی مدل‌های `Small` و `Medium` (همراه و بدون Forced Alignment)",
        "",
        "| پیکربندی | زمان کل (s) | نسبت سرعت (RTF) | پیک RAM (MB) | تعداد کلمات | Aligned | Estimated | Not Assessed | میانه اختلاف مرز شروع با ASR (ms) | P95 اختلاف مرز شروع (ms) | میانه اختلاف پایان (ms) | P95 اختلاف پایان (ms) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for cfg_row in benchmark["runs"]:
        ds = cfg_row.get("delta_vs_raw_asr") or {}
        sd = ds.get("abs_start_delta_ms") or {}
        ed = ds.get("abs_end_delta_ms") or {}
        lines.append(
            f"| `{cfg_row['run_id']}` | `{cfg_row['wall_sec']}` | `{cfg_row['rtf']}` | `{cfg_row['peak_rss_mb']}` | `{cfg_row['word_count']}` | `{cfg_row['aligned_count']}` | `{cfg_row['estimated_count']}` | `{cfg_row['not_assessed_count']}` | `{sd.get('median_ms')}` | `{sd.get('p95_ms')}` | `{ed.get('median_ms')}` | `{ed.get('p95_ms')}` |"
        )

    lines.extend(
        [
            "",
            "> **هشدار صداقت درباره دقت:** اختلاف‌های جدول بالا **مقایسهٔ ماشینی Faster-Whisper در برابر WhisperX** هستند، نه خطای واقعی نسبت به مرجع انسانی. تا پیش از تکمیل [ground_truth_review.csv](ground_truth_review.csv) توسط انسان، شاخص‌های `WER`، `CER` و خطای واقعی مرز کلمه (هدف اولیه `<=80ms` میانه و `<=200ms` صدک ۹۵) برابر **`NOT_ASSESSED`** گزارش می‌شوند.",
            "",
            "### مقایسه مستقیم خروجی `Small` و `Medium` روی هر راش (اختلاف واژگانی، نه حقیقت قطعی)",
            "",
            "| راش | تعداد کلمه Small | تعداد کلمه Medium | اختلاف تعداد (M−S) | فاصله ویرایشی واژگان |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for row in benchmark.get("small_vs_medium_diff", []):
        lines.append(
            f"| `{row['source_id']}` | `{row['count_a']}` | `{row['count_b']}` | `{row['token_delta_b_minus_a']}` | `{row['edit_distance']}` |"
        )

    lines.extend(
        [
            "",
            "## ۲. آزمایش حاشیهٔ امن Silero VAD (ONNX CPU) برای جلوگیری از قطع هجا",
            "",
            "| راش | کف نویز (dBFS) | `pad_ms` | تعداد قطعه | پوشش گفتار (s) | لبه‌های بررسی‌شده | لبه مشکوک به قطع (>=6dB بالای کف) | بیشینه انرژی بیرون لبه (dB) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for src_id, vinfo in benchmark.get("vad_by_source", {}).items():
        for ab in vinfo.get("margin_ablation", []):
            lines.append(
                f"| `{src_id}` | `{vinfo['noise_floor_dbfs']}` | `{ab['pad_ms']}` | `{ab['segment_count']}` | `{ab['speech_coverage_sec']}` | `{ab['edges_checked']}` | `{ab['potential_clipped_edges']}` | `{ab['max_edge_above_floor_db']}` |"
            )

    lines.extend(
        [
            "",
            "## ۳. مقایسه `full_clip` در برابر قطعات حاشیه‌دار VAD (`medium`)",
            "",
            "| راش | کلمات `full_clip` | کلمات `vad_padded` | اختلاف | فاصله ویرایشی | زمان `full_clip` (s) | زمان `vad_padded` (s) |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in benchmark.get("full_vs_vad_diff", []):
        lines.append(
            f"| `{row['source_id']}` | `{row['full_word_count']}` | `{row['vad_word_count']}` | `{row['delta_vad_minus_full']}` | `{row['edit_distance']}` | `{row['full_wall_sec']}` | `{row['vad_wall_sec']}` |"
        )

    lines.extend(
        [
            "",
            "## ۴. خلاصهٔ خروجی‌های استخراج‌شده روی چهار راش واقعی",
            "",
            f"- **تعداد کل کلمات (`words.json`):** `{len(words)}`",
            f"- **کلمات `ALIGNED` / `ESTIMATED` / `NOT_ASSESSED`:** "
            f"`{sum(1 for w in words if w['alignment_status'] == 'ALIGNED')}` / "
            f"`{sum(1 for w in words if w['alignment_status'] == 'ESTIMATED')}` / "
            f"`{sum(1 for w in words if w['alignment_status'] == 'NOT_ASSESSED')}`",
            f"- **تعداد قطعات گفتار (`speech_segments.json`):** `{len(segments)}`",
            f"- **تعداد رویدادهای گفتاری/شنیداری (`speech_events.json`):** `{len(events)}`",
            f"- **تعداد نامزدهای گوینده (`speaker_candidates.json`):** `{len(speaker_candidates)}` (همگی `UNKNOWN` به دلیل عدم فعال‌سازی Pyannote)",
            "",
            "### توزیع انواع رویدادها",
            "",
            "| نوع رویداد | تعداد |",
            "| --- | --- |",
        ]
    )
    counts: dict[str, int] = {}
    for ev in events:
        counts[ev["event_type"]] = counts.get(ev["event_type"], 0) + 1
    for k, v in sorted(counts.items()):
        lines.append(f"| `{k}` | `{v}` |")

    lines.extend(
        [
            "",
            "### متن خام و متن نمایشی استخراج‌شده (برای بازبینی انسانی — هنوز تأییدنشده)",
            "",
        ]
    )
    by_src: dict[str, list[dict[str, Any]]] = {}
    for s in segments:
        by_src.setdefault(s["source_id"], []).append(s)
    for src_id, segs in by_src.items():
        raw_joined = " ".join(x["text_raw"] for x in segs).strip()
        disp_joined = " ".join(x["text_display"] for x in segs).strip()
        lines.extend(
            [
                f"#### `{src_id}` (FPS `{segs[0]['fps_rational']}`, Timebase `{segs[0]['time_base']}`)",
                f"- **متن خام گفتار (`raw`):** {raw_joined or '_(خالی)_'}",
                f"- **متن نمایشی (`display`):** {disp_joined or '_(خالی)_'}",
                "",
            ]
        )

    lines.extend(
        [
            "## ۵. شاخص‌های وابسته به مرجع انسانی (`NOT_ASSESSED`)",
            "",
            "| شاخص | وضعیت | دلیل |",
            "| --- | --- | --- |",
            "| WER فارسی | `NOT_ASSESSED` | مرجع انسانی مستقل موجود نیست؛ فایل `ground_truth_review.csv` برای بازبینی آماده شده است. |",
            "| CER فارسی | `NOT_ASSESSED` | مرجع انسانی مستقل موجود نیست. |",
            "| خطای واقعی میانه و P95 مرز کلمه (هدف <=80ms / <=200ms) | `NOT_ASSESSED` | نیازمند برچسب زمانی مرجع انسانی روی فایل صوتی. |",
            "| دقت تشخیص مکث‌ها و مرز گفتار نسبت به انسان | `NOT_ASSESSED` | نیازمند برچسب‌گذاری مرجع انسانی. |",
            "| صحت نهایی نام‌ها، اعداد و ادعاهای مهم | `NOT_ASSESSED` | همه موارد مشکوک با برچسب `important_name_number_or_claim_review` و `PENDING_REVIEW` علامت‌گذاری شده‌اند. |",
            "| هویت گوینده / تفکیک قطعی فیلم‌بردار | `NOT_ASSESSED` | Pyannote و مدل‌های gated طبق دستور غیرفعال‌اند؛ تمام گویندگان `UNKNOWN` هستند. |",
            "| مدل `Large-v3` | `NOT_ASSESSED` | مطابق محدودیت، فعلاً اجرا نشده؛ پس از بازبینی انسانی دقت `Small`/`Medium` در صورت نیاز قابل فعال‌سازی است. |",
            "",
        ]
    )

    if test_summary:
        lines.extend(
            [
                "## ۶. نتایج تست‌های واقعی",
                "",
                f"- **مجموع تست‌ها:** `{test_summary.get('total')}` | **موفق:** `{test_summary.get('passed')}` | **ناموفق:** `{test_summary.get('failed')}`",
                f"- **دستور اجرا:** `{test_summary.get('command')}`",
                "",
            ]
        )
    return "\n".join(lines)
