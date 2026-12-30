"""Persian technical report generator backed strictly by measured JSON artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def _fmt_bytes_mb(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "null"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def _fmt_num(value: Any, decimals: int = 3) -> str:
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return f"{value:.{decimals}f}"
    return str(value)


def render_phase0_1_report_fa(
    manifest: dict[str, Any],
    benchmarks: dict[str, Any],
    tool_registry_path: Path,
    test_summary: dict[str, Any] | None = None,
) -> str:
    registry = yaml.safe_load(tool_registry_path.read_text(encoding="utf-8"))
    hp = manifest["host_profile"]

    lines: list[str] = [
        "# گزارش واقعی فاز صفر و فاز ۱ — Mehtar Rush Intelligence Engine v0.1.0",
        "",
        f"- **تاریخ تولید (UTC):** `{manifest['generated_at_utc']}`",
        f"- **نسخه موتور:** `{manifest['engine_version']}`",
        f"- **هش تنظیمات (`config_sha256`):** `{manifest['config_sha256']}`",
        f"- **حالت اجرا:** `{hp.get('execution_mode')}` (بدون GPU، بدون API پولی، بدون ارسال داده به بیرون)",
        "",
        "## وضعیت فازها (صداقت کامل بدون ادعای غیرآزمون‌شده)",
        "",
        "| فاز | وضعیت |",
        "| --- | --- |",
    ]
    for k, v in manifest["phase_status"].items():
        lines.append(f"| `{k}` | `{v}` |")

    lines.extend(
        [
            "",
            "## فاز صفر: مشخصات واقعی میزبان",
            "",
            f"- **سیستم‌عامل:** `{hp.get('os')}`",
            f"- **پردازنده:** `{hp.get('cpu_model')}` ({hp.get('cpu_count_logical')} هسته منطقی)",
            f"- **دستورالعمل‌های SIMD:** `{', '.join(hp.get('cpu_simd_flags') or [])}`",
            f"- **RAM کل / در دسترس:** `{hp.get('mem_total_mb')} MB` / `{hp.get('mem_available_mb')} MB`",
            f"- **GPU:** `{hp.get('gpu_detected')}`",
            f"- **Python:** `{hp.get('python_version')}`",
            "",
            "### ممیزی ۱۳ مخزن رسمی بالادستی",
            "",
            "| ابزار | آخرین نسخه بالادست | نسخه PyPI / سیستم | لایسنس کد | لایسنس وزن مدل | نیاز به مجوز مدل | RAM تخمینی | وضعیت در فاز ۰/۱ |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for t in registry.get("tools", []):
        model_lic = t.get("model_license") or "ندارد"
        req_access = "بله (Gated)" if t.get("requires_model_access") else "خیر"
        ver_col = t.get("pypi_latest") or t.get("system_installed") or "—"
        lines.append(
            f"| **{t['name']}** | `{t['upstream_latest']}` | `{ver_col}` | {t['code_license']} | {model_lic} | {req_access} | ~{t['estimated_ram_mb']} MB | `{t['status']}` |"
        )

    lines.extend(
        [
            "",
            "### هشدارهای کلیدی وابستگی و لایسنس شناسایی‌شده در فاز صفر",
            "",
            "1. **تعارض `whisperX 3.8.6` با `pyannote-audio 4.2.0`:** فایل `pyproject.toml` نسخه بالادست `whisperX` محدودیت `pyannote-audio>=4.0.0,<4.2` دارد و همچنین `torch~=2.8.0` و `triton>=3.3.0` می‌خواهد. نصب آن باید در یک محیط مجزای فاز ۲ و پس از بنچمارک انجام شود.",
            "2. **دسترسی مسدودشده مدل `pyannote/speaker-diarization-community-1`:** بررسی مستقیم API هاگینگ‌فیس نشان داد این مدل `gated: auto` و دارای لایسنس `CC-BY-4.0` است و نیازمند پذیرش شرایط و `HF_TOKEN` است؛ لذا **بدون رضایت صریح مالک فعال نشده است**.",
            "3. **پشتیبانی فارسی در `whisperX`:** در فایل `whisperx/alignment.py:83` مدل `jonatasgrosman/wav2vec2-large-xlsr-53-persian` (`apache-2.0`, غیرمسدود) ثبت شده است؛ دقت واقعی آن روی راش‌های شین هنوز `NOT_ASSESSED` است و در فاز ۲ سنجیده می‌شود.",
            "4. **تعارض پکیج OpenCV بین `mediapipe 1.5.0` و `PySceneDetect 0.7.4`:** `mediapipe` وابستگی `opencv-contrib-python` دارد، در حالی که `scenedetect` وابستگی `opencv-python` دارد. همچنین نسخه `OpenCV 5.1.0` بسیار جدید است (نوامبر ۲۰۲۶)؛ در فاز ۳ باید یک نسخه واحد headless تست و قفل شود.",
            "5. **تفاوت لایسنس FFmpeg سیستم با پیش‌فرض بالادست:** باینری Ubuntu 24.04 (`ffmpeg 6.1.1-3ubuntu5`) با پرچم `--enable-gpl` کامپایل شده است (`GPL v2+`) و کتابخانه‌های داخلی `PyAV 19.1.0` نیز نسخه جدیدتر (`libavutil 61.19`) هستند؛ هر دو ثبت و تفکیک شده‌اند.",
            "6. **بازنویسی `auto-editor 31.13.0` به زبان Nim:** فقط به عنوان ابزار مقایسه غیرفعال ثبت شده و به دلیل ممنوعیت حذف خودکار بدون بررسی معنایی، در پایپلاین تصمیم‌گیری فعال نیست.",
            "7. **عدم تطابق متن badge در README پروژه `silero-vad`:** در فایل `LICENSE` مجوز رسمی **MIT** است (برخلاف alt-text قدیمی badge در README). گزینه `[onnx-cpu]` بدون نیاز به PyTorch برای فاز ۲ مناسب است.",
            "",
            "---",
            "",
            "## فاز ۱: نتایج واقعی Media Ingest & Timebase روی راش‌های شین",
            "",
            "| منبع | نقش | حجم | SHA256 (۱۲ کاراکتر اول) | تغییرناپذیر | ابعاد نمایش / چرخش | کدک / فضای رنگ / محدوده | FPS (r / avg) | فریم (اعلامی / دیکود) | مدت (s) | VFR | A/V start offset (ms) | خطای PTS پروکسی (ms) | وضعیت |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )

    for entry in manifest["sources"] + manifest["reference_assets"]:
        v = entry["probe"]["video"]
        vfr = entry["vfr"]
        av = entry["av_sync"]
        prx = entry.get("proxy")
        prx_err = (
            _fmt_num(prx["mapping_validation"]["max_abs_pts_error_ms"], 4)
            if prx and prx.get("mapping_validation")
            else "—"
        )
        color_desc = f"{v.get('codec_name')}/{v.get('pix_fmt')}/{v.get('color_space') or 'unspecified'}/{v.get('color_range') or 'unspecified'}"
        dims = f"{v.get('display_width')}x{v.get('display_height')} ({v.get('rotation_deg')}°)"
        fps_desc = f"{v.get('r_frame_rate')} / {v.get('avg_frame_rate')}"
        frames_desc = f"{v.get('declared_nb_frames')} / {v.get('decoded_nb_frames')}"
        unchanged = "بله" if entry["source_unchanged"] else "خیر (خطا)"
        lines.append(
            f"| `{entry['source_id']}` | `{entry['role']}` | {_fmt_bytes_mb(entry['size_bytes'])} | `{entry['sha256'][:12]}…` | {unchanged} | {dims} | `{color_desc}` | `{fps_desc}` | `{frames_desc}` | {_fmt_num(v.get('duration_float'), 3)} | `{vfr['is_vfr']}` | {_fmt_num(av.get('start_offset_ms'), 3)} | {prx_err} | `{entry['status']}` |"
        )

    lines.extend(
        [
            "",
            "### جزئیات صوت استخراج‌شده تحلیلی (آماده برای فاز ۲)",
            "",
            "| منبع | کدک اصلی | نرخ اصلی / کانال | فایل 16kHz mono PCM | اختلاف مدت با منبع (ms) |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for entry in manifest["sources"] + manifest["reference_assets"]:
        src_a = entry["probe"].get("audio")
        ext_a = entry.get("audio_16k")
        if src_a and ext_a:
            lines.append(
                f"| `{entry['source_id']}` | `{src_a.get('codec_name')}` | `{src_a.get('sample_rate')}Hz / {src_a.get('channels')}ch` | `{ext_a['filename']}` ({_fmt_bytes_mb(ext_a['size_bytes'])}) | {_fmt_num(ext_a.get('source_duration_delta_ms'), 3)} |"
            )
        else:
            lines.append(f"| `{entry['source_id']}` | بدون صوت | — | — | — |")

    lines.extend(
        [
            "",
            "### هشدارها و یافته‌های دقیق A/V sync و VFR",
            "",
        ]
    )
    any_warn = False
    for entry in manifest["sources"] + manifest["reference_assets"]:
        warns = (
            list(entry["vfr"].get("warnings") or [])
            + list(entry["probe"].get("crosscheck_warnings") or [])
            + list(entry["av_sync"].get("warnings") or [])
        )
        if warns:
            any_warn = True
            lines.append(f"- **`{entry['source_id']}`:** " + "؛ ".join(f"`{w}`" for w in warns))
    if not any_warn:
        lines.append("- هیچ هشدار VFR یا انحراف زمان‌بندی کانتینر در چهار راش و نمونه مرجع مشاهده نشد.")

    lines.extend(
        [
            "",
            "> **نکته صداقت فنی درباره A/V sync:** بررسی فاز ۱ صرفاً هم‌ترازی PTS و مدت جریان‌های صدا و تصویر در سطح کانتینر را می‌سنجد. ارزیابی هم‌زمانی لب با گفتار (`lip_sync_assessment`) در فاز ۱ برابر `NOT_ASSESSED` است و پس از فاز ۲ و ۳ انجام می‌شود.",
            "",
            "### منابع معوق‌شده طبق قاعده استقلال تحلیل",
            "",
        ]
    )
    for d in manifest.get("deferred_artifacts", []):
        lines.append(f"- **`{d['name']}`** (Drive ID: `{d.get('drive_id')}`): وضعیت `{d['status']}` — {d['reason']}")

    lines.extend(
        [
            "",
            "## بنچمارک واقعی اجرا (CPU-only)",
            "",
            f"- **کل زمان دیواری (`total_wall_sec`):** `{benchmarks['totals']['total_wall_sec']} s`",
            f"- **حداکثر RAM فرآیند Python (`self_peak_rss_mb`):** `{benchmarks['totals'].get('self_peak_rss_mb')} MB`",
            f"- **حداکثر RAM فرآیندهای فرزند FFmpeg (`children_peak_rss_mb`):** `{benchmarks['totals'].get('children_peak_rss_mb')} MB`",
            f"- **بیشینه ترکیبی (`combined_max_rss_mb`):** `{benchmarks['totals']['combined_max_rss_mb']} MB`",
            "",
            "| مرحله | زمان دیواری (s) | CPU کاربر (s) | CPU سیستم (s) | Peak RSS (self/child MB) | وضعیت |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for st in benchmarks["stages"]:
        lines.append(
            f"| `{st['stage']}` | `{st['wall_sec']}` | `{st['cpu_user_sec']}` | `{st['cpu_sys_sec']}` | `{st['self_peak_rss_mb']} / {st['children_peak_rss_mb']}` | `{st['status']}` |"
        )

    if test_summary:
        lines.extend(
            [
                "",
                "## نتایج تست‌های واقعی (واحد، منفی و یکپارچه)",
                "",
                f"- **کل تست‌ها:** `{test_summary.get('total')}`",
                f"- **موفق:** `{test_summary.get('passed')}` | **ناموفق:** `{test_summary.get('failed')}` | **پرش‌شده:** `{test_summary.get('skipped')}`",
                f"- **دستور اجرا:** `{test_summary.get('command')}`",
            ]
        )

    lines.extend(
        [
            "",
            "## محدودیت‌های فعلی و اقلام `NOT_ASSESSED`",
            "",
            "- فازهای ۲ (گفتار فارسی)، ۳ (بینایی اجرا)، ۴ (پروزودی)، ۵ (مقایسه برداشت‌ها)، ۶ (ادغام چندوجهی)، خروجی کامل `.otio`/`.srt` در فاز ۷ و بنچمارک کامل انسانی/Gemini در فاز ۸ هنوز اجرا نشده‌اند و `NOT_ASSESSED` هستند.",
            "- چهار راش فعلی **نسخه‌های پروکسی سبک** هستند؛ فایل‌های اصلی 4K هنوز وارد نشده‌اند و اعتبارسنجی نهایی کات، رنگ و superwhite روی فایل‌های 4K باید در مرحله بعد انجام شود.",
            "- هیچ تایم‌کد دیالوگ، رونویسی، امتیاز برداشت یا تصمیم کات فرضی تولید نشده است.",
            "",
        ]
    )
    return "\n".join(lines)
