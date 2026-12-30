# ممیزی فاز صفر: محیط و ۱۳ مخزن رسمی ابزارها

- **تاریخ ممیزی:** `2026-12-26` (UTC)
- **منبع راستی‌آزمایی:** بررسی زنده GitHub API (`gh api`)، Hugging Face API و PyPI (`pip index versions`) روی سیستم ميزبان واقعی.
- **میزبان:** Linux 6.18.65 x86_64، CPU: `Intel(R) Xeon(R) CPU @ 2.30GHz` (۴ هسته منطقی، پشتیبانی از `AVX`, `AVX2`, `FMA`, `F16C`, `SSE4.2`، بدون `AVX-512`، بدون `GPU`)، RAM: `15 GiB` (حدود `15 GiB` در دسترس)، دیسک آزاد: `85 GiB`، Python `3.12.16`.

## جدول مقایسه ۱۳ مخزن رسمی

| # | ابزار | مخزن | آخرین نسخه GitHub | نسخه PyPI / سیستم | لایسنس کد | لایسنس وزن مدل | مجوز / Gated | RAM تخمینی | سازگاری CPU | پشتیبانی فارسی | وضعیت فاز ۰/۱ |
| - | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | PyAV | `PyAV-Org/PyAV` | `v19.1.0` | `19.1.0` (نصب‌شده) | `BSD-3-Clause` | ندارد (کتابخانه‌های FFmpeg در wheel) | خیر | ~120 MB | بله | — | `ACTIVE_INSTALLED` |
| 2 | FFmpeg | `FFmpeg/FFmpeg` | `n8.1.4` (`n7.1.6`) | `6.1.1-3ubuntu5` (apt) | `GPL v2+` در بیلد Ubuntu (`--enable-gpl`)؛ هسته خام `LGPL v2.1+` | ندارد | خیر | ~250 MB | بله | `libfribidi`/`libharfbuzz` فعال | `ACTIVE_INSTALLED` |
| 3 | faster-whisper | `SYSTRAN/faster-whisper` | `v1.2.1` | `1.2.1` | `MIT` | `MIT` (`Systran/faster-whisper-large-v3`) | خیر | ~0.8–4.5 GB (بسته به مدل INT8) | بله (CTranslate2 AVX2) | چندزبانه (`language=fa`)، دقت روی شین `NOT_ASSESSED` | `DEFERRED_PENDING_PHASE2_BENCHMARK` |
| 4 | whisperX | `m-bain/whisperX` | `v3.8.6` (`main: 3.8.7rc1`) | `3.8.6` | `BSD-2-Clause` | `Apache-2.0` (`jonatasgrosman/wav2vec2-large-xlsr-53-persian`) | خیر | ~4.5 GB | بله (کندتر روی CPU) | تأییدشده در `whisperx/alignment.py:83`؛ دقت واقعی `NOT_ASSESSED` | `DEFERRED_PENDING_PHASE2_BENCHMARK` |
| 5 | silero-vad | `snakers4/silero-vad` | `v6.3` | `6.3` | `MIT` (در فایل `LICENSE`؛ alt-text badge اشتباه است) | `MIT` | خیر | ~250 MB | بله (`[onnx-cpu]` بدون PyTorch) | مستقل از زبان (+6000 زبان) | `DEFERRED_PENDING_PHASE2_BENCHMARK` |
| 6 | pyannote-audio | `pyannote/pyannote-audio` | `4.2.0` | `4.2.0` | `MIT` | `CC-BY-4.0` (`speaker-diarization-community-1`) | **بله (`gated: auto`)** | ~2.5 GB | بله | مستقل از زبان | `BLOCKED_REQUIRES_USER_MODEL_CONSENT` |
| 7 | MediaPipe | `google-ai-edge/mediapipe` | `v1.5.0` | `1.5.0` | `Apache-2.0` | `Apache-2.0` (فایل‌های `.task`) | خیر | ~700 MB | بله | — (فقط تحلیل، نه ترک چشم روی شین) | `DEFERRED_PENDING_PHASE3_BENCHMARK` |
| 8 | OpenCV | `opencv/opencv` | `5.1.0` | `5.1.0.95` (headless) | `Apache-2.0` | ندارد | خیر | ~300 MB | بله | — | `DEFERRED_PENDING_PHASE3_BENCHMARK` |
| 9 | librosa | `librosa/librosa` | `1.1.0` | `1.0.1` | `ISC` | ندارد | خیر | ~400 MB | بله | مستقل از زبان | `DEFERRED_PENDING_PHASE4` |
| 10 | RapidFuzz | `rapidfuzz/RapidFuzz` | `v4.0.1` | `4.0.1` | `MIT` | ندارد | خیر | ~30 MB | بله (AVX2) | نیازمند نرمال‌سازی `ی/ک`/نیم‌فاصله | `DEFERRED_PENDING_PHASE5` |
| 11 | PySceneDetect | `Breakthrough/PySceneDetect` | `v0.7.4` | `0.7.4` | `BSD-3-Clause` | ندارد | خیر | ~250 MB | بله | — | `DEFERRED_PENDING_PHASE3_BENCHMARK` |
| 12 | auto-editor | `WyattBlue/auto-editor` | `31.13.0` | `31.13.0` | `Unlicense` | ندارد | خیر | ~250 MB | بله (بازنویسی‌شده به Nim) | فاقد درک معنایی فارسی | `OPTIONAL_DISABLED_BY_POLICY` |
| 13 | OpenTimelineIO | `AcademySoftwareFoundation/OpenTimelineIO` | `v0.18.1` | `0.18.1` | `Apache-2.0` | ندارد | خیر | ~60 MB | بله | UTF-8 و `RationalTime` | `DEFERRED_PENDING_PHASE7` |

## ریسک‌های مهم وابستگی و راهکار قفل محیط
1. **ایزوله‌سازی فازها:** در فاز ۰/۱ تنها بسته‌های سبک (`av==19.1.0`, `PyYAML==6.0.5`, `jsonschema==4.26.0`, `pytest==9.2.0`) در `.venv` نصب و در `requirements-phase0-1.lock` قفل شده‌اند.
2. **تعارض `whisperX` و `pyannote-audio`:** `whisperX 3.8.6` محدودیت `pyannote-audio>=4.0.0,<4.2` و `torch~=2.8.0` و `triton>=3.3.0` دارد. در فاز ۲ یک venv اختصاصی گفتار ساخته خواهد شد و `pyannote` بدون رضایت مالک برای مدل `gated` دانلود نخواهد شد.
3. **تعارض `OpenCV`:** `mediapipe` وابستگی `opencv-contrib-python` و `PySceneDetect` وابستگی `opencv-python` دارد. همچنین OpenCV `5.1.0` جدید است؛ در فاز ۳ سازگاری `4.14.x` در برابر `5.1.x` تست و تک‌پکیج خواهد شد.
4. **اختلاف کتابخانه FFmpeg در `PyAV` و `ffmpeg` سیستم:** `PyAV 19.1.0` شامل `libavutil 61.19` و `libavcodec 63.24` است؛ سیستم Ubuntu شامل `ffmpeg 6.1.1-3ubuntu5` (`libavutil 58.29`).
5. **بسته `auto-editor`:** در نسخه `31.13.0` به زبان Nim بازنویسی شده و صرفاً به عنوان مرجع غیرفعال نگهداری می‌شود تا هیچ حذف خودکاری بدون تحلیل معنایی انجام نشود.
