# Mehtar Rush Intelligence Engine (v0.2.0 — Phases 0, 1 & 2)

موتور محلی، CPU-first، ماژولار و قابل بازتولید برای تحلیل فنی و گفتار فارسی راش‌های ویدیویی مهتر.

## وضعیت پیاده‌سازی فعلی
- **فاز صفر (محیط و اعتبارسنجی ابزارها):** تکمیل‌شده — ممیزی ۱۳ مخزن رسمی در [config/tool_registry.yaml](config/tool_registry.yaml) و خروجی واقعی در [docs/phase0_audit.json](docs/phase0_audit.json).
- **فاز ۱ (Media Ingest & Timebase):** تکمیل‌شده (بدون بازنویسی در نسخه `0.2.0`) — روی `C1517`, `C1531`, `C1532`, `C1534` و مرجع `VID_20261225_134138_055.mp4` (`24fps` متمایز از `25fps` راش‌ها).
- **فاز ۲ (Persian Speech Intelligence):** تکمیل‌شده روی CPU بدون Pyannote/مدل gated/HF_TOKEN و بدون استفاده از گزارش Gemini.
  - محیط مستقل: `.venv-speech` (قفل‌شده در [requirements-phase2-speech.lock](requirements-phase2-speech.lock))
  - ابزارها: `Silero VAD 6.3` (ONNX CPU)، `faster-whisper 1.2.1` (CPU INT8، مقایسه `small` و `medium` + `full_clip` در برابر `vad_padded`)، `whisperX 3.8.6` با مدل غیرمسدود فارسی `jonatasgrosman/wav2vec2-large-xlsr-53-persian` (`apache-2.0`).
- **فازهای ۳ تا ۸:** همچنان `NOT_ASSESSED` (دستورات `analyze`, `compare-takes`, `propose-cuts`, `export`, `evaluate` کد خروج `2` و وضعیت `NOT_ASSESSED` برمی‌گردانند).

## راه‌اندازی محیط‌های ایزوله
```bash
# محیط پایه فاز ۰ و ۱
python3 -m venv .venv
.venv/bin/pip install -r requirements-phase0-1.lock
.venv/bin/pip install --no-deps -e .

# محیط مستقل گفتار فاز ۲ (CPU-only، بدون CUDA و بدون Pyannote)
python3 -m venv .venv-speech
.venv-speech/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchaudio==2.8.0
.venv-speech/bin/pip install -r requirements-phase2-speech.lock
.venv-speech/bin/pip install --no-deps -e .
```

## دستورات CLI
```bash
# فاز ۰ و ۱
.venv/bin/mehtar audit --out docs/phase0_audit.json
.venv/bin/mehtar ingest --input-dir inputs/raw --reference-dir inputs/reference --out-dir workspace --write-report

# فاز ۲ (با چک‌پوینت خودکار در workspace/phase2/_cache/)
.venv-speech/bin/mehtar speech \
  --manifest workspace/manifest.json \
  --out-dir workspace/phase2 \
  --config config/phase2_speech.yaml \
  --step all
# مراحل مجزای قابل بازیابی: vad | small | medium_full | medium_vad_align | export
```

## اجرای آزمون‌ها
```bash
.venv-speech/bin/pytest -v   # تمام تست‌های فاز ۰، ۱ و ۲
.venv/bin/pytest -v tests/unit/test_timebase.py tests/unit/test_hashing.py tests/unit/test_av_sync.py tests/unit/test_schema_validate.py tests/negative/test_missing_file.py tests/negative/test_corrupt_media.py tests/negative/test_vfr_mapping_error.py tests/negative/test_phase2_to_8_not_assessed.py tests/integration/test_phase1_real_rushes.py
```

## خروجی‌های فاز ۲ (`workspace/phase2/`)
- `words.json` — کلمه‌به‌کلمه با `start_pts`/`end_pts`، شماره فریم (`25/1 fps`)، متن خام و نمایشی، اعتماد و وضعیت هم‌ترازی (`ALIGNED`/`ESTIMATED`/`NOT_ASSESSED`)
- `speech_segments.json`, `speech_events.json`, `speaker_candidates.json` (همگی `UNKNOWN`)
- `transcript.raw.fa.txt`, `transcript.display.fa.txt`, `transcript.srt`, `transcript.display.srt`
- `alignment_benchmark.json`, `asr_model_hypotheses.json` (`small_full`, `medium_full`, `medium_vad_padded`)
- `ground_truth_review.csv` (UTF-8 BOM؛ ستون‌های انسانی عمداً خالی برای بازبینی مستقل)
- `evidence/` (فایل‌های WAV بریده شده + فریم PNG متناظر + `evidence_index.json`)
- `phase2_report.fa.md`

## محدودیت‌ها و منابع معوق
- شاخص‌های `WER`، `CER` و خطای واقعی مرز کلمه نسبت به مرجع انسانی تا تکمیل `ground_truth_review.csv` برابر `NOT_ASSESSED` هستند.
- گزارش بازتحلیل Gemini (`1yC-KTbPRoN2mkYOb8FiDdrCfZFhtaIxa`) همچنان خوانده نشده و `DEFERRED_TO_PHASE_8` است.
