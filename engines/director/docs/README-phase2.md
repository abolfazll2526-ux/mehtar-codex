# اجرای بازبینی فاز ۲
گزارش PHASE2_REPORT_FA.md و پوشهٔ phase2 خروجی این نسخه‌اند. workspace/phase1 و logs مربوط به پایه هستند. شواهد آزمون این مرحله در logs2 قرار دارند. در اولین آزمون، شمارش تعداد بخش‌های split یک واحد بیش از تعداد نشانه‌های زمان بود. آزمون اصلاح و تمام موارد دوباره اجرا شدند.

در لینوکس و Python 3.12 با ffmpeg و ffprobe نسخه 7.1.6، روی کپی تازه از ریشهٔ پروژه اجرا کنید.

```bash
sha256sum -c SHA256SUMS.txt
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-phase2.lock
pip install --no-build-isolation --no-deps -e .
export MEHTAR_INPUT=/absolute/path/to/02-Standard
export SHIN_ROOT=/absolute/path/to/shin
pytest -vv
```

دو مسیر مربوط به استاندارد اصلی و سه فایل اصلی شین هستند. بدون آن‌ها آزمون‌های منبع خارجی SKIPPED می‌شوند. برای بازاجرای مدل‌ها وزن‌های خارج از ZIP را از مسیرهای model_registry.json دریافت کنید. زیر پوشهٔ WEIGHTS نام فایل‌ها دقیقاً مطابق کلیدهای hashes باشد. wh شامل چهار فایل تبدیل Whisper است. Vosk از حالت ZIP خارج شود. Silero مستقل همراه بستهٔ faster-whisper است. پیش از اجرا هش‌ها را با رجیستری بسنجید. این دستورات فقط روی کپی کاری اجرا شوند چون خروجی‌های فاز ۲ را جایگزین می‌کنند.

```bash
export WEIGHTS=/absolute/path/to/weights
python -m mehtar.speech prepare
for model in tiny whisper vosk silero; do python -m mehtar.speech "$model" || exit 1; done
python -m mehtar.review
python docs/training.py
```

متن‌های هر مدل با مرزها در phase2/raw، نسخهٔ یکسان‌سازی‌شده در words.json و فایل‌های SRT به‌صورت جدا برای هر راش هستند. نامزدهای اصلاح را فقط پس از شنیدن صدا تأیید کنید. در صورت خطای مدل، پردازش متوقف شود و خروجی قبلی به جای نتیجهٔ تازه استفاده نشود.
