# مهتر | داوری گفتار فارسی ۲٫۱
فایل MEHTAR-Workbench.html را دانلود و در مرورگر باز کنید. صداها داخل فایل‌اند. برای شنیدن عبارت، یک ردیف را انتخاب کنید. بازهٔ قبلی و بازهٔ جدید را جداگانه بشنوید. حرکت روی موج با لمس نزدیک‌ترین مرز یا ورود زمان به ثانیه انجام می‌شود. برای مقایسهٔ منصفانه، مرز تأییدشده را با توجه به خود صوت تعیین کنید. پس از هر ویرایش ثبت داوری را بزنید. برای نگهداری دائمی، خروجی JSON بگیرید. زمان‌های range در فایل ذخیره‌شده بر حسب نمونهٔ ۱۶ کیلوهرتز و پایان انحصاری است. اگر مرورگر داخلی گوشی اجرای فایل را محدود کرد، آن را با مرورگر مستقل باز کنید.

## بازتولید
پایتون ۳٫۱۲، FFmpeg و ffprobe نسخهٔ ۷٫۱٫۶ و Git روی لینوکس. برای آزمون کامل، MEHTAR_INPUT مسیر مطلق پوشهٔ استاندارد 02-Standard و SHIN_ROOT مسیر مطلق راش‌هاست. همهٔ شواهد قبلی در phase2 و workspace هستند. روی کپی تازه کار کنید.

```bash
sha256sum -c SHA256SUMS.txt
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-phase21.lock
pip install --no-build-isolation --no-deps -e .
export MEHTAR_INPUT=/absolute/path/to/02-Standard
export SHIN_ROOT=/absolute/path/to/shin
pytest -vv
python -m mehtar.align
python docs/build21.py
```

بازسازی تراز از logits ذخیره‌شده آفلاین است. برای تکرار استنتاج، وزن ۳۵۵٬۰۴۲٬۹۳۶ بایتی زیر را جدا دریافت و پیش از mehtar.align فرمان python -m mehtar.acoustic /absolute/path/to/model_int8.onnx را اجرا کنید. برنامه هش وزن را پیش از بارگذاری کنترل می‌کند.

https://huggingface.co/XDcobra/wav2vec2-large-xlsr-53-persian-ONNX/resolve/f3704ea1da09bc43528c1e332475b2c70ac9dd28/onnx/model_int8.onnx

آزمون مرورگر جداگانه با Playwright 1.62.0 و Chromium 158.0.8127.0 اجرا شد. متغیر CHROME مسیر فایل اجرایی مرورگر است. دستور آزمون python docs/browser21.py است.
