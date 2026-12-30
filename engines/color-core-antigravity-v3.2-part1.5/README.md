# هستهٔ هوشمند علم رنگ مهتر — MEHTAR Creative Color Intelligence Core v0.1.0

پروژهٔ مستقل، ماژولار و قطعی (CPU-only) برای **ممیزی ورودی، مدیریت رنگ Scene-Referred مبتنی بر ACES/OCIO، تشخیص هایلایت، فشرده‌سازی گاموت مرجع ACES 1.3، مسیر دقیق FFmpeg/libzimg، تحلیل ادراکی رنگ در OKLab/OKLCh و CIEDE2000، حفاظت دقیق پیکسلی (`ProtectionBundle`) و پایداری زمانی پالت**.

> **دامنهٔ نسخهٔ v0.1.0:** فقط **فاز صفر** و **فصل‌های ۱ و ۲** با تست‌های مصنوعی علمی و آزمون واقعی کدک پیاده‌سازی و ممیزی شده‌اند. سگمنتیشن، Relighting، Film Look، گرید خودکار و ادغام FilmCraft/EffectCraft عمداً به فازهای بعد موکول شده‌اند و هیچ قابلیت بومی تأییدنشده‌ای ادعا نمی‌شود.

## ساختار ماژولار (۸ ماژول اصلی + هسته)
```text
mehtar_color_core/
├── mehtar_color/
│   ├── core/                        # ColorBuffer تغییرناپذیر، TransformFlags، FrameTiming، استثناهای Fail-Closed
│   ├── ingest/profile_audit.py      # ممیزی ffprobe فقط-خواندنی، قرارداد Full/Limited، تشخیص تعارض ADVISORY، مسدودسازی UNKNOWN
│   ├── decode_encode/ffmpeg_io.py   # I/O ده‌بیتی و float32، ترتیب gbrpf32le (G,B,R)، فرمول خام BT.709، zscale و سنجش Super-Whites
│   ├── color_management/
│   │   ├── curves.py                # S-Log3 (با محافظ عدم نرمال‌سازی دوباره)، BT.709، BT.1886، sRGB و HLG
│   │   ├── ocio_manager.py          # OpenColorIO v2.6.0، IDT/ODT معتبر، اکسپوژر 2**EV، ۳ حالت WB، ترکیب لوگوی برند پس از ODT
│   │   └── rgc.py                   # ACES 1.3 RGC رسمی (معادلات ۱ تا ۶ و معکوس ۴b) جدا از حالت پارامتریک هنری
│   ├── highlight_diagnostics/       # تفکیک Super-Whites / Display Clip / Probable / Hard Clip، بازسازی تخمینی RAW و زیرفضای وارون‌پذیر
│   ├── perceptual_analysis/
│   │   ├── models.py                # DisplaySpec، BT.1886، OKLab/OKLCh، Linear->XYZ->CIELAB مستقیم و CIEDE2000
│   │   └── palette_and_saliency.py  # هیستوگرام دایره‌ای کل فریم، سهم آکروماتیک مستقل، Matsuda مشورتی، Saliency پروکسی
│   ├── protection_and_color_ops/    # C_max(L,h) Rec.709، هشدار فشار گاموت با ماسک مشترک، ProtectionBundle ۶دسته‌ای، عبور بیت‌به‌بیت
│   ├── temporal_palette/            # EMA مبتنی بر زمان واقعی (dt)، چرخش 0/360°، ریست کات، هیسترزیس و خطای بازمحاسبه‌شده
│   ├── validation_and_evidence/     # صحنه‌های مصنوعی، صدور JSON Schema، بنچمارک CPU/RAM، تولید شواهد و بسته‌بندی ZIP
│   └── cli.py                       # رابط خط فرمان mehtar-color
├── schemas/                         # ۵ JSON Schema استاندارد (Pydantic v2)
├── tests/                           # ۲۵ آزمون واحد، مرزی، property-based، FFmpeg E2E و دادهٔ ۳۴جفتی Sharma
├── reports/                         # خروجی واقعی pytest، ممیزی محیط، superwhite_probe، benchmark و scientific_metrics
├── artifacts_evidence/              # تصاویر قبل/بعد، نقشهٔ Saliency و فایل‌های کدک مصنوعی
├── requirements.lock.txt            # قفل کامل نسخه‌های محیط مجازی .venv
├── dependencies_licenses.json       # فهرست نسخه و مجوز ابزارهای سیستم و پکیج‌های Python
├── techniques.json                  # وضعیت صریح هر قابلیت (EXECUTED_PASS / EXECUTED_FAIL / UNTESTED / NOT_ASSESSED)
└── limitations.json                 # محدودیت‌های فنی و موارد موکول‌شده به فازهای بعد
```

## راه‌اندازی و اجرای خط فرمان
```bash
# فعال‌سازی محیط مجازی مستقل
source .venv/bin/activate

# اجرای تمام آزمون‌ها
pytest -v

# ممیزی محیط، FFmpeg و پیکربندی OCIO
mehtar-color audit-env

# ممیزی فقط-خواندنی یک فایل ویدئویی
mehtar-color audit-media path/to/clip.mov --output audit.json

# سنجش واقعی حفظ Super-Whites روی FFV1 و ProRes
mehtar-color probe-superwhites --output reports/superwhite_probe.json

# صدور JSON Schemaها، بنچمارک و شواهد مصنوعی
mehtar-color export-schemas schemas/
mehtar-color benchmark --output reports/benchmark.json
mehtar-color generate-evidence artifacts_evidence/
```

## اصول ایمنی و راستی‌آزمایی عددی
- **فایل ورودی تغییرناپذیر:** پیش و پس از `ffprobe`، SHA256 کنترل می‌شود.
- **مسدودسازی محافظه‌کارانه (`Fail-Closed`):** پروفایل `UNKNOWN`، تعارض تگ/نام‌فایل/هیستوگرام، Inverse ODT تهاجمی روی SDR، اجرای دوبارهٔ IDT/ODT/خطی‌سازی/RGC، `verified=True` بدون ماسک/شاهد معتبر و نبود تأییدیه در `ProtectionBundle` همگی صریح مسدود می‌شوند.
- **گزارش واقعی `zscale` و مسیر خام:** در این محیط (FFmpeg 6.1.1 + `libzimg.so.2`) هر دو مسیر `raw_python_yuv10` (خطای `0.0` کد) و `zscale_yuv10` (خطای `8.71e-8`) کدهای `[64, 502, 940, 960, 980, 1000, 1019]` را روی پچ‌های یکنواخت FFV1، ProRes 4444 و ProRes HQ حفظ کردند.
- **مرجع‌های عددی تأییدشده:**
  - `CIEDE2000` روی تمام ۳۴ جفت Sharma، حداکثر خطا `4.95e-5` نسبت به جدول ۴رقمی و `0.0` نسبت به `colour-science 0.4.7`.
  - `ACES 1.3 RGC` حداکثر اختلاف `2.80e-7` نسبت به Look رسمی OCIO، و `dc = [1.0, 1.0, 1.0]` در `d = l`.
  - `S-Log3` معکوس در کد ۹۵ دقیقاً `0.0` (نه `36.202` ناشی از نرمال‌سازی اشتباه limited range).
  - آزمون نقض گاموت `OKLCh(0.75, 0.19, 140°)` → `RGB = [0.12634, 0.58813, 0.07131]`، `C_max = 0.24144`، `C_rel = 0.78693` (سالم، بدون هشدار عیب).
  - پیکسل‌های محافظت‌شده و انتخاب‌نشده دقیقاً با همان بایت ورودی میزبان برمی‌گردند (۰ عدم تطابق بیتی).

## منابع مرجع
- [ACES 1.3 Reference Gamut Compression Specification](https://docs.acescentral.com/rgc/specification/)
- [ACES Output Transforms](https://docs.acescentral.com/system-components/output-transforms/)
- [OpenColorIO Documentation](https://opencolorio.readthedocs.io/)
- [FFmpeg `zscale` Filter](https://ffmpeg.org/ffmpeg-filters.html#zscale)
- [Oklab by Björn Ottosson](https://bottosson.github.io/posts/oklab/)
- [Gaurav Sharma CIEDE2000 Test Data](https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/)
- [W3C CSS Color 4](https://www.w3.org/TR/css-color-4/)
- استانداردهای ITU-R BT.709، BT.1886، BT.2100 و مشخصات فنی Sony S-Log3.

## محدودیت‌ها
جزئیات کامل در [limitations.json](file:///home/antigravity/mehtar_color_core/limitations.json) و وضعیت هر قابلیت در [techniques.json](file:///home/antigravity/mehtar_color_core/techniques.json) ثبت شده است. آزمون‌های عددی به‌تنهایی زیبایی هنری را ثابت نمی‌کنند؛ ارزیابی A/B راش واقعی و بررسی FilmCraft/EffectCraft تا زمان تأمین ورودی‌ها `NOT_ASSESSED` هستند.
