# گزارش فاز ۵ — موتور مقایسهٔ برداشت‌های فارسی مهتر (v0.5.0)

**تاریخ اجرا:** 2026-12-26  
**نسخهٔ موتور:** `0.5.0` (نسخه‌های `v0.1.0`، `v0.2.0`، `v0.2.1`، `v0.3.0` و `v0.4.0` دست‌نخورده حفظ شده‌اند)  
**وضعیت کالیبراسیون:** `UNCALIBRATED_INITIAL_HEURISTIC`  
**حالت اجرا:** `CPU_ONLY` (محلی، خصوصی، بدون API پولی، بدون آپلود خارجی، بدون گزارش Gemini، بدون انتخاب نهایی برداشت، بدون تایم‌لاین/کات/افکت/رندر، `applied=false`)

---

## ۱. محیط ایزوله، کارایی و حفظ یکپارچگی

محیط مجازی مستقل `.venv-takes` ساخته و در `requirements-phase5-takes.lock` قفل شد:

- **بسته‌های کلیدی:** `rapidfuzz 3.14.7`، `PyYAML 6.0.5`، `jsonschema 4.26.0`، `pytest 9.2.0`
- **زمان اجرا روی چهار راش واقعی:** `wall = 4.124 s` | **پیک RAM (`ru_maxrss`):** `56.33 MB`
- **خطای timebase:** `0`
- **برندهٔ قطعی (`definitive_winners_count`):** `0` | **`applied`:** `false`
- **راستی‌آزمایی `inputs/BASELINE_SHA256.txt`:** هر ۶ فایل `OK` (بدون تغییر).
- **راستی‌آزمایی SHA-256 آرشیوهای قبلی:**
  - `v0.1.0`: `b0feff161a97d13ee7bf774cae7f9b25b38e9350f6f10fa05c4fc1dffc6afd56`
  - `v0.2.0`: `d0d3eb63cd43167407456582f98a9f2ba3bdbb78652aa65990756c71010a49a7`
  - `v0.2.1`: `22ad0e4078a580800f4ce222a8f80596b875a5202a557d9a2ee16dbb44169b87`
  - `v0.3.0`: `9c59f6945457d5e2d61c6e4e2a3aaf81fb9e8d1dde4ef347d6b17990212461a2`
  - `v0.4.0`: `961a38c877f54a2381e2c572a8cd87bb0e0ff79f4b4e3bb8e9118448135a030b`

---

## ۲. شناسایی برداشت‌های قابل مقایسه و ایزوله‌سازی غیردیالوگ

ورودی مرجع سناریو صرفاً بند ۳ فایل `MEHTAR-CREATIVE-DIRECTION-BRIEF-FA.txt` به‌صورت **داده** بوده است (`config/phase5_reference_beats.yaml`, `is_full_verbatim_script: false`). بیت‌های فاقد متن در بریف (`C1531` و `C1532_SEG001`) با وضعیت **`NOT_ASSESSED`** ثبت شده‌اند و **هرگز صفر نمره نگرفته‌اند**.

### الف) آیتم‌های غیردیالوگ جداشده (`4` مورد)
- `C1532_SEG004` (`C1532`, `18.53–19.06s`, `f463–477`): `NON_TAKE_CREW_CUE` — `'از یه بار دیگه بگی'` (`countdown_audit:CD_C1532_01`)
- `C1532_SEG005` (`C1532`, `19.65–19.94s`, `f491–499`): `NON_TAKE_CREW_CUE` — `'3 2 1'` (`countdown_audit:CD_C1532_01`)
- `C1534_SEG001` (`C1534`, `0.13–0.34s`, `f3–9`): `NON_TAKE_CREW_CUE` — `'یک'` (`countdown_audit:CD_C1534_02`)
- `C1534_SEG003` (`C1534`, `7.25–7.50s`, `f181–188`): `SUSPICIOUS_TAIL_FRAGMENT` — `'شاید'` (`suspicious_token:SUSP_C1534_001`)

### ب) گروه‌های برداشتی و مقایسهٔ چندمعیاره (`UNCALIBRATED`)

وزن‌های اولیه (کالیبره‌نشده؛ با اولویت بیان بر تصویر در صورت قابل‌اصلاح بودن نور/قاب و نبود خطای بحرانی):  
`delivery_expression: 0.42` | `content_integrity: 0.30` | `visual_quality: 0.28`

| گروه | نوع گروه | شناسه برداشت (منبع / سگمنت) | بازه / فریم (25fps) | دسته | پوشش داده | کل* | بیان/صوت | محتوا | تصویر | وضعیت |
|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| `GRP_BEAT_HOOK_01_01` | مکمل یکتا | `TAKE_C1517_01` (`C1517`) | `0.34–10.49s` (`f8–263`) | `COMPLEMENTARY_DIALOGUE` | 100% | 50.76 | 34.87 | 66.94 | 57.25 | `NEEDS_HUMAN_REVIEW` |
| `GRP_BEAT_02` | مکمل یکتا | `TAKE_C1531_02` (`C1531`) | `0.56–10.88s` (`f14–272`) | `COMPLEMENTARY_DIALOGUE` | 94% | 53.19 | 43.25 | 56.76 | 64.26 | `NEEDS_HUMAN_REVIEW` |
| `GRP_BEAT_03` | مکمل یکتا | `TAKE_C1532_03` (`C1532_SEG001`) | `0.72–7.76s` (`f18–194`) | `COMPLEMENTARY_DIALOGUE` | 94% | 60.28 | 58.36 | 57.39 | 66.26 | `NEEDS_HUMAN_REVIEW` |
| `GRP_BEAT_CLOSING_01_04` | چندبرداشتی | `TAKE_C1532_04` (`C1532_SEG002`) | `12.03–17.59s` (`f300–440`) | `COMPLETE_TAKE` | 100% | **75.88** | 76.42 | 73.21 | 77.94 | `NEEDS_HUMAN_REVIEW` |
| `GRP_BEAT_CLOSING_01_04` | چندبرداشتی | `TAKE_C1532_07` (`C1532_SEG007+008`) | `23.57–29.07s` (`f589–727`) | `RETAKE_REPEAT` | 100% | **74.06** | 76.41 | 73.68 | 70.93 | `ALTERNATIVE` |
| `GRP_BEAT_CLOSING_01_04` | چندبرداشتی | `TAKE_C1534_08` (`C1534_SEG002`) | `1.15–6.69s` (`f28–168`) | `ALTERNATE_COVERAGE` | 100% | **71.29** | 55.87 | 81.57 | **83.41** | `ALTERNATIVE` |
| `GRP_BEAT_CLOSING_01_04` | چندبرداشتی | `TAKE_C1532_05` (`C1532_SEG003`) | `17.65–18.41s` (`f441–461`) | `WORD_CORRECTION` | 94% | 68.68 | 76.28 | 58.45 | 68.23 | `NEEDS_HUMAN_REVIEW` |
| `GRP_BEAT_CLOSING_01_04` | چندبرداشتی | `TAKE_C1532_06` (`C1532_SEG006`) | `20.57–21.91s` (`f514–548`) | `RESTART` | 94% | 66.30 | 75.54 | 51.89 | 67.87 | `NEEDS_HUMAN_REVIEW` |

*\*اعداد کالیبره‌نشده هستند و برندهٔ قطعی محسوب نمی‌شوند.*

### نکات مهم گروه مقایسهٔ پایان (`GRP_BEAT_CLOSING_01_04`)
- **عدم حذف بیت‌های مکمل:** سه بیت یکتا (`C1517`، `C1531`، `C1532_SEG001`) همگی با `is_complementary_unique=true` حفظ شده‌اند.
- **نزدیکی امتیاز و جلوگیری از انتخاب خودکار:** فاصلهٔ `TAKE_C1532_04` (`75.88`) و `TAKE_C1532_07` (`74.06`) فقط `1.82` امتیاز بود و علاوه بر آن در `TAKE_C1532_04` اختلاف واژگانی پایان جمله (`"برای تیمه"` در برابر `"صحنت کمه"`) دیده می‌شود؛ بنابراین موتور به‌جای `PREFERRED_CANDIDATE` وضعیت **`NEEDS_HUMAN_REVIEW`** صادر کرد.
- **پیشنهاد ترکیبی مشروط (`applied=false`):** موتور بین بهترین امتیاز بیان/صوت (`TAKE_C1532_04` از `C1532`، `deliv=76.42`) و بهترین امتیاز تصویر (`TAKE_C1534_08` از `C1534`، `vis=83.41`, `sharp_face=1676.93`) پیشنهاد ترکیبی مشروط ثبت کرده است با چهار قید اجباری: `content_equivalence_verified_by_human`، `exact_duration_and_timing_alignment`، `visual_and_lighting_continuity_check` و `lip_sync_feasibility_check` (`NOT_ASSESSED`).
- **مشاهدهٔ چشمی فریم‌های واقعی شاهد (مهم):** بازرسی مستقیم `TAKE_C1532_04_f0370.png` و `TAKE_C1532_07_f0658.png` در برابر `TAKE_C1534_08_f0098.png` نشان داد در `C1532` یک **جسم تیره (لپ‌تاپ/پایه)** در گوشهٔ پایین راست پیش‌زمینه قرار دارد که در متریک عددی پروکسی صورت/متن فاز ۳ ثبت نشده بود؛ از طرف دیگر `TAKE_C1532_07` بیان چهره/لبخند گرم‌تری در فریم میانی دارد. این تفاوت لزوم بازبینی انسانی در میز HTML را تأیید می‌کند.

---

## ۳. انتقال مستقیم عدم‌قطعیت‌های فازهای ۳ و ۴

- **کف نویز بالاتر `C1517` (فاز ۴):** پرچم `elevated_ambient_noise_floor=true` (`-35.21 dBFS`) مستقیماً در عدم‌قطعیت `TAKE_C1517_01` ثبت شده است.
- **سقف `F0 = 500 Hz` (فاز ۴):** برخورد فریم‌ها به سقف ۵۰۰ هرتز صراحتاً در عدم‌قطعیت برداشت‌های مربوطه لحاظ شده است (`TAKE_C1517_01`: `2` فریم، `TAKE_C1531_02`: `10` فریم، `TAKE_C1534_08`: `14` فریم). توجه شود افت نمرهٔ `delivery` در `TAKE_C1534_08` (`55.87`) عمدتاً ناشی از همین قرنطینه‌های آکوستیکی است و نه لزوماً ضعف واقعی اجرای انسانی!
- **عینک قرمز و `eye_gaze=UNKNOWN` (فاز ۳):** در `88.8%` تا `100%` فریم‌ها به‌علت بازتاب شیشه `UNKNOWN` ثبت شده و **هرگز به‌عنوان خطای نگاه پایین جریمه نشده است**.
- **پلک عادی (`blink_normal`):** در امتیازدهی جریمه نشده است.
- **تخمین نور/کلیپینگ:** صرفاً برآورد پروکسی ۸بیت (`PROXY_8BIT_ESTIMATE_NOT_4K_SUPERWHITE_RECOVERY`)؛ قضاوت نهایی نور با فایل‌های 4K خواهد بود.

---

## ۴. تست‌های نقض و رگرسیون کامل (با لاگ‌های خام)

تمام لاگ‌های خام در `workspace/phase5/raw_pytest_logs/` ذخیره شده‌اند:

| محیط مجازی | محدودهٔ آزمون | نتیجه | زمان | فایل لاگ خام |
|---|---|---|---:|---|
| `.venv-takes` | فاز ۵ (۷ تست نقض/مصنوعی + ۳ یکپارچه + ۵ گیت `NOT_ASSESSED`) | **`15 passed`** | `2.07s` | `raw_pytest_logs/venv_takes_phase5.log` |
| `.venv-prosody` | فاز ۴ (۷ مصنوعی + ۳ یکپارچه) | **`10 passed`** | `5.76s` | `raw_pytest_logs/venv_prosody_phase4.log` |
| `.venv-vision` | فاز ۳ (۴ مصنوعی + ۲ یکپارچه) | **`6 passed`** | `0.48s` | `raw_pytest_logs/venv_vision_phase3.log` |
| `.venv-speech` | فازهای ۰ تا ۲.۱ | **`49 passed`** | `3.66s` | `raw_pytest_logs/venv_speech_phase0_2_1.log` |
| `.venv` | فازهای ۰ و ۱ (خالص بدون numpy/torch/cv2/librosa/rapidfuzz) | **`28 passed`** | `3.14s` | `raw_pytest_logs/venv_core_phase0_1.log` |

- **مجموع آزمون‌های یکتای موفق کل پروژه:** **`75 passed`**
- **خروجی `mehtar evaluate-takes` روی `ground_truth_review.csv` واقعی:** `NOT_ASSESSED` (`8` سطر، `0` برچسب‌گذاری‌شده) — فایل `raw_pytest_logs/evaluate_takes_blank.json`.
- **تأکید:** قبولی در تست‌های مصنوعی فقط صحت منطق کد را اثبات می‌کند و **هرگز** معادل اعتبارسنجی انسانی واقعی نیست.

---

## ۵. شاخص‌های `NOT_ASSESSED` و محدودیت‌ها

- `grouping_accuracy`: `NOT_ASSESSED`
- `preferred_candidate_agreement`: `NOT_ASSESSED`
- `semantic_delivery_validation`: `NOT_ASSESSED`
- `emotion_intent_accuracy`: `NOT_ASSESSED`
- `lip_sync_feasibility`: `NOT_ASSESSED`
- `speaker_identity`: `NOT_ASSESSED` (`UNKNOWN` در تمام رکوردها)
- `scenario_beat_match` برای `C1531` و `C1532_SEG001`: `NOT_ASSESSED` (فقدان متن کامل سناریو در بریف)

---

## ۶. تحویلی‌های فاز ۵

- `workspace/phase5/take_groups.json`
- `workspace/phase5/take_comparison.json`
- `workspace/phase5/candidate_rankings.json`
- `workspace/phase5/review_take_workbench.html` (آفلاین RTL، بدون هیچ URL بیرونی)
- `workspace/phase5/ground_truth_review.csv` (`8` سطر با ستون‌های داوری کاملاً خالی)
- `workspace/phase5/takes_evaluation.json` (`NOT_ASSESSED`)
- `workspace/phase5/benchmark.json`
- `workspace/phase5/evidence/audio/*.wav` (`8` برش صوتی) و `workspace/phase5/evidence/frames/*.png` (`8` فریم شاهد)
- `workspace/phase5/raw_pytest_logs/*`
- `workspace/phase5/phase5_report.fa.md` و `docs/phase5_report.fa.md`
- `requirements-phase5-takes.lock`
- آرشیو مستقل: `/home/antigravity/mehtar-rush-engine-phase0-5-v0.5.0.zip`

**دروازهٔ توقف:** بدون انتخاب نهایی برداشت، ساخت تایم‌لاین، کات، افکت یا رندر. تا بررسی گزارش فاز ۵ وارد فاز ۶ نخواهم شد.
