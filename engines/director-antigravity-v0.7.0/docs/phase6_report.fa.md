# گزارش فاز ۶ — موتور یکپارچه‌سازی شواهد چندوجهی مهتر (v0.6.0)

**تاریخ اجرا:** 2026-12-26  
**نسخهٔ موتور:** `0.6.0` (نسخه‌های `v0.1.0` تا `v0.5.0`، تمام خروجی‌های قبلی و راش‌های اصلی دست‌نخورده حفظ شده‌اند)  
**حالت اجرا:** `CPU_ONLY` (بدون تدوین، بدون کات، بدون حذف برداشت، بدون انتخاب نهایی، بدون ساخت OTIO، بدون رندر، بدون گزارش Gemini، `applied=false`)

---

## ۱. محیط، کارایی و حفظ تمامیت

- **وابستگی‌ها:** تمام کد فاز ۶ با کتابخانهٔ استاندارد پایتون + `PyYAML 6.0.5` + `jsonschema 4.26.0` در محیط `.venv` (قفل‌شده در `requirements-phase6-fusion.lock`) بدون هیچ دانلود جدید یا مدل سنگین اجرا شد.
- **زمان اجرا روی چهار راش واقعی:** `wall = 0.048 s` | **پیک RAM (`ru_maxrss`):** `26.59 MB`
- **تایم‌لاین یکپارچه:** `620` رویداد متصل به `source_id + start_frame/end_frame_exclusive + start_pts/end_pts + time_base + fps_rational`.
- **ادغام واژه‌ها:** هر `144` واژهٔ `workspace/phase2/words.json` (شامل `source_id` و `word_id`) به‌صورت ۱‌به‌۱ با زمان‌بندی محلی `workspace/phase2_1/words_local_aligned.json` ادغام شدند (`word_merge_warnings = 0`).
  *(شفافیت فنی: در فاز ۵ به‌دلیل نبود فیلد `source_id` در `words_local_aligned.json`، کلمات سطح واژه در امتیاز فاز ۵ متصل نشده بودند؛ این شکاف در فاز ۶ برطرف شد بدون تغییر فایل‌های فاز ۵.)*
- **تمامیت فایل‌های پایه (`inputs/BASELINE_SHA256.txt`):** هر ۶ فایل `OK`.
- **ثبات SHA-256 آرشیوهای قبلی:**
  - `v0.1.0`: `b0feff161a97d13ee7bf774cae7f9b25b38e9350f6f10fa05c4fc1dffc6afd56`
  - `v0.2.0`: `d0d3eb63cd43167407456582f98a9f2ba3bdbb78652aa65990756c71010a49a7`
  - `v0.2.1`: `22ad0e4078a580800f4ce222a8f80596b875a5202a557d9a2ee16dbb44169b87`
  - `v0.3.0`: `9c59f6945457d5e2d61c6e4e2a3aaf81fb9e8d1dde4ef347d6b17990212461a2`
  - `v0.4.0`: `961a38c877f54a2381e2c572a8cd87bb0e0ff79f4b4e3bb8e9118448135a030b`
  - `v0.5.0`: `f858897b8297c8aa8deffa8db55a447bb6b6b42b7bd1f71ae64aac403202b688`

---

## ۲. بیت‌های معنایی و بردارهای شواهد (بدون ترکیب کورکورانه نمرات)

برای هر ۴ بیت، بردارهای `audio`، `visual`، `content` و `continuity` به‌صورت **کاملاً جداگانه** همراه `confidence`، `coverage_ratio` و `limitations` ثبت شده‌اند (`overall_status: NOT_ASSESSED_SEPARATE_VECTORS_ONLY`، `final_take_selected: null`، `applied: false`).

| بیت معنایی | نقش کاندیدا (تأییدنشده) | مکمل یکتا | واژهٔ ادغام‌شده | اعتماد صوت | اعتماد تصویر | اعتماد محتوا | تداوم / لب‌خوانی | تعارض‌ها |
|---|---|---|---|---:|---:|---:|---|---:|
| `SEM_GRP_BEAT_HOOK_01_01` (`C1517`) | `HOOK` / `PROBLEM_STATEMENT` | بله (حفظ‌شده) | 28 (`0.8261`) | 0.535 | 0.660 | 0.455 | `NOT_ASSESSED` | 5 |
| `SEM_GRP_BEAT_02` (`C1531`) | `FOUNDER_INTRO_BRIDGE` / `EXAMPLE` / `EXPLANATION` | بله (حفظ‌شده) | 28 (`0.7425`) | 0.630 | 0.660 | 0.338 | `NOT_ASSESSED` | 4 |
| `SEM_GRP_BEAT_03` (`C1532_SEG001`) | `CTA` / `EXPLANATION` / `EMPHASIS_POINT` | بله (حفظ‌شده) | 23 (`0.7657`) | 0.700 | 0.750 | 0.338 | `NOT_ASSESSED` | 3 |
| `SEM_GRP_BEAT_CLOSING_01_04` (`C1532`+`C1534`) | `CLOSING_PAYOFF` / `EMPHASIS_POINT` | خیر (۵ برداشت موازی) | 18/15/15/3/4 | 0.630 | 0.750 | 0.269 | **`UNKNOWN`** | 13 |

*(مجموع کلمات ۵ برداشت گروه پایان + ۳ بیت یکتا = `136` واژه + `8` واژهٔ داخل ۴ آیتم غیردیالوگ جداشده = دقیقاً `144` واژه.)*

---

## ۳. دفتر تعارض‌های باز (`20` مورد — `8` مسدودکنندهٔ انتخاب خودکار)

مهم‌ترین تعارض‌های حفظ‌شده در `conflict_register.json`:

1. **`CONF_004 [CRITICAL, block=true]`:** اختلاف امتیاز کالیبره‌نشده بین `TAKE_C1532_04` (`75.88`) و `TAKE_C1532_07` (`74.06`) تنها **`1.82` امتیاز** است؛ انتخاب خودکار مجاز نیست.
2. **`CONF_005 [HIGH, block=true]`:** اختلاف واژگانی پایان بین `«برای تیمه» / «سهنه تیمه»` در برابر `«صحنت کمه»`.
3. **`CONF_006 [MEDIUM]`:** وجود تکرار/اصلاح واژه (`TAKE_C1532_05`) و شروع مجدد ناقص (`TAKE_C1532_06`).
4. **`CONF_007 [HIGH, block=true]`:** معاوضهٔ صوت برتر (`TAKE_C1532_04`) در برابر تصویر برتر پروکسی (`TAKE_C1534_08`).
5. **`CONF_008 [HIGH, block=true]`:** امکان لب‌خوانی/هم‌زمانی لب (`lip_sync_feasibility`) برای ترکیب دو برداشت **`UNKNOWN / NOT_ASSESSED`**.
6. **`CONF_001 / CONF_003 / CONF_009 [WARNING]`:** برخورد فریم‌های `F0` به سقف `500 Hz` فاز ۴ (`C1517`: `2`، `C1531`: `10`، `C1534`: `14` فریم).
7. **`CONF_002 [WARNING]`:** کف نویز محیطی بالاتر `C1517` (`-35.21 dBFS`).
8. **`CONF_010–013 [HIGH, block=true]`:** خوشه‌های اختلاف سه‌مدلهٔ ASR (`C1517: 6`، `C1531: 7`، `C1532: 14`، `C1534: 3` — مجموعاً `30`).
9. **`CONF_014–017 [INFO]`:** جهت نگاه `UNKNOWN` به‌علت بازتاب عینک قرمز در فاز ۳ (`100%` / `84.4%` / `89.3%` / `96.9%` — هرگز جریمه نشده).
10. **`CONF_018 [INFO]`:** محدودیت برآورد نور/هایلایت پروکسی ۸بیت (`PROXY_8BIT_EXPOSURE_LIMIT`).
11. **`CONF_019 [MEDIUM]`:** جسم تیره (لپ‌تاپ/پایه) در گوشهٔ پایین راست پیش‌زمینهٔ `C1532` (مغفول در متریک عددی پروکسی).
12. **`CONF_020 [INFO]`:** مشاهدهٔ چشمی لبخند گرم‌تر در `TAKE_C1532_07 (f0658)` نسبت به `TAKE_C1532_04 (f0370)` (صرفاً تک‌فریم؛ نیازمند بازبینی کل شات).

---

## ۴. تست‌های نقض و شمارش دقیق بدون تکرار (`82` تست یکتای موفق)

تمامی لاگ‌های خام در `workspace/phase6/raw_pytest_logs/` و شمارش یکتایی در `raw_pytest_logs/deduplicated_test_summary.json` ثبت شده‌اند:

| محیط مجازی | لاگ خام | تست‌های یکتای PASS |
|---|---|---:|
| `.venv` | `venv_core_phase0_1_6.log` (فازهای ۰، ۱ و ۶ + ۵ گیت `NOT_ASSESSED`) | `35` |
| `.venv-speech` | `venv_speech_phase2_2_1.log` (فازهای ۲ و ۲.۱) | `21` |
| `.venv-vision` | `venv_vision_phase3.log` (فاز ۳) | `6` |
| `.venv-prosody` | `venv_prosody_phase4.log` (فاز ۴) | `10` |
| `.venv-takes` | `venv_takes_phase5.log` (فاز ۵) | `10` |
| **جمع کل (بدون تکرار)** | **`duplicate_nodeids_across_logs = 0`** | **`82`** |

- خروجی `mehtar evaluate-fusion` روی `ground_truth_review.csv` واقعی: **`NOT_ASSESSED`** (`4` سطر، `0` برچسب‌گذاری‌شده).
- آزمون‌های نقض فاز ۶ پوشش داده‌اند: جابه‌جایی تایم‌کد (`pts_sec_drift_ms`), حفظ `PTS` منفی با علامت، تفاوت نرخ فریم (`24/1` در برابر `25/1`), هم‌پوشانی ناقص و `end_sec=None`, تضاد عدد و نقش معنایی نامطمئن، قلهٔ صوت بدون شاهد واژگانی، حفظ مکث معنادار، حفظ بیت‌های مکمل، شاهد گم‌شده (`None` نه `0`), اختلاف رتبهٔ `1.82`، مسدودسازی پرچم‌های سیاست‌گذاری (شامل منع `OTIO` و `render`) و ارزیاب خالی `NOT_ASSESSED`.

---

## ۵. شاخص‌های `NOT_ASSESSED`

- `semantic_beat_accuracy`: `NOT_ASSESSED`
- `conflict_resolution_status`: `NOT_ASSESSED`
- `editorial_moment_precision`: `NOT_ASSESSED`
- `lip_sync_feasibility`: `NOT_ASSESSED` (`UNKNOWN` روی پیشنهاد ترکیبی)
- `final_take_selection_accuracy`: `NOT_ASSESSED`
- `speaker_identity`: `NOT_ASSESSED` (`UNKNOWN` در تمام رکوردها)
- `otio_timeline_and_render`: `NOT_ASSESSED_DEFERRED_TO_PHASE_7`

---

## ۶. تحویلی‌های فاز ۶

- `workspace/phase6/evidence_timeline.json`
- `workspace/phase6/semantic_beats.json`
- `workspace/phase6/multimodal_fusion.json`
- `workspace/phase6/conflict_register.json`
- `workspace/phase6/evidence_index.json` (`36` ارجاع معتبر به شواهد فازهای ۳ تا ۵)
- `workspace/phase6/review_fusion_workbench.html` (کاملاً آفلاین RTL)
- `workspace/phase6/ground_truth_review.csv` (`4` سطر خالی)
- `workspace/phase6/fusion_evaluation.json` (`NOT_ASSESSED`)
- `workspace/phase6/benchmark.json`
- `workspace/phase6/manifest_v0.6.0.json`
- `workspace/phase6/raw_pytest_logs/*`
- `workspace/phase6/phase6_report.fa.md` و `docs/phase6_report.fa.md`
- `requirements-phase6-fusion.lock`
- آرشیو مستقل: `/home/antigravity/mehtar-rush-engine-phase0-6-v0.6.0.zip`

**دروازهٔ توقف:** بدون تدوین، کات، حذف برداشت، انتخاب نهایی، ساخت `OTIO` یا رندر. فاز ۷ تنها پس از ممیزی و تأیید فاز ۶ آغاز خواهد شد.
