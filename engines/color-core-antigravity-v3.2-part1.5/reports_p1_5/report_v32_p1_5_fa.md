# گزارش نهایی ممیزی فنی بخش اول فصل ۳ — MEHTAR `v3.2-part1.5`

**وضعیت فنی بخش اول:** `EXECUTED_PASS` (`80/80` تست واقعی موفق در `5.79s`)
**دروازهٔ آمادگی تولید:** `NOT_ASSESSED` (جدا از نقص پیاده‌سازی؛ بدون راش واقعی، کالیبراسیون واقعی، داوری انسانی و استقرار OS/HSM).
**دروازهٔ توقف:** بخش دوم فصل ۳ و فصل ۴ آغاز نشده‌اند.

---

## ۱. یکپارچه‌سازی `ColorBuffer` (`v1.1.0` ↔ فصل ۳ `v0.1.0`)
آداپتور صریح و Fail-Closed در `ch3_colorbuffer_bridge.py` ساخته شد و دو کلاس ناسازگار (`mehtar_color.core.buffer.ColorBuffer` و `mehtar_ch3_v32_p1_3_core.ColorBuffer`) به‌عنوان یک کلاس واحد معرفی نمی‌شوند. نسخهٔ ماشین‌خوان جدول در `reports_p1_5/colorbuffer_mapping_matrix.json` قرار دارد.

| بُعد | `mehtar_color.core.buffer.ColorBuffer` (`v1.1.0`) | `mehtar_ch3_v32_p1_3_core.ColorBuffer` (`v0.1.0`) | قانون تبدیل صریح |
|---|---|---|---|
| پیکسل‌ها | `data: ndarray (H,W,3)` | `data: float32 read-only (H,W,3)` | فقط `float32` متناهی؛ تبدیل پنهان و دارای افت دقت مسدود است. |
| وضعیت رنگ | `color_space`, `primaries`, `transfer_function`, `scene_display_state` | `color_space (BufferColorSpace)`, `domain (BufferDomain)` | نگاشت بسته و صریح؛ `UNKNOWN`/`BLOCKED_UNKNOWN` مسدود می‌شود. |
| پرچم `ODT` | `flags` (`odt_applied`, `idt_applied`, `linearized`, `rgc_applied`, `inverse_odt_applied`) | `odt_applied: bool` | حفظ دقیق؛ در `Safe SDR` مقدار `False` و پس از `ODT` مقدار `True`. |
| شناسه منبع/فریم | `timing.source_path`, `timing.frame_index` | `source_id`, `frame_id` | رشته غیرخالی و صحیح غیرمنفی (غیر `bool`). |
| `PTS` و زمان کسری | `timing.pts`, `timing.time_base` (`str`), `timing.pts_time_sec` | `TimestampContract(pts, num, den)` | پارس دقیق `Fraction`؛ حفظ `PTS` منفی معتبر؛ رد مقدار مفقود یا ناسازگار. |
| هش `ingest` | `timing.source_sha256` (هش فایل/کانتینر) | `ingest_frame_sha256` (هش `<f4` فریم) | **کاملاً جدا**؛ هش کانتینر هرگز جایگزین هش پیکسل نمی‌شود. |
| شاهد `Hard-Clip` | `raw_encoding_ceiling` (بدون امضا) | `hard_clip_evidence: HardClipEvidence` | باید صریح داده شود؛ در نبود آن Fail-Closed به `UNKNOWN` (هرگز `VERIFIED_NONE` جعلی). |
| گواهی `Ingest` | موجود نیست | `ingest_attestation` | ورودی فاقد گواهی امضاشده اجباراً `DIAGNOSTIC_ONLY_NOT_FOR_PRODUCTION` می‌شود. |
| `DisplaySpec` | `metadata_extra['display_spec']` (فصل ۲) | `display_spec: DisplaySpecV01` | تبدیل دوطرفهٔ صریح؛ الزامی در `DISPLAY_*` و ممنوع در `CAMERA_LOG`/`SCENE_LINEAR`. |
| تاریخچه عملیات | `operation_history` (`OperationRecord`) | `transform_history` (`TransformStepRecord` + `OCIOExecutionReceipt`) | هیچ رسید OCIO برای گام‌های پیش از پل جعل نمی‌شود؛ در خروج تمام گام‌ها و رسیدها در `operation_history` ثبت می‌شوند. |

**آزمون‌های زنجیرهٔ واقعی (هر دو موفق):**
- مسیر کامل سینمایی: `v1.1.0 S-Log3 S-Gamut3.Cine` → پل → `apply_real_ocio_idt (ACEScg)` → `Key+Fill` → `apply_real_ocio_odt (Rec.709 DISPLAY_LINEAR)` → روتوش واقعی `OKLab` فصل ۲ → پل برگشت به `v1.1.0` با حفظ رسیدهای OCIO، `PTS=-42` و `source_sha256`.
- مسیر `Safe SDR`: `v1.1.0 Rec.709 BT.1886 DISPLAY_ENCODED (odt_applied=False)` → پل → `BT.1886 EOTF` → روتوش واقعی `OKLab` → `BT.1886 inverse EOTF` → پل برگشت به `v1.1.0` با حفظ `odt_applied=False`, `inverse_odt_applied=False` و `pipeline_path=SAFE_SDR`.

---

## ۲. ممیزی و اصلاح قطعی سقف ۸۰٪ (اندازه‌گیری مستقیم از `log2(Y_out / Y_in)`)
**یافتهٔ فنی مهم:** گزارش `v3.2-part1.4` اشتباه داشت؛ حذف ضریب `w_p` در `GaussianBlur(ev_p)` مرجع سقف را از **نور واقعی اعمال‌شده به پوست مجاور (`ev_cand = face_a * ev_raw`)** به **میدان نور خام پیش از ماسک (`ev_raw`)** تغییر داده بود. در نتیجه روی پوست نیمه‌شفاف (`face_a=0.55`, `key=0.50 EV`) پوست واقعی `0.275 EV` تغییر می‌کرد اما چشم `0.40 EV` می‌گرفت (**`145.45%`** — نقض واقعی سقف ۸۰٪!).

**اصلاح در `v3.2-part1.5`:** مرجع قراردادی صریحاً برابر میانگین وزن‌دار (با وزن `w_p = face_a`) از **EV واقعی اعمال‌شده به پوست مجاور** (`ev_applied_skin = np.where(pure_skin, ev_cand, 0.0)`) تعریف و اجرا شد: `num = GaussianBlur(w_p * ev_applied_skin)`, `den = GaussianBlur(w_p)`, `ev_ref = num / den`.

**شاهد شکست پیش از اصلاح assertion در `test_ch3_v32_p1_4_violations.py`:** `reports_p1_5/raw_pytest_before_p14_assertion_fix.log` (`66 passed, 1 failed`؛ مقدار واقعی خروجی `0.2200 EV` در برابر ادعای غلط قبلی `0.4000 EV`).

**مقایسهٔ واقعی `v1.4` در برابر `v1.5` روی `log2(Y_out / Y_in)` (منبع: `reports_p1_5/cap_audit_80pct_measured_luma.json`):**

| سناریو | `face_a` | `key / fill` | `v1.4` پوست | `v1.4` چشم | `v1.4` نسبت | `v1.5` پوست | `v1.5` چشم | `v1.5` نسبت |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| آلفای کامل روشن | `1.00` | `+0.50 / +0.60` | `0.500` | `0.400` | `80.0%` | `0.500` | `0.400` | **`80.0%`** |
| نیمه‌شفاف روشن | `0.55` | `+0.50 / 0.00` | `0.275` | `0.400` | **`145.45%` (نقض)** | `0.275` | `0.220` | **`80.0%`** |
| نیمه‌شفاف روشن + Fill | `0.55` | `+0.50 / +0.60` | `0.275` | `0.400` | **`145.45%` (نقض)** | `0.275` | `0.220` | **`80.0%`** |
| آلفای کامل تیره (clamp سراسری `0.60`) | `1.00` | `+0.50 / +0.60` | `0.600` | `0.480` | `80.0%` | `0.600` | `0.480` | **`80.0%`** |
| آلفای کامل تیره (بی‌clamp `0.35`) | `1.00` | `+0.20 / +0.15` | `0.350` | `0.280` | `80.0%` | `0.350` | `0.280` | **`80.0%`** |
| نیمه‌شفاف تیره + Fill مثبت | `0.55` | `0.00 / +0.60` | `0.330` | `0.480` | **`145.45%` (نقض)** | `0.330` | `0.264` | **`80.0%`** |
| آلفای کامل Key منفی | `1.00` | `-0.50 / 0.00` | `-0.500` | `-0.400` | `80.0%` | `-0.500` | `-0.400` | **`80.0%`** |
| نیمه‌شفاف Key منفی | `0.55` | `-0.50 / 0.00` | `-0.275` | `-0.400` | **`145.45%` (نقض)** | `-0.275` | `-0.220` | **`80.0%`** |
| Key منفی + Fill مثبت (گارد علامت) | `1.00` | `-0.30 / +0.50` | `-0.300` | `0.000` | `0.0%` | `-0.300` | `0.000` | **`0.0%`** |
| فقط Fill مثبت روی پوست روشن | `1.00` | `0.00 / +0.50` | `0.000` | `0.000` | `N/A` | `0.000` | `0.000` | **`N/A`** |

---

## ۳. سقف ترکیبی سراسری و رگرسیون‌ها
- **سقف ترکیبی صریح:** `MIN_COMBINED_KEY_FILL_EV = -0.50` و `MAX_COMBINED_KEY_FILL_EV = +0.60` (جدا از سقف نسبی ۸۰٪ چشم/لب؛ با سناریوی `0.20 + 0.15 = 0.35 < 0.60` ثابت شد سقف ۸۰٪ مستقل از محدودسازی سراسری برقرار است).
- رگرسیون‌های دو چهره با نور متفاوت، عینک خارج از صورت (`0.0 EV` بیت‌به‌بیت)، نرمال غیرواحد، قفل محصول و Hard-Clip، تغییرات `PTS` (منفی معتبر، `time_base`، تغییر منبع، وقفه، غیریکنوا) و گذارهای غیرمجاز رنگ (`double IDT/ODT/linearization`, `scene_linear` در روتوش) همگی `EXECUTED_PASS` شدند.

---

## ۴. نتیجهٔ نهایی `pytest`
- **دستور:** `PYTHONPATH=/home/antigravity/mehtar_color_core_v32_p1_5 /home/antigravity/mehtar_color_core_v32_p1_4/.venv/bin/python3 -m pytest -vv tests/`
- **آمار قطعی:** `collected: 80 | passed: 80 | failed: 0 | skipped: 0 | duration: 5.79s`
- **لاگ خام:** `reports_p1_5/raw_pytest_final_p1_5.log`
- **Diff:** `reports_p1_5/patch_v32_p1_4_to_p1_5.diff`

---

## ۵. دروازه‌های آمادگی تولید (`NOT_ASSESSED` — نه نقص پیاده‌سازی)
جستجوی `/home/antigravity` نشان داد فقط ۳ فایل مصنوعی تست کدک (`superwhite_ffv1.mkv`, `superwhite_prores_4444.mov`, `superwhite_prores_hq.mov`) وجود دارد و هیچ راش واقعی دوربین در دسترس نیست. موارد زیر به‌عنوان دروازهٔ آمادگی تولید `NOT_ASSESSED` ثبت شدند:
1. آزمون چندفریمی روی راش واقعی دوربین مجاز.
2. کالیبراسیون واقعی مدل‌های سگمنتیشن/غیاب و ممیز Hard-Clip.
3. داوری انسانی کالریست (A/B review).
4. ایزولاسیون امنیتی OS و فایل استقرار `/etc/mehtar/trust_anchor.json` (`SECURITY_DEPLOYMENT_NOT_ASSESSED`).
5. سرویس امضای Ed25519 / HSM خارجی.

**توقف طبق دستور:** بخش دوم فصل ۳ و فصل ۴ آغاز نشده‌اند.
