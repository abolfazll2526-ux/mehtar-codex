# گزارش فاز ۴ — موتور ریتم گفتار و پروسودی مهتر (v0.4.0)

**تاریخ اجرا:** 2026-12-26  
**نسخهٔ موتور:** `0.4.0` (نسخه‌های `v0.1.0`، `v0.2.0`، `v0.2.1` و `v0.3.0` دست‌نخورده حفظ شده‌اند)  
**حالت اجرا:** `CPU_ONLY` (محلی، خصوصی، بدون API پولی، بدون آپلود خارجی، بدون استفاده از گزارش Gemini، بدون اعمال کات یا افکت)

---

## ۱. پایبندی به محدودیت‌ها و عدم تغییر داده‌های قبلی

- **ورودی فاز ۴:** فقط فایل‌های صوتی `16kHz` مونو PCM (`workspace/audio_16k/*.16k.mono.wav`)، نگاشت دقیق فریم/PTS فاز ۱ (`workspace/frame_maps/*.frames.jsonl`, نرخ فریم اصلی `25/1 fps`) و بازه‌های خام صوتی `Silero VAD` (`workspace/phase2/_cache/vad.json` — صرفاً `raw_segments` و `raw_gaps`، بدون خواندن هیچ متن ASR).
- **محدودیت‌های اجباری (`policy`):** `use_unverified_asr_text=false`، `apply_cuts_or_effects=false`، `choose_takes=false`، `guess_speaker_identity=false`، `allow_paid_apis=false`، `allow_external_upload=false`، `allow_gemini_as_reference=false` و `raw_sources_unchanged=true`.
- **هویت گوینده:** در تمام ۱۸۶ رویداد، ۸ پنجرهٔ کنترل و ۱۳۸ کاندیدای تدوین، مقدار `speaker_label` برابر `UNKNOWN` ثبت شده است.
- **مرز صداقت فنی:** صدای بلند لزوماً تأکید معنایی نیست (`semantic_emphasis_status="NOT_ASSESSED"`) و تغییر `F0` دلیل قطعی احساس یا نیت گوینده نیست (`emotion_intent_status="NOT_ASSESSED"`).
- **حفظ فایل‌های پایه و بسته‌های قبلی:** هر ۶ فایل داخل `inputs/BASELINE_SHA256.txt` تأیید `OK` شدند و SHA256 هر چهار آرشیو قبلی ثابت ماند:
  - `v0.1.0`: `b0feff161a97d13ee7bf774cae7f9b25b38e9350f6f10fa05c4fc1dffc6afd56`
  - `v0.2.0`: `d0d3eb63cd43167407456582f98a9f2ba3bdbb78652aa65990756c71010a49a7`
  - `v0.2.1`: `22ad0e4078a580800f4ce222a8f80596b875a5202a557d9a2ee16dbb44169b87`
  - `v0.3.0`: `9c59f6945457d5e2d61c6e4e2a3aaf81fb9e8d1dde4ef347d6b17990212461a2`

---

## ۲. محیط ایزوله و بنچمارک واقعی CPU

محیط مجازی مستقل `.venv-prosody` ساخته و در `requirements-phase4-prosody.lock` قفل شد:

- **سخت‌افزار:** `Intel(R) Xeon(R) CPU @ 2.30GHz` (۴ هسته منطقی، `avx, avx2, f16c, fma, sse4_2`، بدون GPU)، RAM کل `16010.6 MB` (`14993.2 MB` در دسترس)، Python `3.12.16`.
- **نسخهٔ بسته‌های کلیدی:** `librosa 1.0.1`، `scipy 1.18.1`، `numpy 2.5.5`، `soundfile 0.14.0`، `matplotlib 3.11.2`، `numba 0.68.1`.
- **جمع کل زمان صوت:** `61.44 s`
- **زمان اجرای واقعی (Wall):** `11.1008 s` | **CPU:** `12.2838 s` | **RTF:** `0.1807` (حدود `5.5×` سریع‌تر از زمان واقعی)
- **پیک RAM (`ru_maxrss`):** `373.93 MB`

| راش | مدت صوت (s) | زمان اجرا (s) | RTF | رویداد | کاندیدا (اعمال‌نشده) | WAV شاهد | نمودار PNG (بایت) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `C1517` | 11.52 | 3.1566 | 0.2740 | 44 | 30 | 12 | 275,379 |
| `C1531` | 11.52 | 2.1812 | 0.1893 | 37 | 37 | 12 | 282,253 |
| `C1532` | 30.72 | 4.2104 | 0.1371 | 75 | 53 | 12 | 311,848 |
| `C1534` | 7.68 | 1.5509 | 0.2019 | 30 | 18 | 12 | 230,171 |

---

## ۳. اصلاح کالیبراسیون و رفع اشکال در حین اجرا

در اجرای اولیه روی چهار راش و بازرسی چشمی نمودارهای `C1517` و `C1532` دو نقص فنی واقعی شناسایی و اصلاح شد:

1. **خطای import در CLI محیط ایزوله:** `src/mehtar/cli.py` ماژول `ingest` (وابسته به `PyAV`) را در سطح فایل import می‌کرد. با انتقال آن به داخل `_cmd_ingest`، فرمان `mehtar prosody` در `.venv-prosody` بدون نیاز به نصب `av` اجرا شد.
2. **هشدار بیش‌ازحد روی همخوان‌های طبیعی و حذف پنجره‌های کنترل:** در نسخهٔ اول (`min_voiced_prob: 0.60`، سقف `450 Hz` و آستانهٔ `120 ms`) تعداد ۱۲۳ هشدار `f0_invalid_or_unreliable` روی همخوان‌های عادی فارسی ثبت شده بود و شرط `abs(rms_z) < 0.75` باعث صفر شدن `control_windows` شده بود (چون هم مکث ساکت و هم نوسان طبیعی هجاها حذف می‌شدند).
   - اصلاح در `config/phase4_prosody.yaml`: `fmax_hz: 500.0` و `min_voiced_prob: 0.50` (با حفظ گارد `max_spectral_flatness_for_valid_f0: 0.35`؛ تست نویز سفید همچنان `valid_f0_ratio = 0.0` می‌دهد).
   - اصلاح در `src/mehtar/prosody/events.py`: قرنطینهٔ `f0_invalid_or_unreliable` محدود به افت پیوسته `>= 300 ms` در صدای بلند (`> -32 dBFS`) یا نویز/پرش اکتاو شد (کاهش از ۱۲۳ به ۱۰) و انتخابگر `control_negative` اصلاح شد تا پنجره‌های بدون تأکید و بدون ناهنجاری را از هر چهار راش استخراج کند (`8` پنجرهٔ کنترل).

---

## ۴. خلاصهٔ ویژگی‌های صوتی نرمال‌شده (نسبت به همان کلیپ)

| راش | میانه RMS گفتار (dBFS) | کف نویز P15 (dBFS) | SNR تخمینی (dB) | بازه دینامیک P95-P5 (dB) | میانه F0 معتبر (Hz) | IQR F0 (Hz) | نسبت F0 معتبر | پرش اکتاو ردشده | نرخ تقریبی onset/ثانیه گفتار |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C1517` | -19.06 | -35.21 | 16.16 | 31.45 | 263.02 | 89.29 | 26.71% | 0 | 3.727 |
| `C1531` | -20.92 | -40.90 | 19.98 | 30.56 | 234.33 | 89.21 | 23.87% | 0 | 4.969 |
| `C1532` | -19.77 | -56.36 | 36.59 | 29.67 | 221.17 | 53.64 | 25.69% | 0 | 3.704 |
| `C1534` | -18.37 | -51.36 | 32.99 | 34.00 | 257.76 | 82.15 | 21.62% | 0 | 3.261 |

*(نرخ onset تقریب آکوستیکی ضربهٔ هجایی است، نه کلمه در ثانیهٔ زبانی.)*

---

## ۵. توزیع رویدادها، قرنطینهٔ UNKNOWN، پنجره‌های کنترل و کاندیداهای تدوین

- **مجموع رویدادها:** `186`
  - `acoustic_emphasis_peak`: `44` (`C1517: 11`، `C1531: 12`، `C1532: 15`، `C1534: 6`) — نیازمند حداقل ۲ نشانهٔ صوتی هم‌زمان (RMS نرمال، شیب حمله یا جهش F0)
  - `speech_beat_onset`: `39` (`7, 11, 17, 4`)
  - `speech_rate_change`: `23` (`7, 1, 12, 3`)
  - `phrase_boundary_candidate`: `11` (`1, 2, 6, 2`)
  - `pause_short`: `5` (`1, 2, 1, 1`) | `pause_medium`: `5` (`0, 1, 2, 2`) | `pause_long`: `3` (`0, 0, 3, 0`)
  - `breath_candidate`: `1` (`C1532: 1`)
- **قرنطینهٔ `UNKNOWN` (`55` مورد):**
  - `overlap_or_spectral_shift_unknown`: `17`
  - `noise_or_high_floor_segment`: `16`
  - `f0_invalid_or_unreliable`: `10`
  - `possible_vad_split_or_clipped_edge`: `8`
  - `background_or_offcamera_energy_unknown`: `4`
- **کاندیداهای غیرمخرب تدوین (`138` مورد — همگی `applied: false`):**
  - `candidate_sound_effect_peak_sync`: `44` (لنگرشده روی `peak_sec` انرژی، نه ابتدای فایل SFX)
  - `candidate_element_motion`: `44`
  - `candidate_typography_entry`: `39`
  - `candidate_reframe_point`: `11`
- **پنجره‌های کنترل بدون رویداد (`8` مورد — ۲ مورد در هر راش):**
  - `C1517_PR_CTRL_075`: `0.82–1.98s` (`f20–f50`, `steady_non_emphasis_speech`)
  - `C1517_PR_CTRL_076`: `7.30–8.50s` (`f182–f213`, `steady_non_emphasis_speech`)
  - `C1531_PR_CTRL_075`: `1.85–2.60s` (`f46–f65`, `steady_non_emphasis_speech`)
  - `C1531_PR_CTRL_076`: `11.02–11.52s` (`f275–f288`, `quiet_non_event_pause`)
  - `C1532_PR_CTRL_129`: `1.27–1.88s` (`f31–f47`, `steady_non_emphasis_speech`)
  - `C1532_PR_CTRL_130`: `7.96–9.17s` (`f199–f230`, `quiet_non_event_pause`)
  - `C1534_PR_CTRL_049`: `1.49–2.24s` (`f37–f56`, `steady_non_emphasis_speech`)
  - `C1534_PR_CTRL_050`: `6.55–7.35s` (`f163–f184`, `quiet_non_event_pause`)
- **شواهد بازبینی (`48` برش WAV و `48` سطر در `prosody_ground_truth_review.csv`):** در هر راش `6` نمونهٔ مثبت، `4` نمونهٔ `UNKNOWN` و `2` پنجرهٔ کنترل (`positive: 24`، `unknown_quarantine: 16`، `control_negative: 8`) با `300 ms` حاشیهٔ صوتی.

### مشاهدات بصری از نمودارهای چهارپنلی
- **`C1532`:** سکوت کامل `~7.8–12.0s` (انتخاب‌شده به‌عنوان کنترل `quiet_non_event_pause`) و ناحیهٔ شمارش/خارج از قاب احتمالی قبل از `20.5s` به‌درستی با نوار کهربایی `UNKNOWN` جدا شده‌اند.
- **`C1534`:** انرژی ابتدایی `0.0–0.4s` و مکث پس از آن و همچنین برآمدگی ضعیف انتهایی (`~7.5–7.68s`) مستقل از هر متن ASR به‌صورت کهربایی قرنطینه شده‌اند.
- **`C1531`:** بیشترین نرخ تقریبی ضربهٔ گفتار (`4.969/s`) در میان چهار راش ثبت شده است.
- **`C1517`:** بیشترین کف نویز محیطی (`-35.21 dBFS`, `SNR=16.16 dB`) و عدم وجود مکث طولانی ساکت (بنابراین هر دو پنجرهٔ کنترل آن از نوع `steady_non_emphasis_speech` هستند).

---

## ۶. نتایج آزمون‌ها (واقعی و رگرسیون چهار محیط مجازی)

- **`.venv-prosody` (فاز ۴ — مصنوعی و واقعی):** `10 passed in 6.05s`
  - آزمون‌های مصنوعی (`7`): سکوت خالص، تون معلوم `220 Hz` (خطای بازیابی ≤ ۲٪)، پلهٔ شدت (`-24 → -8 dBFS`)، نویز سفید پهن‌باند (`valid_f0_ratio = 0.0` و قرنطینه)، هم‌پوشانی دو تون + نویز، مسدودسازی پرچم‌های سیاست‌گذاری، و ارزیاب `evaluate_prosody_human_csv` (برگشت `NOT_ASSESSED` روی CSV خالی و صحت حسابی روی دادهٔ مصنوعی).
  - آزمون‌های یکپارچه (`3`): وجود تمام خروجی‌ها، حفظ `v0.3.0` و `BASELINE_SHA256.txt`، صحت `policy` و `applied=false` و `speaker_label=UNKNOWN`، معتبر بودن WAVهای شاهد و PNGها، خالی بودن ستون‌های انسانی CSV و آفلاین بودن HTML (بدون `http://`/`https://`).
  - خروجی `mehtar evaluate-prosody` روی CSV واقعی: `NOT_ASSESSED` (`48` سطر، `0` برچسب‌گذاری‌شده).
- **`.venv-vision` (رگرسیون فاز ۳):** `6 passed in 1.39s`
- **`.venv-speech` (رگرسیون فازهای ۰ تا ۲.۱):** `49 passed in 6.88s`
- **`.venv` (رگرسیون خالص فازهای ۰ و ۱):** `28 passed in 3.15s`
- **جمع آزمون‌های یکتای موفق کل پروژه:** `65 passed` (۴۹ در `.venv-speech` + ۶ در `.venv-vision` + ۱۰ در `.venv-prosody`؛ ۲۸ تست پایه در `.venv` نیز مجدداً تأیید شدند).

---

## ۷. محدودیت‌ها و شاخص‌های `NOT_ASSESSED`

- در سه راش (`C1517` حوالی `0.45s`، `C1531` حوالی `4.1s` و `C1534` حوالی `1.2s`) چند نقطهٔ کوتاه `F0` به سقف `500 Hz` برخورد کرده‌اند؛ این نقاط ممکن است قفل هارمونیک یا اوج هیجانی باشند و باید توسط بازبین انسانی بررسی شوند.
- نسبت `F0` معتبر روی گفتار فعال `21.6%–26.7%` است که ناشی از محافظه‌کاری برای جلوگیری از ثبت هرزروی همخوان‌ها/نویز است؛ این شاخص نباید به‌معنای کیفیت کل گفتار تلقی شود.
- تفکیک صدای فیلم‌بردار از مجری در این فاز انجام نشده و تمام گویندگان `UNKNOWN` هستند.
- تا زمان تکمیل و واردکردن `prosody_ground_truth_review.csv` توسط انسان، تمام شاخص‌های زیر رسماً `NOT_ASSESSED` هستند:
  - `precision`, `recall`, `f1`, `median_boundary_error_ms`, `p95_boundary_error_ms`
  - `semantic_emphasis_accuracy`, `emotion_intent_accuracy`
  - `speaker_diarization_or_identity`, `take_selection_or_cuts`

---

## ۸. خروجی‌های تحویلی فاز ۴

- `workspace/phase4/prosody.json`
- `workspace/phase4/rhythm_events.json`
- `workspace/phase4/emphasis_candidates.json`
- `workspace/phase4/benchmark.json`
- `workspace/phase4/prosody_ground_truth_review.csv`
- `workspace/phase4/prosody_evaluation.json`
- `workspace/phase4/review_prosody_workbench.html`
- `workspace/phase4/features/*.prosody.jsonl`
- `workspace/phase4/evidence/plots/*.png` (۴ نمودار چهارپنلی)
- `workspace/phase4/evidence/audio/*.wav` (۴۸ برش صوتی)
- `workspace/phase4/evidence/evidence_index.json`
- `workspace/phase4/phase4_report.fa.md` و `docs/phase4_report.fa.md`
- `requirements-phase4-prosody.lock`
- آرشیو مستقل: `/home/antigravity/mehtar-rush-engine-phase0-4-v0.4.0.zip`

**وضعیت توقف:** فاز ۴ کامل شد. هیچ برداشتی انتخاب نشده و هیچ کات یا افکتی اعمال نشده است؛ منتظر بازبینی و تأیید شما برای ورود به فاز ۵ هستم.
