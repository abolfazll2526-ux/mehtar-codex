# گزارش فاز ۷ — موتور پیشنهاد تدوین مبتنی بر شواهد مهتر (v0.7.0)

**تاریخ اجرا:** 2026-12-26  
**نسخهٔ موتور:** `0.7.0` (نسخه‌های `v0.1.0` تا `v0.6.0` و تمام راش‌های اصلی دست‌نخورده حفظ شده‌اند)  
**استاندارد متصل‌شده:** `MEHTAR-ART-DIRECTION-QC-1.0` (`inputs/standards/MEHTAR-Standard-v1.0.zip`، دانلود مجاز از Google Drive، `105` قاعده در `MEHTAR-Standard-Rules-v1.0.json`, `SHA256: 57fb5a747ce43ae38fc8c2c8eab6c2b0f11f4be891005d8716864c24a1fbb721`)  
**حالت اجرا:** `CPU_ONLY` (بدون رندر، بدون کات، بدون انتخاب نهایی، بدون اعمال افکت، بدون گزارش Gemini، `applied=false`)

---

## ۱. محیط، کارایی و حفظ تمامیت

- **محیط ایزوله `.venv-otio`:** `opentimelineio 0.18.1`، `PyYAML 6.0.5`، `jsonschema 4.26.0`، `pytest 9.2.0` (قفل‌شده در `requirements-phase7-otio.lock`).
- **اجرای واقعی `mehtar proposals`:** `wall = 0.0718 s` | **پیک RAM (`ru_maxrss`):** `29.82 MB`.
- **تایم‌لاین‌های OTIO پیش‌نویس (تأییدشده با open/round-trip واقعی):**
  - `timeline_path_a_c1532.otio` (`60,635` بایت): `ROUNDTRIP_OK` — `8` کلیپ ویدیو، `8` کلیپ صوت، `8` مارکر بازبینی، `809` فریم (`32.36 s` @ `25/1 fps`)، `applied=false`.
  - `timeline_path_b_c1534.otio` (`60,642` بایت): `ROUNDTRIP_OK` — `8` کلیپ ویدیو، `8` کلیپ صوت، `8` مارکر بازبینی، `809` فریم (`32.36 s` @ `25/1 fps`)، `applied=false`.
  *(طول دو برداشت پایانی `C1532_SEG002` (`f300–440`) و `C1534_SEG002` (`f28–168`) هر دو به‌طور واقعی دقیقاً `140` فریم / `5.60 s` هستند.)*
- **تمامیت فایل‌های پایه (`inputs/BASELINE_SHA256.txt`):** هر ۶ فایل `OK`.
- **ثبات SHA-256 بسته‌های قبلی:** `v0.1.0` تا `v0.6.0` همگی بدون تغییر (`v0.6.0`: `583c7abb4d925c38c3ae5bdffa3b93e50b5e0ebd9ac3e61cf3b14dbaf426a7cc`).

---

## ۲. تجزیهٔ طبیعی بیت‌ها (بدون تقسیم مصنوعی) و دو مسیر مستقل A/B

چهار گروه معنایی فاز ۶ صرفاً بر مبنای بخش‌های واقعی `segments_hardened.json` فاز ۲.۱ شکسته شدند (`7` بیت مشترک + `1` بیت پایانی مستقل در هر مسیر):

| بیت | مسیر | منبع / سگمنت | بازهٔ فریم (`25fps`) | PTS (`1/12800`) | نقش | ترنزیشن پیشنهادی |
|---|---|---|---|---|---|---|
| `BP_01` | مشترک | `C1517_SEG001` | `f8–103` (`95f`) | `4378–52480` | `HOOK` | `tight_dialogue_open` |
| `BP_02` | مشترک | `C1517_SEG002` | `f106–229` (`123f`) | `54272–117248` | `PROBLEM_STATEMENT` | `soft_match_continuation` |
| `BP_03` | مشترک | `C1517_SEG003` | `f231–263` (`32f`) | `118528–134336` | `PROBLEM_STATEMENT` | `l_cut_candidate_to_next_source` |
| `BP_04` | مشترک | `C1531_SEG001` | `f14–91` (`77f`) | `7206–46579` | `FOUNDER_INTRO_BRIDGE` | `j_cut_candidate_or_straight_cut` |
| `BP_05` | مشترک | `C1531_SEG002` | `f99–196` (`97f`) | `50701–100083` | `EXAMPLE` | `soft_cut_on_speech_pause` |
| `BP_06` | مشترک | `C1531_SEG003` | `f203–272` (`69f`) | `103949–139251` | `EXPLANATION` | `l_cut_candidate_to_cta` |
| `BP_07` | مشترک | `C1532_SEG001` | `f18–194` (`176f`) | `9242–99328` | `CTA` | `clean_cut_to_closing_path` |
| `BP_08A` | **مسیر A** | `C1532_SEG002` (`TAKE_C1532_04`؛ ارجاع به `TAKE_C1532_07`) | `f300–440` (`140f`) | `153997–225152` | `CLOSING_PAYOFF` | `soft_resolve_out` |
| `BP_08B` | **مسیر B** | `C1534_SEG002` (`TAKE_C1534_08`) | `f28–168` (`140f`) | `14733–85632` | `CLOSING_PAYOFF` | `soft_resolve_out` |

- **انطباق با بریف شین (`MHT-12-02`):** در هر دو مسیر، بیت «زبون خنده بچه‌ها رو بلدی» دقیقاً پس از تمام بیت‌های بدنه و CTA در انتها قرار گرفته است.
- **ممنوعیت‌های اجباری شین (`MHT-04-04`, `MHT-05-07`, `MHT-12-02`):** `eye_tracker_enabled=false`، `camera_tracker_3d_enabled=false`، `arrows_used=false` در تمام بیت‌ها؛ مربع پاستیلی صرفاً برای عبارت مصوب «دلشون پر از ایده و شوقه» در `BP_01`.
- **حفظ تعارض‌ها و دفتر تصمیم (`decision_register.json` — `7` مورد):**
  - `DEC_001` (`OPEN_NEEDS_HUMAN_CHOICE`): انتخاب بین `TAKE_C1532_04`، `TAKE_C1532_07` (`f589–727`، «صحنت کمه» و لبخند گرم‌تر در `f0658`) و `TAKE_C1534_08` به‌علت اختلاف `1.82` امتیاز (`CONF_004`)، اختلاف واژه (`CONF_005`) و لب‌خوانی `UNKNOWN` (`CONF_008`).
  - `DEC_002` (`BLOCKED_PENDING_VERIFICATION`): ترکیب صوت `C1532` و تصویر `C1534` مسدود است.
  - `DEC_003–005`: پیشنهاد خروج شمارش فیلم‌بردار (`C1532_SEG004/005`, `C1534_SEG001`)، دنبالهٔ مشکوک `"شاید"` (`C1534_SEG003`) و اصلاح/شروع مجدد (`C1532_SEG003`, `C1532_SEG006`) با `applied=false`.
  - `DEC_006`: فقدان فایل موسیقی مجاز کاربر (`MHT-10-05`) و فایل‌های اصلی `4K` برای ارزیابی نهایی رنگ/superwhite.
  - `DEC_007`: اعمال محدودیت‌های اجباری شین.

---

## ۳. نقشهٔ دوگانهٔ خلاقیت (`technique_map.json`)

برای تمام `9` واحد (`BP_01..BP_07`, `BP_08A`, `BP_08B`) دو مفهوم متمایز ثبت شده است:
- **مفهوم A (زبان آشنای مهتر):** پالت پاستیلی `#F8C8DC / #BFE9FF / #D9C7FA / #FFF8ED`، تایپوگرافی RTL کلمه‌به‌کلمه با فونت‌های **Meem** و **Manli**، گلس نیمه‌شفاف واقعی‌نما و استعاره‌های بریف (قلب قطره‌ای `BP_01`، لامپ روشن‌شونده `BP_02`، کارت‌های موزاییکی مشروط به دریافت رسانهٔ واقعی `BP_05`).
- **مفهوم B (ایدهٔ تازه):** رویکرد محدودتر و متفاوت (لایهٔ کاغذی/مات `Frosted Paper-Layer`، گوبو نور پنجره، خط‌زمان سادهٔ متنی، فضای منفی عمدی در پایان).
- تمام قواعد ارجاع‌شده (`MHT-xx-yy`) به‌صورت برنامه‌ای در برابر `MEHTAR-Standard-Rules-v1.0.json` راستی‌آزمایی شده‌اند.

---

## ۴. آزمون‌های نقض ۱۲گانه و شمارش یکتای بدون تکرار (`88` تست PASS)

لاگ‌های خام در `workspace/phase7/raw_pytest_logs/` و خلاصه در `deduplicated_test_summary.json` ذخیره شده‌اند:

| محیط مجازی | لاگ خام | تست‌های یکتای PASS |
|---|---|---:|
| `.venv-otio` | `venv_otio_phase7.log` (فاز ۷ — شامل ۱۲ تست نقض + OTIO round-trip) | `6` |
| `.venv` | `venv_core_phase0_1_6.log` (فازهای ۰، ۱ و ۶ + ۵ گیت `NOT_ASSESSED`) | `35` |
| `.venv-speech` | `venv_speech_phase2_2_1.log` (فازهای ۲ و ۲.۱) | `21` |
| `.venv-vision` | `venv_vision_phase3.log` (فاز ۳) | `6` |
| `.venv-prosody` | `venv_prosody_phase4.log` (فاز ۴) | `10` |
| `.venv-takes` | `venv_takes_phase5.log` (فاز ۵) | `10` |
| **جمع کل (بدون تکرار)** | **`duplicate_nodeids_across_logs = 0`** | **`88`** |

- ۱۲ حالت نقض آزموده‌شده: بازه خارج منبع، `PTS` منفی، نرخ فریم متفاوت، `overlap`، ترتیب غلط دیالوگ، مغایرت عدد/واژه، حذف بیت مکمل، انتخاب قطعی از تعارض باز، خطای لب‌خوانی نامعلوم، فقدان شاهد، ترنزیشن بیش از فضای handle، و نقض محدودیت‌های شین (ترک چشم / `3D Camera Tracker` / پیکان).

---

## ۵. محدودیت‌ها، فایل‌های مورد نیاز بعدی و شاخص‌های `NOT_ASSESSED`

- **فایل‌های مورد نیاز پیش از رندر واقعی:** (۱) فایل‌های اصلی `4K` برای کنترل رنگ/superwhite، (۲) فایل موسیقی مجاز کاربر برای نیمهٔ دوم (`MHT-10-05`)، (۳) رسانهٔ واقعی کمپ تابستونه در صورت تمایل به کارت‌های موزاییکی `BP_05`، (۴) فونت‌های مجاز `Meem` و `Manli`، و (۵) تکمیل `human_choice_review.csv` و سایر CSVهای داوری انسانی.
- **شاخص‌های `NOT_ASSESSED`:** `final_render_qc`, `aesthetic_score_mehtar_100`, `audio_aesthetic_review_MHT_10_06`, `lip_sync_feasibility`, `music_sync_MHT_10_05`, `4k_color_superwhite_recovery`, `human_choice_approval`.

---

## ۶. تحویلی‌های فاز ۷

- `workspace/phase7/edit_proposals.json`
- `workspace/phase7/technique_map.json`
- `workspace/phase7/decision_register.json`
- `workspace/phase7/timeline_path_a_c1532.otio` و `timeline_path_b_c1534.otio`
- `workspace/phase7/otio_roundtrip_report.json`
- `workspace/phase7/evidence_index.json`
- `workspace/phase7/review_edit_workbench.html` (آفلاین RTL)
- `workspace/phase7/human_choice_review.csv` (`9` سطر خالی)
- `workspace/phase7/benchmark.json`
- `workspace/phase7/manifest_v0.7.0.json`
- `workspace/phase7/raw_pytest_logs/*`
- `workspace/phase7/phase7_report.fa.md` و `docs/phase7_report.fa.md`
- `requirements-phase7-otio.lock`
- آرشیو مستقل: `/home/antigravity/mehtar-rush-engine-phase0-7-v0.7.0.zip`

**دروازهٔ توقف:** بدون رندر، انتخاب نهایی، تغییر راش یا اجرای افکت. پس از ممیزی گزارش فاز ۷، برای فاز ۸ منتظر تأیید شما می‌مانم.
