# نقشه راه بازسازی
قبل از هر فاز: تایید کاربر؛ بعد: ZIP مستقل، هش، خام‌لاگ تست اجراشده، نسخه، گزارش فارسی و موارد NOT_ASSESSED.

## فاز 0
ممیزی محیط، ابزار، مجوز و معماری؛ رجیستری، manifest، state، schemas، CLI
- خروجی: phase0_audit.json; tool_registry.yaml; input_manifest.json; state.json; requirements-phase0.lock
- گیت: چک قابلیت اجرا، اثرانگشت و هش، ورودی خراب و داده مصنوعی جدا

## فاز 1
Ingest، ffprobe، timebase دقیق Fraction، نگاشت frame/PTS، proxy، audio 16k mono؛ هیچ تغییر اصل راش
- خروجی: manifest.json; benchmarks.json; frame_maps/; proxies/; audio_16k/
- گیت: CFR/VFR و offset و immutability آزمایش شوند

## فاز 2
ASR فارسی چندمدلی، VAD، کلمات تایم‌دار، uncertainty، گوینده UNKNOWN؛ ground truth انسانی
- خروجی: words.json; segments.json; review_workbench.html; ground_truth_review.csv
- گیت: WER/CER و خطای مرز کلمه فقط با برچسب واقعی

## فاز 2.1
بررسی سه مدل، تطبیق کلید کلمات، غیر دیالوگ و کاندیدای شمارش؛ بازبینی WAV
- خروجی: words_local_aligned.json; ASR disagreements; ground_truth_review.csv
- گیت: هیچ کلمه یا صوت بدون شاهد حذف نشود، لینک شواهد درست

## فاز 3
مشاهده فریم‌بندی و حرکت، وضعیت چشم/دهان/نگاه، نه تشخیص هویت؛ محدودیت proxy
- خروجی: per-frame evidence; benchmark; review CSV
- گیت: تمام فریم‌ها، بازتاب و occlusion بررسی شوند

## فاز 4
Prosody صرفاً صوتی: مکث، F0، تأکید، انرژی، ریتم، کنترل منفی و UNKNOWN
- خروجی: prosody.json; rhythm_events.json; emphasis_candidates.json; benchmark.json; prosody_ground_truth_review.csv
- گیت: سقف F0 و نویز؛ RTF واقعی، دقت معنایی بدون برچسب NOT_ASSESSED

## فاز 5
مقایسه برداشت، بردارهای مجزای صوت/محتوا/تصویر؛ restart و word correction
- خروجی: take_groups.json; take_comparison.json; candidate_rankings.json; ground_truth_review.csv
- گیت: هیچ برنده خودکار، lip sync نامعلوم مسدود

## فاز 6
Fusion بر پایه شواهد، semantic beats، تعارض و شواهد، بدون میانگین کور
- خروجی: evidence_timeline.json; semantic_beats.json; multimodal_fusion.json; conflict_register.json; evidence_index.json
- گیت: تایم‌بیس صحیح و هر تعارضِ مسدودکننده حفظ شود

## فاز 7
دو کانسپت مستقل و مسیر OTIO غیرمخرب؛ rule_id و نقشه تکنیک
- خروجی: edit_proposals.json; technique_map.json; decision_register.json; two draft OTIO; human_choice_review.csv
- گیت: Roundtrip؛ applied=false؛ render_executed=false

## فاز 8
اعتبارسنجی واقعی ۰–۷ روی چند پروژه با برچسب کاربر و holdout مستقل
- خروجی: evaluation; ground truth; calibration report; evidence register
- گیت: عدم استفاده از تایید کارفرما به عنوان معیار؛ سنجه‌های نامعلوم بدون نمره

## فاز 9
مغز کارگردان، بریف و مخاطب، تحلیل معنا، سه کانسپت مستقل
- خروجی: Creative Brief; Concept Plan
- گیت: تایید کاربر، دلیل و ریسک هر کانسپت

## فاز 10
استوری‌بورد و دکوپاژ، timeline، کات، ریتم، حرکت دوربین، مکث، نقطه اوج
- خروجی: visual storyboard; editable timeline
- گیت: تایم کد و Flow واقعی

## فاز 11
کارگردان هنری، تایپو، متریال، نور و رنگ، 3D، صدا، فاصله و عمق
- خروجی: Art Direction Plan; technique map
- گیت: رنگ محصول ثابت، عدم همپوشانی صورت، تنوع تکنیک

## فاز 12
آداپتور عملیاتی Color Core، EffectCraft، Animation، ترکینگ، روتو، matting، depth، camera pose و صدا
- خروجی: versioned contracts; real tests; three 15s previews
- گیت: شفافیت شیشه، speed ramp و تایپو پشت مجری واقعاً اجرا شوند

## فاز 13
اجرای طرح تایید شده؛ پروژه editable، checkpoint/retry، رندر
- خروجی: video candidate; project; manifest; checkpoints
- گیت: پخش و صحت نسخه و عدم تغییر راش

## فاز 14
داوری مستقل؛ فریم‌به‌فریم و شنیدن واقعی صدا، اصلاح و بازبینی کل نسخه
- خروجی: QC report; exact timecodes; evidence; remediation
- گیت: ۹۰/۱۰۰ و ۸۰٪ هر دسته، صفر خطای بحرانی، تایید نهایی فقط کاربر

## فاز 15
یادگیری سلیقه خود ابوالفضل بر اساس قبول/رد و علت، قابلیت rollback
- خروجی: owner preference model; decision log
- گیت: بدون استفاده نمونه کارفرما؛ تغییر قواعد قطعی با تایید

## فاز 16
آزمون واقعی سه پروژه شین، راد و صنعتی از راش تا رندر
- خروجی: three full projects; quality/speed/cost report
- گیت: کاربر کیفیت را تایید کند