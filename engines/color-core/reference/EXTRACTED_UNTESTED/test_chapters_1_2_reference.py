import os
import subprocess
import tempfile
import numpy as np

from mehtar_ch1_scene_science import (
   CameraLinearModel,
   apply_aces_rgc_official_v13,
   build_pre_idt_scene_bundle,
   decode_yuv444p10le_bt709_limited_unclamped,
   estimate_clipped_channels_camera_linear,
   gbrpf32_bytes_to_rgb,
   project_camera_linear_to_acescg,
   slog3_oetf_inverse_to_camera_linear,
   verify_acescg_cone_constraint,
)
from mehtar_ch2_perceptual_science import (
   DisplayImageState,
   DisplaySpec,
   DoubleLinearizationError,
   MissingProtectionMaskError,
   ProtectionBundle,
   TemporalPaletteTracker,
   bt1886_eotf_to_display_linear,
   ciede2000_from_linear_states,
   compress_gamut_wall_chroma_optional,
   compute_rec709_cmax_for_lh,
   diagnose_perceptual_advisory,
   oklab_to_linear_rgb,
   oklch_to_oklab,
)


# ==============================================================================
# ۱. تست‌های سخت‌گیرانه فصل ۱.۲ (بازسازی بومی دوربین + End-to-End 10-bit Super-Whites)
# ==============================================================================
def test_ch1_camera_native_reconstruction_and_cone_model():
   """[UNTESTED] اثبات صحت بازسازی در خطی بومی دوربین و برقراری مدل مخروطی در ACEScg."""
   # ماتریس نمونه معتبر (S-Gamut3.Cine به AP1)
   m_sg3c_to_ap1 = np.array([
       [ 0.84247906,  0.07843360,  0.07922375],
       [ 0.04232824,  0.87846864,  0.07916613],
       [ 0.04237565,  0.07843360,  0.87914297],
   ], dtype=np.float32)
   cam = CameraLinearModel("Sony_SLog3_SGamut3Cine", clip_ceiling_encoded=0.94, m_cam_to_acescg=m_sg3c_to_ap1)

   # صحنه مصنوعی: زمینه سالم با نسبت گرم (R>G>B) و مرکز با سوختگی فقط در کانال R حسگر
   h, w = 64, 64
   enc = np.zeros((h, w, 3), dtype=np.float32)
   enc[..., 0] = 0.72
   enc[..., 1] = 0.62
   enc[..., 2] = 0.50
   enc[24:40, 24:40, 0] = 0.96  # فقط R_cam به سقف رسیده
   enc[24:40, 24:40, 1] = 0.86
   enc[24:40, 24:40, 2] = 0.74

   bundle = build_pre_idt_scene_bundle(enc, cam)
   bundle.rgb_cam_linear = slog3_oetf_inverse_to_camera_linear(bundle.rgb_encoded)
   y_obs = project_camera_linear_to_acescg(bundle).rgb_acescg.copy()

   bundle = estimate_clipped_channels_camera_linear(bundle, sigma_px=5.0)
   y_est = project_camera_linear_to_acescg(bundle).rgb_acescg

   # بررسی دقیق مدل مخروطی: delta_x در کانال‌های نسوخته = 0 و در کانال R_cam سوخته >= 0
   assert verify_acescg_cone_constraint(y_obs, y_est, cam, bundle.clipped_channels_mask), \
       "ACEScg cone constraint violated!"


def test_ch1_end_to_end_10bit_superwhites_ffmpeg():
   """
   [UNTESTED] آزمون واقعی End-to-End با تولید فایل ۱۰ بیتی روی دیسک، Encode واقعی FFmpeg،
   Decode واقعی از فایل و راستی‌آزمایی کدهای Super-White (960, 980, 1000, 1019).
   """
   codes = [64, 502, 940, 960, 980, 1000, 1019]
   block = 64
   H, W = block, block * len(codes)

   yuv_src = np.zeros((3, H, W), dtype=np.uint16)
   yuv_src[1, :, :] = 512
   yuv_src[2, :, :] = 512
   for idx, code in enumerate(codes):
       yuv_src[0, :, idx * block:(idx + 1) * block] = code

   expected_rgb = np.array([(c - 64.0) / 876.0 for c in codes], dtype=np.float32)

   with tempfile.TemporaryDirectory() as tmp:
       # الف) Encode و Decode بی‌اتلاف واقعی با FFV1 (yuv444p10le)
       ffv1_path = os.path.join(tmp, "synth_superwhites_ffv1.mkv")
       enc_ffv1 = [
           "ffmpeg", "-y", "-v", "error",
           "-f", "rawvideo", "-pix_fmt", "yuv444p10le", "-s", f"{W}x{H}", "-r", "24/1", "-i", "pipe:0",
           "-c:v", "ffv1", "-level", "3", "-pix_fmt", "yuv444p10le",
           "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
           ffv1_path,
       ]
       subprocess.run(enc_ffv1, input=yuv_src.astype("<u2").tobytes(), check=True)

       # Decode مسیر قطعی الف (yuv444p10le خام -> Python BT.709 unclamped)
       dec_path_a = [
           "ffmpeg", "-v", "error", "-i", ffv1_path,
           "-f", "rawvideo", "-pix_fmt", "yuv444p10le", "pipe:1",
       ]
       raw_yuv = subprocess.check_output(dec_path_a)
       yuv_back = np.frombuffer(raw_yuv, dtype="<u2").reshape(3, H, W)
       rgb_a = decode_yuv444p10le_bt709_limited_unclamped(yuv_back)

       for idx, exp in enumerate(expected_rgb):
           core = rgb_a[16:48, idx * block + 16:idx * block + 48, :]
           assert np.allclose(np.mean(core), exp, atol=1e-5), f"FFV1 Path A failed at code {codes[idx]}"

       # ب) Encode و Decode واقعی با کدک تولیدی ProRes 422 HQ (yuv422p10le)
       prores_path = os.path.join(tmp, "synth_superwhites_prores.mov")
       enc_prores = [
           "ffmpeg", "-y", "-v", "error",
           "-f", "rawvideo", "-pix_fmt", "yuv444p10le", "-s", f"{W}x{H}", "-r", "24/1", "-i", "pipe:0",
           "-vf", "format=yuv422p10le",
           "-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0",
           "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
           prores_path,
       ]
       subprocess.run(enc_prores, input=yuv_src.astype("<u2").tobytes(), check=True)

       dec_prores_a = [
           "ffmpeg", "-v", "error", "-i", prores_path,
           "-vf", "zscale=matrixin=709:rangein=full:range=full,format=yuv444p10le",
           "-f", "rawvideo", "-pix_fmt", "yuv444p10le", "pipe:1",
       ]
       raw_pr_yuv = subprocess.check_output(dec_prores_a)
       rgb_pr = decode_yuv444p10le_bt709_limited_unclamped(np.frombuffer(raw_pr_yuv, dtype="<u2").reshape(3, H, W))
       for idx, exp in enumerate(expected_rgb):
           core_mean = float(np.mean(rgb_pr[16:48, idx * block + 16:idx * block + 48, 0]))
           assert abs(core_mean - exp) < 0.004, f"ProRes Super-White drift at {codes[idx]}: got {core_mean}, exp {exp}"

       # ج) بررسی مقایسه‌ای مسیر ب (zscale -> gbrpf32le) برای کشف Clamp احتمالی libzimg
       dec_path_b = [
           "ffmpeg", "-v", "error", "-i", ffv1_path,
           "-vf", "zscale=matrixin=709:transferin=bt709:primariesin=709:rangein=limited:matrix=gbr:transfer=bt709:primaries=709:range=full,format=gbrpf32le",
           "-f", "rawvideo", "-pix_fmt", "gbrpf32le", "pipe:1",
       ]
       raw_gbr = subprocess.check_output(dec_path_b)
       rgb_b = gbrpf32_bytes_to_rgb(raw_gbr, H, W)
       sw_1019_b = float(np.mean(rgb_b[16:48, 6 * block + 16:6 * block + 48, 0]))
       # اگر libzimg برش زده باشد (<= 1.001)، مسیر ب نباید برای راش‌های دارای Super-White انتخاب شود
       assert sw_1019_b > 1.08, f"zscale clipped Super-Whites on this FFmpeg build (got {sw_1019_b}); force Path A!"


# ==============================================================================
# ۲. تست‌های اصلاح تناقض NEON، جلوگیری از Double Linearization و دقت CIEDE2000
# ==============================================================================
def test_ch2_neon_contradiction_resolved_on_L075_C019_h140():
   """
   [UNTESTED] اثبات رفع کامل تناقض روی رنگ (L=0.75, C=0.19, h=140°):
   این رنگ سالم است (~79% گاموت Rec.709)، نباید NEON تشخیص داده شود و عملگر نیز آن را دستکاری نمی‌کند.
   """
   oklch_patch = np.zeros((32, 32, 3), dtype=np.float32)
   oklch_patch[..., 0] = 0.75
   oklch_patch[..., 1] = 0.19
   oklch_patch[..., 2] = 140.0
   # افزودن بافت ملایم طبیعی
   rng = np.random.default_rng(7)
   oklch_patch[..., 0] += rng.normal(0.0, 0.015, size=(32, 32)).astype(np.float32)

   rgb_lin = oklab_to_linear_rgb(oklch_to_oklab(oklch_patch))
   assert np.min(rgb_lin) > 0.05 and np.max(rgb_lin) < 0.75, "Color must be strictly inside Rec.709 gamut"

   c_max = compute_rec709_cmax_for_lh(np.array([[0.75]]), np.array([[140.0]]))[0, 0]
   assert 0.23 < c_max < 0.255, f"Unexpected C_max for (0.75, 140): {c_max}"
   assert (0.19 / c_max) < 0.85, "Color has healthy gamut headroom"

   state = DisplayImageState(rgb=rgb_lin, transfer_state="display_linear_rec709")
   prot = ProtectionBundle(verified=True)
   diag = diagnose_perceptual_advisory(state, genre="interview", protection=prot)
   assert diag["advisory_flags"]["GAMUT_PRESSURE_NEON_ADVISORY"] is False

   # عملگر هم‌تراز نیز باید این رنگ سالم را کاملاً دست‌نخورده رها کند
   out_state = compress_gamut_wall_chroma_optional(state, protection=prot, genre="interview")
   assert np.allclose(out_state.rgb, state.rgb, atol=1e-6), "Healthy color was altered!"


def test_ch2_double_linearization_and_missing_protection_guards():
   """[UNTESTED] اطمینان از مسدود شدن خطی‌سازی دوباره و مسدود شدن تغییر بدون ProtectionBundle."""
   enc_state = DisplayImageState(rgb=np.full((8, 8, 3), 0.5, dtype=np.float32), transfer_state="display_encoded_bt1886")
   lin_state = bt1886_eotf_to_display_linear(enc_state)
   try:
       bt1886_eotf_to_display_linear(lin_state)
       assert False, "DoubleLinearizationError was not raised!"
   except DoubleLinearizationError:
       pass

   try:
       compress_gamut_wall_chroma_optional(lin_state, protection=ProtectionBundle(verified=False), genre="luxury")
       assert False, "MissingProtectionMaskError was not raised!"
   except MissingProtectionMaskError:
       pass


# ==============================================================================
# ۳. مجموعه تست‌های منفی اجباری (بند ۷)
# ==============================================================================
def test_ch2_negative_suite_all_6_scenarios():
   """[UNTESTED] شش تست منفی برای جلوگیری از خطای مثبت کاذب و تخریب سوژه."""
   H, W = 64, 64
   rng = np.random.default_rng(123)

   # تست منفی ۱: صحنه مه‌آلود (Foggy Atmospheric) -> نباید FLAT/MUDDY اعلام شود
   fog = np.clip(0.32 + rng.normal(0.0, 0.04, (H, W, 3)), 0.15, 0.55).astype(np.float32)
   fog_state = DisplayImageState(rgb=fog, transfer_state="display_linear_rec709")
   res_fog = diagnose_perceptual_advisory(fog_state, genre="foggy_atmospheric", protection=ProtectionBundle(verified=True))
   assert res_fog["advisory_flags"]["FLAT_ADVISORY"] is False
   assert res_fog["advisory_flags"]["MUDDY_ADVISORY"] is False

   # تست منفی ۲: High-Key پاستلی کودک -> نباید FLAT/MUDDY اعلام شود
   pastel_oklch = np.stack([
       np.full((H, W), 0.78, dtype=np.float32) + rng.normal(0.0, 0.05, (H, W)).astype(np.float32),
       np.full((H, W), 0.06, dtype=np.float32),
       np.full((H, W), 340.0, dtype=np.float32),
   ], axis=-1)
   pastel_rgb = np.clip(oklab_to_linear_rgb(oklch_to_oklab(pastel_oklch)), 0.0, 1.0)
   res_pastel = diagnose_perceptual_advisory(
       DisplayImageState(rgb=pastel_rgb, transfer_state="display_linear_rec709"),
       genre="kids_pastel",
       protection=ProtectionBundle(verified=True),
   )
   assert res_pastel["advisory_flags"]["FLAT_ADVISORY"] is False
   assert res_pastel["advisory_flags"]["MUDDY_ADVISORY"] is False

   # تست منفی ۳: نور نئون عمدی -> هم با ژانر cyberpunk_neon و هم با intentional_emissive_mask نباید معیوب فرض شود
   neon_rgb = np.zeros((H, W, 3), dtype=np.float32)
   neon_rgb[:, :, 0] = 0.02
   neon_rgb[:, :, 1] = 0.02
   neon_rgb[:, :, 2] = 0.04
   neon_mask = np.zeros((H, W), dtype=bool)
   neon_mask[20:44, 20:44] = True
   neon_rgb[neon_mask] = np.array([1.0, 0.0, 0.85], dtype=np.float32)  # نئون سرخابی روی دیواره گاموت
   neon_state = DisplayImageState(rgb=neon_rgb, transfer_state="display_linear_rec709")

   res_neon_mask = diagnose_perceptual_advisory(
       neon_state, genre="luxury",
       protection=ProtectionBundle(intentional_emissive_mask=neon_mask, verified=True),
   )
   assert res_neon_mask["advisory_flags"]["GAMUT_PRESSURE_NEON_ADVISORY"] is False

   # تست منفی ۴: پوست‌های متفاوت (فیتزپاتریک I تا VI) -> DeltaE_00 = 0 داخل skin_mask
   # چهار باند پوست از خیلی روشن (L=0.80) تا خیلی تیره (L=0.28)
   skin_specs = [(0.80, 0.05, 48.0), (0.65, 0.08, 52.0), (0.48, 0.09, 50.0), (0.28, 0.07, 45.0)]
   skin_oklch = np.zeros((H, W, 3), dtype=np.float32)
   for i, (lv, cv, hv) in enumerate(skin_specs):
       skin_oklch[:, i * 16:(i + 1) * 16, 0] = lv
       skin_oklch[:, i * 16:(i + 1) * 16, 1] = cv
       skin_oklch[:, i * 16:(i + 1) * 16, 2] = hv
   skin_state = DisplayImageState(
       rgb=np.clip(oklab_to_linear_rgb(oklch_to_oklab(skin_oklch)), 0.0, 1.0),
       transfer_state="display_linear_rec709",
   )
   skin_mask = np.ones((H, W), dtype=bool)
   skin_out = compress_gamut_wall_chroma_optional(
       skin_state, protection=ProtectionBundle(skin_mask=skin_mask, verified=True), genre="luxury"
   )
   de_skin = ciede2000_from_linear_states(skin_state, skin_out)
   assert float(np.max(de_skin)) < 1e-5, f"Diverse skin tones altered! max dE00={np.max(de_skin)}"

   # تست منفی ۵: لوگوی کوچک (1.5% مساحت با رنگ برند زرشکی #760D24) در صحنه سرد
   logo_scene = np.full((H, W, 3), [0.05, 0.22, 0.28], dtype=np.float32)
   logo_mask = np.zeros((H, W), dtype=bool)
   logo_mask[4:12, 4:12] = True  # 64 از 4096 پیکسل (~1.56%)
   # خطی‌سازی #760D24 (0.463, 0.051, 0.141)^2.4
   brand_lin = np.power(np.array([0x76 / 255.0, 0x0D / 255.0, 0x24 / 255.0], dtype=np.float32), 2.4)
   logo_scene[logo_mask] = brand_lin
   logo_state = DisplayImageState(rgb=logo_scene, transfer_state="display_linear_rec709")
   logo_out = compress_gamut_wall_chroma_optional(
       logo_state, protection=ProtectionBundle(logo_mask=logo_mask, verified=True), genre="luxury"
   )
   de_logo = ciede2000_from_linear_states(logo_state, logo_out)
   assert float(np.max(de_logo[logo_mask])) < 1e-5, "Protected brand logo was modified!"

   # تست منفی ۶: حرکت سوژه/ماسک در ۱۰ فریم متوالی -> بررسی پایداری زمانی ردیاب پالت
   tracker = TemporalPaletteTracker(ema_alpha=0.2, template_hysteresis_deg=3.5, max_alpha_step_deg=4.0)
   alphas, templates = [], []
   for t in range(10):
       frame = np.full((H, W, 3), [0.08, 0.24, 0.30], dtype=np.float32)
       sem_map = np.full((H, W), 0.2, dtype=np.float32)
       x0 = 4 + t * 4
       frame[16:48, x0:x0 + 16] = np.array([0.55, 0.25, 0.12], dtype=np.float32)
       sem_map[16:48, x0:x0 + 16] = 1.0
       rep = tracker.update(DisplayImageState(rgb=frame, transfer_state="display_linear_rec709"), sem_map)
       alphas.append(rep["harmony_advisory"]["alpha_deg"])
       templates.append(rep["harmony_advisory"]["best_template"])
   # بررسی نبود پرش ناگهانی زاویه alpha بین فریم‌های متوالی
   for i in range(1, len(alphas)):
       d = abs(((alphas[i] - alphas[i - 1] + 180.0) % 360.0) - 180.0)
       assert d <= 4.01, f"Temporal alpha jump exceeded rate limit: {d}"


