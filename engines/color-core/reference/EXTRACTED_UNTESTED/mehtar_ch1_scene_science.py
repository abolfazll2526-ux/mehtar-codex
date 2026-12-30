from dataclasses import dataclass
from typing import Dict, Literal, Optional, Tuple
import numpy as np
import cv2


@dataclass(frozen=True)
class CameraLinearModel:
   """مدل تفکیک‌شده IDT: تفکیک OETF معکوس از ماتریس گاموت 3x3 برای صحت فیزیکی بازسازی."""
   name: str
   clip_ceiling_encoded: float           # سقف اشباع واقعی در فضای کدگذاری دوربین
   m_cam_to_acescg: np.ndarray           # ماتریس 3x3 از فضای خطی بومی دوربین به ACEScg (AP1)


@dataclass
class SceneFrameBundle:
   """بسته فریم شامل تصویر در فضای کدگذاری، فضای خطی بومی دوربین، ACEScg و ماسک‌های Clipping."""
   rgb_encoded: np.ndarray
   rgb_cam_linear: Optional[np.ndarray]
   rgb_acescg: Optional[np.ndarray]
   hard_clip_mask: np.ndarray            # سوختگی سه‌کاناله تخت (محاسبه‌شده در فضای کدگذاری دوربین)
   chroma_clip_mask: np.ndarray          # سوختگی 1 یا 2 کاناله (محاسبه‌شده در فضای کدگذاری دوربین)
   clipped_channels_mask: np.ndarray     # بولی (H, W, 3) برای کانال‌های اشباع‌شده حسگر دوربین
   camera_model: CameraLinearModel
   recon_status: str = "NOT_RUN"


def decode_yuv444p10le_bt709_limited_unclamped(yuv_planes_u16: np.ndarray) -> np.ndarray:
   """
   تبدیل قطعی و بدون Clamp از صفحات خام yuv444p10le (3, H, W) در Limited Range
   با ضرایب دقیق ITU-R BT.709 به float32 RGB (حفظ کامل Sub-Blacks و Super-Whites).
   """
   y = (yuv_planes_u16[0].astype(np.float32) - 64.0) / 876.0
   cb = (yuv_planes_u16[1].astype(np.float32) - 512.0) / 896.0
   cr = (yuv_planes_u16[2].astype(np.float32) - 512.0) / 896.0

   r = y + 1.5748 * cr
   g = y - 0.18732427 * cb - 0.46812427 * cr
   b = y + 1.8556 * cb
   return np.stack([r, g, b], axis=-1).astype(np.float32)


def gbrpf32_bytes_to_rgb(raw_bytes: bytes, height: int, width: int) -> np.ndarray:
   """تبدیل صریح بافر gbrpf32le (صفحات G, B, R) به آرایه (H, W, 3) با ترتیب [R, G, B]."""
   planar = np.frombuffer(raw_bytes, dtype="<f4").reshape(3, height, width)
   return np.transpose(planar[[2, 0, 1], :, :], (1, 2, 0)).copy()


def slog3_oetf_inverse_to_camera_linear(rgb_enc: np.ndarray) -> np.ndarray:
   """
   معکوس دقیق OETF سونی S-Log3 به فضای خطی بومی دوربین (S-Gamut3.Cine Linear)
   پیش از ضرب ماتریس گاموت به ACEScg (مطابق مشخصات فنی رسمی Sony).
   """
   x = rgb_enc.astype(np.float64, copy=False)
   cv = x * 1023.0
   lin = np.where(
       cv >= 171.2102946929,
       np.power(10.0, (cv - 420.0) / 261.5) * (0.18 + 0.01) - 0.01,
       (cv - 95.0) * 0.01125000 / (171.2102946929 - 95.0),
   )
   return lin.astype(np.float32)


def build_pre_idt_scene_bundle(rgb_encoded: np.ndarray,
                              camera_model: CameraLinearModel,
                              flat_grad_thresh: float = 0.004,
                              chroma_margin: float = 0.04) -> SceneFrameBundle:
   """محاسبه ماسک‌های Clipping در فضای کدگذاری معتبر دوربین پیش از هر تبدیل ماتریسی."""
   enc = rgb_encoded.astype(np.float32, copy=False)
   ceil = camera_model.clip_ceiling_encoded

   luma_enc = 0.2126 * enc[..., 0] + 0.7152 * enc[..., 1] + 0.0722 * enc[..., 2]
   gx = cv2.Sobel(luma_enc, cv2.CV_32F, 1, 0, ksize=3)
   gy = cv2.Sobel(luma_enc, cv2.CV_32F, 0, 1, ksize=3)
   grad_mag = np.sqrt(gx * gx + gy * gy)

   clipped_ch = enc >= ceil
   clipped_count = np.sum(clipped_ch, axis=-1)
   c_min = np.min(enc, axis=-1)

   hard_clip_mask = (clipped_count == 3) & (grad_mag < flat_grad_thresh)
   chroma_clip_mask = ((clipped_count == 1) | (clipped_count == 2)) & (c_min < (ceil - chroma_margin))

   return SceneFrameBundle(
       rgb_encoded=enc,
       rgb_cam_linear=None,
       rgb_acescg=None,
       hard_clip_mask=hard_clip_mask,
       chroma_clip_mask=chroma_clip_mask,
       clipped_channels_mask=clipped_ch,
       camera_model=camera_model,
   )


def estimate_clipped_channels_camera_linear(bundle: SceneFrameBundle,
                                           sigma_px: float = 7.0) -> SceneFrameBundle:
   """
   بازسازی تخمینی (Heuristic Estimation - غیرقطعی) برای سوختگی 1 یا 2 کاناله
   مستقیماً در فضای خطی بومی دوربین (پیش از ماتریس گاموت M_cam_to_AP1)
   تا محدودیت‌های اشباع حسگر دقیقاً هم‌راستای محورها باقی بمانند.
   """
   if bundle.rgb_cam_linear is None:
       raise ValueError("ابتدا معکوس OETF دوربین را اعمال کنید تا rgb_cam_linear محاسبه شود.")

   out = bundle.rgb_cam_linear.astype(np.float32, copy=True)
   partial = bundle.chroma_clip_mask
   if not np.any(partial):
       bundle.recon_status = "SKIPPED_NO_PARTIAL_CLIP"
       return bundle

   # فقط همسایه‌های کاملاً سالم با مقدار خطی مثبت معتبر برای تخمین نسبت استفاده می‌شوند
   unclipped_px = (np.sum(bundle.clipped_channels_mask, axis=-1) == 0) & (np.min(out, axis=-1) > 0.005)
   w = unclipped_px.astype(np.float32)

   # انتخاب کانال مرجع نسوخته (به ازای هر پیکسل نیمه‌سوخته، کانال غیرسوخته با بالاترین SNR / بیشترین مقدار)
   valid_vals = np.where(~bundle.clipped_channels_mask, out, -1.0)
   ref_ch = np.maximum(np.max(valid_vals, axis=-1), 0.0)
   denom = cv2.GaussianBlur(ref_ch * w, (0, 0), sigma_px) + 1e-6
   w_blur = cv2.GaussianBlur(w, (0, 0), sigma_px)

   # فقط در جاهایی که همسایه سالم کافی وجود دارد تخمین بزن (جلوگیری از برون‌یابی بی‌اساس)
   support_ok = w_blur > 0.05

   for c in range(3):
       ch = out[..., c]
       num = cv2.GaussianBlur(ch * w, (0, 0), sigma_px)
       ratio = np.clip(num / denom, 0.25, 4.0)
       est = np.maximum(ch, ref_ch * ratio)
       target = partial & bundle.clipped_channels_mask[..., c] & support_ok
       out[..., c] = np.where(target, est, ch)

   bundle.rgb_cam_linear = out
   bundle.recon_status = "HEURISTIC_ESTIMATION_APPLIED_IN_CAMERA_LINEAR"
   return bundle


def project_camera_linear_to_acescg(bundle: SceneFrameBundle) -> SceneFrameBundle:
   """اعمال مرحله ب IDT: ضرب ماتریس 3x3 گاموت از خطی بومی دوربین به ACEScg."""
   if bundle.rgb_cam_linear is None:
       raise ValueError("rgb_cam_linear موجود نیست.")
   M = bundle.camera_model.m_cam_to_acescg.astype(np.float32)
   bundle.rgb_acescg = np.tensordot(bundle.rgb_cam_linear, M.T, axes=([-1], [0])).astype(np.float32)
   return bundle


def verify_acescg_cone_constraint(y_obs_acescg: np.ndarray,
                                 y_est_acescg: np.ndarray,
                                 camera_model: CameraLinearModel,
                                 clipped_channels_mask: np.ndarray,
                                 atol: float = 1e-5) -> bool:
   """
   مدل ریاضی راستی‌آزمایی انتقال محدودیت به ACEScg:
   بررسی می‌کند که delta_x = M^-1 (y_est - y_obs) در کانال‌های غیرسوخته صفر
   و در کانال‌های سوخته غیرمنفی (alpha_k >= 0) باشد.
   """
   M_inv = np.linalg.inv(camera_model.m_cam_to_acescg.astype(np.float64))
   delta_y = (y_est_acescg.astype(np.float64) - y_obs_acescg.astype(np.float64))
   delta_x = np.tensordot(delta_y, M_inv.T, axes=([-1], [0]))

   unclipped_zero = np.all(np.abs(delta_x[~clipped_channels_mask]) <= atol)
   clipped_nonneg = np.all(delta_x[clipped_channels_mask] >= -atol)
   return bool(unclipped_zero and clipped_nonneg)


def apply_aces_rgc_official_v13(img_acescg: np.ndarray,
                               lim: Tuple[float, float, float] = (1.147, 1.264, 1.312),
                               thr: Tuple[float, float, float] = (0.815, 0.803, 0.880),
                               power: float = 1.2) -> np.ndarray:
   """پیاده‌سازی دقیق ACES 1.3 RGC (مشخصات S-2021-001، معادلات ۲ تا ۵)."""
   img = img_acescg.astype(np.float64, copy=False)
   ach = np.max(img, axis=-1, keepdims=True)
   abs_ach = np.abs(ach)

   nonzero_a = (ach != 0.0)
   safe_abs_a = np.where(nonzero_a, abs_ach, 1.0)
   dn = np.where(nonzero_a, (ach - img) / safe_abs_a, 0.0)

   thr_arr = np.array(thr, dtype=np.float64).reshape(1, 1, 3)
   lim_arr = np.array(lim, dtype=np.float64).reshape(1, 1, 3)

   ratio = (1.0 - thr_arr) / (lim_arr - thr_arr)
   s = (lim_arr - thr_arr) / np.power(np.power(ratio, -power) - 1.0, 1.0 / power)

   over = dn >= thr_arr
   delta = np.where(over, dn - thr_arr, 0.0)
   dc = np.where(over, thr_arr + delta / np.power(1.0 + np.power(delta / s, power), 1.0 / power), dn)

   return (ach - dc * abs_ach).astype(np.float32)


