from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple
import numpy as np
import cv2


class DoubleLinearizationError(RuntimeError):
   """خطای ممانعت از خطی‌سازی دوباره روی تصویر Display-Linear."""


class MissingProtectionMaskError(RuntimeError):
   """خطای ممانعت از اجرای عملگر تغییردهنده بدون ماسک‌های حفاظتی اجباری."""


# ==============================================================================
# ۱. مشخصات دقیق نمایشگر، BT.1886 و ماتریس‌های D65
# ==============================================================================
@dataclass(frozen=True)
class DisplaySpec:
   """مشخصات صریح نمایشگر مرجع Rec.709 / BT.1886 با نقطه سفید D65."""
   primaries_name: str = "ITU-R BT.709"
   white_point_name: str = "D65 (x=0.3127, y=0.3290)"
   gamma: float = 2.4
   peak_luminance_nits: float = 100.0   # L_W
   black_luminance_nits: float = 0.0    # L_B (0.0 = نمایشگر مرجع ایده‌آل؛ مثلاً 0.05 برای LCD)
   white_xyz_d65: Tuple[float, float, float] = (0.95045593, 1.00000000, 1.08905775)


@dataclass
class DisplayImageState:
   """ظرف دارای نوع برای ثبت دقیق مسیر خطی‌سازی و جلوگیری از Double Linearization."""
   rgb: np.ndarray
   transfer_state: Literal["display_encoded_bt1886", "display_linear_rec709"]
   display_spec: DisplaySpec = field(default_factory=DisplaySpec)
   provenance_log: List[str] = field(default_factory=list)


# ماتریس دقیق ITU-R BT.709 Linear RGB -> CIE XYZ (D65: x=0.3127, y=0.3290)
_M_BT709_TO_XYZ_D65 = np.array([
   [0.41239080, 0.35758434, 0.18048079],
   [0.21263901, 0.71516868, 0.07219232],
   [0.01933082, 0.11919478, 0.95053215],
], dtype=np.float64)

# ماتریس‌های دقیق OKLab (Björn Ottosson, 2020 — D65)
_M_RGB_TO_LMS = np.array([
   [0.4122214708, 0.5363325363, 0.0514459929],
   [0.2119034982, 0.6806995451, 0.1073969566],
   [0.0883024619, 0.2817188376, 0.6299787005],
], dtype=np.float32)

_M_LMS_TO_OKLAB = np.array([
   [0.2104542553,  0.7936177850, -0.0040720468],
   [1.9779984951, -2.4285922050,  0.4505937099],
   [0.0259040371,  0.7827717662, -0.8086757660],
], dtype=np.float32)

_M_OKLAB_TO_LMS_CBRT = np.array([
   [1.0,  0.3963377774,  0.2158037573],
   [1.0, -0.1055613458, -0.0638541728],
   [1.0, -0.0894841775, -1.2914855480],
], dtype=np.float32)

_M_LMS_TO_RGB = np.array([
   [ 4.0767416621, -3.3077115913,  0.2309699292],
   [-1.2684380046,  2.6097574011, -0.3413193965],
   [-0.0041960863, -0.7034186147,  1.7076147010],
], dtype=np.float32)


def bt1886_eotf_to_display_linear(state: DisplayImageState,
                                 normalize_black_offset: bool = True) -> DisplayImageState:
   """
   اعمال دقیق EOTF استاندارد ITU-R BT.1886 با L_W و L_B و ممانعت قطعی از خطی‌سازی دوباره.
   """
   if state.transfer_state != "display_encoded_bt1886":
       raise DoubleLinearizationError(
           f"تلاش برای خطی‌سازی دوباره! وضعیت فعلی تصویر '{state.transfer_state}' است."
       )
   spec = state.display_spec
   v = np.clip(state.rgb.astype(np.float64, copy=False), 0.0, 1.0)
   g = spec.gamma
   lw_inv = spec.peak_luminance_nits ** (1.0 / g)
   lb_inv = spec.black_luminance_nits ** (1.0 / g)

   a = (lw_inv - lb_inv) ** g
   b = lb_inv / (lw_inv - lb_inv)
   l_abs = a * np.power(np.maximum(v + b, 0.0), g)

   if normalize_black_offset:
       e_rel = (l_abs - spec.black_luminance_nits) / (spec.peak_luminance_nits - spec.black_luminance_nits)
   else:
       e_rel = l_abs / spec.peak_luminance_nits

   return DisplayImageState(
       rgb=np.clip(e_rel, 0.0, 1.0).astype(np.float32),
       transfer_state="display_linear_rec709",
       display_spec=spec,
       provenance_log=state.provenance_log + [
           f"BT1886_EOTF(gamma={g}, Lw={spec.peak_luminance_nits}, Lb={spec.black_luminance_nits}, norm_lb={normalize_black_offset})"
       ],
   )


def display_linear_to_cielab_d65(state: DisplayImageState) -> np.ndarray:
   """تبدیل دقیق از Display-Linear Rec.709 به CIE L*a*b* (D65) بدون خطی‌سازی پنهان."""
   if state.transfer_state != "display_linear_rec709":
       raise ValueError("ورودی CIELAB باید دقیقاً در وضعیت display_linear_rec709 باشد.")
   xyz = np.tensordot(state.rgb.astype(np.float64), _M_BT709_TO_XYZ_D65.T, axes=([-1], [0]))
   wn = np.array(state.display_spec.white_xyz_d65, dtype=np.float64).reshape(1, 1, 3)
   t = xyz / wn

   delta = 6.0 / 29.0
   t0 = delta ** 3
   f = np.where(t > t0, np.cbrt(t), t / (3.0 * delta * delta) + 4.0 / 29.0)

   L_star = 116.0 * f[..., 1] - 16.0
   a_star = 500.0 * (f[..., 0] - f[..., 1])
   b_star = 200.0 * (f[..., 1] - f[..., 2])
   return np.stack([L_star, a_star, b_star], axis=-1)


def ciede2000_from_linear_states(state1: DisplayImageState,
                                state2: DisplayImageState,
                                kL: float = 1.0, kC: float = 1.0, kH: float = 1.0) -> np.ndarray:
   """
   پیاده‌سازی کامل و استاندارد CIEDE2000 (Sharma, Wu, Dalal, 2005) مستقیم روی
   دو DisplayImageState در حالت display_linear_rec709 (بدون عبور از sRGB یا خطی‌سازی دوباره).
   """
   if state1.display_spec != state2.display_spec:
       raise ValueError("مشخصات نمایشگر و نقطه سفید دو تصویر برای محاسبه CIEDE2000 باید یکسان باشند.")
   lab1 = display_linear_to_cielab_d65(state1)
   lab2 = display_linear_to_cielab_d65(state2)

   L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
   L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

   C1 = np.sqrt(a1 * a1 + b1 * b1)
   C2 = np.sqrt(a2 * a2 + b2 * b2)
   C_bar = 0.5 * (C1 + C2)
   C_bar7 = np.power(C_bar, 7.0)
   G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7)))

   a1p = (1.0 + G) * a1
   a2p = (1.0 + G) * a2
   C1p = np.sqrt(a1p * a1p + b1 * b1)
   C2p = np.sqrt(a2p * a2p + b2 * b2)

   h1p = np.mod(np.degrees(np.arctan2(b1, a1p)), 360.0)
   h2p = np.mod(np.degrees(np.arctan2(b2, a2p)), 360.0)
   h1p = np.where((a1p == 0.0) & (b1 == 0.0), 0.0, h1p)
   h2p = np.where((a2p == 0.0) & (b2 == 0.0), 0.0, h2p)

   dLp = L2 - L1
   dCp = C2p - C1p

   prod_C = C1p * C2p
   dh = h2p - h1p
   dhp = np.where(prod_C == 0.0, 0.0,
                  np.where(np.abs(dh) <= 180.0, dh,
                           np.where(dh > 180.0, dh - 360.0, dh + 360.0)))
   dHp = 2.0 * np.sqrt(prod_C) * np.sin(np.radians(0.5 * dhp))

   L_barp = 0.5 * (L1 + L2)
   C_barp = 0.5 * (C1p + C2p)
   h_sum = h1p + h2p
   h_barp = np.where(prod_C == 0.0, h_sum,
                     np.where(np.abs(h1p - h2p) <= 180.0, 0.5 * h_sum,
                              np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0))))

   T = (1.0
        - 0.17 * np.cos(np.radians(h_barp - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_barp))
        + 0.32 * np.cos(np.radians(3.0 * h_barp + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_barp - 63.0)))

   d_theta = 30.0 * np.exp(-(((h_barp - 275.0) / 25.0) ** 2))
   C_barp7 = np.power(C_barp, 7.0)
   R_C = 2.0 * np.sqrt(C_barp7 / (C_barp7 + 25.0 ** 7))

   L_term = (L_barp - 50.0) ** 2
   S_L = 1.0 + (0.015 * L_term) / np.sqrt(20.0 + L_term)
   S_C = 1.0 + 0.045 * C_barp
   S_H = 1.0 + 0.015 * C_barp * T
   R_T = -np.sin(np.radians(2.0 * d_theta)) * R_C

   tL = dLp / (kL * S_L)
   tC = dCp / (kC * S_C)
   tH = dHp / (kH * S_H)
   return np.sqrt(np.maximum(tL * tL + tC * tC + tH * tH + R_T * tC * tH, 0.0))


# ==============================================================================
# ۲. تبدیل OKLab/OKLCh و محاسبه دقیق مرز گاموت Rec.709 (C_max(L, h))
# ==============================================================================
def linear_state_to_oklab(state: DisplayImageState) -> np.ndarray:
   if state.transfer_state != "display_linear_rec709":
       raise ValueError("ورودی OKLab باید در وضعیت display_linear_rec709 باشد.")
   lms = np.tensordot(state.rgb, _M_RGB_TO_LMS.T, axes=([-1], [0]))
   return np.tensordot(np.cbrt(lms), _M_LMS_TO_OKLAB.T, axes=([-1], [0])).astype(np.float32)


def oklab_to_linear_rgb(oklab: np.ndarray) -> np.ndarray:
   lms_cbrt = np.tensordot(oklab, _M_OKLAB_TO_LMS_CBRT.T, axes=([-1], [0]))
   return np.tensordot(lms_cbrt * lms_cbrt * lms_cbrt, _M_LMS_TO_RGB.T, axes=([-1], [0])).astype(np.float32)


def oklab_to_oklch(oklab: np.ndarray) -> np.ndarray:
   L, a, b = oklab[..., 0], oklab[..., 1], oklab[..., 2]
   C = np.sqrt(a * a + b * b)
   h = np.mod(np.degrees(np.arctan2(b, a)), 360.0)
   return np.stack([L, C, h], axis=-1).astype(np.float32)


def oklch_to_oklab(oklch: np.ndarray) -> np.ndarray:
   L, C, h_rad = oklch[..., 0], oklch[..., 1], np.radians(oklch[..., 2])
   return np.stack([L, C * np.cos(h_rad), C * np.sin(h_rad)], axis=-1).astype(np.float32)


def compute_rec709_cmax_for_lh(L: np.ndarray, h_deg: np.ndarray, iters: int = 10) -> np.ndarray:
   """
   محاسبه حداکثر کرومای مجاز داخل گاموت Rec.709 (C_max(L, h)) با جستجوی دودویی برداری روی CPU.
   پشتوانه ریاضی حذف آستانه‌های ثابت و رفع تناقض آشکارساز NEON.
   """
   L_c = np.clip(L.astype(np.float32, copy=False), 1e-4, 1.0 - 1e-4)
   h_rad = np.radians(h_deg.astype(np.float32, copy=False))
   cos_h = np.cos(h_rad)
   sin_h = np.sin(h_rad)

   c_lo = np.zeros_like(L_c)
   c_hi = np.full_like(L_c, 0.35)  # کران بالای مطمئن برای تمام فام‌های Rec.709 در OKLCh

   for _ in range(iters):
       c_mid = 0.5 * (c_lo + c_hi)
       lab = np.stack([L_c, c_mid * cos_h, c_mid * sin_h], axis=-1)
       rgb = oklab_to_linear_rgb(lab)
       inside = (np.min(rgb, axis=-1) >= 0.0) & (np.max(rgb, axis=-1) <= 1.0)
       c_lo = np.where(inside, c_mid, c_lo)
       c_hi = np.where(inside, c_hi, c_mid)
   return c_lo


# ==============================================================================
# ۳. ماسک‌های حفاظتی اجباری و سیاست ژانر
# ==============================================================================
@dataclass
class ProtectionBundle:
   """بسته اجباری حفاظت معنایی؛ نبود ماسک تأییدشده مانع تغییر خودکار رنگ می‌شود."""
   skin_mask: Optional[np.ndarray] = None
   product_mask: Optional[np.ndarray] = None
   logo_mask: Optional[np.ndarray] = None
   brand_color_mask: Optional[np.ndarray] = None
   intentional_emissive_mask: Optional[np.ndarray] = None
   verified: bool = False

   def combined_mask(self, shape_hw: Tuple[int, int]) -> np.ndarray:
       if not self.verified:
           raise MissingProtectionMaskError("ProtectionBundle تأیید نشده است؛ اعمال تغییر رنگی مسدود شد.")
       acc = np.zeros(shape_hw, dtype=np.float32)
       for m in (self.skin_mask, self.product_mask, self.logo_mask,
                 self.brand_color_mask, self.intentional_emissive_mask):
           if m is not None:
               acc = np.maximum(acc, np.clip(m.astype(np.float32), 0.0, 1.0))
       return acc


@dataclass(frozen=True)
class GenreAdvisoryProfile:
   name: str
   gamut_wall_crel_thresh: float     # آستانه یکسان برای آشکارساز فشار گاموتی و عملگر نرم
   gamut_pressure_ratio_advisory: float
   expected_l_spread_min: float
   allow_high_key_pastel: bool = False
   allow_intentional_neon: bool = False
   allow_fog_haze: bool = False


GENRE_PROFILES: Dict[str, GenreAdvisoryProfile] = {
   "luxury":            GenreAdvisoryProfile("luxury", 0.92, 0.015, 0.45),
   "interview":         GenreAdvisoryProfile("interview", 0.94, 0.015, 0.42),
   "industrial":        GenreAdvisoryProfile("industrial", 0.94, 0.020, 0.48),
   "kids_pastel":       GenreAdvisoryProfile("kids_pastel", 0.97, 0.030, 0.28, allow_high_key_pastel=True),
   "cyberpunk_neon":    GenreAdvisoryProfile("cyberpunk_neon", 0.995, 0.250, 0.40, allow_intentional_neon=True),
   "foggy_atmospheric": GenreAdvisoryProfile("foggy_atmospheric", 0.95, 0.020, 0.20, allow_fog_haze=True),
}


# ==============================================================================
# ۴. آشکارساز مشورتی هم‌تراز با عملگر اصلاح (رفع کامل تناقض L=0.75, C=0.19, h=140)
# ==============================================================================
def diagnose_perceptual_advisory(linear_state: DisplayImageState,
                                genre: str = "interview",
                                protection: Optional[ProtectionBundle] = None) -> Dict[str, object]:
   """
   آشکارساز کاملاً مشورتی (ADVISORY_ONLY).
   هیچ رنگ سالمی صرفاً به‌خاطر اشباع زیاد معیوب فرض نمی‌شود؛
   فشار نئونی نیازمند هم‌زمانی فشار دیواره گاموت (C_rel) + افت بافت/بریدگی کانال + خارج از ماسک حفاظتی است.
   """
   profile = GENRE_PROFILES[genre]
   oklab = linear_state_to_oklab(linear_state)
   oklch = oklab_to_oklch(oklab)
   L, C, h = oklch[..., 0], oklch[..., 1], oklch[..., 2]
   rgb = linear_state.rgb

   # محاسبه دقیق کرومای نسبی نسبت به مرز گاموت Rec.709
   c_max = compute_rec709_cmax_for_lh(L, h, iters=10)
   c_rel = C / (c_max + 1e-5)

   # شاخص بافت موضعی برای تفکیک سطح سالم پررنگ از ناحیه تخت/بریده‌شده روی دیواره گاموت
   gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
   gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
   grad_l = np.sqrt(gx * gx + gy * gy)

   channel_wall = (np.min(rgb, axis=-1) <= 0.008) | (np.max(rgb, axis=-1) >= 0.985)
   texture_collapsed = grad_l < 0.012

   if protection is not None and protection.verified:
       unprotected = protection.combined_mask(L.shape) < 0.5
       semantic_eval_status = "ASSESSED_WITH_VERIFIED_MASKS"
   else:
       unprotected = np.ones(L.shape, dtype=bool)
       semantic_eval_status = "NOT_ASSESSED_NO_VERIFIED_PROTECTION_MASKS"

   gamut_pressure_mask = (
       (c_rel >= profile.gamut_wall_crel_thresh)
       & (channel_wall & texture_collapsed)
       & unprotected
   )
   gamut_pressure_ratio = float(np.mean(gamut_pressure_mask))

   l02, l05, l25, l50, l75, l95 = np.percentile(L, [2, 5, 25, 50, 75, 95])
   l_spread = float(l95 - l05)
   mid_spread = float(l75 - l25)
   c50 = float(np.percentile(C, 50))

   # بررسی محافظت از سایه‌های پوست (مثلاً پوست تیره فیتزپاتریک V-VI) در ارزیابی کدری سایه
   shadow_eval_mask = (L < 0.25) & unprotected
   shadow_mean_c = float(np.mean(C[shadow_eval_mask])) if np.any(shadow_eval_mask) else 0.0

   # تفکیک High-Key پاستلی و صحنه مه‌آلود از FLAT/MUDDY
   is_high_key_signature = (l05 >= 0.22 and l50 >= 0.62)
   flat_advisory = (
       (l_spread < profile.expected_l_spread_min)
       and not profile.allow_fog_haze
       and not (profile.allow_high_key_pastel and is_high_key_signature)
   )
   muddy_advisory = (
       ((mid_spread < 0.20 and c50 < 0.035) or (shadow_mean_c > 0.048 and c50 < 0.045))
       and not profile.allow_fog_haze
       and not (profile.allow_high_key_pastel and is_high_key_signature)
   )
   neon_pressure_advisory = (
       (gamut_pressure_ratio > profile.gamut_pressure_ratio_advisory)
       and not profile.allow_intentional_neon
   )

   return {
       "role": "ADVISORY_ONLY",
       "auto_modify_allowed": False,
       "genre": genre,
       "semantic_eval_status": semantic_eval_status,
       "metrics": {
           "L_spread_95_05": l_spread,
           "L_mid_spread_75_25": mid_spread,
           "L_p05": float(l05),
           "L_p50": float(l50),
           "C_rel_p95": float(np.percentile(c_rel, 95)),
           "gamut_pressure_ratio": gamut_pressure_ratio,
           "shadow_unprotected_mean_C": shadow_mean_c,
       },
       "advisory_flags": {
           "FLAT_ADVISORY": bool(flat_advisory),
           "MUDDY_ADVISORY": bool(muddy_advisory),
           "GAMUT_PRESSURE_NEON_ADVISORY": bool(neon_pressure_advisory),
       },
   }


def compress_gamut_wall_chroma_optional(linear_state: DisplayImageState,
                                       protection: ProtectionBundle,
                                       genre: str = "interview",
                                       crel_cap: float = 0.96) -> DisplayImageState:
   """
   عملگر اختیاری کاملاً هم‌تراز با آشکارساز:
   دقیقاً از همان آستانه profile.gamut_wall_crel_thresh روی C_rel استفاده می‌کند
   و بدون ProtectionBundle تأییدشده اجرا نمی‌شود.
   """
   profile = GENRE_PROFILES[genre]
   if profile.allow_intentional_neon:
       return linear_state

   prot_w = protection.combined_mask(linear_state.rgb.shape[:2])
   oklch = oklab_to_oklch(linear_state_to_oklab(linear_state))
   L, C, h = oklch[..., 0], oklch[..., 1], oklch[..., 2]

   c_max = compute_rec709_cmax_for_lh(L, h, iters=10)
   c_rel = C / (c_max + 1e-5)
   knee = profile.gamut_wall_crel_thresh
   cap = max(crel_cap, knee + 0.01)

   # فشرده‌سازی نرم فقط برای پیکسل‌های بالای knee (هم‌تراز با آشکارساز) و خارج از ماسک حفاظتی
   over = c_rel > knee
   t = np.where(over, (c_rel - knee) / max(1.0 - knee, 1e-4), 0.0)
   compressed_crel = knee + (cap - knee) * (t / (1.0 + t))
   target_crel = np.where(over, compressed_crel, c_rel)

   # اعمال حفاظت اجباری روی پوست، محصول، لوگو، رنگ برند و نور عمدی
   blended_crel = prot_w * c_rel + (1.0 - prot_w) * target_crel
   out_oklch = oklch.copy()
   out_oklch[..., 1] = blended_crel * c_max

   out_rgb = np.clip(oklab_to_linear_rgb(oklch_to_oklab(out_oklch)), 0.0, 1.0)
   return DisplayImageState(
       rgb=out_rgb,
       transfer_state="display_linear_rec709",
       display_spec=linear_state.display_spec,
       provenance_log=linear_state.provenance_log + [f"OPTIONAL_GAMUT_WALL_COMPRESS(genre={genre}, knee={knee})"],
   )


# ==============================================================================
# ۵. تحلیل پالت سه‌محوره (مساحت، وزن کروما، اهمیت معنایی) + پایداری زمانی فریم‌به‌فریم
# ==============================================================================
MATSUDA_TEMPLATES: Dict[str, List[Tuple[float, float]]] = {
   "i_monochromatic": [(0.0, 9.0)],
   "V_analogous":     [(0.0, 46.8)],
   "I_complementary": [(0.0, 9.0), (180.0, 9.0)],
   "Y_split_comp":    [(0.0, 46.8), (180.0, 9.0)],
   "L_orthogonal":    [(0.0, 9.0), (90.0, 39.6)],
   "T_half_wheel":    [(0.0, 90.0)],
   "X_wide_comp":     [(0.0, 46.8), (180.0, 46.8)],
}


def _circ_dist(h1: np.ndarray, h2: float) -> np.ndarray:
   d = np.abs(h1 - h2)
   return np.minimum(d, 360.0 - d)


class TemporalPaletteTracker:
   """
   ردیاب پایدار زمانی برای تحلیل پالت سه‌محوره در طول یک پلان:
     - EMA روی هیستوگرام‌های مساحت، کروما و معنایی
     - هیسترزیس تغییر الگو برای جلوگیری از پرش فریم‌به‌فریم
     - محدودسازی سرعت تغییر زاویه alpha
   """
   def __init__(self,
                ema_alpha: float = 0.20,
                template_hysteresis_deg: float = 3.5,
                max_alpha_step_deg: float = 4.0,
                chroma_min: float = 0.025):
       self.ema_alpha = ema_alpha
       self.hysteresis = template_hysteresis_deg
       self.max_alpha_step = max_alpha_step_deg
       self.chroma_min = chroma_min
       self.reset()

   def reset(self):
       self._ema_area_hist: Optional[np.ndarray] = None
       self._ema_chroma_hist: Optional[np.ndarray] = None
       self._ema_sem_hist: Optional[np.ndarray] = None
       self._ema_achromatic_area: Optional[float] = None
       self._prev_template: Optional[str] = None
       self._prev_alpha_deg: Optional[float] = None

   def _fit_matsuda(self, hist: np.ndarray, complexity_penalty: float = 0.04) -> Tuple[str, float, float]:
       bin_centers = np.arange(2.5, 360.0, 5.0, dtype=np.float32)
       total_w = float(np.sum(hist)) + 1e-6

       scores: Dict[str, Tuple[float, float, float]] = {}
       for name, sectors in MATSUDA_TEMPLATES.items():
           cov = sum(2.0 * hw for _, hw in sectors)
           pen = complexity_penalty * cov
           best_t_score, best_t_raw, best_t_alpha = 1e9, 1e9, 0.0
           for alpha in range(0, 360, 5):
               min_d = np.full(bin_centers.shape, 180.0, dtype=np.float32)
               for off, hw in sectors:
                   d = np.maximum(0.0, _circ_dist(bin_centers, (alpha + off) % 360.0) - hw)
                   min_d = np.minimum(min_d, d)
               raw = float(np.sum(hist * min_d) / total_w)
               sc = raw + pen
               if sc < best_t_score:
                   best_t_score, best_t_raw, best_t_alpha = sc, raw, float(alpha)
           scores[name] = (best_t_score, best_t_raw, best_t_alpha)

       cand_name = min(scores, key=lambda k: scores[k][0])
       cand_score, cand_raw, cand_alpha = scores[cand_name]

       # هیسترزیس برای جلوگیری از نوسان بین دو الگو در فریم‌های متوالی
       if self._prev_template is not None and self._prev_template in scores:
           prev_score, prev_raw, prev_alpha = scores[self._prev_template]
           if (prev_score - cand_score) < self.hysteresis:
               cand_name, cand_raw, cand_alpha = self._prev_template, prev_raw, prev_alpha

       # محدودسازی نرخ تغییر زاویه alpha روی دایره
       if self._prev_alpha_deg is not None:
           diff = ((cand_alpha - self._prev_alpha_deg + 180.0) % 360.0) - 180.0
           diff = float(np.clip(diff, -self.max_alpha_step, self.max_alpha_step))
           cand_alpha = (self._prev_alpha_deg + diff) % 360.0

       self._prev_template = cand_name
       self._prev_alpha_deg = cand_alpha
       return cand_name, cand_alpha, cand_raw

   @staticmethod
   def _extract_top_bins(hist: np.ndarray, top_k: int = 4) -> List[Dict[str, float]]:
       total = float(np.sum(hist))
       if total <= 1e-6:
           return []
       bin_centers = np.arange(2.5, 360.0, 5.0, dtype=np.float32)
       idx = np.argsort(hist)[::-1][:top_k]
       return [{"hue_deg": float(bin_centers[i]), "share": float(hist[i] / total)} for i in idx if hist[i] > 0]

   def update(self,
              linear_state: DisplayImageState,
              semantic_weight_map: Optional[np.ndarray] = None) -> Dict[str, object]:
       oklch = oklab_to_oklch(linear_state_to_oklab(linear_state))
       C, h = oklch[..., 1], oklch[..., 2]
       chromatic = C >= self.chroma_min
       achromatic_area = float(np.mean(~chromatic))

       area_h, _ = np.histogram(h[chromatic], bins=72, range=(0.0, 360.0))
       area_h = area_h.astype(np.float32) / max(h.size, 1)

       chroma_h, _ = np.histogram(h[chromatic], bins=72, range=(0.0, 360.0), weights=C[chromatic])
       chroma_h = chroma_h.astype(np.float32)
       if np.sum(chroma_h) > 1e-6:
           chroma_h /= float(np.sum(chroma_h))

       # به‌روزرسانی EMA برای پایداری زمانی
       a = self.ema_alpha
       if self._ema_area_hist is None:
           self._ema_area_hist = area_h
           self._ema_chroma_hist = chroma_h
           self._ema_achromatic_area = achromatic_area
       else:
           self._ema_area_hist = (1.0 - a) * self._ema_area_hist + a * area_h
           self._ema_chroma_hist = (1.0 - a) * self._ema_chroma_hist + a * chroma_h
           self._ema_achromatic_area = (1.0 - a) * self._ema_achromatic_area + a * achromatic_area

       # محور سوم: پالت با وزن اهمیت معنایی (در نبود نقشه معنایی صراحتاً NOT_ASSESSED)
       if semantic_weight_map is not None:
           sem_w = np.clip(semantic_weight_map.astype(np.float32), 0.0, None)
           sem_h, _ = np.histogram(h[chromatic], bins=72, range=(0.0, 360.0), weights=(C * sem_w)[chromatic])
           sem_h = sem_h.astype(np.float32)
           if np.sum(sem_h) > 1e-6:
               sem_h /= float(np.sum(sem_h))
           self._ema_sem_hist = sem_h if self._ema_sem_hist is None else (1.0 - a) * self._ema_sem_hist + a * sem_h
           sem_report = {
               "status": "ASSESSED",
               "top_hues": self._extract_top_bins(self._ema_sem_hist),
           }
       else:
           sem_report = {"status": "NOT_ASSESSED", "top_hues": None}

       template, alpha_deg, harm_err = self._fit_matsuda(self._ema_chroma_hist)

       return {
           "role": "ADVISORY_ONLY",
           "auto_modify_allowed": False,
           "achromatic_area_share": float(self._ema_achromatic_area),
           "area_palette": self._extract_top_bins(self._ema_area_hist),
           "chroma_weighted_palette": self._extract_top_bins(self._ema_chroma_hist),
           "semantic_weighted_palette": sem_report,
           "harmony_advisory": {
               "best_template": template,
               "alpha_deg": float(alpha_deg),
               "harmony_error_deg": float(harm_err),
           },
       }


