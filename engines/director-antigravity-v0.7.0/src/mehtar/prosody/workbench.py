"""Offline self-contained RTL Persian HTML review workbench for Phase 4 Prosody."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_prosody_workbench_html(
    *,
    prosody_summary: dict[str, Any],
    review_items: list[dict[str, Any]],
    editorial_cues: list[dict[str, Any]],
    benchmark: dict[str, Any],
    out_path: Path,
) -> None:
    """Write offline RTL Persian HTML workbench with zero external URLs."""
    payload = {
        "engine_version": prosody_summary["engine_version"],
        "sources": list(prosody_summary["by_source"].keys()),
        "by_source": prosody_summary["by_source"],
        "review_items": review_items,
        "editorial_cues": editorial_cues,
        "benchmark": benchmark,
    }
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    html = f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>میز بازبینی ریتم گفتار و پروسودی مهتر — فاز ۴ (v0.4.0)</title>
<style>
  :root {{
    --bg:#0f131a; --card:#171d27; --card2:#1f2735; --border:#2b364a;
    --text:#eef2f7; --muted:#9aa7bd; --pink:#f8c8dc; --blue:#bfe9ff; --lilac:#d9c7fa; --ivory:#fff8ed;
    --warn:#f5b971; --ok:#7be495; --bad:#ff8a8a;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:18px; background:var(--bg); color:var(--text); font-family:system-ui,-apple-system,Tahoma,sans-serif; line-height:1.6; }}
  header {{ background:linear-gradient(135deg,#1b2332,#231d2f); border:1px solid var(--border); border-radius:14px; padding:16px 20px; margin-bottom:16px; display:flex; flex-wrap:wrap; justify-content:space-between; gap:12px; align-items:center; }}
  h1 {{ margin:0 0 4px; font-size:20px; color:var(--ivory); }}
  .sub {{ font-size:12.5px; color:var(--muted); }}
  button, select, input {{ font-family:inherit; font-size:13px; border-radius:8px; border:1px solid var(--border); background:var(--card2); color:var(--text); padding:6px 10px; }}
  button {{ cursor:pointer; font-weight:600; }}
  button.primary {{ background:#2c4a63; border-color:var(--blue); color:var(--ivory); }}
  .tabs {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:14px; }}
  .tab.active {{ background:#2a3950; border-color:var(--blue); color:var(--ivory); }}
  .panel {{ display:none; }} .panel.active {{ display:block; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px 16px; margin-bottom:12px; }}
  .grid4 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:9px; margin-bottom:10px; }}
  .grid2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:12px; }}
  .stat {{ background:var(--card2); border:1px solid var(--border); border-radius:10px; padding:9px 12px; }}
  .stat .k {{ font-size:11.5px; color:var(--muted); }} .stat .v {{ font-size:16px; font-weight:700; color:var(--ivory); margin-top:2px; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; border:1px solid var(--border); background:var(--card2); color:var(--blue); margin-inline-start:4px; }}
  .badge.warn {{ color:var(--warn); border-color:#6b4e27; }}
  .badge.ok {{ color:var(--ok); border-color:#2f6340; }}
  .badge.pink {{ color:var(--pink); border-color:#663d51; }}
  .badge.lilac {{ color:var(--lilac); border-color:#4b3f6b; }}
  .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; direction:ltr; display:inline-block; }}
  .hint {{ background:#1e2430; border-right:3px solid var(--warn); padding:9px 13px; border-radius:8px; margin-bottom:12px; font-size:12.5px; color:#e9d7bf; }}
  .filters {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:10px; align-items:center; }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; }}
  th, td {{ border-bottom:1px solid var(--border); padding:7px 7px; text-align:right; vertical-align:top; }}
  .chart-img {{ width:100%; border-radius:8px; border:1px solid var(--border); display:block; margin-top:8px; }}
  audio {{ width:210px; height:32px; max-width:100%; }}
  audio.full {{ width:100%; height:36px; margin:6px 0 4px; }}
  .scroll-x {{ overflow-x:auto; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>میز بازبینی ریتم گفتار و پروسودی مهتر — فاز ۴ (v0.4.0)</h1>
    <div class="sub">صرفاً صوتی و مشاهده‌ای | بدون متن ASR تأییدنشده | بدون انتخاب برداشت یا کات | گوینده همیشه <span class="mono">UNKNOWN</span> | آفلاین و محلی</div>
  </div>
  <div>
    <button class="primary" onclick="exportCSV()">خروجی prosody_ground_truth_review.csv</button>
    <button onclick="clearSaved()">پاک‌کردن پیش‌نویس</button>
  </div>
</header>

<div class="hint">
  هشدار صداقت فنی: صدای بلند لزوماً تأکید معنایی نیست و تغییر زیر و بمی (<span class="mono">F0</span>) دلیل قطعی احساس یا نیت گوینده تلقی نمی‌شود.
  تمام نرمال‌سازی‌ها نسبت به سطح طبیعی <strong>همان کلیپ</strong> انجام شده‌اند.
  مقادیر <span class="mono">F0</span> نامعتبر، نویز، تداخل احتمالی، لبه‌های مشکوک VAD و صداهای نامشخص با برچسب <span class="mono">UNKNOWN</span> قرنطینه شده‌اند.
  نمونه‌های کنترل بدون رویداد (<span class="mono">control_negative</span>) برای سنجش منصفانهٔ <span class="mono">TN/FP</span> در جدول بازبینی گنجانده شده‌اند.
</div>

<div class="tabs">
  <button class="tab active" data-tab="overview">۱. نمودارها و صوت کامل راش‌ها</button>
  <button class="tab" data-tab="review">۲. بازبینی انسانی رویدادها / UNKNOWN / کنترل‌ها</button>
  <button class="tab" data-tab="cues">۳. کاندیداهای غیرمخرب تدوین (اعمال‌نشده)</button>
  <button class="tab" data-tab="bench">۴. بنچمارک و محدودیت‌ها</button>
</div>

<div id="tab-overview" class="panel active"></div>
<div id="tab-review" class="panel"></div>
<div id="tab-cues" class="panel"></div>
<div id="tab-bench" class="panel"></div>

<script>
const DATA = {safe_json};
const STORE_KEY = "mehtar_phase4_prosody_review_v1";
let state = {{}};
try {{ state = JSON.parse(localStorage.getItem(STORE_KEY) || "{{}}"); }} catch (_) {{ state = {{}}; }}

function esc(s) {{ return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;"); }}
function save(id, field, val) {{
  if (!state[id]) state[id] = {{}};
  state[id][field] = val;
  try {{ localStorage.setItem(STORE_KEY, JSON.stringify(state)); }} catch (_) {{}}
}}

document.querySelectorAll(".tab").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
  }});
}});

function badgeClass(cat) {{
  if (cat === "emphasis") return "pink";
  if (cat === "unknown_quarantine") return "warn";
  if (cat === "control_negative") return "ok";
  if (cat === "editorial_cue") return "lilac";
  return "";
}}

function renderOverview() {{
  const host = document.getElementById("tab-overview");
  let html = "";
  DATA.sources.forEach(sid => {{
    const s = DATA.by_source[sid];
    const b = s.baseline;
    const c = s.counts;
    html += `<div class="card">
      <h3>${{esc(sid)}}
        <span class="badge mono">${{s.duration_sec.toFixed(2)}}s</span>
        <span class="badge mono">${{esc(s.fps_rational || "N/A")}} fps</span>
        <span class="badge pink">اوج تأکید صوتی: ${{c.emphasis_peaks}}</span>
        <span class="badge warn">UNKNOWN: ${{c.unknown_quarantine}}</span>
        <span class="badge ok">کنترل: ${{c.control_windows}}</span>
      </h3>
      <div class="grid4">
        <div class="stat"><div class="k">میانه RMS گفتار (dBFS)</div><div class="v mono">${{b.voiced_rms_median_dbfs}}</div></div>
        <div class="stat"><div class="k">کف نویز P15 (dBFS) / SNR</div><div class="v mono">${{b.noise_floor_dbfs_p15}} / ${{b.snr_estimate_db}} dB</div></div>
        <div class="stat"><div class="k">میانه F0 معتبر (Hz) / IQR</div><div class="v mono">${{b.f0_median_hz ?? "UNKNOWN"}} / ${{b.f0_iqr_hz ?? "—"}}</div></div>
        <div class="stat"><div class="k">نسبت F0 معتبر / پرش ردشده</div><div class="v mono">${{(b.valid_f0_ratio_in_active * 100).toFixed(1)}}% / ${{b.octave_jump_rejected_frames}}</div></div>
        <div class="stat"><div class="k">نرخ تقریبی ضربه/ثانیه گفتار</div><div class="v mono">${{b.median_onset_rate_per_voiced_sec ?? "—"}}</div></div>
        <div class="stat"><div class="k">ضربه هجایی / مکث / عبارت</div><div class="v mono">${{c.beats}} / ${{c.pauses}} / ${{c.phrase_boundaries}}</div></div>
      </div>
      <div class="sub">صوت کامل ۱۶ کیلوهرتز مونو (مرجع نگاشت زمان PTS اصلی):</div>
      <audio class="full" controls preload="none" src="${{esc(s.full_audio_rel)}}"></audio>
      <img class="chart-img" loading="lazy" src="${{esc(s.plot_rel)}}" alt="${{esc(sid)}} prosody chart" />
    </div>`;
  }});
  host.innerHTML = html;
}}

let activeSource = "ALL";
let activeCat = "ALL";

function renderReview() {{
  const host = document.getElementById("tab-review");
  const filtered = DATA.review_items.filter(it =>
    (activeSource === "ALL" || it.source_id === activeSource) &&
    (activeCat === "ALL" || it.category === activeCat)
  );
  let html = `<div class="card">
    <div class="filters">
      <strong>فیلتر:</strong>
      <select onchange="activeSource=this.value;renderReview()">
        <option value="ALL" ${{activeSource==="ALL"?"selected":""}}>همهٔ راش‌ها</option>
        ${{DATA.sources.map(sid => `<option value="${{esc(sid)}}" ${{activeSource===sid?"selected":""}}>${{esc(sid)}}</option>`).join("")}}
      </select>
      <select onchange="activeCat=this.value;renderReview()">
        <option value="ALL" ${{activeCat==="ALL"?"selected":""}}>همهٔ دسته‌ها (${{DATA.review_items.length}})</option>
        <option value="emphasis" ${{activeCat==="emphasis"?"selected":""}}>اوج تأکید صوتی</option>
        <option value="rhythm" ${{activeCat==="rhythm"?"selected":""}}>ریتم / مکث / عبارت / تنفس</option>
        <option value="unknown_quarantine" ${{activeCat==="unknown_quarantine"?"selected":""}}>قرنطینه UNKNOWN</option>
        <option value="control_negative" ${{activeCat==="control_negative"?"selected":""}}>کنترل بدون رویداد</option>
      </select>
      <span class="badge mono">${{filtered.length}} / ${{DATA.review_items.length}} نمونه</span>
    </div>
    <div class="scroll-x"><table><thead><tr>
      <th>شناسه</th><th>راش</th><th>دسته / نوع</th><th>فریم / زمان</th><th>اعتماد</th><th>صوت شاهد</th><th>رأی انسانی</th><th>شروع(ms)</th><th>پایان(ms)</th><th>یادداشت</th>
    </tr></thead><tbody>`;
  filtered.forEach(it => {{
    const st = state[it.event_id] || {{}};
    html += `<tr>
      <td class="mono">${{esc(it.event_id)}}</td>
      <td>${{esc(it.source_id)}}</td>
      <td><span class="badge ${{badgeClass(it.category)}}">${{esc(it.event_type)}}</span><div class="sub mono">${{esc(it.category)}} | speaker=${{esc(it.speaker_label)}}</div></td>
      <td class="mono">f${{it.start_frame}}–f${{it.end_frame_exclusive}}<br/>${{it.start_sec.toFixed(3)}}–${{it.end_sec.toFixed(3)}}s</td>
      <td class="mono">${{it.confidence ?? "null"}}</td>
      <td>${{it.audio_evidence_rel ? `<audio controls preload="none" src="${{esc(it.audio_evidence_rel)}}"></audio>` : "—"}}</td>
      <td><select onchange="save('${{it.event_id}}','human_verdict',this.value)">
        ${{["","TRUE_POSITIVE","FALSE_POSITIVE","FALSE_NEGATIVE","TRUE_NEGATIVE","UNCERTAIN"].map(o => `<option value="${{o}}" ${{(st.human_verdict||"")===o?"selected":""}}>${{o||"—"}}</option>`).join("")}}
      </select></td>
      <td><input type="number" style="width:76px" placeholder="${{Math.round(it.start_sec*1000)}}" value="${{esc(st.human_start_ms_verified||"")}}" oninput="save('${{it.event_id}}','human_start_ms_verified',this.value)"/></td>
      <td><input type="number" style="width:76px" placeholder="${{Math.round(it.end_sec*1000)}}" value="${{esc(st.human_end_ms_verified||"")}}" oninput="save('${{it.event_id}}','human_end_ms_verified',this.value)"/></td>
      <td><input type="text" style="width:125px" value="${{esc(st.notes||"")}}" oninput="save('${{it.event_id}}','notes',this.value)"/></td>
    </tr>`;
  }});
  html += `</tbody></table></div></div>`;
  host.innerHTML = html;
}}

function renderCues() {{
  const host = document.getElementById("tab-cues");
  let html = `<div class="card">
    <h3>کاندیداهای زمان‌بندی غیرمخرب (${{DATA.editorial_cues.length}}) <span class="badge warn">applied: false</span></h3>
    <div class="sub">هیچ تایپوگرافی، انیمیشن، ساند افکت یا کاتی اعمال نشده است. همگام‌سازی SFX پیشنهادی روی اوج انرژی (<span class="mono">peak_sec</span>) تنظیم شده است.</div>
    <div class="scroll-x"><table><thead><tr>
      <th>شناسه</th><th>راش</th><th>نوع پیشنهاد</th><th>فریم / زمان</th><th>PTS</th><th>اعتماد</th><th>وضعیت اجرا</th><th>جزئیات</th>
    </tr></thead><tbody>`;
  DATA.editorial_cues.forEach(c => {{
    html += `<tr>
      <td class="mono">${{esc(c.event_id)}}</td>
      <td>${{esc(c.source_id)}}</td>
      <td><span class="badge lilac">${{esc(c.event_type)}}</span></td>
      <td class="mono">f${{c.start_frame}}–f${{c.end_frame_exclusive}} (${{c.start_sec.toFixed(3)}}–${{c.end_sec.toFixed(3)}}s)</td>
      <td class="mono">${{c.start_pts}}–${{c.end_pts}}</td>
      <td class="mono">${{c.confidence ?? "null"}}</td>
      <td><span class="badge ok">applied=${{String(c.applied)}}</span></td>
      <td class="mono" style="font-size:11px;max-width:260px;word-break:break-word;">${{esc(JSON.stringify(c.details))}}</td>
    </tr>`;
  }});
  html += `</tbody></table></div></div>`;
  host.innerHTML = html;
}}

function renderBench() {{
  const host = document.getElementById("tab-bench");
  const bm = DATA.benchmark;
  host.innerHTML = `<div class="grid2">
    <div class="card"><h3>خلاصهٔ اجرا و سخت‌افزار</h3><pre class="mono" style="white-space:pre-wrap;font-size:11.5px;">${{esc(JSON.stringify({{
      engine_version: bm.engine_version,
      execution_mode: bm.execution_mode,
      total_audio_duration_sec: bm.total_audio_duration_sec,
      total_wall_sec: bm.total_wall_sec,
      total_cpu_sec: bm.total_cpu_sec,
      overall_rtf: bm.overall_rtf,
      peak_rss_mb: bm.peak_rss_mb,
      packages: bm.packages,
      host_profile: bm.host_profile
    }}, null, 2))}}</pre></div>
    <div class="card"><h3>شاخص‌های NOT_ASSESSED تا تأیید انسانی</h3><pre class="mono" style="white-space:pre-wrap;font-size:11.5px;">${{esc(JSON.stringify(bm.not_assessed_metrics, null, 2))}}</pre></div>
  </div>`;
}}

function csvCell(v) {{ return '"' + String(v ?? "").replace(/"/g,'""') + '"'; }}
function exportCSV() {{
  const cols = ["event_id","source_id","category","event_type","start_sec","end_sec","start_frame","end_frame_exclusive","speaker_label","confidence","audio_evidence_rel","human_verdict","human_start_ms_verified","human_end_ms_verified","notes"];
  const lines = [cols.map(csvCell).join(",")];
  DATA.review_items.forEach(it => {{
    const st = state[it.event_id] || {{}};
    lines.push([it.event_id, it.source_id, it.category, it.event_type, it.start_sec, it.end_sec, it.start_frame, it.end_frame_exclusive, it.speaker_label, it.confidence ?? "", it.audio_evidence_rel || "", st.human_verdict||"", st.human_start_ms_verified||"", st.human_end_ms_verified||"", st.notes||""].map(csvCell).join(","));
  }});
  const blob = new Blob(["\\uFEFF" + lines.join("\\r\\n")], {{type:"text/csv;charset=utf-8"}});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "prosody_ground_truth_review.csv"; a.click();
}}
function clearSaved() {{ if (confirm("پیش‌نویس‌ها پاک شوند؟")) {{ localStorage.removeItem(STORE_KEY); state={{}}; renderReview(); }} }}

renderOverview(); renderReview(); renderCues(); renderBench();
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
