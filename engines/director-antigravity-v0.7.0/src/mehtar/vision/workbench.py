"""Offline self-contained RTL Persian HTML review workbench for Phase 3 Performance Vision."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_vision_workbench_html(
    *,
    performance: dict[str, Any],
    events: list[dict[str, Any]],
    quality: dict[str, Any],
    uncertainty: dict[str, Any],
    overlays: list[dict[str, Any]],
    series_by_source: dict[str, dict[str, list]],
    out_path: Path,
) -> None:
    base = out_path.parent.resolve()

    def _rel(p: str | None) -> str:
        if not p:
            return ""
        pp = Path(p).resolve()
        try:
            return pp.relative_to(base).as_posix()
        except ValueError:
            return pp.name

    payload = {
        "sources": list(performance["by_source"].keys()),
        "performance": performance["by_source"],
        "quality": quality["by_source"],
        "uncertainty": uncertainty["by_source"],
        "failure_mode_breakdown": uncertainty["separate_condition_evaluation"],
        "series": series_by_source,
        "events": events,
        "overlays": [{**o, "img_url": _rel(o.get("png_path"))} for o in overlays],
    }
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    html = f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>میز بازبینی بینایی اجرا مهتر — فاز ۳ (v0.3.0)</title>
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
  button, select, input {{ font-family:inherit; font-size:13px; border-radius:8px; border:1px solid var(--border); background:var(--card2); color:var(--text); padding:7px 11px; }}
  button {{ cursor:pointer; font-weight:600; }}
  button.primary {{ background:#2c4a63; border-color:var(--blue); color:var(--ivory); }}
  .tabs {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:14px; }}
  .tab.active {{ background:#2a3950; border-color:var(--blue); color:var(--ivory); }}
  .panel {{ display:none; }} .panel.active {{ display:block; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px 16px; margin-bottom:12px; }}
  .grid4 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:10px; }}
  .grid2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:12px; }}
  .stat {{ background:var(--card2); border:1px solid var(--border); border-radius:10px; padding:10px 12px; }}
  .stat .k {{ font-size:11.5px; color:var(--muted); }} .stat .v {{ font-size:18px; font-weight:700; color:var(--ivory); margin-top:2px; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; border:1px solid var(--border); background:var(--card2); color:var(--blue); margin-inline-start:4px; }}
  .badge.warn {{ color:var(--warn); border-color:#6b4e27; }}
  .badge.ok {{ color:var(--ok); border-color:#2f6340; }}
  .badge.pink {{ color:var(--pink); border-color:#663d51; }}
  .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; direction:ltr; display:inline-block; }}
  .overlay-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:12px; }}
  .overlay-grid img {{ width:100%; border-radius:8px; border:1px solid var(--border); display:block; }}
  svg.chart {{ width:100%; height:170px; background:#121720; border:1px solid var(--border); border-radius:8px; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
  th, td {{ border-bottom:1px solid var(--border); padding:7px 8px; text-align:right; vertical-align:top; }}
  .hint {{ background:#1e2430; border-right:3px solid var(--warn); padding:9px 13px; border-radius:8px; margin-bottom:12px; font-size:12.5px; color:#e9d7bf; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>میز بازبینی بینایی اجرا مهتر — فاز ۳ (v0.3.0)</h1>
    <div class="sub">صرفاً تحلیل مشاهده‌ای | بدون کات | بدون Eye/3D Camera Tracker روی شین | بدون تشخیص هویت | مبتنی بر پروکسی ۸بیت</div>
  </div>
  <div>
    <button class="primary" onclick="exportCSV()">خروجی vision_ground_truth_review.csv</button>
    <button onclick="clearSaved()">پاک‌کردن پیش‌نویس</button>
  </div>
</header>

<div class="hint">
  هشدار صداقت فنی: جهت سر (<span class="mono">Pitch/Yaw/Roll</span>) با جهت نگاه چشم (<span class="mono">eye_gaze_status</span>) جداست. به‌دلیل عینک قرمز و بازتاب، فریم‌های نامطمئن با <span class="mono">UNKNOWN</span> ثبت شده‌اند. پلک‌زدن عادی (<span class="mono">blink_normal</span>) خطای تدوین نیست. تمام ارقام کیفیت/کلیپینگ برآورد پروکسی <span class="mono">720x1280 8-bit</span> هستند و جایگزین اعتبارسنجی فایل 4K نمی‌شوند.
</div>

<div class="tabs">
  <button class="tab active" data-tab="charts">۱. نمودار زاویه سر، فوکوس و حرکت دوربین</button>
  <button class="tab" data-tab="overlays">۲. شواهد تصویری (Overlays)</button>
  <button class="tab" data-tab="events">۳. بازبینی انسانی رویدادها</button>
  <button class="tab" data-tab="conditions">۴. ارزیابی جداگانه عینک / نگاه / پس‌زمینه / دست</button>
</div>

<div id="tab-charts" class="panel active"></div>
<div id="tab-overlays" class="panel"></div>
<div id="tab-events" class="panel"></div>
<div id="tab-conditions" class="panel"></div>

<script>
const DATA = {safe_json};
const STORE_KEY = "mehtar_phase3_vision_review_v1";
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

function makeSvgLineChart(seriesList, title, yMin, yMax) {{
  const W = 680, H = 160, P = 28;
  const maxN = Math.max(...seriesList.map(s => s.vals.length), 1);
  let paths = "";
  seriesList.forEach(s => {{
    let d = "", open = false;
    s.vals.forEach((v, i) => {{
      if (v === null || v === undefined || Number.isNaN(v)) {{ open = false; return; }}
      const x = P + (i / Math.max(1, maxN - 1)) * (W - 2*P);
      const y = H - P - ((Math.max(yMin, Math.min(yMax, v)) - yMin) / Math.max(1e-6, yMax - yMin)) * (H - 2*P);
      d += (open ? "L" : "M") + x.toFixed(1) + "," + y.toFixed(1);
      open = true;
    }});
    paths += `<path d="${{d}}" fill="none" stroke="${{s.color}}" stroke-width="1.8" />`;
  }});
  const y0 = (yMin <= 0 && yMax >= 0) ? (H - P - ((0 - yMin) / (yMax - yMin)) * (H - 2*P)) : null;
  const zeroLine = y0 !== null ? `<line x1="${{P}}" y1="${{y0}}" x2="${{W-P}}" y2="${{y0}}" stroke="#39465e" stroke-dasharray="4 3"/>` : "";
  const legend = seriesList.map(s => `<span style="color:${{s.color}};margin-inline-start:12px;">● ${{esc(s.label)}}</span>`).join("");
  return `<div class="stat"><div class="k">${{esc(title)}} ${{legend}}</div>
    <svg class="chart" viewBox="0 0 ${{W}} ${{H}}">
      ${{zeroLine}}${{paths}}
      <text x="6" y="16" fill="#8b97ab" font-size="10">${{yMax}}</text>
      <text x="6" y="${{H-8}}" fill="#8b97ab" font-size="10">${{yMin}}</text>
    </svg></div>`;
}}

function renderCharts() {{
  const host = document.getElementById("tab-charts");
  let html = "";
  DATA.sources.forEach(sid => {{
    const p = DATA.performance[sid], u = DATA.uncertainty[sid], q = DATA.quality[sid], ser = DATA.series[sid];
    html += `<div class="card">
      <h3>${{esc(sid)}} <span class="badge mono">${{p.frame_count}} frames</span>
      <span class="badge ok">چهره: ${{(p.face_detected_ratio*100).toFixed(1)}}%</span>
      <span class="badge warn">نگاه UNKNOWN: ${{(u.eye_gaze_unknown_ratio*100).toFixed(1)}}%</span>
      <span class="badge pink">دوربین UNKNOWN: ${{(u.camera_motion_unknown_ratio*100).toFixed(1)}}%</span></h3>
      <div class="grid2">
        ${{makeSvgLineChart([
          {{label:"Pitch (درجه)", vals:ser.pitch, color:"#bfe9ff"}},
          {{label:"Yaw", vals:ser.yaw, color:"#f8c8dc"}},
          {{label:"Roll", vals:ser.roll, color:"#d9c7fa"}}
        ], "زاویه سر (منفی = خم به پایین؛ جدا از جهت نگاه)", -35, 35)}}
        ${{makeSvgLineChart([
          {{label:"Glare چشم (%)", vals:ser.glare_pct, color:"#f5b971"}},
          {{label:"کلیپ هایلایت ≥235 (%)", vals:ser.hi235_pct, color:"#ff8a8a"}},
          {{label:"حرکت دوربین (px)", vals:ser.cam_px, color:"#7be495"}}
        ], "بازتاب عینک، ریسک هایلایت پروکسی و جابه‌جایی دوربین (RANSAC)", 0, 25)}}
      </div>
    </div>`;
  }});
  host.innerHTML = html;
}}

function renderOverlays() {{
  const host = document.getElementById("tab-overlays");
  let html = `<div class="card"><div class="overlay-grid">`;
  DATA.overlays.forEach(o => {{
    html += `<div class="box"><img loading="lazy" src="${{esc(o.img_url)}}" alt="${{esc(o.event_label)}}" />
      <div class="sub" style="margin-top:5px;"><strong>${{esc(o.source_id)}}</strong> f<span class="mono">${{o.frame_index}}</span> — ${{esc(o.event_label)}}</div></div>`;
  }});
  html += `</div></div>`;
  host.innerHTML = html;
}}

function renderEvents() {{
  const host = document.getElementById("tab-events");
  let html = `<div class="card"><h3>رویدادهای مشاهده‌ای (${{DATA.events.length}})</h3><table><thead><tr>
    <th>شناسه</th><th>راش</th><th>نوع رویداد</th><th>فریم / زمان</th><th>اهمیت</th><th>تأیید انسانی</th><th>شروع(ms)</th><th>پایان(ms)</th><th>یادداشت</th>
  </tr></thead><tbody>`;
  DATA.events.forEach(ev => {{
    const st = state[ev.event_id] || {{}};
    html += `<tr>
      <td class="mono">${{esc(ev.event_id)}}</td>
      <td>${{esc(ev.source_id)}}</td>
      <td><span class="badge">${{esc(ev.event_type)}}</span></td>
      <td class="mono">f${{ev.start_frame}}–f${{ev.end_frame_exclusive}} (${{ev.start_sec.toFixed(2)}}–${{ev.end_sec.toFixed(2)}}s)</td>
      <td>${{esc(ev.editorial_severity)}}</td>
      <td><select onchange="save('${{ev.event_id}}','human_verdict',this.value)">
        ${{["","TRUE_POSITIVE","FALSE_POSITIVE","NORMAL_IGNORE","UNCERTAIN"].map(o => `<option value="${{o}}" ${{(st.human_verdict||"")===o?"selected":""}}>${{o||"—"}}</option>`).join("")}}
      </select></td>
      <td><input type="number" style="width:82px" placeholder="${{Math.round(ev.start_sec*1000)}}" value="${{esc(st.human_start_ms_verified||"")}}" oninput="save('${{ev.event_id}}','human_start_ms_verified',this.value)"/></td>
      <td><input type="number" style="width:82px" placeholder="${{Math.round(ev.end_sec*1000)}}" value="${{esc(st.human_end_ms_verified||"")}}" oninput="save('${{ev.event_id}}','human_end_ms_verified',this.value)"/></td>
      <td><input type="text" style="width:130px" value="${{esc(st.notes||"")}}" oninput="save('${{ev.event_id}}','notes',this.value)"/></td>
    </tr>`;
  }});
  html += `</tbody></table></div>`;
  host.innerHTML = html;
}}

function renderConditions() {{
  const host = document.getElementById("tab-conditions");
  const fm = DATA.failure_mode_breakdown;
  host.innerHTML = `<div class="grid2">
    <div class="card"><h3>۱. عینک قرمز و بازتاب</h3><pre class="mono" style="white-space:pre-wrap;font-size:12px;">${{esc(JSON.stringify(fm.glasses_and_glare, null, 2))}}</pre></div>
    <div class="card"><h3>۲. نگاه پایین (سر در برابر چشم)</h3><pre class="mono" style="white-space:pre-wrap;font-size:12px;">${{esc(JSON.stringify(fm.look_down_head_vs_gaze, null, 2))}}</pre></div>
    <div class="card"><h3>۳. محیط کم‌بافت و حل دوربین</h3><pre class="mono" style="white-space:pre-wrap;font-size:12px;">${{esc(JSON.stringify(fm.low_texture_and_camera_flow, null, 2))}}</pre></div>
    <div class="card"><h3>۴. حرکت دست و بدن</h3><pre class="mono" style="white-space:pre-wrap;font-size:12px;">${{esc(JSON.stringify(fm.hand_and_body_motion, null, 2))}}</pre></div>
  </div>`;
}}

function csvCell(v) {{ return '"' + String(v ?? "").replace(/"/g,'""') + '"'; }}
function exportCSV() {{
  const cols = ["event_id","source_id","event_type","start_sec","end_sec","start_frame","end_frame_exclusive","editorial_severity","human_verdict","human_start_ms_verified","human_end_ms_verified","notes"];
  const lines = [cols.map(csvCell).join(",")];
  DATA.events.forEach(ev => {{
    const st = state[ev.event_id] || {{}};
    lines.push([ev.event_id, ev.source_id, ev.event_type, ev.start_sec, ev.end_sec, ev.start_frame, ev.end_frame_exclusive, ev.editorial_severity, st.human_verdict||"", st.human_start_ms_verified||"", st.human_end_ms_verified||"", st.notes||""].map(csvCell).join(","));
  }});
  const blob = new Blob(["\\uFEFF" + lines.join("\\r\\n")], {{type:"text/csv;charset=utf-8"}});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "vision_ground_truth_review.csv"; a.click();
}}
function clearSaved() {{ if (confirm("پیش‌نویس‌ها پاک شوند؟")) {{ localStorage.removeItem(STORE_KEY); state={{}}; renderEvents(); }} }}

renderCharts(); renderOverlays(); renderEvents(); renderConditions();
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
