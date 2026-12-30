"""Offline self-contained RTL Persian HTML workbench for Phase 7 Edit Proposals (Path A vs Path B)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_edit_workbench_html(
    *,
    proposals_doc: dict[str, Any],
    technique_doc: dict[str, Any],
    decisions: list[dict[str, Any]],
    otio_reports: dict[str, Any],
    benchmark_doc: dict[str, Any],
    review_rows: list[dict[str, Any]],
    out_path: Path,
) -> None:
    payload = {
        "engine_version": proposals_doc["engine_version"],
        "standard_release": proposals_doc["standard_release_id"],
        "path_a": proposals_doc["paths"]["PATH_A_C1532"]["beats"],
        "path_b": proposals_doc["paths"]["PATH_B_C1534"]["beats"],
        "technique_map": technique_doc["beats"],
        "decisions": decisions,
        "otio": otio_reports,
        "benchmark": benchmark_doc,
        "review_rows": review_rows,
    }
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    html = f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>میز پیشنهاد تدوین مهتر — فاز ۷ (v0.7.0)</title>
<style>
  :root {{
    --bg:#0f131a; --card:#171d27; --card2:#1f2735; --border:#2b364a;
    --text:#eef2f7; --muted:#9aa7bd; --pink:#f8c8dc; --blue:#bfe9ff; --lilac:#d9c7fa; --ivory:#fff8ed;
    --warn:#f5b971; --ok:#7be495; --bad:#ff8a8a;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:18px; background:var(--bg); color:var(--text); font-family:system-ui,-apple-system,Tahoma,sans-serif; line-height:1.58; }}
  header {{ background:linear-gradient(135deg,#1b2332,#241e30); border:1px solid var(--border); border-radius:14px; padding:16px 20px; margin-bottom:14px; display:flex; flex-wrap:wrap; justify-content:space-between; gap:12px; align-items:center; }}
  h1 {{ margin:0 0 4px; font-size:20px; color:var(--ivory); }}
  .sub {{ font-size:12px; color:var(--muted); }}
  button, select, input {{ font-family:inherit; font-size:12.5px; border-radius:8px; border:1px solid var(--border); background:var(--card2); color:var(--text); padding:6px 10px; }}
  button {{ cursor:pointer; font-weight:600; }}
  button.primary {{ background:#2c4a63; border-color:var(--blue); color:var(--ivory); }}
  .tabs {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:14px; }}
  .tab.active {{ background:#2a3950; border-color:var(--blue); color:var(--ivory); }}
  .panel {{ display:none; }} .panel.active {{ display:block; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px 16px; margin-bottom:14px; }}
  .grid2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(310px,1fr)); gap:12px; margin-top:8px; }}
  .box {{ background:var(--card2); border:1px solid var(--border); border-radius:10px; padding:10px 12px; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; border:1px solid var(--border); background:#141a24; color:var(--blue); margin-inline-start:4px; }}
  .badge.ok {{ color:var(--ok); border-color:#2f6340; }}
  .badge.warn {{ color:var(--warn); border-color:#6b4e27; }}
  .badge.pink {{ color:var(--pink); border-color:#663d51; }}
  .badge.lilac {{ color:var(--lilac); border-color:#4b3f6b; }}
  .badge.bad {{ color:var(--bad); border-color:#6d3535; }}
  .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; direction:ltr; display:inline-block; }}
  .hint {{ background:#1e2430; border-right:3px solid var(--warn); padding:9px 13px; border-radius:8px; margin-bottom:12px; font-size:12.5px; color:#e9d7bf; }}
  img.frame {{ width:100%; max-height:220px; object-fit:contain; background:#0d1016; border-radius:7px; border:1px solid var(--border); margin-top:6px; }}
  audio {{ width:100%; height:32px; margin-top:6px; }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; }}
  th, td {{ border-bottom:1px solid var(--border); padding:6px 7px; text-align:right; vertical-align:top; }}
  .scroll-x {{ overflow-x:auto; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>میز پیشنهاد تدوین مهتر — فاز ۷ (v0.7.0)</h1>
    <div class="sub">مبتنی بر استاندارد <span class="mono">{proposals_doc['standard_release_id']}</span> | <span class="mono">applied=false</span> | بدون رندر/کات/ترک چشم/3D Camera Tracker | آفلاین</div>
  </div>
  <div>
    <button class="primary" onclick="exportCSV()">خروجی human_choice_review.csv</button>
    <button onclick="clearSaved()">پاک‌کردن پیش‌نویس</button>
  </div>
</header>

<div class="hint">
  تمام بیت‌ها و دو فایل OTIO پیش‌نویس (<span class="mono">PATH_A_C1532</span> و <span class="mono">PATH_B_C1534</span>) صرفاً پیشنهاد قابل بازبینی هستند.
  محدودیت‌های شین (<span class="mono">MHT-04-04 / MHT-05-07 / MHT-12-02</span>): بدون ترک چشم، بدون 3D Camera Tracker، بدون پیکان، و قرار گرفتن «زبون خنده بچه‌ها رو بلدی» در پایان.
</div>

<div class="tabs">
  <button class="tab active" data-tab="ab">۱. مسیرهای مستقل A / B</button>
  <button class="tab" data-tab="tech">۲. نقشهٔ دوگانهٔ خلاقیت و تکنیک</button>
  <button class="tab" data-tab="dec">۳. دفتر تصمیم‌ها و OTIO</button>
  <button class="tab" data-tab="review">۴. فرم انتخاب انسانی</button>
</div>

<div id="tab-ab" class="panel active"></div>
<div id="tab-tech" class="panel"></div>
<div id="tab-dec" class="panel"></div>
<div id="tab-review" class="panel"></div>

<script>
const DATA = {safe_json};
const STORE_KEY = "mehtar_phase7_edit_review_v1";
let state = {{}};
try {{ state = JSON.parse(localStorage.getItem(STORE_KEY) || "{{}}"); }} catch (_) {{ state = {{}}; }}
function esc(s) {{ return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;"); }}
function save(id, f, v) {{ if (!state[id]) state[id]={{}}; state[id][f]=v; try {{ localStorage.setItem(STORE_KEY, JSON.stringify(state)); }} catch(_){{}} }}

document.querySelectorAll(".tab").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
  }});
}});

function renderPath(title, beats) {{
  let h = `<div class="card"><h3>${{esc(title)}} <span class="badge mono">${{beats.length}} بیت</span> <span class="badge warn">applied=false</span></h3><div class="scroll-x"><table><thead><tr>
    <th>بیت</th><th>منبع / فریم</th><th>PTS</th><th>نقش</th><th>متن کاندیدا (تأییدنشده)</th><th>ترنزیشن / هندل</th><th>تعارض</th>
  </tr></thead><tbody>`;
  beats.forEach(b => {{
    h += `<tr><td class="mono">${{esc(b.beat_id)}}</td>
      <td class="mono">${{esc(b.source_id)}} f${{b.start_frame}}–f${{b.end_frame_exclusive}} (${{b.duration_frames}}f)</td>
      <td class="mono">${{b.start_pts}}–${{b.end_pts}}</td>
      <td><span class="badge lilac">${{esc(b.role)}}</span></td>
      <td>${{esc(b.spoken_text)}}<div class="sub mono">conf=${{b.transcript_confidence ?? "N/A"}}</div></td>
      <td class="mono">${{esc(b.transition_proposal.type)}}<br/>h:${{b.available_head_handle_frames}}f / t:${{b.available_tail_handle_frames}}f</td>
      <td><span class="badge ${{b.conflicts.length ? "bad" : "ok"}}">${{b.conflicts.length}}</span></td></tr>`;
  }});
  return h + `</tbody></table></div></div>`;
}}

function renderAB() {{
  document.getElementById("tab-ab").innerHTML =
    renderPath("مسیر A — پایان C1532 (TAKE_C1532_04، با اشاره به TAKE_C1532_07)", DATA.path_a) +
    renderPath("مسیر B — پایان C1534 (TAKE_C1534_08)", DATA.path_b);
}}

function renderTech() {{
  let h = "";
  DATA.technique_map.forEach(b => {{
    h += `<div class="card"><h3>${{esc(b.beat_id)}} <span class="badge lilac">${{esc(b.role)}}</span> <span class="badge mono">${{esc(b.source_id)}}</span></h3>
      <div class="grid2">
        <div class="box"><strong>مفهوم A (زبان آشنای مهتر)</strong><div style="font-size:12.5px;">${{esc(b.primary_concept)}}</div></div>
        <div class="box"><strong>مفهوم B (ایدهٔ تازه)</strong><div style="font-size:12.5px;">${{esc(b.alternate_concept)}}</div></div>
      </div>
      <div class="grid2" style="margin-top:8px;">
        <div class="box"><div class="sub"><strong>تایپو:</strong> ${{esc(b.typography)}}</div>
          <div class="sub"><strong>متریال:</strong> ${{esc(b.material)}}</div>
          <div class="sub"><strong>فلو/منحنی:</strong> ${{esc(b.animation_curve)}}</div>
          <div class="sub"><strong>صدا:</strong> ${{esc(b.audio_cue)}}</div>
          <div class="sub"><strong>قواعد استاندارد:</strong> <span class="mono">${{esc(b.applicable_rule_ids.map(r=>r.id).join(", "))}}</span></div></div>
        <div class="box">
          ${{b.evidence_frame_rel ? `<img class="frame" loading="lazy" src="${{esc(b.evidence_frame_rel)}}" alt="${{esc(b.beat_id)}}" />` : ""}}
          ${{b.evidence_audio_rel ? `<audio controls preload="none" src="${{esc(b.evidence_audio_rel)}}"></audio>` : ""}}
        </div>
      </div></div>`;
  }});
  document.getElementById("tab-tech").innerHTML = h;
}}

function renderDec() {{
  let h = `<div class="card"><h3>وضعیت فایل‌های OTIO پیش‌نویس</h3><pre class="mono" style="white-space:pre-wrap;font-size:11.5px;">${{esc(JSON.stringify(DATA.otio, null, 2))}}</pre></div>
    <div class="card"><h3>دفتر تصمیم‌ها و استثناها</h3><div class="scroll-x"><table><thead><tr><th>شناسه</th><th>دامنه</th><th>وضعیت</th><th>دلیل</th><th>applied</th></tr></thead><tbody>`;
  DATA.decisions.forEach(d => {{
    h += `<tr><td class="mono">${{esc(d.decision_id)}}</td><td class="mono">${{esc(d.scope)}}</td>
      <td><span class="badge warn">${{esc(d.status)}}</span></td><td>${{esc(d.reason)}}</td><td class="mono">${{String(d.applied)}}</td></tr>`;
  }});
  h += `</tbody></table></div></div>`;
  document.getElementById("tab-dec").innerHTML = h;
}}

function renderReview() {{
  let h = `<div class="card"><h3>فرم انتخاب انسانی (${{DATA.review_rows.length}} سطر — ستون‌های انسانی خالی)</h3>
    <div class="scroll-x"><table><thead><tr><th>بیت</th><th>مسیر</th><th>منبع</th><th>فریم</th><th>انتخاب مفهوم (A/B)</th><th>انتخاب برداشت</th><th>تأیید برش</th><th>یادداشت</th></tr></thead><tbody>`;
  DATA.review_rows.forEach(r => {{
    const st = state[r.beat_id] || {{}};
    h += `<tr><td class="mono">${{esc(r.beat_id)}}</td><td class="mono">${{esc(r.path)}}</td><td class="mono">${{esc(r.source_id)}}</td>
      <td class="mono">f${{r.start_frame}}–f${{r.end_frame_exclusive}}</td>
      <td><select onchange="save('${{r.beat_id}}','human_concept_choice',this.value)">
        ${{["","CONCEPT_A_MEHTAR","CONCEPT_B_FRESH","CUSTOM_REVISE"].map(o=>`<option value="${{o}}" ${{(st.human_concept_choice||"")===o?"selected":""}}>${{o||"—"}}</option>`).join("")}}
      </select></td>
      <td><input type="text" style="width:110px" value="${{esc(st.human_take_choice||"")}}" oninput="save('${{r.beat_id}}','human_take_choice',this.value)"/></td>
      <td><select onchange="save('${{r.beat_id}}','human_cut_approval',this.value)">
        ${{["","APPROVE","ADJUST","HOLD","REJECT"].map(o=>`<option value="${{o}}" ${{(st.human_cut_approval||"")===o?"selected":""}}>${{o||"—"}}</option>`).join("")}}
      </select></td>
      <td><input type="text" style="width:140px" value="${{esc(st.notes||"")}}" oninput="save('${{r.beat_id}}','notes',this.value)"/></td></tr>`;
  }});
  document.getElementById("tab-review").innerHTML = h + `</tbody></table></div></div>`;
}}

function csvCell(v) {{ return '"' + String(v ?? "").replace(/"/g,'""') + '"'; }}
function exportCSV() {{
  const cols = ["beat_id","path","source_id","start_frame","end_frame_exclusive","role","human_concept_choice","human_take_choice","human_cut_approval","notes"];
  const lines = [cols.map(csvCell).join(",")];
  DATA.review_rows.forEach(r => {{
    const st = state[r.beat_id] || {{}};
    lines.push([r.beat_id, r.path, r.source_id, r.start_frame, r.end_frame_exclusive, r.role, st.human_concept_choice||"", st.human_take_choice||"", st.human_cut_approval||"", st.notes||""].map(csvCell).join(","));
  }});
  const blob = new Blob(["\\uFEFF" + lines.join("\\r\\n")], {{type:"text/csv;charset=utf-8"}});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "human_choice_review.csv"; a.click();
}}
function clearSaved() {{ if (confirm("پیش‌نویس‌ها پاک شوند؟")) {{ localStorage.removeItem(STORE_KEY); state={{}}; renderReview(); }} }}

renderAB(); renderTech(); renderDec(); renderReview();
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
