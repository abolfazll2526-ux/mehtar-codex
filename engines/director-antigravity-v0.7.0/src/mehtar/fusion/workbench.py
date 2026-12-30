"""Offline self-contained RTL Persian HTML workbench for Phase 6 Multimodal Evidence Fusion."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_fusion_workbench_html(
    *,
    fusion_doc: dict[str, Any],
    conflicts: list[dict[str, Any]],
    timeline_stats: dict[str, Any],
    benchmark_doc: dict[str, Any],
    review_rows: list[dict[str, Any]],
    out_path: Path,
) -> None:
    payload = {
        "engine_version": fusion_doc["engine_version"],
        "beats": fusion_doc["beats"],
        "conflicts": conflicts,
        "timeline_stats": timeline_stats,
        "benchmark": benchmark_doc,
        "review_rows": review_rows,
    }
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    html = f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>میز یکپارچه‌سازی شواهد مهتر — فاز ۶ (v0.6.0)</title>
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
  .grid4 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:10px; margin-top:8px; }}
  .grid2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:12px; margin-top:8px; }}
  .box {{ background:var(--card2); border:1px solid var(--border); border-radius:10px; padding:10px 12px; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; border:1px solid var(--border); background:#141a24; color:var(--blue); margin-inline-start:4px; }}
  .badge.ok {{ color:var(--ok); border-color:#2f6340; }}
  .badge.warn {{ color:var(--warn); border-color:#6b4e27; }}
  .badge.pink {{ color:var(--pink); border-color:#663d51; }}
  .badge.lilac {{ color:var(--lilac); border-color:#4b3f6b; }}
  .badge.bad {{ color:var(--bad); border-color:#6d3535; }}
  .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; direction:ltr; display:inline-block; }}
  .hint {{ background:#1e2430; border-right:3px solid var(--warn); padding:9px 13px; border-radius:8px; margin-bottom:12px; font-size:12.5px; color:#e9d7bf; }}
  img.frame {{ width:100%; max-height:240px; object-fit:contain; background:#0d1016; border-radius:7px; border:1px solid var(--border); margin-top:6px; }}
  audio {{ width:100%; height:33px; margin-top:6px; }}
  ul.compact {{ margin:4px 0; padding-inline-start:18px; font-size:11.5px; color:#d5dce7; }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; }}
  th, td {{ border-bottom:1px solid var(--border); padding:6px 7px; text-align:right; vertical-align:top; }}
  .scroll-x {{ overflow-x:auto; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>میز یکپارچه‌سازی شواهد مهتر — فاز ۶ (v0.6.0)</h1>
    <div class="sub">مدل شواهد برای کارگردانی تدوین | بدون کات/تایم‌لاین/OTIO/رندر | <span class="mono">applied=false</span> | گوینده <span class="mono">UNKNOWN</span> | آفلاین</div>
  </div>
  <div>
    <button class="primary" onclick="exportCSV()">خروجی ground_truth_review.csv</button>
    <button onclick="clearSaved()">پاک‌کردن پیش‌نویس</button>
  </div>
</header>

<div class="hint">
  این صفحه صرفاً شواهد چندوجهی را جداگانه نمایش می‌دهد و هیچ نمره‌ای را کورکورانه ترکیب نمی‌کند.
  تعارض‌های باز (اختلاف سه‌مدلهٔ ASR، تفاوت «برای تیمه»، اختلاف امتیاز ۱٫۸۲، لب‌خوانی <span class="mono">UNKNOWN</span>، سقف <span class="mono">F0=500Hz</span>، کف نویز <span class="mono">C1517</span>، عینک قرمز و جسم تیره پایین راست <span class="mono">C1532</span>) صریح نگه داشته شده‌اند.
</div>

<div class="tabs">
  <button class="tab active" data-tab="beats">۱. بیت‌های معنایی و بردار شواهد</button>
  <button class="tab" data-tab="conflicts">۲. دفتر تعارض‌های باز</button>
  <button class="tab" data-tab="review">۳. فرم داوری انسانی</button>
  <button class="tab" data-tab="stats">۴. آمار تایم‌لاین و بنچمارک</button>
</div>

<div id="tab-beats" class="panel active"></div>
<div id="tab-conflicts" class="panel"></div>
<div id="tab-review" class="panel"></div>
<div id="tab-stats" class="panel"></div>

<script>
const DATA = {safe_json};
const STORE_KEY = "mehtar_phase6_fusion_review_v1";
let state = {{}};
try {{ state = JSON.parse(localStorage.getItem(STORE_KEY) || "{{}}"); }} catch (_) {{ state = {{}}; }}

function esc(s) {{ return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;"); }}
function save(id, field, val) {{
  if (!state[id]) state[id] = {{}};
  state[id][field] = val;
  try {{ localStorage.setItem(STORE_KEY, JSON.stringify(state)); }} catch (_) {{}}
}}
function sevBadge(s) {{
  if (s === "CRITICAL") return "bad";
  if (s === "HIGH" || s === "WARNING") return "warn";
  if (s === "MEDIUM") return "pink";
  return "";
}}

document.querySelectorAll(".tab").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
  }});
}});

function renderBeats() {{
  const host = document.getElementById("tab-beats");
  let html = "";
  DATA.beats.forEach(b => {{
    const sc = b.semantic_role_candidates;
    const ev = b.evidence_vectors;
    html += `<div class="card">
      <h3>${{esc(b.beat_id)}}
        <span class="badge lilac">${{esc(sc.primary_candidate_role)}}</span>
        <span class="badge warn">${{esc(sc.label_certainty)}}</span>
        ${{b.is_complementary_unique ? `<span class="badge ok">مکمل یکتا (حفظ‌شده)</span>` : `<span class="badge pink">چندبرداشتی موازی (${{b.parallel_take_candidates.length}})</span>`}}
        <span class="badge bad">تعارض: ${{b.conflicts.length}}</span>
      </h3>
      <div class="sub">نقش‌های احتمالی: <span class="mono">${{esc(sc.possible_roles.join(", "))}}</span> | دلیل عدم‌قطعیت: ${{esc(sc.uncertainty_reason)}}</div>
      <div class="grid4">
        <div class="box"><strong>بردار صوتی</strong><div class="sub mono">conf=${{ev.audio.confidence ?? "N/A"}} | cov=${{(ev.audio.coverage_ratio*100).toFixed(0)}}%</div>
          <ul class="compact">${{ev.audio.limitations.map(x=>`<li>${{esc(x)}}</li>`).join("")}}</ul></div>
        <div class="box"><strong>بردار تصویری (پروکسی)</strong><div class="sub mono">conf=${{ev.visual.confidence ?? "N/A"}} | cov=${{(ev.visual.coverage_ratio*100).toFixed(0)}}%</div>
          <ul class="compact">${{ev.visual.limitations.map(x=>`<li>${{esc(x)}}</li>`).join("")}}</ul></div>
        <div class="box"><strong>بردار محتوا (ASR خام)</strong><div class="sub mono">conf=${{ev.content.confidence ?? "N/A"}} | cov=${{(ev.content.coverage_ratio*100).toFixed(0)}}%</div>
          <ul class="compact">${{ev.content.limitations.map(x=>`<li>${{esc(x)}}</li>`).join("")}}</ul></div>
        <div class="box"><strong>بردار تداوم</strong><div class="sub mono">lip_sync=${{esc(ev.continuity.lip_sync_feasibility)}} | ${{esc(ev.continuity.status)}}</div>
          <div class="sub">محدودیت جایگاه: <span class="mono">${{esc(ev.continuity.position_constraint || "—")}}</span></div></div>
      </div>
      <div class="grid2">
        ${{b.parallel_take_candidates.map(pt => `<div class="box">
          <div><strong class="mono">${{esc(pt.take_id)}}</strong> <span class="badge">${{esc(pt.take_category)}}</span> <span class="badge warn">${{esc(pt.phase5_verdict_uncalibrated)}}</span></div>
          <div class="sub mono">${{esc(pt.source_id)}} | aligned_words=${{pt.merged_aligned_word_count}} | word_conf=${{pt.merged_mean_word_confidence ?? "N/A"}} | p5_score*=${{pt.phase5_score_uncalibrated ?? "N/A"}}</div>
          ${{pt.evidence_frame_rel ? `<img class="frame" loading="lazy" src="${{esc(pt.evidence_frame_rel)}}" alt="${{esc(pt.take_id)}}" />` : ""}}
          ${{pt.evidence_audio_rel ? `<audio controls preload="none" src="${{esc(pt.evidence_audio_rel)}}"></audio>` : ""}}
        </div>`).join("")}}
      </div>
      <div style="margin-top:8px;"><strong>محدودیت‌های تدوین:</strong><ul class="compact">${{b.editorial_constraints.map(x=>`<li>${{esc(x)}}</li>`).join("")}}</ul></div>
    </div>`;
  }});
  host.innerHTML = html;
}}

let activeSev = "ALL";
function renderConflicts() {{
  const host = document.getElementById("tab-conflicts");
  const list = DATA.conflicts.filter(c => activeSev === "ALL" || c.severity === activeSev);
  let html = `<div class="card">
    <div style="margin-bottom:8px;"><strong>فیلتر شدت:</strong>
      <select onchange="activeSev=this.value;renderConflicts()">
        <option value="ALL" ${{activeSev==="ALL"?"selected":""}}>همه (${{DATA.conflicts.length}})</option>
        ${{["CRITICAL","HIGH","MEDIUM","WARNING","INFO"].map(s => `<option value="${{s}}" ${{activeSev===s?"selected":""}}>${{s}}</option>`).join("")}}
      </select>
    </div>
    <div class="scroll-x"><table><thead><tr><th>شناسه</th><th>شدت</th><th>نوع تعارض</th><th>گروه/منبع</th><th>مسدودکنندهٔ خودکار</th><th>شرح</th></tr></thead><tbody>`;
  list.forEach(c => {{
    html += `<tr><td class="mono">${{esc(c.conflict_id)}}</td><td><span class="badge ${{sevBadge(c.severity)}}">${{esc(c.severity)}}</span></td>
      <td class="mono">${{esc(c.conflict_type)}}</td><td class="mono">${{esc(c.beat_or_group_id || c.source_ids.join(","))}}</td>
      <td class="mono">${{String(c.blocks_auto_selection)}}</td><td>${{esc(c.summary)}}</td></tr>`;
  }});
  html += `</tbody></table></div></div>`;
  host.innerHTML = html;
}}

function renderReview() {{
  const host = document.getElementById("tab-review");
  let html = `<div class="card"><h3>داوری انسانی بیت‌های یکپارچه (${{DATA.review_rows.length}} سطر — ستون‌های انسانی خالی‌اند)</h3>
    <div class="scroll-x"><table><thead><tr><th>بیت</th><th>گروه</th><th>نقش پیشنهادی</th><th>تعداد تعارض</th><th>رأی انسانی</th><th>نقش اصلاحی</th><th>برداشت منتخب انسان</th><th>یادداشت</th></tr></thead><tbody>`;
  DATA.review_rows.forEach(r => {{
    const st = state[r.beat_id] || {{}};
    html += `<tr><td class="mono">${{esc(r.beat_id)}}</td><td class="mono">${{esc(r.group_id)}}</td><td>${{esc(r.primary_candidate_role)}}</td>
      <td class="mono">${{r.conflict_count}}</td>
      <td><select onchange="save('${{r.beat_id}}','human_verdict',this.value)">
        ${{["","CONFIRM","REVISE","REJECT","UNCERTAIN"].map(o => `<option value="${{o}}" ${{(st.human_verdict||"")===o?"selected":""}}>${{o||"—"}}</option>`).join("")}}
      </select></td>
      <td><input type="text" style="width:120px" value="${{esc(st.human_semantic_role||"")}}" oninput="save('${{r.beat_id}}','human_semantic_role',this.value)"/></td>
      <td><input type="text" style="width:120px" value="${{esc(st.human_selected_take_id||"")}}" oninput="save('${{r.beat_id}}','human_selected_take_id',this.value)"/></td>
      <td><input type="text" style="width:150px" value="${{esc(st.notes||"")}}" oninput="save('${{r.beat_id}}','notes',this.value)"/></td></tr>`;
  }});
  html += `</tbody></table></div></div>`;
  host.innerHTML = html;
}}

function renderStats() {{
  const host = document.getElementById("tab-stats");
  host.innerHTML = `<div class="grid2">
    <div class="card"><h3>آمار تایم‌لاین یکپارچه</h3><pre class="mono" style="white-space:pre-wrap;font-size:11.5px;">${{esc(JSON.stringify(DATA.timeline_stats, null, 2))}}</pre></div>
    <div class="card"><h3>بنچمارک و شاخص‌های NOT_ASSESSED</h3><pre class="mono" style="white-space:pre-wrap;font-size:11.5px;">${{esc(JSON.stringify(DATA.benchmark, null, 2))}}</pre></div>
  </div>`;
}}

function csvCell(v) {{ return '"' + String(v ?? "").replace(/"/g,'""') + '"'; }}
function exportCSV() {{
  const cols = ["beat_id","group_id","primary_candidate_role","conflict_count","review_required","human_verdict","human_semantic_role","human_selected_take_id","notes"];
  const lines = [cols.map(csvCell).join(",")];
  DATA.review_rows.forEach(r => {{
    const st = state[r.beat_id] || {{}};
    lines.push([r.beat_id, r.group_id, r.primary_candidate_role, r.conflict_count, r.review_required, st.human_verdict||"", st.human_semantic_role||"", st.human_selected_take_id||"", st.notes||""].map(csvCell).join(","));
  }});
  const blob = new Blob(["\\uFEFF" + lines.join("\\r\\n")], {{type:"text/csv;charset=utf-8"}});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "ground_truth_review.csv"; a.click();
}}
function clearSaved() {{ if (confirm("پیش‌نویس‌ها پاک شوند؟")) {{ localStorage.removeItem(STORE_KEY); state={{}}; renderReview(); }} }}

renderBeats(); renderConflicts(); renderReview(); renderStats();
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
