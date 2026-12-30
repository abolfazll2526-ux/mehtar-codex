"""Offline self-contained RTL Persian HTML workbench for side-by-side take comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_take_workbench_html(
    *,
    comparison_doc: dict[str, Any],
    rankings_doc: dict[str, Any],
    non_take_items: list[dict[str, Any]],
    benchmark_doc: dict[str, Any],
    review_rows: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Write offline RTL Persian HTML workbench with zero external URLs."""
    payload = {
        "engine_version": comparison_doc["engine_version"],
        "calibration_status": comparison_doc["calibration_status"],
        "groups": rankings_doc["groups"],
        "pairwise": comparison_doc["pairwise_comparisons"],
        "non_take_items": non_take_items,
        "benchmark": benchmark_doc,
        "review_rows": review_rows,
    }
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    html = f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>میز مقایسهٔ برداشت‌های مهتر — فاز ۵ (v0.5.0)</title>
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
  .takes-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(310px,1fr)); gap:12px; margin-top:10px; }}
  .take-box {{ background:var(--card2); border:1px solid var(--border); border-radius:11px; padding:12px; display:flex; flex-direction:column; gap:7px; }}
  .take-box.preferred {{ border-color:var(--ok); }}
  .take-box.review {{ border-color:var(--warn); }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; border:1px solid var(--border); background:#141a24; color:var(--blue); margin-inline-start:4px; }}
  .badge.ok {{ color:var(--ok); border-color:#2f6340; }}
  .badge.warn {{ color:var(--warn); border-color:#6b4e27; }}
  .badge.pink {{ color:var(--pink); border-color:#663d51; }}
  .badge.lilac {{ color:var(--lilac); border-color:#4b3f6b; }}
  .badge.bad {{ color:var(--bad); border-color:#6d3535; }}
  .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; direction:ltr; display:inline-block; }}
  .hint {{ background:#1e2430; border-right:3px solid var(--warn); padding:9px 13px; border-radius:8px; margin-bottom:12px; font-size:12.5px; color:#e9d7bf; }}
  .hybrid {{ background:#221e2e; border:1px solid #594a7a; border-radius:9px; padding:9px 12px; margin-top:10px; font-size:12px; }}
  .frame-img {{ width:100%; max-height:260px; object-fit:contain; background:#0d1016; border-radius:7px; border:1px solid var(--border); }}
  audio {{ width:100%; height:34px; }}
  .bar-wrap {{ display:grid; grid-template-columns:108px 1fr 48px; gap:6px; align-items:center; font-size:11.5px; }}
  .bar {{ height:8px; border-radius:999px; background:#0f141e; overflow:hidden; }}
  .bar > span {{ display:block; height:100%; border-radius:999px; }}
  ul.compact {{ margin:2px 0; padding-inline-start:18px; font-size:11.5px; color:#d5dce7; }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; }}
  th, td {{ border-bottom:1px solid var(--border); padding:6px 7px; text-align:right; vertical-align:top; }}
  .scroll-x {{ overflow-x:auto; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>میز مقایسهٔ برداشت‌های مهتر — فاز ۵ (v0.5.0)</h1>
    <div class="sub">پیشنهاد مقایسه با <span class="mono">UNCALIBRATED_INITIAL_HEURISTIC</span> | <span class="mono">applied=false</span> | بدون انتخاب نهایی/کات/تایم‌لاین | گوینده همیشه <span class="mono">UNKNOWN</span> | آفلاین</div>
  </div>
  <div>
    <button class="primary" onclick="exportCSV()">خروجی ground_truth_review.csv</button>
    <button onclick="clearSaved()">پاک‌کردن پیش‌نویس</button>
  </div>
</header>

<div class="hint">
  اصل صداقت علمی: هیچ برداشتی «برندهٔ قطعی» نیست. وزن‌های اولیه (<span class="mono">بیان 0.42 &gt; محتوا 0.30 &gt; تصویر 0.28</span>) <strong>کالیبره‌نشده</strong> هستند.
  معیارهای بدون داده (<span class="mono">NOT_ASSESSED</span>) هرگز صفر نمره نگرفته‌اند و از مخرج حذف شده‌اند.
  عدم قطعیت‌های فاز ۴ شامل سقف <span class="mono">F0=500Hz</span> و کف نویز بالاتر <span class="mono">C1517</span> و هشدارهای عینک قرمز فاز ۳ به‌طور مستقیم نمایش داده می‌شوند.
</div>

<div class="tabs">
  <button class="tab active" data-tab="groups">۱. مقایسهٔ هم‌زمان گروه‌های برداشتی</button>
  <button class="tab" data-tab="pairs">۲. تطابق جفتی و فکت‌های بحرانی</button>
  <button class="tab" data-tab="review">۳. فرم داوری انسانی</button>
  <button class="tab" data-tab="nontake">۴. بخش‌های غیردیالوگ و بنچمارک</button>
</div>

<div id="tab-groups" class="panel active"></div>
<div id="tab-pairs" class="panel"></div>
<div id="tab-review" class="panel"></div>
<div id="tab-nontake" class="panel"></div>

<script>
const DATA = {safe_json};
const STORE_KEY = "mehtar_phase5_takes_review_v1";
let state = {{}};
try {{ state = JSON.parse(localStorage.getItem(STORE_KEY) || "{{}}"); }} catch (_) {{ state = {{}}; }}

function esc(s) {{ return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;"); }}
function save(id, field, val) {{
  if (!state[id]) state[id] = {{}};
  state[id][field] = val;
  try {{ localStorage.setItem(STORE_KEY, JSON.stringify(state)); }} catch (_) {{}}
}}
function vBadge(v) {{
  if (v === "PREFERRED_CANDIDATE") return "ok";
  if (v === "NEEDS_HUMAN_REVIEW") return "warn";
  if (v === "INCOMPARABLE") return "lilac";
  return "";
}}
function scoreBar(label, val, color) {{
  if (val === null || val === undefined) {{
    return `<div class="bar-wrap"><span>${{esc(label)}}</span><div class="bar"></div><span class="mono" style="color:#9aa7bd;">N/A</span></div>`;
  }}
  const pct = Math.max(0, Math.min(100, val));
  return `<div class="bar-wrap"><span>${{esc(label)}}</span><div class="bar"><span style="width:${{pct}}%;background:${{color}};"></span></div><span class="mono">${{pct.toFixed(1)}}</span></div>`;
}}

document.querySelectorAll(".tab").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
  }});
}});

function renderGroups() {{
  const host = document.getElementById("tab-groups");
  let html = "";
  DATA.groups.forEach(g => {{
    html += `<div class="card">
      <h3>${{esc(g.group_id)}}
        <span class="badge lilac">${{esc(g.group_type)}}</span>
        <span class="badge mono">${{g.ranking.length}} گزینه</span>
        ${{g.is_complementary_unique ? `<span class="badge ok">مکمل / غیرتکراری (حذف نشود)</span>` : ""}}
        ${{g.has_critical_fact_conflict ? `<span class="badge bad">تضاد فکت/عدد</span>` : ""}}
        <span class="badge warn">applied=false</span>
      </h3>`;
    if (g.hybrid_combination_proposal) {{
      const h = g.hybrid_combination_proposal;
      html += `<div class="hybrid"><strong>پیشنهاد ترکیبی مشروط (اعمال‌نشده):</strong>
        بیان/صوت از <span class="mono">${{esc(h.delivery_audio_candidate_take_id)}}</span> (${{esc(h.delivery_audio_source_id)}}) +
        تصویر از <span class="mono">${{esc(h.visual_picture_candidate_take_id)}}</span> (${{esc(h.visual_picture_source_id)}}).
        <div class="sub">پیش‌شرط‌های اجباری قبل از هر برش: <span class="mono">${{esc(h.constraints_required_before_any_edit.join(" | "))}}</span> | lip_sync=<span class="mono">${{esc(h.lip_sync_feasibility_status)}}</span></div>
      </div>`;
    }}
    html += `<div class="takes-grid">`;
    g.ranking.forEach(t => {{
      const sc = t.scores_uncalibrated;
      const cls = t.comparison_verdict === "PREFERRED_CANDIDATE" ? "preferred" : (t.comparison_verdict === "NEEDS_HUMAN_REVIEW" ? "review" : "");
      html += `<div class="take-box ${{cls}}">
        <div>
          <strong class="mono">${{esc(t.take_id)}}</strong>
          <span class="badge ${{vBadge(t.comparison_verdict)}}">${{esc(t.comparison_verdict)}}</span>
          <span class="badge">${{esc(t.take_category)}}</span>
        </div>
        <div class="sub mono">${{esc(t.source_id)}} | ${{t.start_sec.toFixed(2)}}–${{t.end_sec.toFixed(2)}}s | f${{t.start_frame}}–f${{t.end_frame_exclusive}} | پوشش داده: ${{(t.data_coverage.overall_ratio*100).toFixed(0)}}%</div>
        ${{t.evidence_frame_rel ? `<img class="frame-img" loading="lazy" src="${{esc(t.evidence_frame_rel)}}" alt="${{esc(t.take_id)}}" />` : ""}}
        ${{t.evidence_audio_rel ? `<audio controls preload="none" src="${{esc(t.evidence_audio_rel)}}"></audio>` : ""}}
        <div style="font-size:12.5px;background:#141a24;border-radius:7px;padding:7px 9px;border:1px solid var(--border);">${{esc(t.text_raw)}}</div>
        ${{scoreBar("مجموع*", sc.composite_0_100, "#bfe9ff")}}
        ${{scoreBar("بیان/صوت (0.42)", sc.delivery_expression_0_100, "#f8c8dc")}}
        ${{scoreBar("محتوا (0.30)", sc.content_integrity_0_100, "#d9c7fa")}}
        ${{scoreBar("تصویر (0.28)", sc.visual_quality_0_100, "#7be495")}}
        <div class="sub"><strong>دلیل وضعیت:</strong> ${{esc(t.verdict_reason)}}</div>
        ${{t.strengths.length ? `<div><strong style="font-size:11.5px;color:var(--ok);">قوت‌ها:</strong><ul class="compact">${{t.strengths.map(x=>`<li>${{esc(x)}}</li>`).join("")}}</ul></div>` : ""}}
        ${{t.flaws.length ? `<div><strong style="font-size:11.5px;color:var(--bad);">ایرادها:</strong><ul class="compact">${{t.flaws.map(x=>`<li>${{esc(x)}}</li>`).join("")}}</ul></div>` : ""}}
        ${{t.uncertainties.length ? `<div><strong style="font-size:11.5px;color:var(--warn);">عدم‌قطعیت‌ها:</strong><ul class="compact">${{t.uncertainties.map(x=>`<li>${{esc(x)}}</li>`).join("")}}</ul></div>` : ""}}
      </div>`;
    }});
    html += `</div></div>`;
  }});
  host.innerHTML = html;
}}

function renderPairs() {{
  const host = document.getElementById("tab-pairs");
  if (!DATA.pairwise.length) {{
    host.innerHTML = `<div class="card">هیچ جفت قابل مقایسه‌ای یافت نشد.</div>`;
    return;
  }}
  let html = `<div class="card"><h3>جفت‌های مقایسهٔ RapidFuzz و کنترل فکت (${{DATA.pairwise.length}})</h3><div class="scroll-x"><table><thead><tr>
    <th>گروه</th><th>برداشت A</th><th>برداشت B</th><th>token_set</th><th>partial</th><th>ordered_seq</th><th>تضاد فکت</th><th>وضعیت هم‌ارزی</th>
  </tr></thead><tbody>`;
  DATA.pairwise.forEach(p => {{
    html += `<tr>
      <td class="mono">${{esc(p.group_id)}}</td>
      <td class="mono">${{esc(p.take_a)}}</td>
      <td class="mono">${{esc(p.take_b)}}</td>
      <td class="mono">${{p.similarity.token_set}}</td>
      <td class="mono">${{p.similarity.partial}}</td>
      <td class="mono">${{p.similarity.ordered_seq}}</td>
      <td class="mono">${{esc(p.critical_fact_mismatches.join("; ") || "—")}}</td>
      <td><span class="badge">${{esc(p.equivalence_status)}}</span></td>
    </tr>`;
  }});
  html += `</tbody></table></div></div>`;
  host.innerHTML = html;
}}

function renderReview() {{
  const host = document.getElementById("tab-review");
  let html = `<div class="card"><h3>داوری انسانی (${{DATA.review_rows.length}} ردیف — ستون‌ها در فایل اصلی خالی‌اند)</h3>
    <div class="scroll-x"><table><thead><tr>
      <th>گروه</th><th>برداشت</th><th>منبع / فریم</th><th>دسته / پیشنهاد</th><th>داوری انسانی</th><th>انتخاب بهتر</th><th>تأیید هم‌ارزی</th><th>یادداشت</th>
    </tr></thead><tbody>`;
  DATA.review_rows.forEach(r => {{
    const st = state[r.take_id] || {{}};
    html += `<tr>
      <td class="mono">${{esc(r.group_id)}}</td>
      <td class="mono">${{esc(r.take_id)}}</td>
      <td class="mono">${{esc(r.source_id)}} f${{r.start_frame}}–f${{r.end_frame_exclusive}}</td>
      <td><span class="badge">${{esc(r.comparison_verdict)}}</span><div class="sub mono">${{esc(r.take_category)}}</div></td>
      <td><select onchange="save('${{r.take_id}}','human_verdict',this.value)">
        ${{["","AGREE","DISAGREE","SWAP_PREFERRED","UNCERTAIN"].map(o => `<option value="${{o}}" ${{(st.human_verdict||"")===o?"selected":""}}>${{o||"—"}}</option>`).join("")}}
      </select></td>
      <td><input type="text" style="width:110px" placeholder="take_id" value="${{esc(st.human_preferred_take_id||"")}}" oninput="save('${{r.take_id}}','human_preferred_take_id',this.value)"/></td>
      <td><select onchange="save('${{r.take_id}}','human_equivalence_verified',this.value)">
        ${{["","EQUIVALENT","NOT_EQUIVALENT","COMPLEMENTARY","INCOMPLETE","UNKNOWN"].map(o => `<option value="${{o}}" ${{(st.human_equivalence_verified||"")===o?"selected":""}}>${{o||"—"}}</option>`).join("")}}
      </select></td>
      <td><input type="text" style="width:140px" value="${{esc(st.notes||"")}}" oninput="save('${{r.take_id}}','notes',this.value)"/></td>
    </tr>`;
  }});
  html += `</tbody></table></div></div>`;
  host.innerHTML = html;
}}

function renderNonTakeAndBench() {{
  const host = document.getElementById("tab-nontake");
  let html = `<div class="card"><h3>آیتم‌های جداشدهٔ غیردیالوگ (${{DATA.non_take_items.length}})</h3>
    <div class="scroll-x"><table><thead><tr><th>شناسه</th><th>منبع</th><th>رده‌بندی</th><th>زمان / فریم</th><th>متن خام</th><th>دلیل</th></tr></thead><tbody>`;
  DATA.non_take_items.forEach(n => {{
    html += `<tr><td class="mono">${{esc(n.item_id)}}</td><td>${{esc(n.source_id)}}</td><td><span class="badge warn">${{esc(n.classification)}}</span></td>
      <td class="mono">${{n.start_sec.toFixed(2)}}–${{n.end_sec.toFixed(2)}}s (f${{n.start_frame}}–f${{n.end_frame_exclusive}})</td>
      <td>${{esc(n.text_raw)}}</td><td class="mono">${{esc(n.reason)}}</td></tr>`;
  }});
  html += `</tbody></table></div></div>
    <div class="card"><h3>بنچمارک و وضعیت اعتبارسنجی</h3>
    <pre class="mono" style="white-space:pre-wrap;font-size:11.5px;">${{esc(JSON.stringify(DATA.benchmark, null, 2))}}</pre></div>`;
  host.innerHTML = html;
}}

function csvCell(v) {{ return '"' + String(v ?? "").replace(/"/g,'""') + '"'; }}
function exportCSV() {{
  const cols = ["group_id","take_id","source_id","take_category","comparison_verdict","start_sec","end_sec","start_frame","end_frame_exclusive","composite_uncalibrated","delivery_uncalibrated","content_uncalibrated","visual_uncalibrated","data_coverage_ratio","speaker_label","human_verdict","human_preferred_take_id","human_equivalence_verified","notes"];
  const lines = [cols.map(csvCell).join(",")];
  DATA.review_rows.forEach(r => {{
    const st = state[r.take_id] || {{}};
    lines.push([r.group_id, r.take_id, r.source_id, r.take_category, r.comparison_verdict, r.start_sec, r.end_sec, r.start_frame, r.end_frame_exclusive, r.composite_uncalibrated??"", r.delivery_uncalibrated??"", r.content_uncalibrated??"", r.visual_uncalibrated??"", r.data_coverage_ratio, r.speaker_label, st.human_verdict||"", st.human_preferred_take_id||"", st.human_equivalence_verified||"", st.notes||""].map(csvCell).join(","));
  }});
  const blob = new Blob(["\\uFEFF" + lines.join("\\r\\n")], {{type:"text/csv;charset=utf-8"}});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "ground_truth_review.csv"; a.click();
}}
function clearSaved() {{ if (confirm("پیش‌نویس‌ها پاک شوند؟")) {{ localStorage.removeItem(STORE_KEY); state={{}}; renderReview(); }} }}

renderGroups(); renderPairs(); renderReview(); renderNonTakeAndBench();
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
