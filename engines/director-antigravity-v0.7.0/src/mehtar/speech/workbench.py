"""Offline self-contained Persian RTL HTML workbench for human speech review."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def build_review_workbench_html(
    *,
    sources: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    disagreements: list[dict[str, Any]],
    countdown_audits: list[dict[str, Any]],
    glossary_proposals: list[dict[str, Any]],
    suspicious_tokens: list[dict[str, Any]],
    model_comparison: dict[str, Any],
    out_path: Path,
) -> None:
    """Write standalone offline RTL HTML review workbench using relative audio paths."""
    # Convert absolute paths to paths relative to out_path.parent for portable ZIP playback.
    base_dir = out_path.parent.resolve()

    def _rel(abs_or_rel: str | None) -> str:
        if not abs_or_rel:
            return ""
        p = Path(abs_or_rel).resolve()
        try:
            return p.relative_to(base_dir).as_posix()
        except ValueError:
            # Fallback for workspace/audio_16k relative to workspace/phase2_1
            try:
                return ("../" + p.relative_to(base_dir.parent).as_posix())
            except ValueError:
                return p.name

    payload = {
        "sources": [
            {
                "source_id": s["source_id"],
                "fps": s["probe"]["video"]["avg_frame_rate"],
                "duration_sec": s["audio_16k"]["duration_sec"],
                "audio_url": _rel(s["audio_16k"]["path"]),
            }
            for s in sources
        ],
        "segments": [
            {
                "review_id": f"SEG_{i+1:04d}",
                "source_id": seg["source_id"],
                "item_type": "speech_segment",
                "start_sec": seg["start_sec"],
                "end_sec": seg["end_sec"],
                "start_pts": seg["start_pts"],
                "end_pts": seg["end_pts"],
                "start_frame": seg["start_frame"],
                "end_frame_exclusive": seg["end_frame_exclusive"],
                "text_raw": seg["text_raw"],
                "text_display": seg["text_display"],
                "text_display_suggested": seg.get("text_display_suggested", seg["text_display"]),
                "small_text": seg.get("small_text_context", ""),
                "medium_text": seg.get("medium_text_context", seg["text_raw"]),
                "large_text": seg.get("large_text_context", ""),
                "event_type": seg.get("event_type", "speech_segment"),
                "evidence_id": seg.get("evidence_id") or "",
                "audio_url": _rel(seg.get("local_audio_url")),
            }
            for i, seg in enumerate(segments)
        ],
        "disagreements": [
            {
                **d,
                "audio_url": _rel(d.get("evidence_audio_path")),
            }
            for d in disagreements
        ],
        "countdowns": [
            {
                **c,
                "audio_url": _rel(c.get("evidence_audio_path")),
            }
            for c in countdown_audits
        ],
        "glossary": glossary_proposals,
        "suspicious": [
            {
                **t,
                "audio_url": _rel(t.get("evidence_audio_path")),
            }
            for t in suspicious_tokens
        ],
        "model_summary": model_comparison,
    }

    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    page = f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>میز بازبینی انسانی گفتار مهتر — فاز ۲.۱ (v0.2.1)</title>
<style>
  :root {{
    --bg: #0f131a;
    --card: #171d27;
    --card-2: #1f2735;
    --border: #2b364a;
    --text: #eef2f7;
    --muted: #9aa7bd;
    --accent: #f8c8dc;
    --blue: #bfe9ff;
    --lilac: #d9c7fa;
    --ivory: #fff8ed;
    --warn: #f5b971;
    --ok: #7be495;
    --bad: #ff8a8a;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 20px; background: var(--bg); color: var(--text);
    font-family: system-ui, -apple-system, "Segoe UI", Tahoma, sans-serif; line-height: 1.65;
  }}
  header {{
    background: linear-gradient(135deg, #1b2332, #231d2f);
    border: 1px solid var(--border); border-radius: 14px; padding: 18px 22px; margin-bottom: 18px;
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 14px;
  }}
  h1 {{ margin: 0 0 6px; font-size: 20px; color: var(--ivory); }}
  .sub {{ color: var(--muted); font-size: 13px; }}
  .toolbar {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
  button, select, input, textarea {{
    font-family: inherit; font-size: 13px; border-radius: 8px;
    border: 1px solid var(--border); background: var(--card-2); color: var(--text);
  }}
  button {{ padding: 8px 14px; cursor: pointer; font-weight: 600; transition: 0.15s; }}
  button:hover {{ border-color: var(--blue); }}
  button.primary {{ background: #2c4a63; border-color: var(--blue); color: var(--ivory); }}
  button.accent {{ background: #4a2e3e; border-color: var(--accent); color: var(--ivory); }}
  .badge {{
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px;
    background: var(--card-2); border: 1px solid var(--border); color: var(--blue); margin-inline-start: 6px;
  }}
  .badge.warn {{ color: var(--warn); border-color: #6b4e27; }}
  .badge.lilac {{ color: var(--lilac); border-color: #4f426b; }}
  .badge.pink {{ color: var(--accent); border-color: #663d51; }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }}
  .tab.active {{ background: #2a3950; border-color: var(--blue); color: var(--ivory); }}
  .panel {{ display: none; }}
  .panel.active {{ display: block; }}
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 15px 17px; margin-bottom: 12px;
  }}
  .card-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px; margin-bottom: 10px; }}
  audio {{ width: 100%; height: 34px; margin: 6px 0; }}
  .grid3 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; margin: 8px 0; }}
  .box {{
    background: var(--card-2); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-size: 13px;
  }}
  .box .lbl {{ font-size: 11px; color: var(--muted); display: block; margin-bottom: 4px; }}
  .edit-grid {{ display: grid; grid-template-columns: 2.2fr 0.7fr 0.7fr 0.9fr 0.9fr; gap: 8px; margin-top: 8px; }}
  @media (max-width: 900px) {{ .edit-grid {{ grid-template-columns: 1fr; }} }}
  textarea, input[type="number"], input[type="text"], select {{ width: 100%; padding: 7px 9px; }}
  textarea {{ min-height: 46px; resize: vertical; }}
  .note-row {{ margin-top: 6px; }}
  .stats {{ font-size: 13px; color: var(--ok); }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; direction: ltr; display: inline-block; }}
  .hint {{ background: #1e2430; border-right: 3px solid var(--warn); padding: 10px 14px; border-radius: 8px; margin-bottom: 14px; font-size: 13px; color: #e9d7bf; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>میز بازبینی انسانی گفتار فارسی مهتر (فاز ۲.۱ — v0.2.1)</h1>
    <div class="sub">آفلاین و محلی | بدون API خارجی | گوینده تا اثبات انسانی <span class="mono">UNKNOWN</span> باقی می‌ماند | اختلاف مدل‌ها «خطای قطعی» نیست</div>
  </div>
  <div class="toolbar">
    <span class="stats" id="progressText">بازبینی‌شده: 0</span>
    <button class="primary" onclick="exportCSV()">خروجی ground_truth_review.csv</button>
    <button class="accent" onclick="exportJSON()">خروجی human_review.json</button>
    <button onclick="clearSaved()">پاک‌کردن پیش‌نویس مرورگر</button>
  </div>
</header>

<div class="hint">
  راهنما: متن خام و زمان‌بندی ماشینی به‌هیچ‌وجه تغییر نمی‌کنند. لطفاً پس از شنیدن هر بخش، متن صحیح محاوره‌ای و در صورت نیاز زمان شروع/پایان (بر حسب میلی‌ثانیه) را در کادرهای «تأیید انسانی» وارد کنید. پس از دانلود CSV، می‌توانید با دستور <span class="mono">mehtar evaluate-speech --review-csv ground_truth_review.csv</span> شاخص‌های واقعی <span class="mono">WER / CER / Median / P95</span> را محاسبه کنید.
</div>

<div class="tabs">
  <button class="tab active" data-tab="rushes">۱. پخش راش‌ها و بازبینی قطعات</button>
  <button class="tab" data-tab="diffs">۲. اختلاف‌های سه مدل (Small/Medium/Large)</button>
  <button class="tab" data-tab="countdowns">۳. ممیزی شمارش‌ها (با حاشیه ≥۱ ثانیه)</button>
  <button class="tab" data-tab="glossary">۴. پیشنهادهای فرهنگ برند و کلمات مشکوک</button>
</div>

<div id="tab-rushes" class="panel active"></div>
<div id="tab-diffs" class="panel"></div>
<div id="tab-countdowns" class="panel"></div>
<div id="tab-glossary" class="panel"></div>

<script>
const DATA = {safe_json};
const STORE_KEY = "mehtar_phase2_1_review_v1";
let state = {{}};
try {{ state = JSON.parse(localStorage.getItem(STORE_KEY) || "{{}}"); }} catch (_) {{ state = {{}}; }}

function esc(s) {{
  return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}}
function saveState() {{
  try {{ localStorage.setItem(STORE_KEY, JSON.stringify(state)); }} catch (_) {{}}
  updateProgress();
}}
function updateField(id, field, val) {{
  if (!state[id]) state[id] = {{}};
  state[id][field] = val;
  saveState();
}}
function applyText(id, txt) {{
  const el = document.getElementById("txt_" + id);
  if (el) {{ el.value = txt; updateField(id, "human_text_verified", txt); }}
}}
function updateProgress() {{
  const done = Object.values(state).filter(x => (x.human_text_verified && x.human_text_verified.trim()) || (x.human_verdict && x.human_verdict.trim())).length;
  document.getElementById("progressText").textContent = "بازبینی‌شده: " + done + " از " + (DATA.segments.length + DATA.disagreements.length + DATA.countdowns.length);
}}

document.querySelectorAll(".tab").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
  }});
}});

function renderRushes() {{
  const host = document.getElementById("tab-rushes");
  let html = `<div class="card"><h3>فایل‌های صوتی کامل هر راش (۱۶kHz mono PCM)</h3><div class="grid3">`;
  DATA.sources.forEach(s => {{
    html += `<div class="box"><span class="lbl"><strong>${{esc(s.source_id)}}</strong> — FPS <span class="mono">${{esc(s.fps)}}</span> | مدت <span class="mono">${{esc(s.duration_sec)}}s</span></span><audio controls preload="metadata" src="${{esc(s.audio_url)}}"></audio></div>`;
  }});
  html += `</div></div>`;

  DATA.segments.forEach(seg => {{
    const st = state[seg.review_id] || {{}};
    html += `<div class="card">
      <div class="card-head">
        <div><strong>${{esc(seg.source_id)}}</strong> <span class="badge">${{esc(seg.review_id)}}</span>
        <span class="badge lilac mono">${{seg.start_sec.toFixed(3)}}s → ${{seg.end_sec.toFixed(3)}}s | f${{seg.start_frame}}–f${{seg.end_frame_exclusive}} | pts ${{seg.start_pts}}–${{seg.end_pts}}</span></div>
        <div>
          <button onclick="applyText('${{seg.review_id}}', ${{JSON.stringify(seg.text_raw)}})">کپی خام</button>
          <button onclick="applyText('${{seg.review_id}}', ${{JSON.stringify(seg.text_display_suggested)}})">کپی پیشنهاد فرهنگ</button>
        </div>
      </div>
      ${{seg.audio_url ? `<audio controls preload="none" src="${{esc(seg.audio_url)}}"></audio>` : ""}}
      <div class="grid3">
        <div class="box"><span class="lbl">متن خام (Medium/منتخب — تغییرناپذیر)</span>${{esc(seg.text_raw)}}</div>
        <div class="box"><span class="lbl">متن نمایشی (بدون پیشنهاد برند)</span>${{esc(seg.text_display)}}</div>
        <div class="box"><span class="lbl">پیشنهاد نمایشی فرهنگ (PROPOSED)</span>${{esc(seg.text_display_suggested)}}</div>
      </div>
      <div class="edit-grid">
        <div><label class="sub">متن تأییدشدهٔ انسانی</label><textarea id="txt_${{seg.review_id}}" oninput="updateField('${{seg.review_id}}','human_text_verified',this.value)">${{esc(st.human_text_verified || "")}}</textarea></div>
        <div><label class="sub">شروع (ms)</label><input type="number" step="1" placeholder="${{Math.round(seg.start_sec*1000)}}" value="${{esc(st.human_start_ms_verified || "")}}" oninput="updateField('${{seg.review_id}}','human_start_ms_verified',this.value)" /></div>
        <div><label class="sub">پایان (ms)</label><input type="number" step="1" placeholder="${{Math.round(seg.end_sec*1000)}}" value="${{esc(st.human_end_ms_verified || "")}}" oninput="updateField('${{seg.review_id}}','human_end_ms_verified',this.value)" /></div>
        <div><label class="sub">گوینده</label><select onchange="updateField('${{seg.review_id}}','human_speaker_label',this.value)">
          ${{["UNKNOWN","PRESENTER","OFFCAMERA_CREW","OTHER"].map(o => `<option value="${{o}}" ${{(st.human_speaker_label||"UNKNOWN")===o?"selected":""}}>${{o}}</option>`).join("")}}
        </select></div>
        <div><label class="sub">وضعیت بازبینی</label><select onchange="updateField('${{seg.review_id}}','human_verdict',this.value)">
          ${{["","APPROVE","EDIT","REJECT_NOISE","KEEP_PAUSE","FLAG_STUTTER"].map(o => `<option value="${{o}}" ${{(st.human_verdict||"")===o?"selected":""}}>${{o||"— انتخاب —"}}</option>`).join("")}}
        </select></div>
      </div>
      <div class="note-row"><input type="text" placeholder="یادداشت انسانی..." value="${{esc(st.notes || "")}}" oninput="updateField('${{seg.review_id}}','notes',this.value)" /></div>
    </div>`;
  }});
  host.innerHTML = html;
}}

function renderDiffs() {{
  const host = document.getElementById("tab-diffs");
  let html = `<div class="card"><h3>اختلاف‌های خام بین Small، Medium و Large-v3 (تعداد: ${{DATA.disagreements.length}})</h3><div class="sub">اختلاف دو مدل خطای قطعی نیست؛ برای تعیین حقیقت صوت را بشنوید.</div></div>`;
  DATA.disagreements.forEach(d => {{
    const st = state[d.disagreement_id] || {{}};
    html += `<div class="card">
      <div class="card-head">
        <div><strong>${{esc(d.source_id)}}</strong> <span class="badge warn">${{esc(d.disagreement_id)}}</span> <span class="badge pink">${{esc(d.agreement_pattern)}}</span>
        <span class="badge lilac mono">${{d.start_sec.toFixed(3)}}s → ${{d.end_sec.toFixed(3)}}s | f${{d.start_frame}}–f${{d.end_frame_exclusive}}</span></div>
      </div>
      <audio controls preload="none" src="${{esc(d.audio_url)}}"></audio>
      <div class="grid3">
        <div class="box"><span class="lbl">Small (raw)</span>${{esc(d.small_text || "—")}}</div>
        <div class="box"><span class="lbl">Medium (raw)</span>${{esc(d.medium_text || "—")}}</div>
        <div class="box"><span class="lbl">Large-v3 (raw)</span>${{esc(d.large_text ?? "اجرا نشده")}}</div>
      </div>
      <div class="edit-grid">
        <div><input type="text" placeholder="متن صحیح شنیده‌شده..." value="${{esc(st.human_text_verified || "")}}" oninput="updateField('${{d.disagreement_id}}','human_text_verified',this.value)" /></div>
        <div><input type="number" step="1" placeholder="${{Math.round(d.start_sec*1000)}}" value="${{esc(st.human_start_ms_verified || "")}}" oninput="updateField('${{d.disagreement_id}}','human_start_ms_verified',this.value)" /></div>
        <div><input type="number" step="1" placeholder="${{Math.round(d.end_sec*1000)}}" value="${{esc(st.human_end_ms_verified || "")}}" oninput="updateField('${{d.disagreement_id}}','human_end_ms_verified',this.value)" /></div>
        <div><select onchange="updateField('${{d.disagreement_id}}','human_speaker_label',this.value)">
          ${{["UNKNOWN","PRESENTER","OFFCAMERA_CREW","OTHER"].map(o => `<option value="${{o}}" ${{(st.human_speaker_label||"UNKNOWN")===o?"selected":""}}>${{o}}</option>`).join("")}}
        </select></div>
        <div><select onchange="updateField('${{d.disagreement_id}}','human_verdict',this.value)">
          ${{["","APPROVE_MEDIUM","APPROVE_LARGE","APPROVE_SMALL","CUSTOM_EDIT","NOISE_OR_HALLUCINATION"].map(o => `<option value="${{o}}" ${{(st.human_verdict||"")===o?"selected":""}}>${{o||"— انتخاب —"}}</option>`).join("")}}
        </select></div>
      </div>
    </div>`;
  }});
  host.innerHTML = html;
}}

function renderCountdowns() {{
  const host = document.getElementById("tab-countdowns");
  let html = "";
  DATA.countdowns.forEach(c => {{
    const st = state[c.audit_id] || {{}};
    html += `<div class="card">
      <div class="card-head">
        <div><strong>${{esc(c.source_id)}}</strong> <span class="badge warn">${{esc(c.audit_id)}}</span>
        <span class="badge lilac mono">${{c.target_start_sec.toFixed(3)}}s → ${{c.target_end_sec.toFixed(3)}}s | f${{c.start_frame}}–f${{c.end_frame_exclusive}} | برش صوتی ${{c.snippet_start_sec.toFixed(3)}}s→${{c.snippet_end_sec.toFixed(3)}}s</span></div>
        <span class="badge">گوینده: ${{esc(c.speaker_label)}}</span>
      </div>
      <audio controls preload="none" src="${{esc(c.audio_url)}}"></audio>
      <div class="grid3">
        <div class="box"><span class="lbl">متن هدف (Medium)</span>${{esc(c.cue_text_medium)}}</div>
        <div class="box"><span class="lbl">توافق با Small / Large</span>Small: ${{esc(c.small_match)}} | Large: ${{esc(c.large_match)}}</div>
        <div class="box"><span class="lbl">تداخل گفتار / انرژی</span>تداخل: ${{esc(c.overlap_with_other_speech)}} | RMS: <span class="mono">${{esc(c.rms_dbfs)}} dBFS</span></div>
      </div>
      <div class="edit-grid">
        <div><input type="text" placeholder="توضیح/متن دقیق شمارش..." value="${{esc(st.human_text_verified || "")}}" oninput="updateField('${{c.audit_id}}','human_text_verified',this.value)" /></div>
        <div><input type="number" placeholder="${{Math.round(c.target_start_sec*1000)}}" value="${{esc(st.human_start_ms_verified || "")}}" oninput="updateField('${{c.audit_id}}','human_start_ms_verified',this.value)" /></div>
        <div><input type="number" placeholder="${{Math.round(c.target_end_sec*1000)}}" value="${{esc(st.human_end_ms_verified || "")}}" oninput="updateField('${{c.audit_id}}','human_end_ms_verified',this.value)" /></div>
        <div><select onchange="updateField('${{c.audit_id}}','human_speaker_label',this.value)">
          ${{["UNKNOWN","OFFCAMERA_CREW","PRESENTER","OTHER"].map(o => `<option value="${{o}}" ${{(st.human_speaker_label||"UNKNOWN")===o?"selected":""}}>${{o}}</option>`).join("")}}
        </select></div>
        <div><select onchange="updateField('${{c.audit_id}}','human_verdict',this.value)">
          ${{["","CONFIRM_COUNTDOWN_DROP","KEEP_SPEECH","FALSE_POSITIVE","UNCERTAIN"].map(o => `<option value="${{o}}" ${{(st.human_verdict||"")===o?"selected":""}}>${{o||"— انتخاب —"}}</option>`).join("")}}
        </select></div>
      </div>
    </div>`;
  }});
  host.innerHTML = html || `<div class="card">مورد شمارش ثبت نشده است.</div>`;
}}

function renderGlossaryAndSuspicious() {{
  const host = document.getElementById("tab-glossary");
  let html = `<div class="card"><h3>کلمات مشکوک لبه/Padding (${{DATA.suspicious.length}})</h3>`;
  DATA.suspicious.forEach(t => {{
    html += `<div class="box" style="margin-bottom:8px;"><strong>${{esc(t.source_id)}}</strong> — «${{esc(t.text_raw)}}» <span class="badge warn mono">${{t.start_sec.toFixed(3)}}s→${{t.end_sec.toFixed(3)}}s (f${{t.start_frame}}–f${{t.end_frame_exclusive}})</span> <span class="badge">${{esc(t.reason)}}</span>
    ${{t.audio_url ? `<audio controls preload="none" src="${{esc(t.audio_url)}}"></audio>` : ""}}</div>`;
  }});
  html += `</div><div class="card"><h3>پیشنهادهای فرهنگ برند و محاوره (${{DATA.glossary.length}} — فقط پیشنهادی)</h3>`;
  DATA.glossary.forEach(g => {{
    html += `<div class="box" style="margin-bottom:6px;"><span class="badge lilac">${{esc(g.rule_id)}}</span> <strong>${{esc(g.source_id)}}</strong>: «${{esc(g.raw_matched)}}» ← پیشنهادی: «<strong>${{esc(g.suggested_display)}}</strong>» <span class="badge">${{esc(g.status)}}</span> <div class="sub">${{esc(g.context_hint)}} | منشأ: <span class="mono">${{esc(g.source_authority)}}</span></div></div>`;
  }});
  html += `</div>`;
  host.innerHTML = html;
}}

function csvCell(v) {{
  const s = String(v ?? "").replace(/"/g, '""');
  return `"${{s}}"`;
}}
function downloadBlob(content, filename, mime) {{
  const blob = new Blob([content], {{ type: mime }});
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = filename; a.click();
  URL.revokeObjectURL(url);
}}
function collectRows() {{
  const rows = [];
  DATA.segments.forEach(seg => {{
    const st = state[seg.review_id] || {{}};
    rows.push({{
      review_id: seg.review_id, source_id: seg.source_id, item_type: "speech_segment",
      start_sec: seg.start_sec, end_sec: seg.end_sec,
      start_frame: seg.start_frame, end_frame_exclusive: seg.end_frame_exclusive,
      start_pts: seg.start_pts, end_pts: seg.end_pts,
      asr_text_raw: seg.text_raw, asr_text_display: seg.text_display,
      event_type: seg.event_type, evidence_id: seg.evidence_id,
      human_text_verified: st.human_text_verified || "",
      human_start_ms_verified: st.human_start_ms_verified || "",
      human_end_ms_verified: st.human_end_ms_verified || "",
      human_speaker_label: st.human_speaker_label || "",
      human_verdict: st.human_verdict || "",
      notes: st.notes || ""
    }});
  }});
  DATA.disagreements.forEach(d => {{
    const st = state[d.disagreement_id] || {{}};
    rows.push({{
      review_id: d.disagreement_id, source_id: d.source_id, item_type: "model_disagreement",
      start_sec: d.start_sec, end_sec: d.end_sec,
      start_frame: d.start_frame, end_frame_exclusive: d.end_frame_exclusive,
      start_pts: d.start_pts, end_pts: d.end_pts,
      asr_text_raw: d.medium_text, asr_text_display: d.large_text || "",
      event_type: d.agreement_pattern, evidence_id: d.disagreement_id,
      human_text_verified: st.human_text_verified || "",
      human_start_ms_verified: st.human_start_ms_verified || "",
      human_end_ms_verified: st.human_end_ms_verified || "",
      human_speaker_label: st.human_speaker_label || "",
      human_verdict: st.human_verdict || "",
      notes: st.notes || ""
    }});
  }});
  DATA.countdowns.forEach(c => {{
    const st = state[c.audit_id] || {{}};
    rows.push({{
      review_id: c.audit_id, source_id: c.source_id, item_type: "countdown_audit",
      start_sec: c.target_start_sec, end_sec: c.target_end_sec,
      start_frame: c.start_frame, end_frame_exclusive: c.end_frame_exclusive,
      start_pts: c.start_pts, end_pts: c.end_pts,
      asr_text_raw: c.cue_text_medium, asr_text_display: "",
      event_type: "countdown_audit", evidence_id: c.audit_id,
      human_text_verified: st.human_text_verified || "",
      human_start_ms_verified: st.human_start_ms_verified || "",
      human_end_ms_verified: st.human_end_ms_verified || "",
      human_speaker_label: st.human_speaker_label || "",
      human_verdict: st.human_verdict || "",
      notes: st.notes || ""
    }});
  }});
  return rows;
}}
function exportCSV() {{
  const rows = collectRows();
  const cols = Object.keys(rows[0] || {{}});
  const lines = [cols.map(csvCell).join(",")];
  rows.forEach(r => lines.push(cols.map(c => csvCell(r[c])).join(",")));
  downloadBlob("\\uFEFF" + lines.join("\\r\\n"), "ground_truth_review.csv", "text/csv;charset=utf-8");
}}
function exportJSON() {{
  downloadBlob(JSON.stringify({{ exported_at: new Date().toISOString(), rows: collectRows() }}, null, 2), "human_review.json", "application/json;charset=utf-8");
}}
function clearSaved() {{
  if (confirm("پیش‌نویس‌های ذخیره‌شده در مرورگر پاک شوند؟")) {{
    localStorage.removeItem(STORE_KEY); state = {{}};
    renderRushes(); renderDiffs(); renderCountdowns(); updateProgress();
  }}
}}

renderRushes(); renderDiffs(); renderCountdowns(); renderGlossaryAndSuspicious(); updateProgress();
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(page, encoding="utf-8")
