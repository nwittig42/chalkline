"""Stage D: gather every charted play from a game, group repeats, and write the playbook page."""
from __future__ import annotations

import argparse
import html
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

SIDE = re.compile(r"\s+(left|right)\b", re.I)


def play_key(p: dict) -> tuple[str, str, str]:
    """Same call, mirrored, is one play: strip left/right before grouping."""
    formation = SIDE.sub("", p["title"].split(",")[0]).strip()
    concept = SIDE.sub("", p.get("concept") or "").strip()
    if p["play_type"] != "pass":
        concept = ""
    return formation, p["play_type"], concept


def chartable(p: dict) -> tuple[bool, str]:
    if p.get("late_lock"):
        return False, "could not read this play: the field was only found after the snap"
    if p.get("no_set"):
        return False, "could not read this play: the shot starts after the snap, so no formation was seen"
    if not p.get("scrimmage", True):
        return False, "could not read this play: no set line of scrimmage was found"
    if p["offense_seen"] < 8 or p["defense_seen"] < 7:
        return False, f"only {p['offense_seen']} offense and {p['defense_seen']} defense in view"
    if p["play_type"] == "unclear":
        return True, "run or pass unclear"
    return True, ""


def _gain(ps: list[dict]) -> float | None:
    g = [p["yards_gained"] for p in ps if p.get("yards_gained") is not None]
    return round(sum(g) / len(g), 1) if g else None


def tendencies(good: list[dict]) -> dict:
    """What a coach asks first: what do they do out of each look, and what do they call most."""
    by_form: dict[str, list[dict]] = defaultdict(list)
    by_call: dict[tuple, list[dict]] = defaultdict(list)
    for p in good:
        by_form[play_key(p)[0]].append(p)
        by_call[play_key(p)].append(p)
    forms = []
    for name, ps in sorted(by_form.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        run = sum(p["play_type"] == "run" for p in ps)
        pas = sum(p["play_type"] == "pass" for p in ps)
        known = run + pas
        forms.append({"formation": name, "plays": len(ps), "run": run, "pass": pas, "unclear": len(ps) - known,
                      "run_pct": round(100 * run / known) if known else None, "avg_gain": _gain(ps),
                      "gain_n": sum(p.get("yards_gained") is not None for p in ps)})
    calls = []
    for (formation, kind, concept), ps in sorted(by_call.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:10]:
        calls.append({"call": formation + (f": {concept}" if concept else f" ({kind})"), "plays": len(ps),
                      "avg_gain": _gain(ps)})
    run = [p for p in good if p["play_type"] == "run"]
    pas = [p for p in good if p["play_type"] == "pass"]
    return {"plays": len(good), "run": len(run), "pass": len(pas), "run_avg_gain": _gain(run),
            "pass_avg_gain": _gain(pas), "avg_gain": _gain(good), "formations": forms, "calls": calls}


def _tendency_html(t: dict) -> str:
    def g(v):
        return "n/a" if v is None else f"{v:+.1f} yd"

    def bar(f):
        if f["run_pct"] is None:
            return ""
        return (f'<span class="bar" role="img" aria-label="{f["run_pct"]}% run"><span style="width:{f["run_pct"]}%"></span></span>')

    rows = "".join(f"<tr><th scope='row'>{html.escape(f['formation'])}</th><td>{f['plays']}</td><td>{f['run']}</td>"
                   f"<td>{f['pass']}</td><td>{'' if f['run_pct'] is None else str(f['run_pct']) + '%'} {bar(f)}</td>"
                   f"<td>{g(f['avg_gain'])}</td></tr>" for f in t["formations"])
    calls = "".join(f"<tr><th scope='row'>{html.escape(c['call'])}</th><td>{c['plays']}</td><td>{g(c['avg_gain'])}</td></tr>"
                    for c in t["calls"])
    known = t["run"] + t["pass"]
    split = f"{round(100 * t['run'] / known)}% run, {round(100 * t['pass'] / known)}% pass" if known else "no plays typed"
    return f"""<section class="tend"><h2>Tendencies</h2>
<p class="lede">Overall: {split} over {t['plays']} charted plays. Average gain {g(t['avg_gain'])}
(run {g(t['run_avg_gain'])}, pass {g(t['pass_avg_gain'])}). Gains are measured from tracking, only on plays
where the ball carrier could be followed, so they cover fewer plays than the counts do.</p>
<div class="tables"><table><caption>Run or pass by formation</caption>
<thead><tr><th scope="col">Formation</th><th scope="col">Plays</th><th scope="col">Run</th><th scope="col">Pass</th><th scope="col">Run share</th><th scope="col">Avg gain</th></tr></thead>
<tbody>{rows or '<tr><td colspan="6">None charted</td></tr>'}</tbody></table>
<table><caption>Most-used calls</caption>
<thead><tr><th scope="col">Call</th><th scope="col">Times</th><th scope="col">Avg gain</th></tr></thead>
<tbody>{calls or '<tr><td colspan="3">None charted</td></tr>'}</tbody></table></div></section>"""


def export_pdf(folder: Path, title: str, good: list[dict], ordered: list, t: dict) -> Path:
    """A printable playbook: one summary page, then the diagrams four to a page, grouped by call."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    def g(v):
        return "n/a" if v is None else f"{v:+.1f}"

    out = folder / "playbook.pdf"
    with PdfPages(out) as pdf:
        fig = plt.figure(figsize=(8.5, 11))
        fig.text(0.07, 0.94, title, fontsize=22, weight="bold")
        known = t["run"] + t["pass"]
        split = f"{round(100 * t['run'] / known)}% run / {round(100 * t['pass'] / known)}% pass" if known else "no plays typed"
        fig.text(0.07, 0.91, f"{t['plays']} plays charted automatically. {split}. Average gain {g(t['avg_gain'])} yd.", fontsize=10)
        fig.text(0.07, 0.893, "Names are read from player positions alone: a first pass to correct, not a final chart.",
                 fontsize=8.5, color="#555")
        ax = fig.add_axes([0.07, 0.47, 0.86, 0.40]); ax.axis("off")
        ax.set_title("Run or pass by formation", loc="left", fontsize=12, weight="bold")
        rows = [[f["formation"], f["plays"], f["run"], f["pass"], "" if f["run_pct"] is None else f"{f['run_pct']}%", g(f["avg_gain"])]
                for f in t["formations"][:16]] or [["none charted", "", "", "", "", ""]]
        tb = ax.table(cellText=rows, colLabels=["Formation", "Plays", "Run", "Pass", "Run share", "Avg gain"],
                      loc="upper left", cellLoc="left", colWidths=[0.42, 0.1, 0.1, 0.1, 0.14, 0.14])
        tb.auto_set_font_size(False); tb.set_fontsize(9); tb.scale(1, 1.35)
        ax = fig.add_axes([0.07, 0.05, 0.86, 0.38]); ax.axis("off")
        ax.set_title("Most-used calls", loc="left", fontsize=12, weight="bold")
        rows = [[c["call"][:70], c["plays"], g(c["avg_gain"])] for c in t["calls"]] or [["none charted", "", ""]]
        tb = ax.table(cellText=rows, colLabels=["Call", "Times", "Avg gain"], loc="upper left", cellLoc="left",
                      colWidths=[0.72, 0.12, 0.16])
        tb.auto_set_font_size(False); tb.set_fontsize(9); tb.scale(1, 1.35)
        pdf.savefig(fig); plt.close(fig)

        cards = [(formation + (f": {concept}" if concept else f" ({kind})"), len(ps), p)
                 for (formation, kind, concept), ps in ordered for p in ps]
        for i in range(0, len(cards), 4):
            fig, axes = plt.subplots(2, 2, figsize=(8.5, 11))
            fig.subplots_adjust(left=0.04, right=0.96, top=0.95, bottom=0.03, hspace=0.16, wspace=0.06)
            for ax, item in zip(axes.flat, cards[i:i + 4] + [None] * 4):
                ax.axis("off")
                if item is None:
                    continue
                name, n, p = item
                img = folder / f"{p['clip']}_simple.png"
                if img.exists():
                    ax.imshow(plt.imread(img))
                gain = "" if p.get("yards_gained") is None else f", {p['yards_gained']:+.0f} yd"
                spot = f", {p['ball_on']}" if p.get("ball_on") else ""
                ax.set_title(f"{name[:52]}  (called {n}x)\n{p.get('film_time') or ''} into film, {p['play_type']}{gain}{spot}",
                             fontsize=8, loc="left")
            pdf.savefig(fig, dpi=150); plt.close(fig)
    return out


def build(folder: Path, title: str, pdf: bool = False) -> Path:
    plays = [json.loads(f.read_text()) for f in sorted(folder.glob("*_play.json"))]
    results = folder / "results.json"
    attempted = json.loads(results.read_text()) if results.exists() else []
    good, weak = [], []
    for p in plays:
        ok, note = chartable(p)
        p["note"] = note
        (good if ok else weak).append(p)
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for p in good:
        groups[play_key(p)].append(p)
    ordered = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    formations = Counter(k[0] for k, v in groups.items() for _ in v)
    types = Counter(p["play_type"] for p in good)
    tend = tendencies(good)
    (folder / "tendencies.json").write_text(json.dumps(tend, indent=1))
    no_lock = [r for r in attempted if not (folder / f"{r['clip']}_play.json").exists()]

    def when(p: dict) -> str:
        return p.get("film_time") or "time n/a"

    def card(p: dict) -> str:
        img = f"{p['clip']}_simple.png"
        routes = ", ".join(f"{r['route']}" for r in sorted(p.get("routes", []), key=lambda r: r["w"])) or "none read"
        note = f'<p class="note">{html.escape(p["note"])}</p>' if p["note"] else ""
        kind = p["play_type"] + (" (likely)" if p.get("play_type_confidence") == "likely" else "")
        why = html.escape(p.get("play_type_evidence") or "")
        clip, tracked = p.get("clip_file"), p.get("tracked_file")
        if clip and tracked:
            video = (f'<div class="film"><video controls preload="metadata" playsinline src="{tracked}" '
                     f'data-plain="{clip}" data-tracked="{tracked}"></video>'
                     f'<button type="button" class="tog" aria-pressed="true">Tracking on</button></div>')
        elif clip:
            video = f'<video controls preload="metadata" playsinline src="{clip}"></video>'
        else:
            video = '<p class="note">no clip cut for this play</p>'
        dbg = f'<br><a href="{p["clip"]}.mp4">tracking video</a>' if (folder / f"{p['clip']}.mp4").exists() else ""
        result = ""
        if p.get("yards_gained") is not None:
            result = f"<br>Result: {p['yards_gained']:+.0f} yd" + (f", ball on the {html.escape(p['ball_on'])}" if p.get("ball_on") else "")
        elif p.get("ball_on"):
            result = f"<br>Ball on the {html.escape(p['ball_on'])}"
        return f"""<figure id="{p['clip']}">
  <div class="when">{when(p)} <span>into the film</span></div>
  {video}
  <a href="{img}"><img src="{img}" alt="Diagram of {html.escape(p['title'])}" loading="lazy"></a>
  <figcaption><b>{html.escape(p['title'])}</b><br>{p['personnel']} personnel, {kind}
  <br><span class="why">Why {html.escape(p['play_type'])}: {why or 'no evidence recorded'}</span>
  <br>Routes: {html.escape(routes)}<br>Defense: {html.escape(p['defense_front'])}, {html.escape(p['defense_shell'])}{result}
  {dbg}{note}</figcaption></figure>"""

    sections = []
    for (formation, kind, concept), ps in ordered:
        ps.sort(key=lambda p: p.get("film_time_s", 0))
        name = formation + (f": {concept}" if concept else f" ({kind})")
        times = ", ".join(f'<a href="#{p["clip"]}">{when(p)}</a>' for p in ps)
        sections.append(f"""<section><h2>{html.escape(name)} <span class="count">called {len(ps)}x</span></h2>
<p class="times">Every time they ran it: {times}</p>
<div class="grid">{''.join(card(p) for p in ps)}</div></section>""")
    weak_html = ""
    if weak:
        weak_html = "<section><h2>Charted with too few players in view</h2><div class='grid'>" + \
            "".join(card(p) for p in weak) + "</div></section>"
    skipped = ""
    if no_lock:
        def reason(r):
            if r.get("simple_error") or r.get("error"):
                return "players could not be sorted into offense and defense"
            view = (r.get("field") or {}).get("view", "")
            if view == "endzone":
                return "end-zone camera angle"
            return "field markings not readable (tight shot or steep angle)"

        def mmss(t):
            return f"{int(t // 60)}:{int(t % 60):02d}"

        rows = "".join(f"<li>{mmss(r['start'])}: {reason(r)}</li>" for r in no_lock)
        skipped = f"<section><h2>Shots that could not be charted ({len(no_lock)})</h2><ul>{rows}</ul></section>"
    summary = "".join(f"<li><b>{html.escape(k)}</b>: {v}</li>" for k, v in formations.most_common())
    mix = ", ".join(f"{v} {k}" for k, v in types.most_common())
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title>
<style>
body{{font:16px/1.5 system-ui,sans-serif;margin:0;background:#f6f7f5;color:#1c2321}}
main{{max-width:1200px;margin:0 auto;padding:32px 20px 80px}}
h1{{font-size:32px;margin:0 0 4px}} h2{{font-size:21px;margin:40px 0 12px;border-top:2px solid #1c2321;padding-top:12px}}
.count{{font-weight:400;color:#5b6663;font-size:16px;margin-left:8px}}
.lede{{color:#4a5552;max-width:70ch}} .grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:18px}}
figure{{margin:0;background:#fff;border:1px solid #d8ddd9;border-radius:6px;overflow:hidden}}
.film{{position:relative}}
.tog{{position:absolute;top:8px;right:8px;font:600 13px system-ui;padding:6px 10px;border-radius:999px;border:1px solid #fff8;background:#143c80;color:#fff;cursor:pointer}}
.tog[aria-pressed=false]{{background:#000a}} .tog:focus-visible,.all:focus-visible{{outline:3px solid #f2b705;outline-offset:2px}}
.all{{font:600 14px system-ui;padding:8px 14px;border-radius:999px;border:1px solid #143c80;background:#143c80;color:#fff;cursor:pointer}}
.all[aria-pressed=false]{{background:#fff;color:#143c80}}
figure video{{width:100%;display:block;background:#000;aspect-ratio:16/9}}
.when{{font-weight:700;font-size:18px;padding:8px 12px;font-variant-numeric:tabular-nums}} .when span{{font-weight:400;font-size:13px;color:#5b6663}}
.times{{margin:0 0 12px;color:#4a5552}} .why{{color:#5b6663}}
figure img{{width:100%;display:block;aspect-ratio:3/4;object-fit:cover;object-position:top}}
figcaption{{padding:10px 12px 14px;font-size:14px}} .note{{color:#a4561b;margin:6px 0 0}}
ul{{columns:2;padding-left:20px}} a{{color:#143c80}}
.tables{{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:24px;align-items:start}}
table{{border-collapse:collapse;width:100%;background:#fff;border:1px solid #d8ddd9;font-size:14px;font-variant-numeric:tabular-nums}}
caption{{text-align:left;font-weight:700;padding:0 0 6px}} th,td{{padding:6px 10px;border-bottom:1px solid #e6eae7;text-align:left}}
thead th{{background:#eef1ee}} tbody th{{font-weight:600}}
.bar{{display:inline-block;width:70px;height:8px;background:#c9d6ea;border-radius:4px;vertical-align:middle;margin-left:6px;overflow:hidden}}
.bar span{{display:block;height:100%;background:#143c80}}
@media print{{video,.tog,.all{{display:none}} figure{{break-inside:avoid}}}}
</style><main>
<h1>{html.escape(title)}</h1>
<p class="lede">{len(good)} plays charted automatically from {len(attempted) or len(plays)} shots ({mix or 'none'}).
Names are read from player positions alone, so treat them as a first pass to correct, not a final chart.</p>
<p><button type="button" class="all" aria-pressed="true">Player tracking: on for all clips</button></p>
{_tendency_html(tend)}
{''.join(sections)}{weak_html}{skipped}
</main>
<script>
function setTracking(btn, on) {{
  const v = btn.parentElement.querySelector('video');
  const t = v.currentTime, playing = !v.paused;
  v.src = on ? v.dataset.tracked : v.dataset.plain;
  v.addEventListener('loadedmetadata', () => {{ v.currentTime = t; if (playing) v.play(); }}, {{once: true}});
  btn.setAttribute('aria-pressed', on); btn.textContent = on ? 'Tracking on' : 'Tracking off';
}}
document.querySelectorAll('.tog').forEach(b => b.addEventListener('click', () => setTracking(b, b.getAttribute('aria-pressed') !== 'true')));
const all = document.querySelector('.all');
all.addEventListener('click', () => {{
  const on = all.getAttribute('aria-pressed') !== 'true';
  all.setAttribute('aria-pressed', on); all.textContent = 'Player tracking: ' + (on ? 'on' : 'off') + ' for all clips';
  document.querySelectorAll('.tog').forEach(b => setTracking(b, on));
}});
</script></html>"""
    out = folder / "playbook.html"
    out.write_text(page)
    if pdf:
        print(f"pdf -> {export_pdf(folder, title, good, ordered, tend)}")
    print(f"playbook -> {out}: {len(good)} plays in {len(groups)} groups, {len(weak)} weak, {len(no_lock)} not charted")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--title", default="Playbook")
    ap.add_argument("--pdf", action="store_true", help="also write playbook.pdf")
    a = ap.parse_args()
    build(a.folder, a.title, a.pdf)
