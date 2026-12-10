"""Score the system against a hand-checked answer key, and print the four UI-gate numbers.

  python scripts/score.py template outputs/<film>   # writes outputs/<film>/answer_key.csv to fill in
  python scripts/score.py score outputs/<film>      # reads the filled key, prints the numbers

Fill in, per row: true_formation (e.g. "Gun Trips Right"), true_type (run / pass), and
is_scrimmage (y / n; n for kicks, penalties, dead shots). Leave a row's truth blank to skip it.
Start a row's note with "extra" if you checked it only because it was charted (see score()).
Every wide-angle shot is listed, charted or not, so coverage counts the plays the system missed.
"""
import csv, json, re, sys
from pathlib import Path

COLS = ["clip", "film_time", "charted", "predicted_formation", "predicted_type", "is_scrimmage", "true_formation", "true_type", "notes"]


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").split(",")[0].strip().lower())


def template(folder: Path) -> None:
    results = json.loads((folder / "results.json").read_text())
    key = folder / "answer_key.csv"
    old = {r["clip"]: r for r in csv.DictReader(key.open())} if key.exists() else {}
    rows = []
    for r in results:
        pj = folder / f"{r['clip']}_play.json"
        p = json.loads(pj.read_text()) if pj.exists() else {}
        ok = bool(p) and p.get("scrimmage", True) and not p.get("late_lock") and not p.get("no_set")
        t = r["start"]
        keep = old.get(r["clip"], {})
        rows.append({"clip": r["clip"], "film_time": p.get("film_time") or f"{int(t // 60)}:{int(t % 60):02d}",
                     "charted": "y" if ok else "n", "predicted_formation": p.get("title", "").split(",")[0] if ok else "",
                     "predicted_type": p.get("play_type", "") if ok else "",
                     **{c: keep.get(c, "") for c in ("is_scrimmage", "true_formation", "true_type", "notes")}})
    with key.open("w", newline="") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {key} ({len(rows)} shots; earlier answers kept)")


def score(folder: Path) -> dict:
    rows = [r for r in csv.DictReader((folder / "answer_key.csv").open()) if r["is_scrimmage"].strip()]
    real = [r for r in rows if r["is_scrimmage"].strip().lower().startswith("y")]
    charted = [r for r in real if r["charted"] == "y"]
    # Coverage needs every shot in a stretch of film checked, charted or not. Rows whose note starts
    # "extra" were checked only because the system charted them, so they count for names, not coverage.
    span = [r for r in real if not r["notes"].strip().lower().startswith("extra")]
    span_charted = [r for r in span if r["charted"] == "y"]
    false_plays = [r for r in rows if not r["is_scrimmage"].strip().lower().startswith("y") and r["charted"] == "y"]
    form = [r for r in charted if r["true_formation"].strip()]
    kind = [r for r in charted if r["true_type"].strip()]
    f_ok = sum(norm(r["predicted_formation"]) == norm(r["true_formation"]) for r in form)
    k_ok = sum(r["predicted_type"].strip().lower() == r["true_type"].strip().lower() for r in kind)

    def pct(a, b):
        return None if not b else round(100 * a / b, 1)

    out = {"hand_checked_shots": len(rows), "real_scrimmage_plays": len(real),
           "coverage_pct": pct(len(span_charted), len(span)), "coverage_checked_on": len(span), "formation_pct": pct(f_ok, len(form)),
           "run_pass_pct": pct(k_ok, len(kind)), "non_plays_wrongly_charted": len(false_plays),
           "gate": {"coverage>=80": (pct(len(span_charted), len(span)) or 0) >= 80, "formation>=85": (pct(f_ok, len(form)) or 0) >= 85,
                    "run_pass>=90": (pct(k_ok, len(kind)) or 0) >= 90, "enough_plays(50)": len(charted) >= 50}}
    print(json.dumps(out, indent=1))
    for r in form:
        if norm(r["predicted_formation"]) != norm(r["true_formation"]):
            print(f"  formation miss {r['film_time']}: said {r['predicted_formation']!r}, truth {r['true_formation']!r}")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("template", "score"):
        sys.exit(__doc__)
    (template if sys.argv[1] == "template" else score)(Path(sys.argv[2]))
