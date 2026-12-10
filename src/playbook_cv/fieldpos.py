"""Absolute field position: read the painted yard numbers, then say which yard line the ball is on.

The field map built for tracking only knows yard lines as "line 0, line 1, ..." counted from the
left edge of the first frame. The painted numbers (10 20 30 40 50 40 ...) tie that count to the real
field. Each number is flattened to a top-down strip first, so it reads the same from any camera angle.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np

FIELD_WIDTH = 160 / 3
PX = 22                    # pixels per yard in the flattened strip
BAND = (5.0, 12.5)         # yards in from a sideline that the numbers occupy (high school: tops at 9 yd)
_reader = None


def _ocr():
    global _reader
    if _reader is None:
        import easyocr
        _reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _reader


def number_strips(frame: np.ndarray, H: np.ndarray, x0: float, x1: float):
    """Two top-down strips (near numbers, far numbers), each with the x of its left edge in field yards.
    The far strip is turned the right way up."""
    out = []
    for near in (True, False):
        y0, y1 = (FIELD_WIDTH - BAND[1], FIELD_WIDTH - BAND[0]) if near else (BAND[0], BAND[1])
        # field (x, y) -> strip pixel
        T = np.array([[PX, 0, -PX * x0], [0, PX, -PX * y0], [0, 0, 1.0]])
        size = (int(PX * (x1 - x0)), int(PX * (y1 - y0)))
        strip = cv2.warpPerspective(frame, T @ H, size, flags=cv2.INTER_LINEAR)
        if not near:
            strip = cv2.rotate(strip, cv2.ROTATE_180)
        out.append((strip, near))
    return out


def _digit(strip: np.ndarray, white: np.ndarray, a: int, b: int, allow: str):
    """Read the one painted digit between strip columns a and b. Returns (digit, confidence) or None.
    The digit is the biggest white shape there; small ones are hash ticks, arrows or bits of a player."""
    if a < 0 or b > strip.shape[1]:
        return None
    n, lab, stats, _ = cv2.connectedComponentsWithStats(white[:, a:b])
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = stats[k]
    if not (1.3 * PX < h < 3.2 * PX and 0.35 * PX < w < 2.4 * PX and area > 0.25 * w * h):
        return None  # a painted number is about two yards tall and blocky
    pad = 7
    crop = strip[max(y - pad, 0):y + h + pad, a + max(x - pad, 0):a + x + w + pad]
    crop = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    res = _ocr().recognize(crop, allowlist=allow, detail=1)
    if not res or len(res[0][1]) != 1:
        return None
    return res[0][1], float(res[0][2])


def read_numbers(frame: np.ndarray, H: np.ndarray, debug: Path | None = None) -> list[tuple[float, int]]:
    """Votes (field x of a yard line, the number painted on it), from one frame.

    The map already says where every yard line is, so there is no need to hunt for text: look just
    left of each line for the tens digit and just right of it for the zero."""
    h, w = frame.shape[:2]
    corners = cv2.perspectiveTransform(np.array([[[0.1 * w, 0.3 * h]], [[0.9 * w, 0.3 * h]], [[0.1 * w, 0.9 * h]], [[0.9 * w, 0.9 * h]]]), H).reshape(-1, 2)
    x0, x1 = float(np.floor(corners[:, 0].min() / 5) * 5 - 5), float(np.ceil(corners[:, 0].max() / 5) * 5 + 5)
    if not np.isfinite([x0, x1]).all() or x1 - x0 > 90 or x1 - x0 < 10:
        return []
    votes = []
    for strip, near in number_strips(frame, H, x0, x1):
        if debug is not None:
            cv2.imwrite(str(debug) + f"_{'near' if near else 'far'}.jpg", strip)
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        white = ((hsv[..., 1] < 90) & (hsv[..., 2] > 165)).astype(np.uint8)
        white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        for k in range(1, int((x1 - x0) / 5)):
            xl = int(k * 5 * PX)
            tens = _digit(strip, white, xl - int(3.1 * PX), xl - int(0.3 * PX), "12345")
            zero = _digit(strip, white, xl + int(0.3 * PX), xl + int(3.1 * PX), "0123456789")
            if tens is None or zero is None or tens[1] < 0.6 or zero[0] != "0" or zero[1] < 0.5:
                continue
            fx = x0 + 5.0 * k if near else x1 - 5.0 * k   # the far strip was turned around
            votes.append((fx, int(tens[0]) * 10))
    return votes


def solve_offset(votes: list[tuple[float, int]]) -> tuple[float | None, int, bool]:
    """Find c so that (field x + c) is yards from the left goal line. Returns (c, votes agreeing, sure).
    A lone "40" cannot say which side of midfield it is on; two different numbers can."""
    if not votes:
        return None, 0, False
    cands = sorted({round(v - x) for x, v in votes} | {round(100 - v - x) for x, v in votes})
    score = lambda c: sum(1 for x, v in votes if abs(min(x + c, 100 - x - c) - v) < 0.6)
    ranked = sorted(cands, key=lambda c: -score(c))
    best = ranked[0]
    rivals = [c for c in ranked[1:] if score(c) == score(best)]
    return float(best), score(best), not rivals


def spot_name(A: float, direction: float) -> str:
    """Yards from the left goal line -> the way a coach says it, from the offense's point of view."""
    own = A if direction > 0 else 100 - A
    own = float(np.clip(own, 0, 100))
    if abs(own - 50) < 0.5:
        return "50"
    return f"own {own:.0f}" if own < 50 else f"opponent {100 - own:.0f}"


def locate(folder: Path, clips: Path, frames_per_play: int = 6) -> None:
    """Add the ball's yard line to every charted play in a batch folder, then yards gained.

    Yards gained is the simple, honest version: where the NEXT snap was, minus where this one was.
    It is blank when the next shot was not charted, the teams changed direction, or the jump is not
    believable. A penalty between two snaps is counted as part of the gain; nothing here can see flags."""
    plays = []
    for pj in sorted(folder.glob("*_play.json")):
        p = json.loads(pj.read_text())
        for k in ("ball_on", "yards_from_left_goal", "spot_sure", "yards_gained"):
            p.pop(k, None)
        hp = folder / f"{p['clip']}_H.npy"
        clip = clips / f"{p['clip']}.mp4"
        if hp.exists() and clip.exists() and "los_x" in p:
            Hs = np.load(hp)
            good = [i for i in range(len(Hs)) if np.isfinite(Hs[i]).all()]
            cap = cv2.VideoCapture(str(clip))
            votes = []
            for i in (np.array(good)[np.linspace(0, len(good) - 1, frames_per_play).astype(int)] if good else []):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
                ok, fr = cap.read()
                if ok:
                    votes += read_numbers(fr, Hs[i])
            cap.release()
            c, n, sure = solve_offset(votes)
            if c is not None and n >= 2:
                A = p["los_x"] + c
                if -1 <= A <= 101:
                    p.update(yards_from_left_goal=round(float(A), 1), spot_sure=bool(sure), ball_on=spot_name(A, p["direction"]))
        plays.append((pj, p))
    num = lambda p: int(p["clip"].rsplit("_", 1)[1])
    for k, (pj, p) in enumerate(plays):
        nxt = plays[k + 1][1] if k + 1 < len(plays) else None
        if (nxt and p.get("spot_sure") and nxt.get("spot_sure") and num(nxt) - num(p) <= 2
                and nxt["direction"] == p["direction"] and p.get("scrimmage") and nxt.get("scrimmage")):
            gain = (nxt["yards_from_left_goal"] - p["yards_from_left_goal"]) * p["direction"]
            if -15 <= gain <= 60:
                p["yards_gained"] = round(float(gain), 1)
        pj.write_text(json.dumps(p, indent=1))
    spotted = sum("ball_on" in p for _, p in plays)
    print(f"field position: {spotted} of {len(plays)} plays placed, {sum('yards_gained' in p for _, p in plays)} with yards gained")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--clips", type=Path, default=None, help="folder of the cut clips (default data/clips/<film>)")
    a = ap.parse_args()
    locate(a.folder, a.clips or Path("data/clips") / a.folder.name)
