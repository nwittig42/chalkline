"""Field registration: find yard lines and hash-mark rows, solve pixel -> field homography.

Field coordinates are in yards.
  x: along the field. Absolute yard numbers are unknown from a single clip, so x is relative:
     the first yard line picked as the anchor is x = 0 and neighbours are +/- 5 yards.
  y: across the field, 0 at the far sideline (top of a normal broadcast shot), 53.33 at the near one.
     College hash rows sit at 20 and 33.33.
"""
from __future__ import annotations

from dataclasses import dataclass, field as dc_field

import cv2
import numpy as np

FIELD_WIDTH = 160 / 3  # 53.33 yd
HASH_FAR = 20.0
HASH_NEAR = FIELD_WIDTH - 20.0
ROW_Y = {"far_side": 0.0, "hash_far": HASH_FAR, "hash_near": HASH_NEAR, "near_side": FIELD_WIDTH}

# Distance from each sideline to the nearer hash row, in yards. The levels paint them differently.
HASH_FROM_SIDELINE = {"college": 20.0, "hs": 160 / 9, "nfl": 70.75 / 3}


def set_profile(name: str) -> None:
    """Switch field markings: 'college' (default), 'hs' or 'nfl'."""
    global HASH_FAR, HASH_NEAR
    HASH_FAR = HASH_FROM_SIDELINE[name]
    HASH_NEAR = FIELD_WIDTH - HASH_FAR
    ROW_Y.update(hash_far=HASH_FAR, hash_near=HASH_NEAR)


@dataclass
class Line:
    """Yard line as x = a*y + b (they are steep in broadcast shots)."""
    a: float
    b: float
    y0: float
    y1: float
    support: float
    index: int | None = None  # field x = 5 * index

    def x_at(self, y: float) -> float:
        return self.a * y + self.b


@dataclass
class Row:
    """Near-horizontal row of tick marks or a sideline, y = m*x + c."""
    m: float
    c: float
    n: int
    kind: str | None = None

    def y_at(self, x: float) -> float:
        return self.m * x + self.c


@dataclass
class Detection:
    lines: list[Line] = dc_field(default_factory=list)
    rows: list[Row] = dc_field(default_factory=list)
    sidelines: list[Row] = dc_field(default_factory=list)
    white: np.ndarray | None = None
    anchor_H: np.ndarray | None = None  # mapping chosen by the first-frame search


def static_overlay_mask(frames: list[np.ndarray], thresh: float = 7.0) -> np.ndarray:
    """Broadcast graphics (scorebug, logos): blocks of pixels that never change and are not grass.

    Grass barely changes even while the camera pans, and on coaches film the camera often sits
    still, so "static" alone is not enough. Requiring non-grass, blocky regions keeps the yard
    lines out of the mask.
    """
    stack = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames])
    std = stack.std(axis=0)
    h, w = std.shape
    if (std > 12).mean() < 0.10:  # camera never moved: nothing can be told apart
        return np.zeros((h, w), np.uint8)
    med = np.median(np.stack(frames), axis=0).astype(np.uint8)
    hsv = cv2.cvtColor(med, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, (30, 50, 40), (95, 255, 255)) > 0
    mask = ((std < thresh) & ~grass).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    out = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] > 0.002 * h * w:
            out[lab == i] = 255
    if out.mean() / 255 > 0.5:
        return np.zeros_like(mask)
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((25, 71), np.uint8))
    return cv2.dilate(out, np.ones((21, 21), np.uint8))


def field_mask(frame: np.ndarray) -> np.ndarray:
    # Loose saturation and brightness floors: night-game turf on compressed video is dim and washed out.
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (30, 28, 30), (95, 255, 255))
    green = cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(green)
    if n <= 1:
        return green
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (lab == big).astype(np.uint8) * 255
    # Fill holes (logos, players) column by column, so the crowd above the sideline stays out.
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    h = m.shape[0]
    has = m.any(axis=0)
    top = np.argmax(m > 0, axis=0)
    bot = h - 1 - np.argmax(m[::-1] > 0, axis=0)
    yy = np.arange(h)[:, None]
    out = ((yy >= top[None, :]) & (yy <= bot[None, :]) & has[None, :]).astype(np.uint8) * 255
    return out


def white_mask(frame: np.ndarray, ignore: np.ndarray | None, boxes: np.ndarray | None) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    top = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17)))
    white = ((top > 45) & (hsv[..., 1] < 95) & (hsv[..., 2] > 150)).astype(np.uint8) * 255
    white &= cv2.erode(field_mask(frame), np.ones((9, 9), np.uint8))
    if ignore is not None:
        white[ignore > 0] = 0
    if boxes is not None:
        for x1, y1, x2, y2 in boxes.astype(int):
            white[max(0, y1 - 4):y2 + 4, max(0, x1 - 4):x2 + 4] = 0
    return white


def _yard_lines(white: np.ndarray) -> list[Line]:
    h, w = white.shape
    segs = cv2.HoughLinesP(white, 1, np.pi / 360, threshold=60, minLineLength=int(0.14 * h), maxLineGap=18)
    if segs is None:
        return []
    cand = []
    for x1, y1, x2, y2 in segs.reshape(-1, 4).astype(float):
        dy, dx = y2 - y1, x2 - x1
        if abs(dy) < 1 or abs(np.degrees(np.arctan2(abs(dy), abs(dx)))) < 28:
            continue
        a = dx / dy
        b = x1 - a * y1
        cand.append((a, b, min(y1, y2), max(y1, y2), float(np.hypot(dx, dy))))
    if not cand:
        return []
    yref = h * 0.45
    cand.sort(key=lambda s: s[0] * yref + s[1])
    groups: list[list[tuple]] = []
    for s in cand:
        xr = s[0] * yref + s[1]
        if groups:
            g = groups[-1]
            gx = np.average([t[0] * yref + t[1] for t in g], weights=[t[4] for t in g])
            ga = np.average([t[0] for t in g], weights=[t[4] for t in g])
            if abs(xr - gx) < 0.014 * w and abs(s[0] - ga) < 0.12:
                g.append(s)
                continue
        groups.append([s])
    lines = []
    for g in groups:
        ys, xs, ws = [], [], []
        for a, b, y0, y1, ln in g:
            ys += [y0, y1]
            xs += [a * y0 + b, a * y1 + b]
            ws += [ln, ln]
        ys, xs, ws = np.array(ys), np.array(xs), np.array(ws)
        y0, y1 = ys.min(), ys.max()
        if y1 - y0 < 0.15 * h:  # benches and players hide the ends of a line; a short stretch still counts
            continue
        a, b = np.polyfit(ys, xs, 1, w=ws)
        lines.append(Line(float(a), float(b), float(y0), float(y1), float(sum(t[4] for t in g))))
    return _vanishing_filter(lines, h)


def _vanishing_filter(lines: list[Line], h: int) -> list[Line]:
    """Parallel field lines meet at one vanishing point, which makes b linear in a."""
    if len(lines) < 4:
        return lines
    A = np.array([[l.a, l.b] for l in lines])
    best = None
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            da = A[j, 0] - A[i, 0]
            if abs(da) < 1e-4:
                continue
            k = (A[j, 1] - A[i, 1]) / da
            c = A[i, 1] - k * A[i, 0]
            # residual measured as x error at mid-frame height
            res = np.abs(A[:, 1] - (k * A[:, 0] + c)) / max(1.0, abs(1 + 0 * k))
            inl = res < 0.02 * h * max(1.0, abs(k) / h)
            if best is None or inl.sum() > best.sum():
                best = inl
    if best is None:
        return lines
    return [l for l, keep in zip(lines, best) if keep]


def _tick_rows(white: np.ndarray, lines: list[Line], rng: np.random.Generator) -> list[Row]:
    h, w = white.shape
    n, lab, stats, cent = cv2.connectedComponentsWithStats(white)
    pts = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if 4 <= area <= 0.0004 * h * w and bw <= 0.02 * w and bh <= 0.045 * h:
            pts.append(cent[i])
    if len(pts) < 12:
        return []
    P = np.array(pts)
    rows: list[Row] = []
    remaining = np.ones(len(P), bool)
    for _ in range(5):
        idx = np.flatnonzero(remaining)
        if len(idx) < 12:
            break
        best_inl = None
        for _ in range(1500):
            i, j = rng.choice(idx, 2, replace=False)
            dx = P[j, 0] - P[i, 0]
            if abs(dx) < 0.08 * w:
                continue
            m = (P[j, 1] - P[i, 1]) / dx
            if abs(m) > 0.25:
                continue
            c = P[i, 1] - m * P[i, 0]
            inl = remaining & (np.abs(P[:, 1] - (m * P[:, 0] + c)) < 0.006 * h + 1.5)
            if best_inl is None or inl.sum() > best_inl.sum():
                best_inl = inl
        if best_inl is None or best_inl.sum() < 12:
            break
        xs = P[best_inl, 0]
        if xs.max() - xs.min() < 0.3 * w:
            remaining &= ~best_inl
            continue
        m, c = np.polyfit(P[best_inl, 0], P[best_inl, 1], 1)
        inl = remaining & (np.abs(P[:, 1] - (m * P[:, 0] + c)) < 0.006 * h + 1.5)
        rows.append(Row(float(m), float(c), int(inl.sum())))
        remaining &= ~(np.abs(P[:, 1] - (m * P[:, 0] + c)) < 0.02 * h)
    rows.sort(key=lambda r: r.y_at(w / 2))
    return rows


def _sidelines(frame: np.ndarray, ignore: np.ndarray | None) -> list[Row]:
    """Long, thick, near-horizontal white bands at the edge of the grass."""
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    wm = ((hsv[..., 1] < 70) & (hsv[..., 2] > 170)).astype(np.uint8) * 255
    fm = cv2.dilate(field_mask(frame), np.ones((31, 31), np.uint8))
    wm &= fm
    if ignore is not None:
        wm[ignore > 0] = 0
    wm = cv2.morphologyEx(wm, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (41, 3)))
    segs = cv2.HoughLinesP(wm, 1, np.pi / 360, threshold=120, minLineLength=int(0.35 * w), maxLineGap=40)
    if segs is None:
        return []
    out: list[Row] = []
    for x1, y1, x2, y2 in sorted(segs.reshape(-1, 4).astype(float), key=lambda s: -abs(s[2] - s[0])):
        if abs(x2 - x1) < 1:
            continue
        m = (y2 - y1) / (x2 - x1)
        if abs(m) > 0.25:
            continue
        c = y1 - m * x1
        if any(abs(r.y_at(w / 2) - (m * w / 2 + c)) < 0.05 * h for r in out):
            continue
        out.append(Row(float(m), float(c), int(abs(x2 - x1))))
    return out


def estimate_rectification(frame: np.ndarray, ignore: np.ndarray | None = None):
    """Find an affine warp that stands the yard lines upright and lays the hash rows flat.

    The line and row finders assume a classic sideline view. Coaches film is often shot from a corner
    of the press box, where both families run diagonally. Returns (A, size, note): A is a 3x3 matrix
    taking original pixels to warped pixels (None = leave the frame alone), size is the warped
    (width, height), and note is 'endzone' when the camera looks down the field and cannot be used.
    """
    h, w = frame.shape[:2]
    white = white_mask(frame, ignore, None)
    segs = cv2.HoughLinesP(white, 1, np.pi / 360, threshold=60, minLineLength=int(0.14 * h), maxLineGap=18)
    if segs is None:
        return None, (w, h), "no lines"
    segs = segs.reshape(-1, 4).astype(float)
    d = segs[:, 2:] - segs[:, :2]
    length = np.hypot(d[:, 0], d[:, 1])
    ang = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 180
    # Count separate long lines in two families. From the sideline, yard lines run steeply up the
    # picture (they may fan out a lot). From behind the end zone they lie flat across it.
    off_h = np.minimum(ang, 180 - ang)  # degrees away from horizontal
    steep = off_h >= 28

    def distinct(sel, pos, cell, need):
        if not sel.any():
            return 0
        key = np.round(pos[sel] / cell).astype(int)
        return int((np.bincount(key - key.min(), weights=length[sel]) >= need).sum())

    with np.errstate(divide="ignore", invalid="ignore"):
        x_mid = segs[:, 0] + (h / 2 - segs[:, 1]) * d[:, 0] / d[:, 1]
        y_mid = segs[:, 1] + (w / 2 - segs[:, 0]) * d[:, 1] / d[:, 0]
    n_steep = distinct(steep & np.isfinite(x_mid), x_mid, 0.03 * w, 0.2 * h)
    n_flat = distinct(~steep & (off_h < 20) & np.isfinite(y_mid), y_mid, 0.03 * h, 0.25 * w)
    if n_steep < 3:
        # A press-box camera panned hard toward a goal line also shows yard lines lying fairly flat,
        # but tilted (10-28 degrees) and all leaning the same way; from behind the end zone they are level.
        rho = segs[:, 1] * np.cos(np.radians(ang)) - segs[:, 0] * np.sin(np.radians(ang))  # offset across the line
        best = (0, None)
        for lean in (ang < 90, ang >= 90):
            sel = lean & (off_h >= 10) & (off_h < 28)
            k = distinct(sel, rho, 0.035 * h, 0.2 * h)
            if k > best[0]:
                best = (k, sel)
        if best[0] < 3:
            return None, (w, h), ("endzone" if n_flat >= 4 else "no lines")
        steep = best[1]
    order = np.argsort(ang[steep])
    cw = np.cumsum(length[steep][order])
    ty = float(ang[steep][order][np.searchsorted(cw, cw[-1] / 2)])  # length-weighted median direction

    n, lab, stats, cent = cv2.connectedComponentsWithStats(white)
    keep = [i for i in range(1, n) if 4 <= stats[i, 4] <= 0.0004 * h * w and stats[i, 2] <= 0.03 * w and stats[i, 3] <= 0.05 * h]
    tr = 0.0
    if len(keep) >= 20:
        P = cent[keep]
        D = np.linalg.norm(P[:, None] - P[None], axis=2)
        np.fill_diagonal(D, 1e9)
        votes = []
        for i in range(len(P)):
            for j in np.argsort(D[i])[:2]:
                if 6 < D[i, j] < 0.09 * w:
                    v = P[j] - P[i]
                    a = np.degrees(np.arctan2(v[1], v[0])) % 180
                    if abs((a - ty + 90) % 180 - 90) > 22:
                        votes.append(a)
        if len(votes) >= 20:
            votes = np.array(votes)
            hh = np.zeros(36)
            np.add.at(hh, (votes // 5).astype(int) % 36, 1)
            hh = hh + np.roll(hh, 1) + np.roll(hh, -1)
            pk = (np.argmax(hh) * 5 + 2.5) % 180
            sel = np.abs((votes - pk + 90) % 180 - 90) < 9
            tr = float(pk + np.mean(((votes[sel] - pk + 90) % 180) - 90))
    upright = abs(ty - 90) < 30
    flat = min(tr % 180, 180 - tr % 180) < 13
    if upright and flat:
        return None, (w, h), "classic"
    dy = np.array([np.cos(np.radians(ty)), np.sin(np.radians(ty))])
    if dy[1] < 0:
        dy = -dy
    dr = np.array([np.cos(np.radians(tr)), np.sin(np.radians(tr))])
    if dr[0] < 0:
        dr = -dr
    B = np.column_stack([dr, dy])
    if np.linalg.det(B) < 0.25:
        return None, (w, h), "degenerate"
    M = np.linalg.inv(B)
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h]], float) @ M.T
    mn, mx = corners.min(0), corners.max(0)
    sc = min(1.0, 1700.0 / max(mx - mn))
    A = np.eye(3)
    A[:2, :2] = sc * M
    A[:2, 2] = -sc * mn
    size = (int(np.ceil(sc * (mx[0] - mn[0]))), int(np.ceil(sc * (mx[1] - mn[1]))))
    return A, size, f"warped (yard lines {ty:.0f} deg, rows {tr:.0f} deg)"


def detect(frame: np.ndarray, ignore: np.ndarray | None = None, boxes: np.ndarray | None = None,
           seed: int = 0) -> Detection:
    white = white_mask(frame, ignore, boxes)
    lines = _yard_lines(white)
    rows = _tick_rows(white, lines, np.random.default_rng(seed))
    sides = _sidelines(frame, ignore)
    return Detection(lines, rows, sides, white)


def _index_by_spacing(lines: list[Line], h: int) -> list[Line]:
    """Number yard lines left to right, leaving gaps where a line was missed.

    Along one image row the 5-yard lines are (almost) evenly spaced, so each gap should be a whole
    multiple of the smallest common gap. Lines that do not fit are dropped as false positives.
    """
    yref = h * 0.45
    lines = sorted(lines, key=lambda l: l.x_at(yref))
    if len(lines) < 2:
        for i, l in enumerate(lines):
            l.index = i
        return lines
    xs = np.array([l.x_at(yref) for l in lines])
    gaps = np.diff(xs)
    best = None
    for unit in gaps:
        if unit < 0.04 * h:
            continue
        # allow the unit to drift slowly across the frame (perspective is not perfectly fronto-parallel)
        mult = gaps / unit
        ok = (np.abs(mult - np.round(mult)) < 0.22) & (np.round(mult) >= 1)
        score = ok.sum() - 0.01 * np.round(mult)[ok].sum()
        if best is None or score > best[0]:
            best = (score, unit)
    unit = best[1] if best else np.median(gaps)
    # walk outwards from the best-supported line, re-estimating the unit locally
    start = int(np.argmax([l.support for l in lines]))
    lines[start].index = 0
    for direction in (1, -1):
        prev, u = start, unit
        i = start + direction
        while 0 <= i < len(lines):
            m = abs(xs[i] - xs[prev]) / u
            k = int(round(m))
            if k >= 1 and abs(m - k) < 0.25:
                lines[i].index = lines[prev].index + direction * k
                u = 0.5 * u + 0.5 * abs(xs[i] - xs[prev]) / k
                prev = i
            else:
                lines[i].index = None
            i += direction
    kept = [l for l in lines if l.index is not None]
    lo = min(l.index for l in kept)
    for l in kept:
        l.index -= lo
    return kept


def label_anchor(det: Detection, shape: tuple[int, int]) -> None:
    """First-frame labelling with no prior: standard sideline camera, far sideline at the top."""
    h, w = shape
    det.lines = _index_by_spacing(det.lines, h)
    cx = w / 2
    hashes = []
    for r in det.rows:
        near_side = [s for s in det.sidelines if abs(s.y_at(cx) - r.y_at(cx)) < 0.06 * h]
        if near_side:
            r.kind = "far_side" if r.y_at(cx) < h / 2 else "near_side"
        else:
            hashes.append(r)
    hashes.sort(key=lambda r: -r.n)
    hashes = sorted(hashes[:2], key=lambda r: r.y_at(cx))
    if len(hashes) == 2:
        hashes[0].kind, hashes[1].kind = "hash_far", "hash_near"
    elif len(hashes) == 1:
        has_far = any(r.kind == "far_side" for r in det.rows)
        has_near = any(r.kind == "near_side" for r in det.rows)
        if has_far and not has_near:
            hashes[0].kind = "hash_far"
        elif has_near and not has_far:
            hashes[0].kind = "hash_near"


NUMBER_BAND = (6.5, 10.0)  # painted yard numbers sit about 7 to 9 yards in from each sideline


def _camera_error(P: np.ndarray, to_orig: np.ndarray, size: tuple[int, int]) -> float:
    """Is this pixel-to-field mapping one a real camera could make? 0 is a perfect camera; a wrong
    row labelling scores high. A flat field seen through a lens with square pixels keeps the field's
    two directions at right angles and equally scaled, for one focal length. Try every plausible
    focal length and report how badly the best one breaks those two facts."""
    w, h = size
    try:
        M = to_orig @ np.linalg.inv(P)
    except np.linalg.LinAlgError:
        return 9.0
    M = np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1.0]]) @ M
    f = np.geomspace(0.4 * w, 30 * w, 90)[:, None]
    a = np.concatenate([M[None, :2, 0] / f, np.full((len(f), 1), M[2, 0])], 1)
    b = np.concatenate([M[None, :2, 1] / f, np.full((len(f), 1), M[2, 1])], 1)
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    cos = (a * b).sum(1) / (na * nb + 1e-18)
    err = np.sqrt(cos ** 2 + np.log((na + 1e-18) / (nb + 1e-18)) ** 2)
    return float(err.min())


def people_mask(boxes: np.ndarray, to_work: np.ndarray, wsize: tuple[int, int], pad: float = 4.0) -> np.ndarray:
    """Mask of every person, drawn in the frame the field finder works on.

    Each box is carried over as the slanted shape it really becomes when a corner view is
    straightened. Taking the upright rectangle around that shape instead covers far more than the
    person, and a full bench along the sideline then wipes out the yard lines."""
    m = np.zeros((wsize[1], wsize[0]), np.uint8)
    for x1, y1, x2, y2 in np.asarray(boxes, float).reshape(-1, 4):
        c = np.array([[x1 - pad, y1 - pad], [x2 + pad, y1 - pad], [x2 + pad, y2 + pad], [x1 - pad, y2 + pad]])
        c = c @ to_work[:2, :2].T + to_work[:2, 2]
        cv2.fillConvexPoly(m, c.round().astype(np.int32), 255)
    return m


def feet_in_view(boxes: np.ndarray, frame_h: int) -> np.ndarray:
    """Which boxes show the person's feet. A box cut off by the bottom of the picture does not, so
    the spot under it is not where he stands (it lands yards up the field from the near bench)."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    return boxes[:, 3] < frame_h - max(3.0, 0.006 * frame_h)


def bench_inside(xy: np.ndarray, band: float = 6.0, need: int = 6) -> bool:
    """True when a line of people stands just inside a sideline: a bench or chain crew that the
    field map has pulled onto the field. That only happens when the map is shifted sideways (a hash
    row or sideline given the wrong name), so the map should be thrown out.

    Real players do not do this: six or more of them strung out along a sideline, all within a few
    yards of it and level with each other, is not a football formation."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    for edge in (0.0, FIELD_WIDTH):
        d = np.abs(xy[:, 1] - edge)
        # a bench crowds the line itself, so people within a yard and a half of it prove nothing
        sel = (d > 1.5) & (d < band) & (xy[:, 1] > 0) & (xy[:, 1] < FIELD_WIDTH)
        if sel.sum() >= need and np.ptp(xy[sel, 0]) >= 12.0 and np.std(xy[sel, 1]) <= 1.3:
            return True
    return False


def _grass_cue(P: np.ndarray, green: np.ndarray, known: np.ndarray, x0: float, x1: float) -> float:
    """How well a mapping puts grass inside the sidelines and something else outside them.
    +1 is perfect, 0 is no better than chance. Points that fall off the picture do not count."""
    h, w = green.shape
    try:
        Pi = np.linalg.inv(P)
    except np.linalg.LinAlgError:
        return -1.0
    xs = np.arange(x0, x1 + 0.1, 2.5)

    def frac(ys):
        pts = project(Pi, np.array([[x, y] for x in xs for y in ys])).round().astype(int)
        ok = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
        ok[ok] &= known[pts[ok, 1], pts[ok, 0]] > 0
        return (float((green[pts[ok, 1], pts[ok, 0]] > 0).mean()) if ok.sum() >= 6 else None), int(ok.sum())

    inside, n_in = frac(np.arange(2.0, FIELD_WIDTH - 1, 3.0))
    if inside is None:
        return -1.0
    out = [f for f, _ in (frac([-8.0, -6.5, -5.0]), frac([FIELD_WIDTH + 5.0, FIELD_WIDTH + 6.5, FIELD_WIDTH + 8.0])) if f is not None]
    # with neither sideline in view there is nothing to tell a shifted field from the true one
    return inside - (max(out) if out else 0.6)


def label_anchor_search(det: Detection, shape: tuple[int, int], to_orig: np.ndarray, size: tuple[int, int],
                        frame: np.ndarray | None = None, feet: np.ndarray | None = None,
                        single_row: bool = False) -> bool:
    """First-frame labelling by trying every way to name two rows and keeping the one that is a
    possible camera and explains the most paint: tick marks on the four rows, numbers in their bands.

    Needed for press-box film shot from a corner, where rows cannot be named by where they sit in
    the picture. Returns True when it found a labelling (rows get their kind), else leaves det alone."""
    h, w = shape
    lines = _index_by_spacing(list(det.lines), h)
    if len(lines) < 2 or det.white is None:
        return False
    n, lab, stats, cent = cv2.connectedComponentsWithStats(det.white)
    area = stats[:, 4]
    small = [i for i in range(1, n) if 4 <= area[i] <= 0.0004 * h * w and stats[i, 2] <= 0.02 * w and stats[i, 3] <= 0.045 * h]
    # digits: chunky blobs, far bigger than a tick and not a long thin line
    big = [i for i in range(1, n) if area[i] > 0.0006 * h * w and max(stats[i, 2], stats[i, 3]) < 0.12 * w
           and area[i] > 0.25 * stats[i, 2] * stats[i, 3]]
    ticks, digits = cent[small], cent[big]
    green = known = None
    if frame is not None:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, (30, 28, 30), (95, 255, 255))
        green = cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        known = (frame.max(axis=2) > 0).astype(np.uint8)
    cands = list(det.rows) + [Row(r.m, r.c, r.n, "side") for r in det.sidelines]
    cands.sort(key=lambda r: r.y_at(w / 2))
    kinds = ["far_side", "hash_far", "hash_near", "near_side"]
    ys = np.array([ROW_Y[k] for k in kinds])
    xs = [5.0 * l.index for l in lines]
    def lres_of(P):
        return [float(np.abs(project(P, np.array([[l.x_at(l.y0), l.y0], [l.x_at(l.y1), l.y1]]))[:, 0] - 5.0 * l.index).max())
                for l in lines]

    def rate(P, cam):
        """Score one candidate mapping, or None if it cannot be right."""
        if feet is not None and len(feet) and bench_inside(project(P, feet)):
            return None
        # every other painted row this naming also explains is strong evidence for it
        Pi = np.linalg.inv(P)
        q = project(Pi, np.array([[np.mean(xs), y] for y in ys]))
        explained = set()
        for r in cands:
            d = np.abs(q[:, 1] - (r.m * q[:, 0] + r.c))
            k = int(np.argmin(d))
            if d[k] < 0.012 * h and not (r.kind == "side" and k in (1, 2)):
                explained.add(k)
        score = -40.0 * cam + 14.0 * len(explained)
        if len(ticks):
            t = project(P, ticks)
            inx = (t[:, 0] > min(xs) - 6) & (t[:, 0] < max(xs) + 6)
            d = np.abs(t[inx, 1][:, None] - ys[None]).min(1)
            score += 0.3 * (d < 0.6).sum()
        if green is not None:
            score += 40.0 * _grass_cue(P, green, known, min(xs), max(xs))
        return score

    line_pix = [[1.0, -l.a, -l.b] for l in lines]
    line_fld = [[1.0, 0.0, -5.0 * l.index] for l in lines]
    best = None
    for i in range(len(cands)):
        for j in range(i + 1, len(cands)):
            ri, rj = cands[i], cands[j]
            if rj.y_at(w / 2) - ri.y_at(w / 2) < 0.04 * h:
                continue
            for a in range(4):
                for b in range(a + 1, 4):
                    # a painted sideline can only be a sideline; a tick row can be any of the four
                    if (ri.kind == "side" and a != 0) or (rj.kind == "side" and b != 3):
                        continue
                    P = _dlt_lines(np.array(line_pix + [[ri.m, -1.0, ri.c], [rj.m, -1.0, rj.c]]),
                                   np.array(line_fld + [[0.0, 1.0, -ys[a]], [0.0, 1.0, -ys[b]]]),
                                   np.array([1.0] * len(lines) + [1.5, 1.5]), shape)
                    if P is None or abs(np.linalg.det(P)) < 1e-12 or np.median(lres_of(P)) > 0.8:
                        continue
                    cam = _camera_error(P, to_orig, size)
                    if cam > 0.45:
                        continue
                    score = rate(P, cam)
                    if score is not None and (best is None or score > best[0]):
                        best = (score, P)
    if single_row and len(lines) >= 3:
        # Corner views: the yard lines plus the laws of a camera fix everything except how far
        # across the field we are, so ONE named row is enough. Of all mappings that fit the yard
        # lines and that row, keep the one a real camera could have made.
        mid = np.array([[w / 2, h / 2]])
        for r in cands:
            for k in range(4):
                if r.kind == "side" and k in (1, 2):
                    continue
                fam = _dlt_lines(np.array(line_pix + [[r.m, -1.0, r.c]]), np.array(line_fld + [[0.0, 1.0, -ys[k]]]),
                                 np.array([1.0] * len(lines) + [1.5]), shape, family=True)
                if fam is None:
                    continue
                found = None
                for th in np.linspace(0, np.pi, 361)[:-1]:
                    P = np.cos(th) * fam[0] + np.sin(th) * fam[1]
                    if abs(P[2, 2]) < 1e-12 or abs(np.linalg.det(P)) < 1e-14:
                        continue
                    P = P / P[2, 2]
                    y_mid = project(P, mid)[0, 1]
                    y_low = project(P, mid + [[0, 0.1 * h]])[0, 1]
                    if not (-30 < y_mid < FIELD_WIDTH + 30) or y_low <= y_mid:  # near side must be lower in the picture
                        continue
                    cam = _camera_error(P, to_orig, size)
                    if found is None or cam < found[0]:
                        found = (cam, P)
                if found is None or found[0] > 0.08 or np.median(lres_of(found[1])) > 0.8:
                    continue
                # One row proves little on its own (a logo edge can pass for one). Believe it only if
                # the mapping it gives lands a second painted row on tick marks it was never shown.
                if not len(ticks):
                    continue
                t = project(found[1], ticks)
                t = t[(t[:, 0] > min(xs) - 6) & (t[:, 0] < max(xs) + 6)]
                others = [int((np.abs(t[:, 1] - ys[o]) < 0.5).sum()) for o in range(4) if o != k]
                if max(others) < 10:
                    continue
                score = rate(found[1], found[0])
                if score is not None and (best is None or score - 6.0 > best[0]):  # prefer a two-row answer when close
                    best = (score - 6.0, found[1])
    if best is None or best[0] < (30 if len(lines) >= 3 else 42):
        return False
    _, P = best
    det.lines = lines
    det.anchor_H = P
    Pi = np.linalg.inv(P)
    q = project(Pi, np.array([[np.mean(xs), y] for y in ys]))  # where each of the four rows should cross mid-field
    for r in det.rows:
        r.kind = None
    for r in det.rows + [Row(s.m, s.c, s.n) for s in det.sidelines]:
        d = np.abs(q[:, 1] - (r.m * q[:, 0] + r.c))
        k = int(np.argmin(d))
        if d[k] < 0.012 * h:
            r.kind = kinds[k]
            if r not in det.rows:
                det.rows.append(r)
    return True


def label_with_prior(det: Detection, H_pred: np.ndarray, shape: tuple[int, int]) -> None:
    """Name lines and rows by where the predicted homography says they are on the field."""
    h, w = shape
    for l in det.lines:
        ym = (l.y0 + l.y1) / 2
        fx, _ = project(H_pred, np.array([[l.x_at(ym), ym]]))[0]
        idx = round(fx / 5)
        l.index = int(idx) if abs(fx - 5 * idx) < 1.6 else None
    seen: dict[int, Line] = {}
    for l in det.lines:
        if l.index is None:
            continue
        if l.index not in seen or l.support > seen[l.index].support:
            seen[l.index] = l
    det.lines = sorted(seen.values(), key=lambda l: l.index)
    for r in det.rows:
        _, fy = project(H_pred, np.array([[w / 2, r.y_at(w / 2)]]))[0]
        kind, target = min(ROW_Y.items(), key=lambda kv: abs(kv[1] - fy))
        r.kind = kind if abs(target - fy) < 2.5 else None


def _dlt_lines(pix_lines: np.ndarray, fld_lines: np.ndarray, weights: np.ndarray,
               shape: tuple[int, int], family: bool = False):
    """Homography P (pixel -> field) from line pairs. Lines map as l_pix ~ P^T l_field."""
    h, w = shape
    T = np.array([[1 / w, 0, -0.5], [0, 1 / w, -0.5 * h / w], [0, 0, 1]])          # pixel normaliser
    fx = -fld_lines[fld_lines[:, 1] == 0, 2]
    cx = fx.mean() if len(fx) else 0.0
    S = np.array([[1 / 25, 0, -cx / 25], [0, 1 / 25, -FIELD_WIDTH / 50], [0, 0, 1]])  # field normaliser
    Ti, Si = np.linalg.inv(T), np.linalg.inv(S)
    rows = []
    for lp, lf, wt in zip(pix_lines, fld_lines, weights):
        lpn = Ti.T @ lp
        lfn = Si.T @ lf
        lpn /= np.linalg.norm(lpn[:2])
        lfn /= np.linalg.norm(lfn[:2])
        A = np.hstack([lfn[0] * np.eye(3), lfn[1] * np.eye(3), lfn[2] * np.eye(3)])  # P^T lf = A @ vec(P rows)
        cross = np.array([[0, -lpn[2], lpn[1]], [lpn[2], 0, -lpn[0]], [-lpn[1], lpn[0], 0]])
        rows.append(wt * (cross @ A))
    M = np.vstack(rows)
    if family:
        # One row short of a full answer: every mapping that fits is a blend of these two.
        if M.shape[0] < 7:
            return None
        _, sv, vt = np.linalg.svd(M)
        return Si @ vt[-1].reshape(3, 3) @ T, Si @ vt[-2].reshape(3, 3) @ T
    if M.shape[0] < 8:
        return None
    _, sv, vt = np.linalg.svd(M)
    Pn = vt[-1].reshape(3, 3)
    P = Si @ Pn @ T
    if abs(P[2, 2]) < 1e-12:
        return None
    return P / P[2, 2]


def solve(det: Detection, shape: tuple[int, int] | None = None) -> tuple[np.ndarray | None, int]:
    """Homography pixel -> field from whole lines: yard lines are x = 5k, rows are y = const.

    Using the full lines (not just their crossings) pins down the perspective even when only the two
    hash rows are visible. A row that disagrees with the fit by more than a few pixels is dropped.
    """
    rows = {}
    for r in det.rows:
        if r.kind and (r.kind not in rows or r.n > rows[r.kind].n):
            rows[r.kind] = r
    lines = [l for l in det.lines if l.index is not None]
    if len(rows) < 2 or len(lines) < 2:
        return None, 0
    if shape is None:
        shape = det.white.shape[:2]
    h, w = shape

    def fit(use_lines, use_rows):
        pix, fld, wts = [], [], []
        for l in use_lines:
            pix.append([1.0, -l.a, -l.b]); fld.append([1.0, 0.0, -5.0 * l.index]); wts.append(1.0)
        for kind, r in use_rows.items():
            pix.append([r.m, -1.0, r.c]); fld.append([0.0, 1.0, -ROW_Y[kind]]); wts.append(1.5)
        P = _dlt_lines(np.array(pix), np.array(fld), np.array(wts), shape)
        if P is None or abs(np.linalg.det(P)) < 1e-12:
            return None
        Pi = np.linalg.inv(P)
        # error of each observed line against where the fitted field puts it, in pixels
        lres = []
        for l in use_lines:
            obs = np.array([[l.x_at(l.y0), l.y0], [l.x_at(l.y1), l.y1]])
            lres.append(float(np.abs(project(P, obs)[:, 0] - 5.0 * l.index).max()))
        xs = [5.0 * l.index for l in use_lines]
        rres = {}
        for kind, r in use_rows.items():
            q = project(Pi, np.array([[min(xs), ROW_Y[kind]], [max(xs), ROW_Y[kind]]]))
            rres[kind] = float(np.abs(q[:, 1] - (r.m * q[:, 0] + r.c)).max())
        return P, np.array(lres), rres

    subsets = [rows]
    if len(rows) > 2:
        subsets += [{k: v for k, v in rows.items() if k != drop} for drop in rows]
    best = None
    for sub in subsets:
        out = fit(lines, sub)
        if out is None:
            continue
        P, lres, rres = out
        # yard-line error is in yards, row error in pixels; rank on the yard-line fit
        score = float(np.median(lres)) + 0.02 * max(rres.values()) - 0.05 * len(sub)
        if best is None or score < best[0]:
            best = (score, P, lres, rres, sub)
    if best is None:
        return None, 0
    _, P, lres, rres, sub = best
    if lres.max() > 0.6 and len(lines) > 3:
        keep = [l for l, e in zip(lines, lres) if e <= max(0.6, np.median(lres) * 3)]
        if len(keep) >= 3 and len(keep) < len(lines):
            out = fit(keep, sub)
            if out is not None:
                P, lres, rres = out
                lines = keep
    if lres.max() > 0.8 or max(rres.values()) > 0.015 * h:
        return None, 0
    return P, len(lines) + len(sub)


def project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H.astype(np.float64)).reshape(-1, 2)


def camera_motion(prev_gray: np.ndarray, gray: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    """Homography taking previous-frame pixels to current-frame pixels, from background flow."""
    p0 = cv2.goodFeaturesToTrack(prev_gray, 600, 0.01, 8, mask=mask)
    if p0 is None or len(p0) < 12:
        return None
    p0 = p0.reshape(-1, 1, 2).astype(np.float32)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, winSize=(25, 25), maxLevel=3)
    back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, p1, None, winSize=(25, 25), maxLevel=3)
    st, st2 = st.reshape(-1), st2.reshape(-1)
    good = (st == 1) & (st2 == 1) & (np.linalg.norm((back - p0).reshape(-1, 2), axis=1) < 1.0)
    if good.sum() < 12:
        return None
    M, inl = cv2.findHomography(p0[good], p1[good], cv2.RANSAC, 2.0)
    if M is None or inl.sum() < 10:
        return None
    return M


def disagreement(Ha: np.ndarray, Hb: np.ndarray, shape: tuple[int, int]) -> float:
    """Mean field-space distance (yards) between two homographies over the visible grass."""
    h, w = shape
    gx, gy = np.meshgrid(np.linspace(0.1 * w, 0.9 * w, 6), np.linspace(0.2 * h, 0.8 * h, 4))
    pts = np.stack([gx.ravel(), gy.ravel()], 1)
    return float(np.linalg.norm(project(Ha, pts) - project(Hb, pts), axis=1).mean())


def draw_debug(frame: np.ndarray, det: Detection, H: np.ndarray | None) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    for l in det.lines:
        p0 = (int(l.x_at(l.y0)), int(l.y0))
        p1 = (int(l.x_at(l.y1)), int(l.y1))
        cv2.line(out, p0, p1, (0, 230, 255), 2)
        if l.index is not None:
            cv2.putText(out, f"YL{l.index:+d}", (p0[0] + 4, p0[1] + 14), 0, 0.45, (0, 230, 255), 1, cv2.LINE_AA)
    for r in det.rows:
        col = (255, 0, 255) if r.kind and r.kind.startswith("hash") else (0, 140, 255)
        cv2.line(out, (0, int(r.y_at(0))), (w, int(r.y_at(w))), col, 1, cv2.LINE_AA)
        cv2.putText(out, f"{r.kind or '?'} n={r.n}", (8, int(r.y_at(8)) - 4), 0, 0.45, col, 1, cv2.LINE_AA)
    for s in det.sidelines:
        cv2.line(out, (0, int(s.y_at(0))), (w, int(s.y_at(w))), (0, 80, 255), 1, cv2.LINE_AA)
    return out
