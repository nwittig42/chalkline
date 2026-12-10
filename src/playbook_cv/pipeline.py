"""Broadcast clip -> tracked players in field coordinates -> annotated video + play diagram."""
from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import KMeans

from . import field as F
from .tracker import assign_ids

TEAM_COLORS = {0: (60, 60, 230), 1: (230, 120, 40), -1: (150, 150, 150)}  # BGR: red, blue, grey
TRAIL_COLORS = [(0, 220, 255), (0, 160, 255), (255, 60, 220), (60, 220, 60), (255, 200, 0), (180, 105, 255)]


def jersey_feature(frame: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    cx1, cx2 = int(x1 + 0.25 * w), int(x2 - 0.25 * w)
    cy1, cy2 = int(y1 + 0.18 * h), int(y1 + 0.55 * h)
    crop = frame[max(cy1, 0):cy2, max(cx1, 0):cx2]
    if crop.size < 30:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    keep = ~((hsv[:, 0] > 32) & (hsv[:, 0] < 92) & (hsv[:, 1] > 60))  # drop grass
    if keep.sum() < 10:
        return None
    L, A, B = lab[keep].T
    # median chroma + brightness, plus brightness spread (referee stripes are high-contrast)
    V = hsv[keep, 2]
    # officials wear black and white stripes: lots of very dark AND very bright pixels at once
    return np.array([np.median(A), np.median(B), 0.5 * np.median(L), np.std(L), (V < 70).mean(), (V > 185).mean()])


def team_vec(f: np.ndarray) -> np.ndarray:
    """What separates two teams: jersey colour, brightness, and how light or dark the kit is overall.
    Brightness gets full weight so black-versus-white games (no colour to go on) still split."""
    f = np.atleast_2d(f)
    return np.stack([f[:, 0], f[:, 1], 2.0 * f[:, 2], 40.0 * (f[:, 5] - f[:, 4])], 1)


def is_official(f: np.ndarray) -> np.ndarray:
    f = np.atleast_2d(f)
    return (f[:, 4] > 0.3) & (f[:, 5] > 0.3) & (np.hypot(f[:, 0] - 128, f[:, 1] - 128) < 12)


def run_tracking(clip: Path, start: float, end: float | None, model_name: str, imgsz: int, device: str,
                 tracker: str = "bytetrack"):
    from ultralytics import YOLO

    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f0 = int(start * fps)
    f1 = min(total, int(end * fps)) if end else total

    # Field markings are found on a copy no taller than 720 px (what the detector was tuned on).
    # Players are detected on the full-resolution frame, where they are biggest.
    probe_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sc = min(1.0, 720.0 / probe_h)
    S = np.diag([sc, sc, 1.0])

    def small(img):
        return img if sc == 1.0 else cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)

    sample = []
    for i in np.linspace(0, total - 1, 14).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if ok:
            sample.append(small(fr))
    ignore = F.static_overlay_mask(sample)

    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    ok, first = cap.read()
    A, wsize, view = F.estimate_rectification(small(first), ignore) if ok else (None, None, "unreadable")
    # The camera is often still swinging onto the huddle when a shot starts, and that first frame can
    # look like an end-zone view or show no lines. Give the shot a few later looks before writing it off.
    for later in (1.0, 2.0, 3.0, 4.5):
        if view not in ("endzone", "unreadable", "no lines", "degenerate") or f0 + later * fps >= total - 1:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0 + int(later * fps))
        ok2, fr2 = cap.read()
        if ok2:
            A2, wsize2, view2 = F.estimate_rectification(small(fr2), ignore)
            if view2 not in ("endzone", "unreadable", "no lines", "degenerate"):
                A, wsize, view = A2, wsize2, view2
    if view in ("endzone", "unreadable"):
        cap.release()
        return [], fps, ignore, {"view": view}
    wignore = cv2.warpAffine(ignore, A[:2], wsize) if A is not None else ignore
    to_work = (A @ S) if A is not None else S  # full-resolution pixels -> the frame the field finder sees

    model = YOLO(model_name)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    records = []
    H = None
    prev_gray = None
    stats = defaultdict(int)
    lost, max_lost = 0, int(0.6 * fps)
    for fi in range(f0, f1):
        ok, frame = cap.read()
        if not ok:
            break
        if tracker == "field":
            res = model.predict(frame, classes=[0], imgsz=imgsz, conf=0.2, iou=0.6, device=device, verbose=False)[0]
        else:
            res = model.track(frame, persist=True, classes=[0], imgsz=imgsz, conf=0.15, iou=0.6,
                              tracker="bytetrack.yaml", device=device, verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
        ids = res.boxes.id.cpu().numpy().astype(int) if res.boxes is not None and res.boxes.id is not None \
            else np.full(len(boxes), -1)

        work = small(frame)
        if A is not None:
            work = cv2.warpAffine(work, A[:2], wsize)
        if len(boxes):
            c = np.stack([boxes[:, [0, 1]], boxes[:, [2, 1]], boxes[:, [0, 3]], boxes[:, [2, 3]]], 1).reshape(-1, 2)
            c = (c @ to_work[:2, :2].T + to_work[:2, 2]).reshape(-1, 4, 2)
            wboxes = np.concatenate([c.min(1), c.max(1)], 1)
        else:
            wboxes = boxes
        wshape = work.shape[:2]
        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        people = F.people_mask(boxes, to_work, (wshape[1], wshape[0]))
        standing = F.feet_in_view(boxes, frame.shape[0])
        det = F.detect(work, cv2.bitwise_or(wignore, people), None, seed=fi)
        source = "none"
        if H is None:
            full_size = (frame.shape[1], frame.shape[0])
            feet = np.zeros((0, 2))
            if standing.any():
                fb = boxes[standing]
                feet = np.stack([(fb[:, 0] + fb[:, 2]) / 2, fb[:, 3]], 1) @ to_work[:2, :2].T + to_work[:2, 2]
            if F.label_anchor_search(det, wshape, np.linalg.inv(to_work), full_size, work, feet, single_row=A is not None):
                H, n = F.solve(det, wshape)
                if H is None or F.disagreement(H, det.anchor_H, wshape) > 1.5:
                    H = det.anchor_H  # the refit needs two named rows; with one, keep the camera-based answer
            elif A is None:
                # square-on views only: naming rows by where they sit in the picture is wrong from a corner
                F.label_anchor(det, wshape)
                H, n = F.solve(det, wshape)
            if H is not None and len(feet) and F.bench_inside(F.project(H, feet)):
                H = None  # a bench mapped onto the field: the rows were named wrong
                stats["bench_on_field"] += 1
            source = "anchor" if H is not None else "none"
        else:
            bg = np.full(gray.shape, 255, np.uint8)
            bg[wignore > 0] = 0
            if A is not None:
                bg[gray == 0] = 0
            bg[cv2.dilate(people, np.ones((5, 5), np.uint8)) > 0] = 0
            M = F.camera_motion(prev_gray, gray, bg)
            H_pred = H @ np.linalg.inv(M) if M is not None else H
            F.label_with_prior(det, H_pred, wshape)
            H_det, n = F.solve(det, wshape)
            if H_det is not None and F.disagreement(H_det, H_pred, wshape) < 1.5:
                H = H_det
                source = "lines"
            else:
                H = H_pred
                source = "flow"
        stats[source] += 1
        prev_gray = gray
        if H is None and fi - f0 > 4 * fps:  # four seconds in and still no field: not a chartable shot
            stats["gave_up"] = 1
            break
        # Flow alone drifts, and a long run of it means the wide shot is over (cut, replay, close-up).
        # Before the first lock there is nothing to drift, so keep looking: players shift, the camera
        # settles, and a frame a moment later often shows the rows the first one hid.
        lost = 0 if (source in ("lines", "anchor") or H is None) else lost + 1
        if lost > max_lost:
            del records[len(records) - (lost - 1):]
            stats["stopped_at_frame"] = fi
            break

        dets = []
        Hfull = None if H is None else H @ to_work
        if H is not None:
            for box, tid, feet_seen in zip(boxes, ids, standing):
                if (tracker != "field" and tid < 0) or not feet_seen:
                    continue
                foot = np.array([[(box[0] + box[2]) / 2, box[3]]])
                fx, fy = F.project(Hfull, foot)[0]
                dets.append({"id": int(tid), "box": box.tolist(), "xy": [float(fx), float(fy)],
                             "feat": jersey_feature(frame, box)})
        records.append({"frame": fi, "H": None if Hfull is None else Hfull.copy(), "dets": dets, "source": source,
                        "n_lines": len([l for l in det.lines if l.index is not None]),
                        "rows": sorted({r.kind for r in det.rows if r.kind})})
    cap.release()
    stats["view"] = view
    if tracker == "field":
        stats["tracks_made"] = assign_ids(records, fps)
    return records, fps, ignore, dict(stats)


def build_tracks(records, fps: float, min_seconds: float = 0.5):
    tracks = defaultdict(lambda: {"frames": [], "xy": [], "feat": []})
    for ri, rec in enumerate(records):
        for d in rec["dets"]:
            t = tracks[d["id"]]
            t["frames"].append(ri)
            t["xy"].append(d["xy"])
            if d["feat"] is not None:
                t["feat"].append(d["feat"])
    out = {}
    for tid, t in tracks.items():
        xy = np.array(t["xy"])
        if len(xy) < min_seconds * fps or len(t["feat"]) < 3:
            continue
        inb = (xy[:, 1] > 1.2) & (xy[:, 1] < F.FIELD_WIDTH - 1.2)
        if inb.mean() < 0.8:  # sideline staff, chain crew, crowd
            continue
        # jersey colour from the track's first second: later frames are often motion-blurred
        out[tid] = {"frames": np.array(t["frames"]), "xy": smooth(xy),
                    "feat": np.median(t["feat"][:int(fps)], axis=0)}
    for tid in bench_tracks({k: v["xy"] for k, v in out.items()}):
        del out[tid]
    return out


def bench_tracks(paths: dict, band: float = 5.0, crowd: int = 3) -> list:
    """Ids of people standing in a bench crowd on a sideline rather than playing.

    A bench stands on the paint, and the camera hides their feet behind each other, so they land a
    yard or two inside the field and pass the in-bounds test. What gives them away: they hug the
    sideline, there are several of them side by side, and they go nowhere for the whole shot.
    A receiver split wide has no crowd around him, and he runs when the ball is snapped."""
    cand = {}
    for tid, xy in paths.items():
        med = np.median(xy, axis=0)
        side = 0 if med[1] < band else (1 if med[1] > F.FIELD_WIDTH - band else None)
        if side is not None and np.linalg.norm(xy[-1] - xy[0]) < 3.0 and np.ptp(xy[:, 0]) < 4.0:
            cand[tid] = (side, med[0])
    return [tid for tid, (side, x) in cand.items()
            if sum(1 for o, (s2, x2) in cand.items() if o != tid and s2 == side and abs(x2 - x) < 12.0) >= crowd]


def smooth(xy: np.ndarray, k: int = 9) -> np.ndarray:
    if len(xy) < k:
        return xy
    pad = k // 2
    out = np.empty_like(xy)
    for c in range(2):
        v = np.pad(xy[:, c], pad, mode="edge")
        med = np.array([np.median(v[i:i + 5]) for i in range(len(v) - 4)])
        med = np.pad(med, 2, mode="edge")
        ker = np.hanning(k + 2)[1:-1]
        ker /= ker.sum()
        out[:, c] = np.convolve(med, ker, mode="valid")
    return out


def assign_teams(tracks: dict) -> None:
    """Two jersey clusters, plus officials: neutral colour, mid brightness, striped (high contrast)."""
    ids = list(tracks)
    X = np.array([tracks[i]["feat"] for i in ids])
    if len(ids) < 4:
        for i in ids:
            tracks[i]["team"] = -1
        return
    # Fit the two jersey colours on players seen from the start (the cleanest, pre-snap view),
    # then give every later track the nearer colour.
    first = min(tracks[i]["frames"][0] for i in ids)
    early = np.array([tracks[i]["frames"][0] <= first + 15 for i in ids])
    fit_on = X[early] if early.sum() >= 8 else X
    km = KMeans(2, n_init=10, random_state=0).fit(team_vec(fit_on))
    labels = km.predict(team_vec(X)).astype(int)
    if km.cluster_centers_[0][2] > km.cluster_centers_[1][2]:
        labels = 1 - labels  # team 0 is always the darker kit, so colours match from clip to clip
    striped = is_official(X)
    if 0 < striped.sum() <= 8:
        labels[striped] = -1
    for i, l in zip(ids, labels):
        tracks[i]["team"] = int(l)


def line_of_scrimmage(tracks: dict) -> float:
    """Field x of the gap between the two teams in the first frames of the clip."""
    xs = {0: [], 1: []}
    for t in tracks.values():
        if t["team"] in xs and t["frames"][0] < 8:
            xs[t["team"]].append(t["xy"][0, 0])
    if not xs[0] or not xs[1]:
        return 0.0
    a, b = np.array(xs[0]), np.array(xs[1])
    if np.median(a) > np.median(b):
        a, b = b, a
    return float((np.percentile(a, 75) + np.percentile(b, 25)) / 2)


class TopDown:
    def __init__(self, tracks: dict, los: float, height: int):
        allx = np.concatenate([t["xy"][:, 0] for t in tracks.values()]) if tracks else np.array([0.0])
        self.x0 = 5 * np.floor((np.percentile(allx, 1) - 4) / 5)
        self.x1 = 5 * np.ceil((np.percentile(allx, 99) + 4) / 5)
        short = 40 - (self.x1 - self.x0)
        if short > 0:  # keep the panel a readable width on short plays
            pad = 5 * np.ceil(short / 10)
            self.x0, self.x1 = self.x0 - pad, self.x1 + pad
        self.s = height / (F.FIELD_WIDTH + 4)
        self.h = height
        self.w = int((self.x1 - self.x0) * self.s)
        self.los = los

    def pt(self, xy) -> tuple[int, int]:
        return int((xy[0] - self.x0) * self.s), int((xy[1] + 2) * self.s)

    def base(self) -> np.ndarray:
        img = np.full((self.h, self.w, 3), 252, np.uint8)
        cv2.rectangle(img, self.pt((self.x0, 0)), self.pt((self.x1, F.FIELD_WIDTH)), (238, 244, 238), -1)
        for x in np.arange(self.x0, self.x1 + 0.1, 5):
            cv2.line(img, self.pt((x, 0)), self.pt((x, F.FIELD_WIDTH)), (200, 205, 200), 1, cv2.LINE_AA)
        for x in np.arange(self.x0, self.x1 + 0.1, 1):
            for hy in (F.HASH_FAR, F.HASH_NEAR):
                cv2.line(img, self.pt((x, hy - 0.3)), self.pt((x, hy + 0.3)), (190, 195, 190), 1)
        for y in (0, F.FIELD_WIDTH):
            cv2.line(img, self.pt((self.x0, y)), self.pt((self.x1, y)), (120, 125, 120), 2, cv2.LINE_AA)
        cv2.line(img, self.pt((self.los, 0)), self.pt((self.los, F.FIELD_WIDTH)), (210, 150, 60), 2, cv2.LINE_AA)
        p = self.pt((self.los, 0))
        cv2.putText(img, "LOS", (p[0] + 5, p[1] + 16), 0, 0.5, (210, 150, 60), 1, cv2.LINE_AA)
        return img

    def draw(self, tracks: dict, upto: int | None, labels: bool = True) -> np.ndarray:
        img = self.base()
        for n, (tid, t) in enumerate(sorted(tracks.items())):
            sel = slice(None) if upto is None else t["frames"] <= upto
            xy = t["xy"][sel]
            if len(xy) == 0:
                continue
            col = TEAM_COLORS[t["team"]]
            pts = np.array([self.pt(p) for p in xy], np.int32)
            if len(pts) > 1:
                cv2.polylines(img, [pts], False, tuple(int(0.55 * c + 0.45 * 255) for c in col), 2, cv2.LINE_AA)
            live = upto is None or t["frames"][sel][-1] >= upto - 2
            end = tuple(pts[-1])
            if live:
                cv2.circle(img, end, 6, col, -1, cv2.LINE_AA)
                cv2.circle(img, end, 6, (40, 40, 40), 1, cv2.LINE_AA)
                if labels:
                    rel = xy[-1] - np.array([self.los, 0])
                    cv2.putText(img, f"P{tid}", (end[0] + 8, end[1] + 4), 0, 0.42, col, 1, cv2.LINE_AA)
                    cv2.putText(img, f"({rel[0]:+.1f}, {rel[1]:.1f})", (end[0] + 8, end[1] + 16), 0, 0.3,
                                (110, 110, 110), 1, cv2.LINE_AA)
            if upto is None:
                cv2.circle(img, tuple(pts[0]), 4, col, 1, cv2.LINE_AA)
        return img


def draw_overlay(frame: np.ndarray, rec: dict, tracks: dict, los: float) -> np.ndarray:
    out = frame.copy()
    H = rec["H"]
    if H is not None:
        Hi = np.linalg.inv(H)
        h, w = frame.shape[:2]
        corners = F.project(H, np.array([[0, h * 0.5], [w, h * 0.5], [0, h], [w, h], [0, h * 0.12], [w, h * 0.12]]))
        xa, xb = 5 * np.floor(corners[:, 0].min() / 5), 5 * np.ceil(corners[:, 0].max() / 5)
        layer = out.copy()
        for x in np.arange(xa, xb + 0.1, 5):
            p = F.project(Hi, np.array([[x, 0], [x, F.FIELD_WIDTH]])).astype(int)
            cv2.line(layer, tuple(p[0]), tuple(p[1]), (0, 230, 255), 1, cv2.LINE_AA)
        for y, col in ((F.HASH_FAR, (255, 0, 255)), (F.HASH_NEAR, (255, 0, 255)), (0, (0, 140, 255)),
                       (F.FIELD_WIDTH, (0, 140, 255))):
            p = F.project(Hi, np.array([[xa, y], [xb, y]])).astype(int)
            cv2.line(layer, tuple(p[0]), tuple(p[1]), col, 1, cv2.LINE_AA)
        p = F.project(Hi, np.array([[los, 0], [los, F.FIELD_WIDTH]])).astype(int)
        cv2.line(layer, tuple(p[0]), tuple(p[1]), (210, 150, 60), 2, cv2.LINE_AA)
        out = cv2.addWeighted(layer, 0.7, out, 0.3, 0)
    for d in rec["dets"]:
        if d["id"] not in tracks:
            continue
        col = TEAM_COLORS[tracks[d["id"]]["team"]]
        x1, y1, x2, y2 = map(int, d["box"])
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 1, cv2.LINE_AA)
        cv2.circle(out, ((x1 + x2) // 2, y2), 3, col, -1, cv2.LINE_AA)
        cv2.putText(out, f"P{d['id']}", (x1, y1 - 3), 0, 0.38, col, 1, cv2.LINE_AA)
    cv2.putText(out, f"field: {rec['source']}  yard lines {rec['n_lines']}  rows {','.join(rec['rows'])}",
                (10, 20), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def render(clip: Path, records, tracks, los, fps, out_dir: Path, name: str) -> None:
    cap = cv2.VideoCapture(str(clip))
    cap.set(cv2.CAP_PROP_POS_FRAMES, records[0]["frame"])
    ok, frame = cap.read()
    h, w = frame.shape[:2]
    top = TopDown(tracks, los, h)
    tmp = out_dir / f"{name}_raw.mp4"
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w + top.w, h))
    mid = None
    for ri, rec in enumerate(records):
        if ri:
            ok, frame = cap.read()
            if not ok:
                break
        canvas = np.hstack([draw_overlay(frame, rec, tracks, los), top.draw(tracks, ri)])
        vw.write(canvas)
        if ri == len(records) // 2:
            mid = canvas
    vw.release()
    cap.release()
    final = out_dir / f"{name}.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "20", str(final)], check=True)
    tmp.unlink()
    cv2.imwrite(str(out_dir / f"{name}_diagram.png"), top.draw(tracks, None, labels=False))
    if mid is not None:
        cv2.imwrite(str(out_dir / f"{name}_frame.jpg"), mid)


def render_tracked(clip: Path, records, tracks, fps, out_dir: Path, name: str, first: int, last: int,
                   height: int = 720, trail_seconds: float = 1.5) -> tuple[str, str]:
    """Two clips of the same frames: the plain film, and the film with every player tracked
    (a team-coloured ring under the feet and a fading trail painted onto the field).
    The page switches between them, so they must stay frame-for-frame identical in length."""
    first, last = max(0, first), min(len(records) - 1, last)
    cap = cv2.VideoCapture(str(clip))
    cap.set(cv2.CAP_PROP_POS_FRAMES, records[first]["frame"])
    # Every on-field detection gets a ring, even if its track was too short to chart.
    by_frame: dict = defaultdict(dict)
    for k, rec in enumerate(records):
        for d in rec["dets"]:
            by_frame[d["id"]][k] = d["xy"]
    for tid, t in tracks.items():  # prefer the smoothed path where there is one
        by_frame[tid].update(zip(t["frames"].tolist(), t["xy"]))
    cents = {}
    for team in (0, 1):
        f = [team_vec(t["feat"])[0] for t in tracks.values() if t["team"] == team]
        if f:
            cents[team] = np.median(f, axis=0)

    def team_of(d):
        f = d["feat"]
        if f is None or not cents:
            return tracks[d["id"]]["team"] if d["id"] in tracks else -1
        if is_official(f)[0]:
            return -1
        v = team_vec(f)[0]
        return min(cents, key=lambda k: np.linalg.norm(v - cents[k]))

    votes: dict = defaultdict(list)
    for rec in records:
        for d in rec["dets"]:
            votes[d["id"]].append(team_of(d))
    team_by_id = {tid: Counter(v).most_common(1)[0][0] for tid, v in votes.items()}
    n_trail = int(trail_seconds * fps)
    writers, tmps = [], []
    for ri in range(first, last + 1):
        ok, frame = cap.read()
        if not ok:
            break
        rec = records[ri]
        over = frame.copy()
        if rec["H"] is not None:
            Hi = np.linalg.inv(rec["H"])
            glow = frame.copy()
            for d in rec["dets"]:
                tid = d["id"]
                team = team_by_id.get(tid, -1)
                if team < 0 or not (0.0 < d["xy"][1] < F.FIELD_WIDTH):
                    continue
                col = TEAM_COLORS[team]
                # the trail lives in field yards, so it stays glued to the turf while the camera pans
                past = [by_frame[tid][k] for k in range(ri - n_trail, ri + 1) if k in by_frame[tid]]
                if len(past) >= 2:
                    pts = F.project(Hi, np.array(past)).astype(np.int32)
                    for i in range(1, len(pts)):
                        a = i / len(pts)
                        cv2.line(glow, tuple(pts[i - 1]), tuple(pts[i]), col, max(1, int(1 + 4 * a * frame.shape[0] / 720)), cv2.LINE_AA)
                x1, y1, x2, y2 = d["box"]
                c = (int((x1 + x2) / 2), int(y2))
                rx = max(6, int(0.55 * (x2 - x1)))
                cv2.ellipse(glow, c, (rx, max(3, rx // 3)), 0, 0, 360, col, max(2, frame.shape[0] // 360), cv2.LINE_AA)
            over = cv2.addWeighted(glow, 0.8, frame, 0.2, 0)
        for i, img in enumerate((frame, over)):
            if img.shape[0] > height:
                img = cv2.resize(img, (int(round(img.shape[1] * height / img.shape[0] / 2)) * 2, height), interpolation=cv2.INTER_AREA)
            if len(writers) < 2:
                tmps.append(out_dir / f"{name}_{'plain' if i == 0 else 'tracked'}_raw.mp4")
                writers.append(cv2.VideoWriter(str(tmps[-1]), cv2.VideoWriter_fourcc(*"mp4v"), fps, (img.shape[1], img.shape[0])))
            writers[i].write(img)
    cap.release()
    names = []
    for w, tmp in zip(writers, tmps):
        w.release()
        final = tmp.with_name(tmp.name.replace("_raw", ""))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22",
                        "-movflags", "+faststart", str(final)], check=True)
        tmp.unlink()
        names.append(final.name)
    return names[0], names[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("clip", type=Path)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--model", default="yolo11m.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument("--field", choices=list(F.HASH_FROM_SIDELINE), default="college",
                    help="field markings: hash rows sit at different widths by level")
    a = ap.parse_args()
    F.set_profile(a.field)

    a.out.mkdir(parents=True, exist_ok=True)
    name = a.clip.stem
    records, fps, _, stats = run_tracking(a.clip, a.start, a.end, a.model, a.imgsz, a.device)
    tracks = build_tracks(records, fps)
    assign_teams(tracks)
    los = line_of_scrimmage(tracks)
    render(a.clip, records, tracks, los, fps, a.out, name)

    summary = {
        "clip": str(a.clip), "frames": len(records), "fps": fps, "field_source_counts": stats,
        "line_of_scrimmage_x": los, "hash_far": F.HASH_FAR,
        "tracks": {str(tid): {"team": t["team"], "start_frame": int(t["frames"][0]), "n": int(len(t["frames"])),
                              "frames": t["frames"].tolist(),
                              "xy_rel_los": (t["xy"] - np.array([los, 0])).round(2).tolist()}
                   for tid, t in tracks.items()},
    }
    (a.out / f"{name}_tracks.json").write_text(json.dumps(summary))
    from .simplify import simplify_play
    simplify_play(a.out / f"{name}_tracks.json", a.out / f"{name}_simple.png")
    teams = np.bincount([t["team"] + 1 for t in tracks.values()], minlength=3)
    print(f"{name}: {len(records)} frames, field {stats}, tracks kept {len(tracks)} "
          f"(other={teams[0]}, team0={teams[1]}, team1={teams[2]}), LOS x={los:.1f}")


if __name__ == "__main__":
    main()
