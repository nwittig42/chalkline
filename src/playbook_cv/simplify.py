"""Tracks JSON -> a clean, coach-style play diagram: formation at the snap plus simplified routes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from . import football

FIELD_WIDTH = 160 / 3
OFF, DEF = (120, 60, 20), (40, 40, 200)  # BGR: navy, red
SS = 2  # supersampling for smooth lines


def _dense(frames: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fill gaps so every frame between first and last has a position."""
    full = np.arange(frames[0], frames[-1] + 1)
    return full, np.stack([np.interp(full, frames, xy[:, 0]), np.interp(full, frames, xy[:, 1])], 1)


def _smooth(xy: np.ndarray, k: int) -> np.ndarray:
    if len(xy) < 5:
        return xy
    k = min(k, len(xy) // 2 * 2 - 1)
    ker = np.hanning(k + 2)[1:-1]
    ker /= ker.sum()
    pad = k // 2
    return np.stack([np.convolve(np.pad(xy[:, c], pad, mode="edge"), ker, mode="valid") for c in range(2)], 1)


def _rdp(pts: np.ndarray, eps: float) -> np.ndarray:
    """Ramer-Douglas-Peucker: keep only the corners that matter."""
    if len(pts) < 3:
        return pts
    a, b = pts[0], pts[-1]
    ab = b - a
    n = np.linalg.norm(ab)
    d = np.linalg.norm(pts - a, axis=1) if n < 1e-9 else np.abs(ab[0] * (pts[:, 1] - a[1]) - ab[1] * (pts[:, 0] - a[0])) / n
    i = int(np.argmax(d))
    if d[i] <= eps:
        return np.array([a, b])
    return np.vstack([_rdp(pts[:i + 1], eps)[:-1], _rdp(pts[i:], eps)])


def _split_teleports(tracks: list[dict], fps: float, max_speed: float = 12.5) -> list[dict]:
    """A player cannot cover more than ~12 yards a second. A bigger jump means the tracker swapped
    onto someone else, so cut the track there."""
    out = []
    for t in tracks:
        f, xy = t["f"], t["xy"]
        if len(f) < 2:
            out.append(t)
            continue
        step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        dt = np.diff(f) / fps
        cuts = np.flatnonzero(step > np.maximum(max_speed * dt, 1.5)) + 1
        for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(f)]):
            if b - a >= 3:
                out.append({"f": f[a:b], "xy": xy[a:b], "team": t["team"]})
    return out


def _merge_fragments(tracks: list[dict], max_gap: int, max_dist: float) -> list[dict]:
    """Stitch a track that ends to the nearest one that starts just after it, close by."""
    tracks = sorted(tracks, key=lambda t: t["f"][0])
    used = [False] * len(tracks)
    out = []
    for i, t in enumerate(tracks):
        if used[i]:
            continue
        used[i] = True
        cur = {"f": t["f"], "xy": t["xy"], "team": t["team"]}
        while True:
            end_f, end_xy = cur["f"][-1], cur["xy"][-1]
            vel = (cur["xy"][-1] - cur["xy"][-6]) / 5 if len(cur["xy"]) > 6 else np.zeros(2)
            best, bd = None, max_dist
            for j, u in enumerate(tracks):
                gap = u["f"][0] - end_f
                if used[j] or gap < 1 or gap > max_gap:
                    continue
                d = np.linalg.norm(u["xy"][0] - (end_xy + vel * min(gap, 8)))
                same_team = u["team"] == cur["team"] or -1 in (u["team"], cur["team"])
                if d < bd and same_team:
                    best, bd = j, d
            if best is None:
                break
            used[best] = True
            u = tracks[best]
            cur["f"] = np.concatenate([cur["f"], u["f"]])
            cur["xy"] = np.vstack([cur["xy"], u["xy"]])
        cur["f"], cur["xy"] = _dense(cur["f"], cur["xy"])
        out.append(cur)
    return out


def _find_snap(tracks: list[dict], n_frames: int, fps: float) -> int:
    """The snap: everybody is set and still, then most of the field starts moving at once.

    Find the first stretch where at least half the players are moving, walk back to the frame the
    movement began, and prefer a start that follows a still period (the set before the snap)
    over one that does not (players jogging to the line)."""
    speed = np.full((len(tracks), n_frames), np.nan)
    for i, t in enumerate(tracks):
        if len(t["f"]) < 4:
            continue
        s = _smooth(t["xy"], 5)
        v = np.linalg.norm(np.diff(s, axis=0), axis=1) * fps / np.maximum(np.diff(t["f"]), 1)
        speed[i, t["f"][1:]] = v
    counts = (~np.isnan(speed)).sum(axis=0)
    with np.errstate(invalid="ignore"):
        frac = np.where(counts >= 6, np.nansum(speed > 1.3, axis=0) / np.maximum(counts, 1), 0.0)
    k = max(3, int(0.33 * fps) | 1)
    frac = np.convolve(frac, np.ones(k) / k, mode="same")
    run, still = int(0.4 * fps), int(0.6 * fps)
    first = None
    f = 0
    while f < n_frames - run:
        if (frac[f:f + run] >= 0.5).all():
            g = f
            while g > 0 and frac[g] >= 0.22:
                g -= 1
            if first is None:
                first = g
            if g >= still and (frac[g - still:g] < 0.3).all():
                return g
            while f < n_frames and frac[f] >= 0.3:  # skip to the end of this burst
                f += 1
        f += 1
    return first or 0


def _arrow(img, p, q, col, th):
    d = np.array(q, float) - np.array(p, float)
    n = np.linalg.norm(d)
    if n < 1:
        return
    d /= n
    perp = np.array([-d[1], d[0]])
    L, W = 13 * SS, 6.5 * SS
    tip = np.array(q, float) + d * 2 * SS
    tri = np.array([tip, tip - d * L + perp * W, tip - d * L - perp * W], np.int32)
    cv2.fillConvexPoly(img, tri, col, cv2.LINE_AA)


def simplify_play(tracks_json: Path, out_png: Path, px_per_yard: int = 26, min_route: float = 3.0,
                  eps: float = 1.1, route_seconds: float = 4.0) -> dict:
    data = json.loads(Path(tracks_json).read_text())
    fps = data["fps"]
    raw = [{"f": np.array(t["frames"]), "xy": np.array(t["xy_rel_los"], float), "team": t["team"]}
           for t in data["tracks"].values() if len(t["frames"]) >= 5]
    n_frames = data["frames"]
    raw = _split_teleports(raw, fps)
    merged = _merge_fragments(raw, max_gap=int(0.7 * fps), max_dist=2.2)
    snap = _find_snap(merged, n_frames, fps)

    # Everyone on the field at the snap. Each side must be on its own side of the ball, which is a
    # stronger cue than jersey colour, so the line of scrimmage is re-fit and decides the side.
    players = []
    for t in merged:
        if t["f"][0] > snap + int(0.25 * fps) or t["f"][-1] < snap - int(2.0 * fps):
            continue  # not part of the formation
        at = (t["f"] >= snap - 4) & (t["f"] <= snap + 1)
        # a player the camera lost just before the snap is drawn where he was last seen
        start = np.median(t["xy"][at], axis=0) if at.any() else np.median(t["xy"][-5:], axis=0)
        path = t["xy"][t["f"] >= snap]
        if len(path) < 2:
            path = np.vstack([start, start])
        players.append({"start": start, "path": path, "frames": len(path), "team": t["team"]})
    xs = np.array([p["start"][0] for p in players])
    tm = np.array([p["team"] for p in players])
    # Line of scrimmage: the x that best splits the two jersey colours, placed mid-way between the
    # nearest players on either side.
    order = np.sort(xs)
    best = (-1, 0.0, 0)
    for k in range(len(order) - 1):
        cut = (order[k] + order[k + 1]) / 2
        for left in (0, 1):
            ok = ((xs < cut) & (tm == left)).sum() + ((xs > cut) & (tm == 1 - left)).sum()
            if ok > best[0]:
                best = (ok, cut, left)
    _, los, left = best
    for p in players:
        by_pos = int(p["start"][0] > los)
        by_col = int(p["team"] != left) if p["team"] in (0, 1) else by_pos
        # in the scrum at the line, trust the jersey; in open field, trust which side he stands on
        p["side"] = by_col if abs(p["start"][0] - los) < 2.0 else by_pos
    # The defense is the side that sits deeper off the ball.
    depth = [np.sort(np.abs(xs[np.array([p["side"] for p in players]) == s] - los)) for s in (0, 1)]
    deep = [d[-2] if len(d) > 1 else (d[-1] if len(d) else 0) for d in depth]
    defense_side = int(deep[1] > deep[0])
    for p in players:
        p["offense"] = p["side"] != defense_side
    kept = []
    for off in (True, False):
        grp = sorted([p for p in players if p["offense"] == off], key=lambda p: -p["frames"])[:11]
        kept += grp
    players = kept

    for p in players:
        # routes are decided in the first few seconds; after that it is scramble and pursuit
        p["path"] = p["path"][:int((route_seconds if p["offense"] else 1.5) * fps)]
        if len(p["path"]) < 2:
            p["path"] = np.vstack([p["start"], p["start"]])
        sm = _smooth(p["path"], int(0.5 * fps) | 1)
        sm[0] = p["start"]
        route = _rdp(sm, eps)
        length = np.linalg.norm(np.diff(route, axis=0), axis=1).sum()
        net = np.linalg.norm(route[-1] - route[0])
        # Linemen on both sides mostly shove each other in place; only draw them if they really go somewhere.
        mates = [q for q in players if q is not p and q["offense"] == p["offense"]
                 and abs(q["start"][0] - los) < 2.5 and abs(q["start"][1] - p["start"][1]) < 2.5]
        on_line = abs(p["start"][0] - los) < 2.5 and len(mates) >= 1
        need = 7.0 if on_line else min_route
        p["route"] = route if (net >= need and length >= need) else None

    analysis = {"players": players, "los": float(los), "fps": fps, "snap": int(snap)}
    summary = football.describe(analysis)
    los = analysis["los"]  # re-seated on the front of the offensive line

    pts = np.vstack([p["start"][None] for p in players] + [p["route"] for p in players if p["route"] is not None])
    x0, x1 = np.floor(pts[:, 0].min() - 4), np.ceil(pts[:, 0].max() + 4)
    s = px_per_yard * SS
    top_pad = 96 * SS
    W, H = int((x1 - x0) * s), int(FIELD_WIDTH * s) + top_pad + 30 * SS

    def P(xy):
        return int((xy[0] - x0) * s), int(xy[1] * s) + top_pad

    img = np.full((H, W, 3), 255, np.uint8)
    cv2.rectangle(img, P((x0, 0)), P((x1, FIELD_WIDTH)), (246, 249, 246), -1)
    yard0 = -data["line_of_scrimmage_x"]  # painted yard lines sit every 5 yards from here
    for x in np.arange(yard0 + 5 * np.ceil((x0 - yard0) / 5), x1, 5):
        cv2.line(img, P((x, 0)), P((x, FIELD_WIDTH)), (222, 228, 222), 1 * SS, cv2.LINE_AA)
    for x in np.arange(np.ceil(x0), x1, 1):
        for hy in (data.get("hash_far", 20.0), FIELD_WIDTH - data.get("hash_far", 20.0)):
            cv2.line(img, P((x, hy - 0.35)), P((x, hy + 0.35)), (205, 212, 205), 1 * SS, cv2.LINE_AA)
    for y in (0, FIELD_WIDTH):
        cv2.line(img, P((x0, y)), P((x1, y)), (150, 155, 150), 2 * SS, cv2.LINE_AA)
    for y in np.arange(0, FIELD_WIDTH, 1.2):  # dashed line of scrimmage
        cv2.line(img, P((los, y)), P((los, min(y + 0.6, FIELD_WIDTH))), (170, 170, 170), 2 * SS, cv2.LINE_AA)

    # routes under symbols; defense lighter so the offense reads first
    for off in (False, True):
        for p in players:
            if p["offense"] != off or p["route"] is None:
                continue
            col = OFF if off else tuple(int(0.45 * c + 0.55 * 255) for c in DEF)
            th = (4 if off else 3) * SS
            px = np.array([P(q) for q in p["route"]], np.int32)
            cv2.polylines(img, [px], False, col, th, cv2.LINE_AA)
            _arrow(img, px[-2], px[-1], col, th)
            if off and p.get("route_name") and p["route_name"] != "block":
                tip = px[-1]
                cv2.putText(img, p["route_name"], (int(tip[0]) + 8 * SS, int(tip[1]) - 8 * SS), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5 * SS, (255, 255, 255), 4 * SS, cv2.LINE_AA)
                cv2.putText(img, p["route_name"], (int(tip[0]) + 8 * SS, int(tip[1]) - 8 * SS), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5 * SS, OFF, 1 * SS, cv2.LINE_AA)
    r = int(0.62 * s)
    for p in players:
        c = P(p["start"])
        if p["offense"]:
            cv2.circle(img, c, r, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, c, r, OFF, 3 * SS, cv2.LINE_AA)
            tag = {"QB": "Q", "RB": "R", "TE": "Y", "OL": ""}.get(p.get("role") or "", "")
            if tag:
                (tw, th2), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42 * SS, 1 * SS)
                cv2.putText(img, tag, (c[0] - tw // 2, c[1] + th2 // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42 * SS, OFF,
                            1 * SS, cv2.LINE_AA)
        else:
            k2 = int(r * 0.8)
            cv2.line(img, (c[0] - k2, c[1] - k2), (c[0] + k2, c[1] + k2), DEF, 3 * SS, cv2.LINE_AA)
            cv2.line(img, (c[0] - k2, c[1] + k2), (c[0] + k2, c[1] - k2), DEF, 3 * SS, cv2.LINE_AA)

    font = cv2.FONT_HERSHEY_SIMPLEX
    clip_name = Path(tracks_json).stem.replace("_tracks", "")
    cv2.putText(img, summary["title"], (16 * SS, 30 * SS), font, 0.8 * SS, (40, 40, 40), 2 * SS, cv2.LINE_AA)
    kind = summary["play_type"] + (" (likely)" if summary.get("play_type_confidence") == "likely" else "")
    sub = f"{summary['personnel']} personnel  |  {kind}"
    if summary["concept"]:
        sub += f"  |  {summary['concept']}"
    cv2.putText(img, sub, (16 * SS, 54 * SS), font, 0.55 * SS, (90, 90, 90), 1 * SS, cv2.LINE_AA)
    lx = 16 * SS
    cv2.circle(img, (lx + 8 * SS, 78 * SS), 7 * SS, OFF, 2 * SS, cv2.LINE_AA)
    cv2.putText(img, "offense", (lx + 22 * SS, 83 * SS), font, 0.5 * SS, (70, 70, 70), 1 * SS, cv2.LINE_AA)
    bx = lx + 110 * SS
    cv2.line(img, (bx, 72 * SS), (bx + 12 * SS, 84 * SS), DEF, 2 * SS, cv2.LINE_AA)
    cv2.line(img, (bx, 84 * SS), (bx + 12 * SS, 72 * SS), DEF, 2 * SS, cv2.LINE_AA)
    cv2.putText(img, "defense", (bx + 20 * SS, 83 * SS), font, 0.5 * SS, (70, 70, 70), 1 * SS, cv2.LINE_AA)
    cv2.putText(img, "dashed line = line of scrimmage", (bx + 110 * SS, 83 * SS), font, 0.5 * SS, (120, 120, 120),
                1 * SS, cv2.LINE_AA)

    img = cv2.resize(img, (W // SS, H // SS), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_png), img)
    play = {"clip": clip_name, "snap_frame": int(snap), **summary,
            # where the ball is in the field map's own count of yards, and which way the offense is going
            # snap at the very start means nobody was ever seen set: the shot began mid-play or after it
            "no_set": bool(snap < 0.4 * fps),
            "los_x": round(float(data["line_of_scrimmage_x"] + los), 2), "direction": float(analysis.get("direction", 1.0)),
            "roles": {"offense": sorted(p["role"] or "?" for p in players if p["offense"]),
                      "defense": sorted(p["role"] or "?" for p in players if not p["offense"])}}
    old_file = Path(out_png).with_name(f"{clip_name}_play.json")
    if old_file.exists():  # re-naming a play must not lose where it sits in the film
        old = json.loads(old_file.read_text())
        if old.get("snap_frame") == play["snap_frame"]:
            play.update({k: old[k] for k in ("film", "film_time", "film_time_s", "clip_file", "tracked_file", "late_lock") if k in old})

    Path(out_png).with_name(clip_name + "_play.json").write_text(json.dumps(play, indent=1))
    info = {"title": summary["title"], "type": summary["play_type"], "concept": summary["concept"], "snap_frame": snap, "offense": sum(p["offense"] for p in players),
            "defense": sum(not p["offense"] for p in players),
            "routes": sum(p["route"] is not None for p in players), "fragments_in": len(raw), "after_merge": len(merged)}
    print(f"simplified -> {out_png}: {info}")
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tracks_json", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    simplify_play(a.tracks_json, a.out or a.tracks_json.with_name(a.tracks_json.name.replace("_tracks.json", "_simple.png")))
