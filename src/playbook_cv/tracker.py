"""A football-specific tracker: it follows players on the field, in yards, not on the screen.

Generic trackers match boxes in image space, so a camera pan looks like every player moving and a
pile-up looks like one big box. Here every detection is first placed on the field, and matching
uses three football facts:
  - nobody covers more than about 11 yards a second,
  - a player's jersey colour does not change,
  - people standing off the field are not players.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

FIELD_WIDTH = 160 / 3
MAX_SPEED = 11.0  # yards per second


class _Track:
    __slots__ = ("id", "xy", "v", "feat", "last", "hits")

    def __init__(self, tid, xy, feat, frame):
        self.id, self.xy, self.v, self.feat, self.last, self.hits = tid, np.array(xy, float), np.zeros(2), feat, frame, 1


def assign_ids(records: list[dict], fps: float, coast_seconds: float = 1.2, margin: float = 2.0) -> int:
    """Give every detection in `records` a track id, in place. Returns the number of tracks made."""
    dt = 1.0 / fps
    max_age = int(coast_seconds * fps)
    tracks: list[_Track] = []
    next_id = 0
    for ri, rec in enumerate(records):
        dets = [d for d in rec["dets"] if -margin <= d["xy"][1] <= FIELD_WIDTH + margin]
        tracks = [t for t in tracks if ri - t.last <= max_age]
        if tracks and dets:
            cost = np.full((len(tracks), len(dets)), 1e6)
            for i, t in enumerate(tracks):
                gap = ri - t.last
                # coast on the last velocity, fading out, while the player is hidden
                pred = t.xy + t.v * dt * min(gap, 6) * (0.85 ** max(0, gap - 1))
                gate = 1.2 + MAX_SPEED * dt * gap * 0.8
                for j, d in enumerate(dets):
                    dist = float(np.hypot(*(pred - np.array(d["xy"]))))
                    if dist > min(gate, 7.0):
                        continue
                    c = dist
                    if t.feat is not None and d["feat"] is not None:
                        colour = float(np.linalg.norm((t.feat - d["feat"])[:3]))
                        c += 0.05 * colour + (2.5 if colour > 30 else 0.0)  # other team's jersey
                    cost[i, j] = c
            rows, cols = linear_sum_assignment(cost)
            taken = set()
            for i, j in zip(rows, cols):
                if cost[i, j] >= 1e5:
                    continue
                t, d = tracks[i], dets[j]
                gap = ri - t.last
                new = np.array(d["xy"], float)
                vel = (new - t.xy) / (dt * gap)
                speed = np.linalg.norm(vel)
                if speed > MAX_SPEED:
                    vel *= MAX_SPEED / speed
                t.v = 0.6 * t.v + 0.4 * vel
                t.xy = new
                if d["feat"] is not None:
                    t.feat = d["feat"] if t.feat is None else 0.9 * t.feat + 0.1 * d["feat"]
                t.last, t.hits = ri, t.hits + 1
                d["id"] = t.id
                taken.add(j)
        else:
            taken = set()
        for j, d in enumerate(dets):
            if j not in taken:
                d["id"] = next_id
                tracks.append(_Track(next_id, d["xy"], d["feat"], ri))
                next_id += 1
        rec["dets"] = dets
    return next_id
