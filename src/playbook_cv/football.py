"""Football understanding: turn tracked dots into roles, a formation name, route names and a concept.

Everything here is rule-based geometry in an offense-centred frame:
  u = yards downfield from the line of scrimmage (negative = in the backfield)
  w = yards to the offense's right of the ball (negative = left)
Names come from VOCAB so a staff can swap in their own terminology.
"""
from __future__ import annotations

import numpy as np

# Shown when no set line of scrimmage was found. That can be a kick, but it is just as often a real
# play the tracking failed on, so the wording must not claim either.
UNREADABLE = "Could not read this play"

VOCAB = {
    "qb": {"under": "Under Center", "gun": "Gun", "pistol": "Pistol"},
    "dist": {(3, 1): "Trips", (2, 2): "Doubles", (3, 2): "Empty Trips", (2, 1): "Twins", (1, 1): "Pro",
             (4, 1): "Quads", (3, 0): "Trips Closed", (2, 0): "Twins Closed", (1, 0): "Heavy", (4, 0): "Quads Closed",
             (2, 3): "Empty Trips", (0, 0): "Jumbo"},
    "routes": ["go", "seam", "post", "corner", "dig", "in", "out", "deep out", "curl", "comeback", "hitch", "slant",
               "drag", "flat", "swing", "wheel", "bubble", "block"],
}


def _frame(analysis: dict):
    """Direction of attack and the ball's lateral spot."""
    off = [p for p in analysis["players"] if p["offense"]]
    dfn = [p for p in analysis["players"] if not p["offense"]]
    los = analysis["los"]
    d_mean = np.mean([p["start"][0] for p in dfn]) if dfn else los + 1
    direction = 1.0 if d_mean > los else -1.0
    return off, dfn, los, direction


def _to_uw(xy: np.ndarray, los: float, direction: float, ball_y: float) -> np.ndarray:
    xy = np.atleast_2d(xy)
    return np.stack([direction * (xy[:, 0] - los), direction * (xy[:, 1] - ball_y)], 1)


def assign_roles(analysis: dict) -> dict:
    off, dfn, los, direction = _frame(analysis)
    # The referee stands 10 to 15 yards behind the offense, often in the same colour as one team.
    # Nobody on offense lines up that deep on a scrimmage play.
    deep = [p for p in off if direction * (p["start"][0] - los) < -10.5]
    if deep and len(off) - len(deep) >= 6:
        analysis["players"][:] = [p for p in analysis["players"] if not any(p is q for q in deep)]
        off = [p for p in off if not any(p is q for q in deep)]
    if not off:
        raise ValueError("no offensive players found at the snap")
    ys = np.array([p["start"][1] for p in off])
    us = np.array([direction * (p["start"][0] - los) for p in off])
    # The ball is in the middle of the pile: the spot along the line where the most players from
    # BOTH teams are packed together. Using both teams matters, because linemen hide each other and
    # two or three are often missing; the defensive front across from them marks the spot anyway.
    near = np.array([p["start"][1] for p in analysis["players"] if abs(p["start"][0] - los) < 4.5])
    if len(near) >= 4:
        pile_y = float(max(near, key=lambda y: ((np.abs(near - y) < 3.5).sum(), -abs(y - np.median(near)))))
        pile_y = float(np.median(near[np.abs(near - pile_y) < 3.5]))
        in_box = np.abs(ys - pile_y) <= 5.2
        if in_box.sum() < 2:
            in_box = np.ones(len(off), bool)
    else:
        in_box = np.ones(len(off), bool)
    # Tracking in the scrum is rough, so re-seat the line of scrimmage on the front of that group.
    front = np.sort(us[in_box])[::-1]
    shift = (front[1] if len(front) > 1 else front[0]) + 0.7
    los = los + direction * shift
    us = us - shift
    cand = [i for i in np.flatnonzero(in_box) if us[i] >= -3.0]
    cand = sorted(cand, key=lambda i: -us[i])
    qb_under = None
    mid = float(np.median(ys[cand])) if cand else float(np.median(ys))
    if len(cand) > 5:
        # a sixth man tucked in behind the middle of the line is a quarterback under center
        extra = max(cand, key=lambda i: (-abs(ys[i] - mid) * 2) - us[i])
        line_u = float(np.median([us[i] for i in cand if i != extra]))
        if abs(ys[extra] - mid) < 1.5 and 0.6 <= line_u - us[extra] <= 2.4:
            qb_under = extra
            cand.remove(extra)
    # The five linemen are centred on the ball, and the quarterback lines up behind the ball.
    # That is what tells a tight end from a tackle when six or seven men are on the line.
    if qb_under is not None:
        centre = ys[qb_under]
    else:
        deep = [i for i in np.flatnonzero(in_box) if -9.0 < us[i] < -3.0]
        centre = ys[min(deep, key=lambda i: (round(abs(ys[i] - mid), 1), -us[i]))] if deep else mid
    cand = sorted(cand, key=lambda i: abs(ys[i] - centre))[:5]
    ol = [off[i] for i in cand]
    ol_y = [p["start"][1] for p in ol]
    ball_y = float((min(ol_y) + max(ol_y)) / 2) if ol else float(np.median(ys))
    for p in analysis["players"]:
        p["uw"] = _to_uw(p["start"], los, direction, ball_y)[0]
        p["role"] = None
    for p in ol:
        p["role"] = "OL"
    half = max(2.5, max(abs(p["uw"][1]) for p in ol)) if ol else 3.0

    rest = [p for p in off if p["role"] is None]
    if qb_under is not None:
        qb = off[qb_under]
    else:
        qb_c = sorted([p for p in rest if abs(p["uw"][1]) < 3.0 and -9.0 < p["uw"][0] < -0.3],
                      key=lambda p: abs(p["uw"][1]))
        qb = qb_c[0] if qb_c else None
    if qb is not None:
        qb["role"] = "QB"
    # Fewer than five linemen found means some were hidden or placed a yard or two off. Anyone
    # still unassigned inside the tackle box and close to the line is a lineman, not a receiver.
    if len(ol) < 5:
        spare = sorted([p for p in rest if p["role"] is None and abs(p["uw"][1]) <= 4.6 and p["uw"][0] >= -4.2
                        and not (abs(p["uw"][1]) < 1.5 and p["uw"][0] < -2.5)], key=lambda p: -p["uw"][0])
        for p in spare[:5 - len(ol)]:
            p["role"] = "OL"
            ol.append(p)
        half = max(half, max(abs(p["uw"][1]) for p in ol)) if ol else half
    half = max(half, 3.3)  # the tackles sit about three yards from the ball whether we saw them or not
    for p in rest:
        if p["role"]:
            continue
        u, w = p["uw"]
        if abs(w) <= half + 1.2 and u < -1.8:
            p["role"] = "RB"
        elif abs(w) <= half + 3.0 and u >= -2.5:
            p["role"] = "TE"      # attached or wing, by alignment
        else:
            p["role"] = "WR"
    if qb is None:
        # Somebody takes every snap. If nobody sat right behind the ball (usually because a hidden
        # lineman pulled the ball's spot sideways), the back nearest the ball is the quarterback.
        backs = [p for p in rest if p["role"] == "RB"]
        if backs:
            qb = min(backs, key=lambda p: (abs(p["uw"][1]), -p["uw"][0]))
            qb["role"] = "QB"
    analysis["linemen_seen"] = len(ol)
    analysis["los"] = float(los)
    for p in dfn:
        u, w = p["uw"]
        if u < 1.8 and abs(w) <= half + 2.5:
            p["role"] = "DL"
        elif u < 6.5 and abs(w) <= half + 5.0:
            p["role"] = "LB"
        elif u >= 9.0 and abs(w) < 14:
            p["role"] = "S"
        else:
            p["role"] = "CB" if abs(w) > half + 4 else "DB"
    # A scrimmage play has a line: several linemen shoulder to shoulder with defenders across from them.
    crowd_at_ball = sum(1 for p in analysis["players"] if abs(p["uw"][0]) < 3.5 and abs(p["uw"][1]) < 8.0)
    analysis["scrimmage"] = bool(crowd_at_ball >= 6 and len(off) >= 6 and len(dfn) >= 6)
    analysis.update(direction=direction, ball_y=ball_y, box_half=half)
    return analysis


def name_formation(analysis: dict) -> dict:
    off = [p for p in analysis["players"] if p["offense"]]
    qb = next((p for p in off if p["role"] == "QB"), None)
    backs = [p for p in off if p["role"] == "RB"]
    tes = [p for p in off if p["role"] == "TE"]
    wrs = [p for p in off if p["role"] == "WR"]
    if qb is None:
        qb_word = "Wildcat" if backs else ""
    else:
        depth = -qb["uw"][0]
        behind = [b for b in backs if abs(b["uw"][1] - qb["uw"][1]) < 1.0 and b["uw"][0] < qb["uw"][0] - 2.5]
        qb_word = VOCAB["qb"]["under"] if depth < 2.3 else (VOCAB["qb"]["pistol"] if behind and depth < 5.5 else VOCAB["qb"]["gun"])
    left = [p for p in wrs + tes if p["uw"][1] < 0]
    right = [p for p in wrs + tes if p["uw"][1] >= 0]
    strong, weak = (right, left) if len(right) >= len(left) else (left, right)
    side = "Right" if strong is right else "Left"
    dist = VOCAB["dist"].get((len(strong), len(weak)), f"{len(strong)}x{len(weak)}")
    if len(strong) == len(weak):
        side = ""
    lat = sorted(abs(p["uw"][1]) for p in strong)
    bunch = len(strong) >= 3 and lat[-1] - lat[0] < 5.0
    back_word = ""
    if not backs:
        back_word = "Empty" if "Empty" not in dist else ""
    elif len(backs) == 1 and qb is not None and qb_word == VOCAB["qb"]["gun"]:
        off_w = backs[0]["uw"][1] - qb["uw"][1]
        if abs(off_w) > 1.0:
            back_word = f"back {'right' if off_w > 0 else 'left'}"
    elif len(backs) >= 2:
        back_word = f"{len(backs)} backs"
    name = " ".join(x for x in [qb_word, "Bunch" if bunch else dist, side] if x)
    out = {"formation": name, "personnel": f"{min(len(backs), 9)}{min(len(tes), 9)}", "backfield": back_word,
           "receivers": f"{len(left)}x{len(right)} (left x right)", "offense_seen": len(off)}
    analysis["names"] = out
    return out


def name_defense(analysis: dict) -> dict:
    dfn = [p for p in analysis["players"] if not p["offense"]]
    dl = sum(p["role"] == "DL" for p in dfn)
    lb = sum(p["role"] == "LB" for p in dfn)
    high = sum(p["role"] == "S" for p in dfn)
    out = {"front": f"{dl} down, {dl + lb} in the box", "shell": f"{high}-high" if len(dfn) >= 10 else f"{high}-high (only {len(dfn)} defenders in view)",
           "defense_seen": len(dfn)}
    analysis["defense"] = out
    return out


def classify_play_type(analysis: dict) -> dict:
    """Run or pass, with the reasons in plain words.

    Signals, all from the first few seconds after the snap:
      - the offensive line fires forward (run) or sets back (pass),
      - the quarterback drops back (pass),
      - a back or the quarterback carries across the line of scrimmage (run),
      - two or more receivers get more than six yards downfield (pass).
    """
    fps, los, d, by = analysis["fps"], analysis["los"], analysis["direction"], analysis["ball_y"]
    t = int(1.4 * fps)

    def u_path(p):
        return _to_uw(p["path"], los, d, by)[:, 0]

    def du(p):
        u = u_path(p)
        return None if len(u) < int(0.5 * fps) else float(u[min(t, len(u) - 1)] - u[0])

    players = analysis["players"]
    ol = [x for x in (du(p) for p in players if p["role"] == "OL") if x is not None]
    qb = next((p for p in players if p["role"] == "QB"), None)
    qd = du(qb) if qb is not None else None
    p_score, r_score, why = 0.0, 0.0, []
    if len(ol) >= 2:
        m = float(np.median(ol))
        if m > 0.8:
            r_score += 1.5
            why.append(f"line fired forward {m:.1f} yd")
        elif m < -0.4:
            p_score += 1.5
            why.append(f"line set back {-m:.1f} yd")
        else:
            why.append("line held its ground")
    if qd is not None:
        if qd < -1.5:
            p_score += 1.0
            why.append(f"QB dropped {-qd:.1f} yd")
        elif qd > 1.0:
            r_score += 0.5
            why.append("QB moved forward")
    crossed = False
    for p in players:
        if p["offense"] and p["role"] in ("RB", "QB"):
            u = u_path(p)[:int(3.5 * fps)]
            if len(u) > int(0.5 * fps) and u.max() > 1.5:
                crossed = True
    if crossed:
        r_score += 1.5
        why.append("a back crossed the line of scrimmage")
    deep = sum(1 for p in players if p["offense"] and p["role"] in ("WR", "TE") and p.get("route") is not None
               and _to_uw(p["route"][-1], los, d, by)[0][0] > 6)
    if deep >= 2:
        p_score += 1.0
        why.append(f"{deep} receivers ran more than 6 yd downfield")
    if not why or (p_score == 0 and r_score == 0):
        out = {"type": "unclear", "confidence": "none",
               "evidence": "; ".join(why) or "the line and backfield were not tracked for long enough after the snap"}
    else:
        diff = p_score - r_score
        kind = "pass" if diff >= 0 else "run"
        conf = "clear" if abs(diff) >= 1.5 else "likely"
        if p_score >= 1.0 and r_score >= 1.5 and not crossed:
            why.append("mixed signals: could be play action")
        out = {"type": kind, "confidence": conf, "evidence": "; ".join(why)}
    analysis["play_type"] = out
    return out


def name_route(route_uw: np.ndarray, start_w: float, role: str) -> str:
    """Name one route from its simplified path. 'in' means toward the ball."""
    pts = np.asarray(route_uw, float)
    side = 1.0 if start_w >= 0 else -1.0
    rel = np.stack([pts[:, 0] - pts[0, 0], -side * (pts[:, 1] - pts[0, 1])], 1)  # (downfield, inward)
    depth0 = pts[0, 0]
    seg = np.diff(rel, axis=0)
    keep = np.linalg.norm(seg, axis=1) > 1.5
    seg = seg[keep] if keep.any() else seg
    end = rel[-1]
    end_depth = pts[-1, 0]
    total = np.linalg.norm(np.diff(rel, axis=0), axis=1).sum()
    if total < 3:
        return "block"
    last = seg[-1]
    ang = lambda v: np.degrees(np.arctan2(v[1], v[0]))  # 0 = straight downfield, +90 = straight in, -90 = out
    # how far downfield the receiver was when he made his final cut
    brk_depth = (pts[0, 0] + rel[:-1][np.flatnonzero(keep)[-1]][0]) if keep.any() and len(seg) > 1 else None

    if role == "RB":
        if end_depth < 1.5:
            return "swing" if abs(end[1]) > 4 else "block"
        return "wheel" if end_depth > 8 and abs(end[1]) > 5 else "flat"
    if end_depth < 0.5 and abs(end[1]) > 2:
        return "bubble"

    if brk_depth is None or len(seg) == 1 or abs(ang(last) - ang(seg[0])) < 22:
        a = ang(end)
        if abs(a) < 20:
            return "go" if abs(pts[0, 1]) > 9 else "seam"
        if a >= 20:
            return "drag" if end_depth < 5 or a > 68 else "slant"
        return "flat" if end_depth < 5 else "out"
    a = ang(last)
    if abs(a) > 115:  # coming back toward the line
        if brk_depth < 7:
            return "hitch"
        return "curl" if a > 0 else "comeback"
    if abs(a) < 22:
        return "go" if abs(pts[0, 1]) > 9 else "seam"
    if a > 62:   # flat across the field, inward
        return "drag" if brk_depth < 4.5 else ("in" if brk_depth < 9 else "dig")
    if a < -62:  # flat toward the sideline
        return "flat" if brk_depth < 3.5 else ("out" if brk_depth < 9 else "deep out")
    if a > 0:
        return "post" if brk_depth >= 7 else "slant"
    return "corner" if brk_depth >= 7 else "out"


def name_routes_and_concept(analysis: dict) -> dict:
    los, d, by = analysis["los"], analysis["direction"], analysis["ball_y"]
    routes = []
    for p in analysis["players"]:
        p["route_name"] = None
        if not p["offense"] or p["role"] in ("OL", "QB") or p.get("route") is None:
            continue
        uw = _to_uw(p["route"], los, d, by)
        p["route_name"] = name_route(uw, p["uw"][1], p["role"])
        if p["route_name"] != "block":
            routes.append({"side": "R" if p["uw"][1] >= 0 else "L", "w": float(p["uw"][1]), "role": p["role"],
                           "route": p["route_name"]})
    names = [r["route"] for r in routes]
    by_side = {s: [r["route"] for r in routes if r["side"] == s] for s in "LR"}
    concept = None
    vert = sum(n in ("go", "seam") for n in names)
    if vert >= 4:
        concept = "Four Verticals"
    elif sum(n == "drag" for n in by_side["L"]) and sum(n == "drag" for n in by_side["R"]):
        concept = "Mesh"
    else:
        for s, rs in by_side.items():
            have = set(rs)
            word = "right" if s == "R" else "left"
            if "corner" in have and have & {"hitch", "flat"}:
                concept = f"Smash {word}"
            elif have & {"go", "seam"} and have & {"deep out", "corner", "out"} and "flat" in have:
                concept = f"Flood {word}"
            elif "slant" in have and "flat" in have:
                concept = f"Slant-Flat {word}"
            elif "curl" in have and "flat" in have:
                concept = f"Curl-Flat {word}"
            elif have & {"post", "seam"} and "dig" in have:
                concept = f"Dagger {word}"
            elif have & {"dig", "in"} and "drag" in have:
                concept = f"Drive {word}"
            elif rs.count("slant") >= 2:
                concept = f"Double Slants {word}"
            elif len(have & {"dig", "in"}) and rs.count("in") + rs.count("dig") >= 2:
                concept = f"Levels {word}"
            if concept:
                break
    if concept is None and names:
        order = sorted(routes, key=lambda r: r["w"])
        concept = " / ".join(r["route"] for r in order)
    out = {"routes": routes, "concept": concept}
    analysis["pass"] = out
    return out


def describe(analysis: dict) -> dict:
    """Run every naming step and return a compact summary."""
    # Two dots on the same spot on the same side are one player seen twice. Keep the longer track.
    keep = []
    for p in sorted(analysis["players"], key=lambda p: -len(p["path"])):
        if not any(q["offense"] == p["offense"] and np.linalg.norm(q["start"] - p["start"]) < 0.6 for q in keep):
            keep.append(p)
    analysis["players"][:] = keep
    assign_roles(analysis)
    f = name_formation(analysis)
    dfn = name_defense(analysis)
    pt = classify_play_type(analysis)
    rc = name_routes_and_concept(analysis)
    title = f["formation"] or "Formation unclear"
    if f["backfield"]:
        title += f", {f['backfield']}"
    if not analysis["scrimmage"]:
        title = UNREADABLE
    summary = {"scrimmage": analysis["scrimmage"], "title": title, "personnel": f["personnel"], "play_type": pt["type"], "play_type_confidence": pt["confidence"], "play_type_evidence": pt["evidence"],
               "concept": rc["concept"] if pt["type"] != "run" else None, "routes": rc["routes"],
               "defense_front": dfn["front"], "defense_shell": dfn["shell"],
               "offense_seen": f["offense_seen"], "defense_seen": dfn["defense_seen"],
               "linemen_seen": analysis["linemen_seen"]}
    analysis["summary"] = summary
    return summary
