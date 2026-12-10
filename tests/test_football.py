"""Known-answer checks for the naming layer: build a play by hand, check it is named correctly."""
import numpy as np
import pytest
from playbook_cv import football as fb

FPS, BALL_Y = 15, 26.67
OL_W = [-3.0, -1.5, 0.0, 1.5, 3.0]


def player(u, w, offense, moves=None, direction=1.0, seconds=4.0):
    """Start at (u, w) in the offense's frame, then follow straight legs [(du, dw, seconds), ...]."""
    n = int(seconds * FPS)
    pts = [np.array([u, w], float)]
    for du, dw, secs in (moves or []):
        k = int(secs * FPS)
        a = pts[-1]
        pts += [a + np.array([du, dw]) * (i + 1) / k for i in range(k)]
    while len(pts) < n:
        pts.append(pts[-1])
    uw = np.array(pts[:n])
    xy = np.stack([direction * uw[:, 0], BALL_Y + direction * uw[:, 1]], 1)
    route = np.array([xy[0]] + [xy[min(len(xy) - 1, int(sum(m[2] for m in moves[:i + 1]) * FPS))] for i in range(len(moves))]) \
        if moves else None
    return {"start": xy[0], "path": xy, "offense": offense, "route": route}


def defense(direction=1.0):
    spots = [(0.8, -3), (0.8, -1), (0.8, 1), (0.8, 3), (4.5, -4), (4.5, 0), (4.5, 4), (6, -18), (6, 18), (12, -7), (12, 7)]
    return [player(u, w, False, direction=direction) for u, w in spots]


def play(offense, direction=1.0, line_moves=None):
    line = [player(-0.5, w, True, line_moves, direction) for w in OL_W]
    return {"fps": FPS, "los": 0.0, "players": line + offense + defense(direction)}


def test_gun_trips_right_back_left():
    a = play([player(-5, 0, True), player(-5, -2, True), player(-1, 10, True), player(-1, 14, True),
              player(-0.5, 18, True), player(-0.5, -18, True)])
    s = fb.describe(a)
    assert s["title"] == "Gun Trips Right, back left"
    assert s["personnel"] == "10"
    assert s["scrimmage"]


def test_same_formation_attacking_the_other_way():
    d = -1.0
    a = play([player(-5, 0, True, direction=d), player(-5, -2, True, direction=d), player(-1, 10, True, direction=d),
              player(-1, 14, True, direction=d), player(-0.5, 18, True, direction=d), player(-0.5, -18, True, direction=d)], d)
    assert fb.describe(a)["title"] == "Gun Trips Right, back left"


def test_under_center_i_formation_tight_end_right():
    a = play([player(-1.3, 0, True), player(-4, 0, True), player(-7, 0, True), player(-0.5, 4.6, True),
              player(-0.5, 17, True), player(-0.5, -17, True)])
    s = fb.describe(a)
    assert s["title"].startswith("Under Center")
    assert s["personnel"] == "21"
    roles = sorted(p["role"] for p in a["players"] if p["offense"])
    assert roles.count("OL") == 5 and roles.count("TE") == 1 and roles.count("RB") == 2
    te = next(p for p in a["players"] if p.get("role") == "TE")
    assert te["uw"][1] > 3.5, "the tight end is the man outside the right tackle"


def test_gun_doubles_and_empty():
    a = play([player(-5, 0, True), player(-5, 2, True), player(-1, 9, True), player(-0.5, 18, True),
              player(-1, -9, True), player(-0.5, -18, True)])
    assert fb.describe(a)["title"] == "Gun Doubles, back right"
    b = play([player(-5, 0, True), player(-1, 8, True), player(-1, 13, True), player(-0.5, 18, True),
              player(-1, -9, True), player(-0.5, -18, True)])
    assert fb.describe(b)["title"] == "Gun Empty Trips Right"


def test_run_is_called_run():
    a = play([player(-5, 0, True), player(-5, -2, True, [(8, 3, 2.0)]), player(-1, 10, True), player(-1, 14, True),
              player(-0.5, 18, True), player(-0.5, -18, True)], line_moves=[(3, 0, 1.5)])
    s = fb.describe(a)
    assert s["play_type"] == "run" and s["play_type_confidence"] == "clear"


def test_pass_is_called_pass():
    a = play([player(-5, 0, True, [(-3, 0, 1.2)]), player(-5, -2, True), player(-1, 10, True, [(12, 0, 2.5)]),
              player(-1, 14, True, [(12, 0, 2.5)]), player(-0.5, 18, True, [(14, 0, 2.5)]), player(-0.5, -18, True)],
             line_moves=[(-1.5, 0, 1.2)])
    s = fb.describe(a)
    assert s["play_type"] == "pass" and s["play_type_confidence"] == "clear"


# (start_w, legs in (downfield, toward-offense's-right)) -> name. Receiver split right, so inward is negative w.
ROUTES = [
    ("go",      15, [(18, 0)]),
    ("seam",     6, [(18, 0)]),
    ("slant",   15, [(2, 0), (5, -5)]),
    ("hitch",   15, [(6, 0), (-2, -1)]),
    ("curl",    15, [(12, 0), (-3, -2)]),
    ("comeback", 15, [(14, 0), (-3, 3)]),
    ("out",     12, [(6, 0), (0, 6)]),
    ("deep out", 12, [(12, 0), (0, 6)]),
    ("in",      15, [(6, 0), (0, -8)]),
    ("dig",     15, [(12, 0), (0, -8)]),
    ("post",    15, [(10, 0), (8, -6)]),
    ("corner",  10, [(10, 0), (8, 6)]),
    ("drag",    10, [(2, 0), (0, -12)]),
    ("flat",    8,  [(1, 0), (0.5, 7)]),
]


@pytest.mark.parametrize("name,w,legs", ROUTES, ids=[r[0] for r in ROUTES])
@pytest.mark.parametrize("mirror", [1, -1], ids=["right", "left"])
def test_route_names(name, w, legs, mirror):
    pts = [np.array([0.0, w * mirror])]
    for du, dw in legs:
        pts.append(pts[-1] + np.array([du, dw * mirror]))
    assert fb.name_route(np.array(pts), w * mirror, "WR") == name


def test_four_verticals_and_smash():
    go = [(14, 0, 2.5)]
    a = play([player(-5, 0, True, [(-3, 0, 1.2)]), player(-1, 8, True, go), player(-0.5, 18, True, go),
              player(-1, -8, True, go), player(-0.5, -18, True, go), player(-5, 2, True)], line_moves=[(-1.5, 0, 1.2)])
    assert fb.describe(a)["concept"] == "Four Verticals"
    b = play([player(-5, 0, True, [(-3, 0, 1.2)]), player(-1, 9, True, [(10, 0, 1.5), (7, 6, 1.2)]),
              player(-0.5, 17, True, [(6, 0, 1.2), (-2, -1, 0.6)]), player(-0.5, -18, True), player(-1, -9, True),
              player(-5, 2, True)], line_moves=[(-1.5, 0, 1.2)])
    assert fb.describe(b)["concept"] == "Smash right"


def test_snap_is_where_movement_starts_after_the_set():
    from playbook_cv.simplify import _find_snap
    rng = np.random.default_rng(1)
    n, snap = 150, 70
    tracks = []
    for i in range(18):
        start = rng.uniform(0, 40, 2)
        xy = np.repeat(start[None], n, 0) + rng.normal(0, 0.05, (n, 2))
        if i < 6:  # some players jog to the line early, then get set
            xy[:25] += np.linspace(6, 0, 25)[:, None]
        v = rng.uniform(3, 7) / FPS
        xy[snap:] += (np.arange(n - snap)[:, None] + 1) * v * np.array([1.0, 0.2])
        tracks.append({"f": np.arange(n), "xy": xy})
    assert abs(_find_snap(tracks, n, FPS) - snap) <= 4


def test_hidden_lineman_does_not_lose_the_quarterback():
    a = play([player(-5, 0.5, True), player(-5, -2.5, True), player(-1, 10, True), player(-1, 14, True),
              player(-0.5, 18, True), player(-0.5, -18, True)])
    a["players"] = [p for i, p in enumerate(a["players"]) if i != 0]  # left tackle lost in the pile
    s = fb.describe(a)
    assert s["title"].startswith("Gun Trips Right")
    assert s["linemen_seen"] == 4
    assert sum(p["role"] == "QB" for p in a["players"] if p["offense"]) == 1


def test_referee_behind_the_offense_is_not_a_back():
    a = play([player(-5, 0, True), player(-5, -2, True), player(-1, 10, True), player(-1, 14, True),
              player(-0.5, 18, True), player(-0.5, -18, True), player(-13, 4, True)])
    s = fb.describe(a)
    assert s["title"] == "Gun Trips Right, back left" and s["offense_seen"] == 11


def test_lineman_knocked_off_the_line_is_not_a_receiver():
    a = play([player(-5, 0, True), player(-5.5, 1.6, True), player(-1, 9, True), player(-0.5, 18, True),
              player(-1, -9, True), player(-0.5, -18, True)])
    a["players"][4]["start"] = a["players"][4]["start"] + np.array([-3.2, 1.0])   # right tackle misplaced
    a["players"][4]["path"] = a["players"][4]["path"] + np.array([-3.2, 1.0])
    a["players"] = [p for i, p in enumerate(a["players"]) if i != 0]              # left tackle hidden
    assert fb.describe(a)["title"].startswith("Gun Doubles")


def test_unreadable_play_does_not_claim_a_kick():
    # six scattered players and no line: the label must say it could not be read, not guess "kick"
    a = {"fps": FPS, "los": 0.0, "players": [player(-10 * i, 20 - 8 * i, True) for i in range(3)]
         + [player(15 + 5 * i, -20 + 9 * i, False) for i in range(3)]}
    s = fb.describe(a)
    assert s["scrimmage"] is False
    assert s["title"] == "Could not read this play"
    assert "kick" not in s["title"].lower()


def test_shot_that_starts_after_the_snap_is_not_charted():
    from playbook_cv.playbook import chartable
    ok, why = chartable({"no_set": True, "scrimmage": True, "offense_seen": 11, "defense_seen": 11, "play_type": "run"})
    assert not ok and "could not read this play" in why
