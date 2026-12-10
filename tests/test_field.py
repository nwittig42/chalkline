"""Known-answer checks for the field map: when to trust it, and when to throw it out."""
import numpy as np
from playbook_cv import field as F

W = F.FIELD_WIDTH


def formation():
    """Twenty-two players set for a snap near midfield, well inside both sidelines."""
    rng = np.random.default_rng(1)
    return np.stack([50 + rng.uniform(-8, 12, 22), rng.uniform(8, W - 8, 22)], 1)


def bench(y):
    """Fifteen people strung out along a sideline at lateral position y."""
    rng = np.random.default_rng(2)
    return np.stack([np.linspace(30, 70, 15), y + rng.uniform(-0.6, 0.6, 15)], 1)


def test_bench_outside_the_sideline_is_fine():
    assert not F.bench_inside(np.vstack([formation(), bench(-3.0)]))
    assert not F.bench_inside(np.vstack([formation(), bench(W + 3.0)]))


def test_bench_crowding_the_line_is_fine():
    # a real bench stands on the paint; within a yard and a half proves nothing
    assert not F.bench_inside(np.vstack([formation(), bench(0.6)]))


def test_bench_mapped_onto_the_field_rejects_the_map():
    # the far bench landing four yards inside means a hash row or sideline was named wrong
    assert F.bench_inside(np.vstack([formation(), bench(4.0)]))
    assert F.bench_inside(np.vstack([formation(), bench(W - 4.0)]))


def test_a_few_players_near_the_sideline_are_not_a_bench():
    wide = np.array([[48.0, 3.0], [52.0, 3.5], [60.0, 2.5]])  # receivers and a corner split out wide
    assert not F.bench_inside(np.vstack([formation(), wide]))


def test_kickoff_line_across_the_field_is_not_a_bench():
    line = np.stack([np.full(11, 40.0), np.linspace(3, W - 3, 11)], 1)  # same yard line, spread sideline to sideline
    assert not F.bench_inside(line)


def test_cut_off_boxes_have_no_feet():
    boxes = np.array([[10, 100, 40, 300], [10, 900, 40, 1079], [10, 900, 40, 1080]], float)
    assert F.feet_in_view(boxes, 1080).tolist() == [True, False, False]


def test_people_mask_follows_the_slant_of_a_straightened_view():
    shear = np.array([[1.0, 0.8, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    m = F.people_mask(np.array([[100, 100, 140, 300]]), shear, (600, 400), pad=0)
    upright_area = (140 * 1 + 300 * 0.8 - (100 + 100 * 0.8)) * 200  # the rectangle around the slanted shape
    assert 0.9 * 40 * 200 < (m > 0).sum() < 1.15 * 40 * 200 < upright_area


def test_bench_crowd_is_dropped_but_a_wide_receiver_is_kept():
    from playbook_cv.pipeline import bench_tracks
    still = lambda x, y: np.tile([x, y], (60, 1)) + np.random.default_rng(int(x)).normal(0, 0.15, (60, 2))
    paths = {i: still(30 + 3 * i, W - 2.0) for i in range(6)}                 # six men standing on the near sideline
    paths[10] = still(45, 3.0)                                                # a lone corner out wide, set and still
    paths[11] = np.stack([np.linspace(50, 70, 60), np.full(60, W - 3.0)], 1)  # a receiver who runs down the sideline
    paths[12] = still(50, 26.0)                                               # the quarterback
    assert sorted(bench_tracks(paths)) == [0, 1, 2, 3, 4, 5]


def test_two_different_numbers_pin_the_field_position():
    from playbook_cv.fieldpos import solve_offset, spot_name
    # map x=5 is a 40, x=15 a 30, x=25 a 20: numbers falling to the right, so we are right of midfield
    c, n, sure = solve_offset([(5.0, 40), (15.0, 30), (25.0, 20), (5.0, 40)])
    assert (c, n, sure) == (55.0, 4, True)
    assert spot_name(12.0 + c, -1.0) == "own 33"       # offense heading left: its own goal is on the right
    assert spot_name(12.0 + c, 1.0) == "opponent 33"


def test_one_number_alone_cannot_say_which_side_of_midfield():
    from playbook_cv.fieldpos import solve_offset
    c, n, sure = solve_offset([(10.0, 30), (10.0, 30)])
    assert n == 2 and sure is False


def test_no_numbers_no_position():
    from playbook_cv.fieldpos import solve_offset
    assert solve_offset([]) == (None, 0, False)
