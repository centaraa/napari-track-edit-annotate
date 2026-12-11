"""Tests for napari_track_edit.proofreading.scores: one value per link and feature."""

from __future__ import annotations

import math

import numpy as np
import pytest

from napari_track_edit.proofreading import (
    FEATURES,
    LinkScores,
    ScoreSettings,
    ScoringStopped,
    TracksSnapshot,
    compute_link_scores,
)
from napari_track_edit.proofreading.divisions import (
    DIVISION_FEATURES,
    SKIP,
    division_link_values,
)
from napari_track_edit.proofreading.lifecycle import segment_sizes
from napari_track_edit.proofreading.scores import (
    AMBIGUITY,
    COMBINABLE,
    MAD_TO_SD,
    REL_STEP,
    REL_STEP_Z,
    SCORE,
    SIZE_RATIO,
    SIZE_VS_SEGMENT,
    SIZE_Z,
    STEP,
    STEP_Z,
    SWAP,
    TRACK_SIZE,
    _nanmedian_rows,
    ambiguity_scores,
    linear_links,
    local_drift,
    rel_step_scores,
    robust_z,
    size_scores,
    step_scores,
    swap_scores,
    swap_scores_and_pairs,
)
from napari_track_edit.proofreading.snapshot import CONTINUATION

# ------------------------------------------------------------------ helpers


def _z(x: float, median: float, mad: float, floor: float = 0.0) -> float:
    """The robust z of the module docstring, computed by hand."""
    return (x - median) / (MAD_TO_SD * max(mad, floor))


def _robust_z_reference(values, groups, order_key, floor, window, min_reference, valid):
    """Slow, obvious version of robust_z: one link at a time.

    The neighbours are the 2 * window links of the same group nearest in order,
    the earlier one first at equal distance.
    """
    n = len(values)
    floor = np.broadcast_to(np.asarray(floor, dtype=float), (n,))
    valid = valid & np.isfinite(values)
    z = np.full(n, np.nan)
    for i in np.flatnonzero(valid):
        same = [j for j in np.flatnonzero(valid) if groups[j] == groups[i]]
        same.sort(key=lambda j: (order_key[j], j))
        p = same.index(i)
        nearest = sorted(
            (q for q in range(len(same)) if q != p), key=lambda q: (abs(q - p), q > p)
        )
        neighbours = [values[same[q]] for q in nearest[: 2 * window]]
        if len(neighbours) < min_reference:
            continue
        median = np.median(neighbours)
        mad = np.median(np.abs(np.asarray(neighbours) - median))
        z[i] = _z(values[i], median, mad, floor[i])
    return z


def _track(xs, node_start=1, track_id=1, y=0.0, t_start=0):
    """Nodes, times, positions, track ids and edges of one straight track along x."""
    n = len(xs)
    ids = list(range(node_start, node_start + n))
    times = list(range(t_start, t_start + n))
    positions = [[y, float(x)] for x in xs]
    edges = list(zip(ids[:-1], ids[1:], strict=True))
    return ids, times, positions, [track_id] * n, edges


def _snapshot(*tracks, **kwargs) -> TracksSnapshot:
    ids, times, positions, track_ids, edges = [], [], [], [], []
    for t in tracks:
        ids += t[0]
        times += t[1]
        positions += t[2]
        track_ids += t[3]
        edges += t[4]
    return TracksSnapshot.from_arrays(ids, times, positions, track_ids, edges, **kwargs)


def _value(snapshot: TracksSnapshot, values: np.ndarray, edge) -> float:
    """The value of one link, by its (source, target) node ids."""
    (row,) = np.flatnonzero(
        (snapshot.edges[:, 0] == edge[0]) & (snapshot.edges[:, 1] == edge[1])
    )
    return float(values[row])


# x positions per frame: 1 per frame, out 20 at frame 5 and back at frame 6
JUMP_BACK_XS = [0, 1, 2, 3, 4, 25, 6, 7, 8, 9, 10]


# ------------------------------------------------------------------ robust_z


def test_robust_z_hand_computed_leave_one_out():
    values = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
    groups = np.zeros(5, dtype=int)
    order = np.arange(5)

    z = robust_z(values, groups, order, floor=0.0, window=2, min_reference=2)

    # window 2: each link is compared with the 4 others, itself left out
    # link 4 (100) with 1, 2, 3, 4: median 2.5, MAD median(1.5, .5, .5, 1.5) = 1
    assert z[4] == pytest.approx(_z(100.0, 2.5, 1.0))
    # link 0 with 2, 3, 4, 100: median 3.5, MAD 1
    assert z[0] == pytest.approx(_z(1.0, 3.5, 1.0))
    # link 2 with 1, 2, 4, 100: median 3, MAD median(2, 1, 1, 97) = 1.5
    assert z[2] == pytest.approx(0.0)
    # link 3 with 1, 2, 3, 100: the outlier barely changes the spread
    assert z[3] == pytest.approx(_z(4.0, 2.5, 1.0))


def test_robust_z_window_limits_neighbours():
    values = np.array([0.0, 0.0, 0.0, 10.0, 1.0, 1.0, 1.0])
    groups = np.zeros(7, dtype=int)
    order = np.arange(7)
    # window 1: link 4 sees 10 and 1 only
    z = robust_z(values, groups, order, floor=0.0, window=1, min_reference=2)
    assert z[4] == pytest.approx(_z(1.0, 5.5, 4.5))
    # window 3: link 4 sees the 6 others: 0, 0, 0, 10, 1, 1
    z = robust_z(values, groups, order, floor=0.0, window=3, min_reference=2)
    assert z[4] == pytest.approx(_z(1.0, 0.5, 0.5))


def test_robust_z_more_neighbours_on_one_side_at_track_ends():
    values = np.array([5.0, 1.0, 2.0, 3.0, 4.0, 10.0, 20.0])
    groups = np.zeros(7, dtype=int)
    z = robust_z(values, groups, np.arange(7), floor=0.0, window=1, min_reference=2)
    # the first link is compared with the next two, the last with the two before
    assert z[0] == pytest.approx(_z(5.0, 1.5, 0.5))
    assert z[6] == pytest.approx(_z(20.0, 7.0, 3.0))
    # the second: one before and one after
    assert z[1] == pytest.approx(_z(1.0, 3.5, 1.5))


def test_robust_z_groups_do_not_mix_and_order_key_sorts():
    # two groups, interleaved and in shuffled order
    values = np.array([30.0, 3.0, 10.0, 1.0, 20.0, 2.0])
    groups = np.array([2, 1, 2, 1, 2, 1])
    order = np.array([2, 2, 0, 0, 1, 1])

    z = robust_z(values, groups, order, floor=0.0, window=3, min_reference=2)

    # group 1 in order: 1, 2, 3; group 2: 10, 20, 30
    assert z[1] == pytest.approx(_z(3.0, 1.5, 0.5))
    assert z[3] == pytest.approx(_z(1.0, 2.5, 0.5))
    assert z[5] == pytest.approx(_z(2.0, 2.0, 1.0))
    assert z[0] == pytest.approx(_z(30.0, 15.0, 5.0))
    assert z[2] == pytest.approx(_z(10.0, 25.0, 5.0))
    assert z[4] == pytest.approx(0.0)


def test_robust_z_window_does_not_reach_into_next_group():
    # group 1 has two links: with min_reference 2 neither has enough neighbours,
    # even though group 2's links are next to them in the sorted order
    values = np.array([1.0, 2.0, 5.0, 5.0, 5.0])
    groups = np.array([1, 1, 2, 2, 2])
    z = robust_z(values, groups, np.arange(5), floor=0.1, window=3, min_reference=2)
    assert np.isnan(z[:2]).all()
    assert z[2:] == pytest.approx([0.0, 0.0, 0.0])


def test_robust_z_min_reference_gives_nan():
    values = np.array([1.0, 5.0])
    groups = np.zeros(2, dtype=int)
    order = np.arange(2)

    z = robust_z(values, groups, order, floor=1.0, window=3, min_reference=2)
    assert np.isnan(z).all()

    # one neighbour is enough with min_reference 1: its MAD is 0, so the floor is used
    z = robust_z(values, groups, order, floor=1.0, window=3, min_reference=1)
    assert z == pytest.approx([_z(1.0, 5.0, 0.0, 1.0), _z(5.0, 1.0, 0.0, 1.0)])


def test_robust_z_floor():
    values = np.array([2.0, 2.0, 2.0, 3.0, 2.0, 2.0, 2.0])
    groups = np.zeros(7, dtype=int)
    order = np.arange(7)

    z = robust_z(values, groups, order, floor=0.5, window=3, min_reference=2)
    # the neighbours are all 2: MAD 0, so the spread is 1.4826 * floor
    assert z[3] == pytest.approx(1.0 / (MAD_TO_SD * 0.5))
    assert z[0] == pytest.approx(0.0)

    # per-link floor: only the floor of the link itself counts
    floors = np.full(7, 100.0)
    floors[3] = 0.25
    z = robust_z(values, groups, order, floor=floors, window=3, min_reference=2)
    assert z[3] == pytest.approx(1.0 / (MAD_TO_SD * 0.25))

    # the floor is a lower limit only: a larger MAD wins
    values = np.array([0.0, 4.0, 0.0, 9.0, 4.0, 0.0, 4.0])
    z = robust_z(values, groups, order, floor=0.5, window=3, min_reference=2)
    # neighbours 0, 4, 0, 4, 0, 4: median 2, MAD 2
    assert z[3] == pytest.approx(_z(9.0, 2.0, 2.0))


def test_robust_z_nan_values_and_invalid_links():
    values = np.array([1.0, 2.0, np.nan, 3.0, 4.0, 100.0, 5.0])
    groups = np.zeros(7, dtype=int)
    order = np.arange(7)
    valid = np.ones(7, dtype=bool)
    valid[5] = False  # e.g. a division

    z = robust_z(
        values, groups, order, floor=0.0, window=1, min_reference=2, valid=valid
    )

    # NaN and invalid links get NaN ...
    assert np.isnan(z[2])
    assert np.isnan(z[5])
    # ... and are not neighbours: link 1 is compared with 1 and 3, link 4 with 3 and 5
    assert z[1] == pytest.approx(_z(2.0, 2.0, 1.0))
    assert z[4] == pytest.approx(_z(4.0, 4.0, 1.0))
    # the first and last valid links with the two next to them
    assert z[0] == pytest.approx(_z(1.0, 2.5, 0.5))
    assert z[6] == pytest.approx(_z(5.0, 3.5, 0.5))


def test_robust_z_nan_values_never_take_part():
    # also without valid
    values = np.array([1.0, np.nan, 2.0, 3.0])
    z = robust_z(values, np.zeros(4), np.arange(4), floor=0.0, window=1)
    assert np.isnan(z[1])
    # link 0 is compared with 2 and 3, not with the NaN
    assert z[0] == pytest.approx(_z(1.0, 2.5, 0.5))


def test_robust_z_empty_and_all_invalid():
    empty = np.zeros(0)
    assert robust_z(empty, empty, empty, floor=1.0).shape == (0,)
    values = np.array([1.0, 2.0, 3.0])
    z = robust_z(
        values,
        np.zeros(3),
        np.arange(3),
        floor=1.0,
        valid=np.zeros(3, dtype=bool),
    )
    assert np.isnan(z).all()


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize(("window", "min_reference"), [(1, 1), (2, 2), (3, 4)])
def test_robust_z_matches_reference(seed, window, min_reference):
    rng = np.random.default_rng(seed)
    n = 60
    values = rng.normal(size=n) * rng.choice([0.1, 1.0, 10.0], size=n)
    values[rng.random(n) < 0.1] = np.nan
    groups = rng.integers(0, 5, size=n)
    order = rng.permutation(n)  # unique keys: no ties
    floor = rng.random(n) * 0.5
    valid = rng.random(n) > 0.1

    z = robust_z(values, groups, order, floor, window, min_reference, valid)

    expected = _robust_z_reference(
        values, groups, order, floor, window, min_reference, valid
    )
    np.testing.assert_allclose(z, expected, equal_nan=True)


# ------------------------------------------------------------------ links


def test_linear_links_rows_and_divisions():
    # node 1 divides into 2 and 3; 3 -> 4
    snapshot = TracksSnapshot.from_arrays(
        node_ids=[4, 3, 2, 1],
        times=[2, 1, 1, 0],
        positions=np.zeros((4, 2)),
        track_ids=[3, 3, 2, 1],
        edges=[(1, 2), (1, 3), (3, 4)],
    )
    src, tgt, linear = linear_links(snapshot)
    assert snapshot.node_ids[src].tolist() == [1, 1, 3]
    assert snapshot.node_ids[tgt].tolist() == [2, 3, 4]
    assert linear.tolist() == [False, False, True]


# ------------------------------------------------------------------ steps


def test_step_z_flags_both_links_of_a_jump_out_and_back():
    snapshot = _snapshot(_track(JUMP_BACK_XS), default_diameter=10.0)

    values = step_scores(snapshot, ScoreSettings())

    step = values[STEP]
    z = values[STEP_Z]
    assert step.tolist() == pytest.approx([1, 1, 1, 1, 21, 19, 1, 1, 1, 1])
    floor = 0.05 * 10.0
    # the neighbours of both jump links are steps of 1 but for the other jump link:
    # median 1, MAD 0, so the floor is the spread
    assert _value(snapshot, z, (5, 6)) == pytest.approx(_z(21.0, 1.0, 0.0, floor))
    assert _value(snapshot, z, (6, 7)) == pytest.approx(_z(19.0, 1.0, 0.0, floor))
    others = [i for i, (s, _) in enumerate(snapshot.edges) if s not in (5, 6)]
    assert np.all(np.abs(z[others]) < 1e-9)


def test_step_is_per_frame_over_gaps():
    # a link over two frames moves 2: one per frame, like its neighbours
    ids, times, positions, track_ids, edges = _track([0, 1, 2, 3, 5, 6, 7, 8])
    times = [0, 1, 2, 3, 5, 6, 7, 8]
    snapshot = TracksSnapshot.from_arrays(ids, times, positions, track_ids, edges)
    values = step_scores(snapshot, ScoreSettings())
    assert values[STEP] == pytest.approx([1.0] * 7)
    assert np.all(np.abs(values[STEP_Z]) < 1e-9)


def test_step_z_nan_at_divisions():
    # mother 1-4 along x; 4 divides into 5 (track 2) and 9 (track 3)
    mother = _track([0, 1, 2, 3], node_start=1, track_id=1)
    daughter_a = _track([4, 5, 6, 7], node_start=5, track_id=2, t_start=4, y=1.0)
    daughter_b = _track([4, 5, 6, 7], node_start=9, track_id=3, t_start=4, y=-1.0)
    snapshot = _snapshot(mother, daughter_a, daughter_b)
    snapshot = TracksSnapshot.from_arrays(
        snapshot.node_ids,
        snapshot.times,
        snapshot.positions,
        snapshot.track_ids,
        [*snapshot.edges.tolist(), (4, 5), (4, 9)],
    )

    values = step_scores(snapshot, ScoreSettings(min_reference=1))

    for edge in ((4, 5), (4, 9)):
        # the step is known, but not compared
        assert _value(snapshot, values[STEP], edge) == pytest.approx(math.sqrt(2))
        assert math.isnan(_value(snapshot, values[STEP_Z], edge))
    assert _value(snapshot, values[STEP_Z], (5, 6)) == pytest.approx(0.0)
    assert _value(snapshot, values[STEP_Z], (1, 2)) == pytest.approx(0.0)


def test_step_floor_scales_with_diameter_of_the_frame():
    # steps of 1, but 3 on the link from frame 5
    xs = [0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12]
    floor = ScoreSettings().step_floor

    uniform = _snapshot(_track(xs), diameters=[10.0] * 11, diameter_window=0)
    z = _value(uniform, step_scores(uniform, ScoreSettings())[STEP_Z], (6, 7))
    assert z == pytest.approx(_z(3.0, 1.0, 0.0, floor * 10.0))

    # large nuclei in frame 5 only: the floor of the link from frame 5 is 4 times
    # larger, so its z is 4 times smaller
    diameters = [10.0] * 11
    diameters[5] = 40.0
    per_frame = _snapshot(_track(xs), diameters=diameters, diameter_window=0)
    assert per_frame.diameter_at(5) == pytest.approx(40.0)
    z_large = _value(per_frame, step_scores(per_frame, ScoreSettings())[STEP_Z], (6, 7))
    assert z_large == pytest.approx(_z(3.0, 1.0, 0.0, floor * 40.0))
    assert z_large == pytest.approx(z / 4)

    # the default diameter is used without diameters
    plain = _snapshot(_track(xs), default_diameter=20.0)
    z_plain = _value(plain, step_scores(plain, ScoreSettings())[STEP_Z], (6, 7))
    assert z_plain == pytest.approx(z / 2)


def test_step_floor_setting():
    snapshot = _snapshot(_track(JUMP_BACK_XS))
    z1 = _value(
        snapshot, step_scores(snapshot, ScoreSettings(step_floor=0.1))[STEP_Z], (5, 6)
    )
    z2 = _value(
        snapshot, step_scores(snapshot, ScoreSettings(step_floor=0.2))[STEP_Z], (5, 6)
    )
    assert z1 == pytest.approx(2 * z2)


# ------------------------------------------------------------------ sizes


def test_size_z_for_a_one_frame_size_jump():
    sizes = [100.0] * 11
    sizes[5] = 200.0  # e.g. two nuclei merged in one frame
    snapshot = _snapshot(_track(range(11)), sizes=sizes)

    values = size_scores(snapshot, ScoreSettings())

    ratio = values[SIZE_RATIO]
    z = values[SIZE_Z]
    assert _value(snapshot, ratio, (5, 6)) == pytest.approx(1.0)
    assert _value(snapshot, ratio, (6, 7)) == pytest.approx(-1.0)
    # |ratio| of the neighbours is 0 but for the other jump link: median 0, MAD 0
    expected = _z(1.0, 0.0, 0.0, ScoreSettings().size_floor)
    assert _value(snapshot, z, (5, 6)) == pytest.approx(expected)
    assert _value(snapshot, z, (6, 7)) == pytest.approx(expected)
    others = [i for i, (s, _) in enumerate(snapshot.edges) if s not in (5, 6)]
    assert np.all(np.abs(z[others]) < 1e-9)


def test_size_scores_without_sizes_and_with_unknown_sizes():
    snapshot = _snapshot(_track(range(6)))
    values = size_scores(snapshot, ScoreSettings())
    assert np.isnan(values[SIZE_RATIO]).all()
    assert np.isnan(values[SIZE_Z]).all()

    sizes = [100.0, 100.0, np.nan, 100.0, 100.0, 100.0]
    snapshot = _snapshot(_track(range(6)), sizes=sizes)
    values = size_scores(snapshot, ScoreSettings(min_reference=1))
    for edge in ((2, 3), (3, 4)):
        assert math.isnan(_value(snapshot, values[SIZE_RATIO], edge))
        assert math.isnan(_value(snapshot, values[SIZE_Z], edge))
    assert _value(snapshot, values[SIZE_Z], (1, 2)) == pytest.approx(0.0)


# ------------------------------------------------------------------ swaps

CROSSING_FRAMES = 11
#: Close frames of the crossing: the centres are less than 1 apart (and closest at 5).
CLOSE = (4, 5, 6)


def _crossing(swapped: bool, gap: bool = False) -> TracksSnapshot:
    """Two cells passing each other along x, 0.5 apart in y.

    P moves right and Q moves left, 0.3 per frame each, so their centres are
    sqrt((0.6 (t - 5))² + 0.25) apart: less than 1 in frames 4-6 and more than 1.5 in
    frames 0-2 and 8-10. Track 1 (nodes 1-11) follows P, track 2 (nodes 21-31)
    follows Q; with ``swapped`` the tracks change cells after frame 6.
    With ``gap``, track 2 has no node in frame 5.
    """

    def p(t):
        return [0.0, 0.3 * (t - 5)]

    def q(t):
        return [0.5, -0.3 * (t - 5)]

    ids, times, positions, track_ids, edges = [], [], [], [], []
    for track, (first, second), start in ((1, (p, q), 1), (2, (q, p), 21)):
        previous = None
        for t in range(CROSSING_FRAMES):
            if gap and track == 2 and t == 5:
                continue
            cell = second if swapped and t > CLOSE[-1] else first
            node = start + t
            ids.append(node)
            times.append(t)
            positions.append(cell(t))
            track_ids.append(track)
            if previous is not None:
                edges.append((previous, node))
            previous = node
    return TracksSnapshot.from_arrays(ids, times, positions, track_ids, edges)


# Two cells passing each other (see _crossing): with the default diameter of 1 they
# are neighbours (centres < 1.5 apart) in frames 3-7. Every track moves in a straight
# line, so predicting a position from the link before is exact, except where the
# tracks swap cells after frame 6: the links leaving frame 6, (7, 8) and (27, 28),
# are then off by the distance of the two cells in frame 7, sqrt(0.5² + 1.2²) = 1.3,
# each, and the swapped links not at all.
SWAP_VALUE = (2 * 1.3) / (0.0 + 0.1 * 1.0)  # floor 0.1 diameter


def test_swap_scores_id_swap():
    snapshot = _crossing(swapped=True)

    swap = swap_scores(snapshot, ScoreSettings())

    assert _value(snapshot, swap, (7, 8)) == pytest.approx(SWAP_VALUE)
    assert _value(snapshot, swap, (27, 28)) == pytest.approx(SWAP_VALUE)
    # all other links fit their motion better than swapped ones. In frame 7 the motion
    # is predicted from the wrong link itself, so it is off a little there (0.29)
    assert np.count_nonzero(swap > 1) == 2
    assert np.sort(swap)[-3] < 0.5


def test_swap_scores_without_swap():
    swap = swap_scores(_crossing(swapped=False), ScoreSettings())
    assert np.allclose(swap, 0.0)


def test_swap_neighbour_distance():
    snapshot = _crossing(swapped=True)
    # closest distance is 0.5 (frame 5): with a neighbour distance of 0.5 the tracks
    # are never neighbours
    assert np.all(swap_scores(snapshot, ScoreSettings(neighbour=0.5)) == 0)
    # frame 6 (distance 0.78) is in with 0.8, so the swap is found
    swap = swap_scores(snapshot, ScoreSettings(neighbour=0.8))
    assert _value(snapshot, swap, (7, 8)) == pytest.approx(SWAP_VALUE)


def test_swap_floor():
    snapshot = _crossing(swapped=True)
    swap = swap_scores(snapshot, ScoreSettings(swap_floor=0.2))
    assert _value(snapshot, swap, (7, 8)) == pytest.approx(2.6 / 0.2)


def test_swap_uses_diameter_of_the_frame():
    base = _crossing(swapped=True)
    # diameter 2 around frame 6: the floor is 0.2, and neighbours reach 3
    snapshot = TracksSnapshot.from_arrays(
        base.node_ids,
        base.times,
        base.positions,
        base.track_ids,
        base.edges,
        diameters=np.full(len(base.node_ids), 2.0),
        diameter_window=0,
    )
    swap = swap_scores(snapshot, ScoreSettings())
    assert _value(snapshot, swap, (7, 8)) == pytest.approx(2.6 / 0.2)


def test_swap_skips_division_links():
    # a mother (track 1) divides after frame 4 into two daughters moving apart
    mother = _track([0, 0, 0, 0, 0], node_start=1, track_id=1)
    d1 = (
        [10, 11, 12, 13],
        [5, 6, 7, 8],
        [[0.2, 0.0], [0.4, 0.0], [0.6, 0.0], [0.8, 0.0]],
    )
    d2 = (
        [20, 21, 22, 23],
        [5, 6, 7, 8],
        [[-0.2, 0.0], [-0.4, 0.0], [-0.6, 0.0], [-0.8, 0.0]],
    )
    ids = mother[0] + d1[0] + d2[0]
    times = mother[1] + d1[1] + d2[1]
    positions = mother[2] + d1[2] + d2[2]
    track_ids = mother[3] + [2] * 4 + [3] * 4
    edges = (
        mother[4]
        + [(5, 10), (5, 20)]
        + [(10, 11), (11, 12), (12, 13), (20, 21), (21, 22), (22, 23)]
    )
    snapshot = TracksSnapshot.from_arrays(ids, times, positions, track_ids, edges)

    swap = swap_scores(snapshot, ScoreSettings())

    assert _value(snapshot, swap, (5, 10)) == 0
    assert _value(snapshot, swap, (5, 20)) == 0
    # sisters moving apart: their links fit, the swapped ones don't
    assert swap.max() < 1


def test_swap_events_name_both_tracks_and_their_nodes():
    snapshot = _crossing(swapped=True)

    swap, pairs = swap_scores_and_pairs(snapshot, ScoreSettings())
    events = pairs.events(snapshot)

    np.testing.assert_array_equal(swap, swap_scores(snapshot, ScoreSettings()))
    # one event per pair of neighbours with links: frames 3-7
    assert sorted(e.frame for e in events) == list(range(3, 8))
    assert all(e.end_frame == e.frame + 1 for e in events)
    (swap_event,) = [e for e in events if e.value > 1]
    assert swap_event.track_ids == (1, 2)
    assert swap_event.frame == 6
    assert sorted(swap_event.links) == [(7, 8), (27, 28)]
    assert swap_event.value == pytest.approx(SWAP_VALUE)
    # both tracks, 2 frames before to 2 frames after
    assert set(swap_event.nodes) == set(range(5, 10)) | set(range(25, 30))
    # only the events at or above a value are made
    assert [e.frame for e in pairs.events(snapshot, min_value=1.0)] == [6]


def test_compute_link_scores_features_and_score_is_max():
    sizes = [100.0] * 11
    sizes[8] = 200.0  # a size jump at frames 8-9, away from the step jump
    snapshot = _snapshot(_track(JUMP_BACK_XS), sizes=sizes, default_diameter=10.0)

    scores = compute_link_scores(snapshot)

    assert isinstance(scores, LinkScores)
    assert len(scores) == 10
    np.testing.assert_array_equal(scores.edges, snapshot.edges)
    assert set(scores.values) == set(FEATURES)
    assert all(len(v) == 10 for v in scores.values.values())
    np.testing.assert_allclose(
        scores.values[SCORE],
        np.fmax(scores.values[STEP_Z], scores.values[SIZE_Z]),
    )
    # the step jump wins on its links, the size jump on its own
    assert _value(snapshot, scores.values[SCORE], (5, 6)) == pytest.approx(
        _value(snapshot, scores.values[STEP_Z], (5, 6))
    )
    assert _value(snapshot, scores.values[SCORE], (9, 10)) == pytest.approx(
        _value(snapshot, scores.values[SIZE_Z], (9, 10))
    )
    assert np.all(scores.values[SWAP] == 0)
    # the edges are a copy
    scores.edges[0, 0] = -5
    assert snapshot.edges[0, 0] != -5


def test_compute_link_scores_nan_only_if_both_are():
    # a division: both z are NaN on its links; no sizes: size_z NaN everywhere
    mother = _track([0, 1, 2, 3], node_start=1, track_id=1)
    daughter = _track([4, 5, 6, 7], node_start=5, track_id=2, t_start=4)
    other = _track([4, 5, 6, 7], node_start=9, track_id=3, t_start=4, y=3.0)
    base = _snapshot(mother, daughter, other)
    snapshot = TracksSnapshot.from_arrays(
        base.node_ids,
        base.times,
        base.positions,
        base.track_ids,
        [*base.edges.tolist(), (4, 5), (4, 9)],
    )
    scores = compute_link_scores(snapshot, ScoreSettings(min_reference=1))
    score = scores.values[SCORE]
    assert math.isnan(_value(snapshot, score, (4, 5)))
    assert _value(snapshot, score, (1, 2)) == pytest.approx(
        _value(snapshot, scores.values[STEP_Z], (1, 2))
    )
    assert np.isnan(scores.values[SIZE_Z]).all()


def test_compute_link_scores_swap_switch():
    snapshot = _crossing(swapped=True)
    on = compute_link_scores(snapshot, ScoreSettings())
    off = compute_link_scores(snapshot, ScoreSettings(swap=False))
    assert on.values[SWAP].max() == pytest.approx(SWAP_VALUE)
    assert np.all(off.values[SWAP] == 0)
    assert len(on.swap_pairs) == 5
    assert len(off.swap_pairs) == 0
    # qc_score is about steps and sizes only
    np.testing.assert_allclose(on.values[SCORE], off.values[SCORE])


def test_compute_link_scores_progress():
    progress: list[float] = []
    compute_link_scores(_snapshot(_track(range(5))), progress=progress.append)
    assert progress == [0.0, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0]


def test_should_stop_raises_scoring_stopped():
    snapshot = _crossing(swapped=True)
    with pytest.raises(ScoringStopped):
        compute_link_scores(snapshot, should_stop=lambda: True)

    # stopped later in the run
    calls = []

    def stop_on_third_check():
        calls.append(1)
        return len(calls) >= 3

    progress: list[float] = []
    with pytest.raises(ScoringStopped):
        compute_link_scores(
            snapshot, progress=progress.append, should_stop=stop_on_third_check
        )
    assert progress == [0.0, 0.2]

    # swap_scores checks too
    with pytest.raises(ScoringStopped):
        swap_scores(snapshot, ScoreSettings(), should_stop=lambda: True)

    # never asked to stop: runs through
    assert len(compute_link_scores(snapshot, should_stop=lambda: False)) == 20


def test_empty_snapshot():
    snapshot = TracksSnapshot.from_arrays([], [], np.zeros((0, 2)), [])
    scores = compute_link_scores(snapshot)
    assert len(scores) == 0
    assert scores.edges.shape == (0, 2)
    assert set(scores.values) == set(FEATURES)
    assert all(len(v) == 0 for v in scores.values.values())


def test_nodes_without_links():
    snapshot = TracksSnapshot.from_arrays(
        [1, 2], [0, 1], [[0.0, 0.0], [5.0, 5.0]], [1, 2]
    )
    scores = compute_link_scores(snapshot)
    assert len(scores) == 0


# ------------------------------------------------------------------ switches


def _sized_jumps() -> TracksSnapshot:
    """A step jump (out and back at frames 5-6) and a size jump at frames 8-9."""
    sizes = [100.0] * 11
    sizes[8] = 200.0
    return _snapshot(_track(JUMP_BACK_XS), sizes=sizes, default_diameter=10.0)


def test_default_settings_combine_step_size_and_rel_step():
    """Every z-score is combined by default, the relative step's too (user decision,
    2026-12-10)."""
    settings = ScoreSettings()
    assert settings.step is True
    assert settings.size is True
    assert settings.rel_step is True
    assert settings.ambiguity is True
    assert settings.combine == (STEP_Z, SIZE_Z, REL_STEP_Z)
    assert COMBINABLE == (STEP_Z, SIZE_Z, REL_STEP_Z)


def test_step_switch_gives_nan_steps():
    snapshot = _sized_jumps()
    on = compute_link_scores(snapshot)
    off = compute_link_scores(snapshot, ScoreSettings(step=False))

    assert np.isfinite(on.values[STEP]).all()
    assert np.isnan(off.values[STEP]).all()
    assert np.isnan(off.values[STEP_Z]).all()
    # the size scores do not depend on it
    np.testing.assert_array_equal(off.values[SIZE_RATIO], on.values[SIZE_RATIO])
    np.testing.assert_array_equal(off.values[SIZE_Z], on.values[SIZE_Z])
    # qc_score is the size z alone
    np.testing.assert_array_equal(off.values[SCORE], off.values[SIZE_Z])


def test_size_switch_gives_nan_sizes():
    snapshot = _sized_jumps()
    on = compute_link_scores(snapshot)
    off = compute_link_scores(snapshot, ScoreSettings(size=False))

    assert np.isfinite(on.values[SIZE_RATIO]).all()
    assert np.isnan(off.values[SIZE_RATIO]).all()
    assert np.isnan(off.values[SIZE_Z]).all()
    np.testing.assert_array_equal(off.values[STEP], on.values[STEP])
    np.testing.assert_array_equal(off.values[STEP_Z], on.values[STEP_Z])
    np.testing.assert_array_equal(off.values[SCORE], off.values[STEP_Z])


def test_all_switches_off():
    snapshot = _crossing(swapped=True)
    off = ScoreSettings(
        step=False,
        size=False,
        swap=False,
        rel_step=False,
        ambiguity=False,
        segment_size=False,
        divisions=False,
    )
    scores = compute_link_scores(snapshot, off)
    assert set(scores.values) == set(FEATURES)
    nan_keys = {STEP, STEP_Z, SIZE_RATIO, SIZE_Z, REL_STEP, REL_STEP_Z, AMBIGUITY}
    nan_keys |= {TRACK_SIZE, SIZE_VS_SEGMENT, *DIVISION_FEATURES, SCORE}
    for key in nan_keys:
        assert np.isnan(scores.values[key]).all(), key
    assert np.all(scores.values[SWAP] == 0)
    assert scores.segment_sizes is None
    # frames skipped are always counted (cheap)
    assert np.isfinite(scores.values[SKIP]).all()
    assert set(FEATURES) - nan_keys == {SWAP, SKIP}


def test_segment_size_division_and_skip_features_are_wired_in():
    """compute_link_scores holds the values of lifecycle.segment_sizes and
    divisions.division_link_values (with its window), and the per-segment sizes
    for the "Segment size" list; none of them is combinable into qc_score."""
    snapshot = _sized_jumps()
    settings = ScoreSettings(segment_size_window=1)
    scores = compute_link_scores(snapshot, settings)
    sizes = segment_sizes(snapshot, window=1)
    np.testing.assert_array_equal(scores.values[TRACK_SIZE], sizes.link_track_size)
    np.testing.assert_array_equal(
        scores.values[SIZE_VS_SEGMENT], sizes.link_size_vs_segment
    )
    np.testing.assert_array_equal(
        scores.segment_sizes.segment_track_size, sizes.segment_track_size
    )
    for key, values in division_link_values(snapshot).items():
        np.testing.assert_array_equal(scores.values[key], values)
    assert not {TRACK_SIZE, SIZE_VS_SEGMENT, SKIP, *DIVISION_FEATURES} & set(COMBINABLE)
    # combining a non-z-score is ignored
    odd = compute_link_scores(snapshot, ScoreSettings(combine=(TRACK_SIZE, SKIP)))
    assert np.isnan(odd.values[SCORE]).all()


@pytest.mark.parametrize("key", [STEP_Z, SIZE_Z])
def test_combine_one_z_score(key):
    snapshot = _sized_jumps()
    scores = compute_link_scores(snapshot, ScoreSettings(combine=(key,)))
    np.testing.assert_array_equal(scores.values[SCORE], scores.values[key])
    # the step jump is in qc_score only when the step z is combined
    step_link = _value(snapshot, scores.values[SCORE], (5, 6))
    if key == STEP_Z:
        assert step_link == pytest.approx(
            _value(snapshot, scores.values[STEP_Z], (5, 6))
        )
    else:
        assert step_link < 3


def test_combine_order_does_not_matter():
    snapshot = _sized_jumps()
    a = compute_link_scores(snapshot, ScoreSettings(combine=(STEP_Z, SIZE_Z)))
    b = compute_link_scores(snapshot, ScoreSettings(combine=(SIZE_Z, STEP_Z)))
    np.testing.assert_array_equal(a.values[SCORE], b.values[SCORE])


@pytest.mark.parametrize("combine", [(), (SWAP,), (STEP, SIZE_RATIO)])
def test_empty_combine_gives_nan_score(combine):
    # only z-scores (COMBINABLE) are combined; anything else is ignored
    snapshot = _sized_jumps()
    scores = compute_link_scores(snapshot, ScoreSettings(combine=combine))
    assert len(scores.values[SCORE]) == len(snapshot.edges)
    assert np.isnan(scores.values[SCORE]).all()
    # the other features are still computed
    assert np.isfinite(scores.values[STEP]).all()


# ------------------------------------------------------------ randomized and boundaries


@pytest.mark.parametrize("seed", range(30))
def test_robust_z_matches_reference_random_shapes(seed):
    """Random sizes, windows (also wider than the groups), min_reference up to
    beyond 2 * window, ties in the order and in the values (MAD 0, so the floor
    decides), one floor or one per link, with and without valid."""
    rng = np.random.default_rng(1000 + seed)
    n = int(rng.integers(0, 80))
    window = int(rng.integers(1, 12))
    min_reference = int(rng.integers(1, 2 * window + 2))
    values = rng.choice([0.0, 1.0, 1.0, 2.0, 5.0, 40.0], size=n) + rng.choice(
        [0.0, rng.normal()], size=n
    )
    values[rng.random(n) < 0.1] = np.nan
    groups = rng.integers(0, int(rng.integers(1, 10)), size=n)
    order = rng.integers(0, max(n // 2, 1), size=n)  # ties
    floor = float(rng.uniform(0.01, 1.0)) if seed % 2 else rng.uniform(0.01, 1.0, n)
    valid = None if seed % 3 == 0 else rng.random(n) > 0.2

    z = robust_z(values, groups, order, floor, window, min_reference, valid)

    expected = _robust_z_reference(
        values,
        groups,
        order,
        floor,
        window,
        min_reference,
        np.ones(n, dtype=bool) if valid is None else valid,
    )
    np.testing.assert_allclose(z, expected, equal_nan=True)
    # a link without enough usable neighbours never gets a z-score
    assert np.isnan(z[~np.isfinite(values)]).all()


def test_window_one_compares_two_links():
    """window 1: two neighbours, also at the track ends (both on one side)."""
    snapshot = _snapshot(_track(JUMP_BACK_XS), default_diameter=10.0)
    scores = compute_link_scores(snapshot, ScoreSettings(window=1, min_reference=2))
    assert np.isfinite(scores.values[STEP_Z]).all()
    # link (5, 6): step 21, neighbours (4, 5) and (6, 7): steps 1 and 19
    expected = _z(21.0, 10.0, 9.0, 0.05 * 10.0)
    assert _value(snapshot, scores.values[STEP_Z], (5, 6)) == pytest.approx(expected)


def test_min_reference_above_twice_the_window_gives_no_z_scores():
    sizes = [100.0] * 11
    sizes[8] = 200.0
    snapshot = _snapshot(_track(JUMP_BACK_XS), sizes=sizes, default_diameter=10.0)
    scores = compute_link_scores(snapshot, ScoreSettings(window=1, min_reference=3))
    assert np.isnan(scores.values[STEP_Z]).all()
    assert np.isnan(scores.values[SIZE_Z]).all()
    assert np.isnan(scores.values[SCORE]).all()
    # the raw values are still there
    assert np.isfinite(scores.values[STEP]).all()
    assert np.isfinite(scores.values[SIZE_RATIO]).all()


@pytest.mark.parametrize(("n_links", "finite"), [(1, False), (2, True)])
def test_min_reference_one(n_links, finite):
    """min_reference 1: a link with a single neighbour gets a z-score."""
    snapshot = _snapshot(_track(list(range(n_links + 1))), default_diameter=10.0)
    scores = compute_link_scores(snapshot, ScoreSettings(min_reference=1))
    assert np.isfinite(scores.values[STEP_Z]).all() == finite


def test_smallest_floors_keep_scores_finite():
    """Perfectly regular motion (MAD 0) with the smallest floors of the settings
    tab: the jump scores very high, but finite."""
    snapshot = _snapshot(
        _track(JUMP_BACK_XS), sizes=[100.0] * 11, default_diameter=10.0
    )
    scores = compute_link_scores(
        snapshot, ScoreSettings(step_floor=0.001, size_floor=0.001, swap_floor=0.001)
    )
    step_z = _value(snapshot, scores.values[STEP_Z], (5, 6))
    assert step_z == pytest.approx(_z(21.0, 1.0, 0.0, 0.001 * 10.0))
    assert np.isfinite(scores.values[STEP_Z]).all()
    # no size change at all: z 0 everywhere
    np.testing.assert_allclose(scores.values[SIZE_Z], 0.0)


def test_smallest_neighbour_distance_compares_no_tracks():
    scores = compute_link_scores(_crossing(swapped=True), ScoreSettings(neighbour=0.01))
    assert np.all(scores.values[SWAP] == 0)
    assert len(scores.swap_pairs) == 0


def test_largest_neighbour_distance_compares_every_frame():
    """Neighbour distance 100 diameters: the two tracks are compared in every frame
    in which both have a link to the next frame."""
    snapshot = _crossing(swapped=True)
    scores = compute_link_scores(snapshot, ScoreSettings(neighbour=100.0))
    assert sorted(scores.swap_pairs.frames.tolist()) == list(range(CROSSING_FRAMES - 1))
    # every link was compared; links that fit their motion exactly score 0
    assert np.isfinite(scores.values[SWAP]).all()
    assert np.all(scores.values[SWAP] >= 0)
    assert scores.values[SWAP].max() > 1  # the swap after the crossing


def test_smallest_swap_floor_keeps_swap_finite():
    """The swapped links fit exactly: only the floor keeps the value finite."""
    small = compute_link_scores(
        _crossing(swapped=True), ScoreSettings(swap_floor=0.001)
    )
    large = compute_link_scores(_crossing(swapped=True), ScoreSettings(swap_floor=1.0))
    assert np.isfinite(small.values[SWAP]).all()
    assert small.values[SWAP].max() > large.values[SWAP].max()


# ------------------------------------------------------------------ merges


def _merge_after_tracks() -> TracksSnapshot:
    """Two straight tracks along x (steps of 1, y 0 and 4) that a person merged into
    one node at frame 6, which goes on along x; the first track jumps by 6 into the
    merge, the second by sqrt(6² + 4²) = 7.2.

        1-2-3-4-5-6 \\
                      30 - 31 - 32 - 33
        11-...-16    /
    """
    first = _track([0, 1, 2, 3, 4, 5], node_start=1, track_id=1)
    second = _track([0, 1, 2, 3, 4, 5], node_start=11, track_id=1, y=4.0)
    merged = _track([11, 12, 13, 14], node_start=30, track_id=1, t_start=6)
    ids, times, positions, tracks, edges = (
        a + b + c for a, b, c in zip(first, second, merged, strict=True)
    )
    edges += [(6, 30), (16, 30)]
    return TracksSnapshot.from_arrays(
        ids, times, positions, tracks, edges, sizes=[100.0] * len(ids)
    )


def test_merge_link_step_z_is_grouped_by_its_source_segment():
    """A link into a merge ends its source's segment: its step z compares it with
    the links before it on that segment (steps of 1), not with the merged node's
    links. All other links are on their own segment, step 1, z 0."""
    snapshot = _merge_after_tracks()
    values = step_scores(snapshot, ScoreSettings(window=3, step_floor=0.05))
    floor = 0.05 * 1.0  # default diameter
    # the five links before it, all steps of 1: median 1, MAD 0 -> floor
    assert _value(snapshot, values[STEP_Z], (6, 30)) == pytest.approx(
        _z(6.0, 1.0, 0.0, floor)
    )
    assert _value(snapshot, values[STEP_Z], (16, 30)) == pytest.approx(
        _z(np.hypot(6.0, 4.0), 1.0, 0.0, floor)
    )
    # the merge links are on the source segments: the last link before the merge
    # is compared with 4 steps of 1 and the merge link
    assert _value(snapshot, values[STEP_Z], (5, 6)) == pytest.approx(0.0)
    assert _value(snapshot, values[STEP_Z], (30, 31)) == pytest.approx(0.0)


def test_merge_links_have_no_size_ratio_and_no_swap():
    snapshot = _merge_after_tracks()
    scores = compute_link_scores(snapshot, ScoreSettings(neighbour=100.0))
    for link in ((6, 30), (16, 30)):
        assert math.isnan(_value(snapshot, scores.values[SIZE_RATIO], link))
        assert math.isnan(_value(snapshot, scores.values[SIZE_Z], link))
        assert _value(snapshot, scores.values[SWAP], link) == 0.0
        assert math.isnan(_value(snapshot, scores.values[REL_STEP], link))
        assert np.isfinite(_value(snapshot, scores.values[STEP_Z], link))
    # the two tracks were compared with each other before the merge
    assert len(scores.swap_pairs) > 0
    assert set(scores.swap_pairs.segments.ravel().tolist()) <= {1, 11}
    assert (scores.swap_pairs.track_ids == 1).all()  # both have track id 1


# ------------------------------------------------------------------ local drift


def _flow(velocities, positions=None, frames=2, **kwargs) -> TracksSnapshot:
    """One-link-per-frame tracks along x: track k starts at positions[k] (x) and
    moves by velocities[k] per frame."""
    positions = (
        positions
        if positions is not None
        else [10.0 * k for k in range(len(velocities))]
    )
    tracks = [
        _track(
            [x + v * t for t in range(frames)],
            node_start=100 * (k + 1),
            track_id=k + 1,
        )
        for k, (x, v) in enumerate(zip(positions, velocities, strict=True))
    ]
    return _snapshot(*tracks, **kwargs)


def test_local_drift_is_the_median_of_the_neighbouring_links():
    """Four tracks 1 apart (diameter 1, radius 3): each link's drift is the
    component-wise median of the other three links' velocities."""
    snapshot = _flow([1.0, 2.0, 3.0, 10.0], positions=[0.0, 1.0, 2.0, 3.0])
    drift = local_drift(snapshot, ScoreSettings(drift_radius=3.0, drift_min_links=3))
    x = {int(s): d[1] for (s, _), d in zip(snapshot.edges, drift, strict=True)}
    assert x == {
        100: pytest.approx(3.0),  # median(2, 3, 10)
        200: pytest.approx(3.0),  # median(1, 3, 10)
        300: pytest.approx(2.0),  # median(1, 2, 10)
        400: pytest.approx(2.0),  # median(1, 2, 3)
    }
    assert np.allclose(drift[:, 0], 0.0)


def test_local_drift_takes_the_nearest_links_and_the_radius():
    # only 2 links within 1.5 (diameter 1): fewer than 3 -> the frame median
    snapshot = _flow([1.0, 2.0, 3.0, 10.0], positions=[0.0, 1.0, 2.0, 3.0])
    drift = local_drift(snapshot, ScoreSettings(drift_radius=1.5, drift_min_links=3))
    assert drift[:, 1] == pytest.approx([2.5] * 4)  # median(1, 2, 3, 10), self included
    # two nearest links only: 100 sees 200 and 300
    drift = local_drift(
        snapshot, ScoreSettings(drift_radius=3.0, drift_links=2, drift_min_links=2)
    )
    assert drift[0, 1] == pytest.approx(2.5)  # median(2, 3)


def test_local_drift_leaves_out_divisions_and_frames_without_links():
    """Division links never count for another link's drift, but get one; a frame
    without continuation links has no drift."""
    #  1 -> {2, 3} (a division at frame 0), and 4 -> 5 moving by 5 in frame 0
    snapshot = TracksSnapshot.from_arrays(
        node_ids=[1, 2, 3, 4, 5],
        times=[0, 1, 1, 0, 1],
        positions=[[0.0, 0.0], [0.0, -3.0], [0.0, 3.0], [0.0, 1.0], [0.0, 6.0]],
        track_ids=[1, 2, 3, 4, 4],
        edges=[(1, 2), (1, 3), (4, 5)],
    )
    drift = local_drift(snapshot, ScoreSettings(drift_min_links=1))
    by_link = {
        tuple(e): d[1] for e, d in zip(snapshot.edges.tolist(), drift, strict=True)
    }
    assert by_link == {(1, 2): 5.0, (1, 3): 5.0, (4, 5): 5.0}
    lonely = TracksSnapshot.from_arrays(
        [1, 2, 3], [0, 1, 1], np.zeros((3, 2)), [1, 2, 3], edges=[(1, 2), (1, 3)]
    )
    assert (local_drift(lonely, ScoreSettings()) == 0).all()


# ------------------------------------------------------------------ relative step


def test_rel_step_is_the_motion_against_the_drift_in_diameters():
    """Tissue flowing by 2 per frame: the three tracks that flow along have a
    relative step of 0, the one moving by 5 is 3 per frame faster than the median of
    the others, i.e. 1.5 diameters (diameter 2) per frame."""
    snapshot = _flow(
        [2.0, 2.0, 2.0, 5.0], positions=[0.0, 1.0, 2.0, 3.0], default_diameter=2.0
    )
    values = rel_step_scores(snapshot, ScoreSettings())
    assert values[REL_STEP] == pytest.approx([0.0, 0.0, 0.0, 1.5])


def test_rel_step_only_for_continuation_links():
    snapshot = _merge_after_tracks()
    divided = TracksSnapshot.from_arrays(
        [1, 2, 3], [0, 1, 1], np.zeros((3, 2)), [1, 2, 3], edges=[(1, 2), (1, 3)]
    )
    for s in (snapshot, divided):
        values = rel_step_scores(s, ScoreSettings())
        continuation = s.link_kinds == CONTINUATION
        assert np.isnan(values[REL_STEP][~continuation]).all()
        assert np.isfinite(values[REL_STEP][continuation]).all()


def test_rel_step_z_flags_a_jump_on_its_segment():
    """A track that jumps out and back (JUMP_BACK_XS) next to a track moving by 1
    per frame, 1 away. Out: the neighbour's drift is 1, so 21 - 1 = 20 diameters per
    frame. Back, the neighbour is far (fewer than drift_min_links = 1 nearby): the
    drift is the median of the frame's two links, (-19 + 1) / 2 = -9, so 10."""
    jump = _track(JUMP_BACK_XS, node_start=1, track_id=1)
    flow = _track(list(range(11)), node_start=101, track_id=2, y=1.0)
    snapshot = _snapshot(jump, flow)
    settings = ScoreSettings(drift_min_links=1)
    values = rel_step_scores(snapshot, settings)
    # the jump's links: |21 - 1| and |-19 - 1| against the neighbour's drift of 1
    assert _value(snapshot, values[REL_STEP], (5, 6)) == pytest.approx(20.0)
    assert _value(snapshot, values[REL_STEP], (6, 7)) == pytest.approx(10.0)
    assert _value(snapshot, values[REL_STEP_Z], (5, 6)) > 10
    assert _value(snapshot, values[REL_STEP_Z], (2, 3)) == pytest.approx(0.0)


# ------------------------------------------------------------------ ambiguity


def _two_cells(swapped: bool) -> TracksSnapshot:
    """Cells at x 0 and 10 in frame 0, at 2 and 11 in frame 1 (1D): linked
    straight, or across."""
    edges = [(1, 4), (2, 3)] if swapped else [(1, 3), (2, 4)]
    return TracksSnapshot.from_arrays(
        node_ids=[1, 2, 3, 4],
        times=[0, 0, 1, 1],
        positions=[0.0, 10.0, 2.0, 11.0],
        track_ids=[1, 2, 1, 2],
        edges=edges,
    )


def test_ambiguity_hand_computed():
    """The two links' velocities are 2 and 1 (straight) or 11 and -8 (across): the
    drift is their frame median (the cells are 10 diameters apart), 1.5 either way.

    Straight, 1 -> 3: forward 0 + 1.5 is 0.5 from node 3 and 9.5 from node 4;
    backward 2 - 1.5 is 0.5 from node 1 and 9.5 from node 2: 0.5 / 9.5.
    Across, 1 -> 4: forward 1.5 is 9.5 from node 4, 0.5 from node 3; backward
    11 - 1.5 = 9.5 is 9.5 from node 1, 0.5 from node 2: 9.5 / 0.5 = 19.
    """
    straight = ambiguity_scores(_two_cells(False), ScoreSettings())
    assert straight == pytest.approx([0.5 / 9.5] * 2)
    across = ambiguity_scores(_two_cells(True), ScoreSettings())
    assert across == pytest.approx([19.0, 19.0])


def test_ambiguity_zero_without_other_nodes_and_for_exact_links():
    lonely = _snapshot(_track([0, 1, 2, 3]))
    assert (ambiguity_scores(lonely, ScoreSettings()) == 0).all()


def test_ambiguity_of_division_links_counts_the_sibling():
    """Each daughter's link on its own: forward, the mother (no drift: no
    continuation link) is 1 from the daughter and 2 from the sibling -> 0.5; the
    other daughter, 2 away, is twice as far as its sibling -> 2. Backward the
    mother is the only node of its frame."""
    snapshot = TracksSnapshot.from_arrays(
        node_ids=[1, 2, 3],
        times=[0, 1, 1],
        positions=[0.0, 1.0, -2.0],
        track_ids=[1, 2, 3],
        edges=[(1, 2), (1, 3)],
    )
    values = ambiguity_scores(snapshot, ScoreSettings())
    assert values == pytest.approx([0.5, 2.0])


def test_ambiguity_at_a_merge_ignores_the_other_parents_backward():
    """Parents at 0 and 2 merge into a node at 1; a node at 5 is unrelated. Backward
    from the merge node, the other parent (1 away) is linked too, so the nearest
    other node is the one at 5: 1 / 4. Forward, the merge node is the only node."""
    snapshot = TracksSnapshot.from_arrays(
        node_ids=[1, 2, 3, 4],
        times=[0, 0, 0, 1],
        positions=[0.0, 2.0, 5.0, 1.0],
        track_ids=[1, 2, 3, 1],
        edges=[(1, 4), (2, 4)],
    )
    values = ambiguity_scores(snapshot, ScoreSettings())
    assert values == pytest.approx([0.25, 0.25])


def test_ambiguity_over_a_frame_gap_uses_the_target_frame():
    """1 -> 3 skips frame 1 (v 2 per frame); 4 -> 5 far away stands still. The
    drift is the frame median of the two velocities, 1, times 2 frames for 1 -> 3:
    forward 0 + 2 is 2 from node 3, and frame 2 has no other node (node 2 sits
    right on the prediction, but in frame 1): 0. Backward 4 - 2 is 2 from node 1 and
    98 from node 4. For 4 -> 5: 1 from node 5 and 99 from node 2, both ways."""
    snapshot = TracksSnapshot.from_arrays(
        node_ids=[1, 2, 3, 4, 5],
        times=[0, 1, 2, 0, 1],
        positions=[0.0, 2.0, 4.0, 100.0, 100.0],
        track_ids=[1, 2, 1, 3, 3],
        edges=[(1, 3), (4, 5)],
    )
    values = ambiguity_scores(snapshot, ScoreSettings())
    assert values == pytest.approx([2.0 / 98.0, 1.0 / 99.0])


def test_new_features_switches_and_combination():
    snapshot = _sized_jumps()
    on = compute_link_scores(snapshot)
    assert np.isfinite(on.values[REL_STEP][~np.isnan(on.values[STEP_Z])]).all()
    assert np.isfinite(on.values[AMBIGUITY]).all()
    off = compute_link_scores(snapshot, ScoreSettings(rel_step=False, ambiguity=False))
    for key in (REL_STEP, REL_STEP_Z, AMBIGUITY):
        assert np.isnan(off.values[key]).all()
    combined = compute_link_scores(snapshot, ScoreSettings(combine=(REL_STEP_Z,)))
    np.testing.assert_array_equal(combined.values[SCORE], combined.values[REL_STEP_Z])
    # qc_ambiguity is not a z-score: never combined
    alone = compute_link_scores(snapshot, ScoreSettings(combine=(AMBIGUITY,)))
    assert np.isnan(alone.values[SCORE]).all()


def test_nanmedian_rows_matches_numpy():
    rng = np.random.default_rng(0)
    values = rng.normal(size=(200, 7, 3))
    values[rng.random(values.shape) < 0.4] = np.nan
    values[0] = np.nan
    with pytest.warns(RuntimeWarning):
        expected = np.nanmedian(values, axis=1)
    np.testing.assert_allclose(_nanmedian_rows(values), expected, equal_nan=True)
    flat = values[:, :, 0]
    with pytest.warns(RuntimeWarning):
        expected = np.nanmedian(flat, axis=1)
    np.testing.assert_allclose(_nanmedian_rows(flat), expected, equal_nan=True)
