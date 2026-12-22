"""Tests for proofreading.lifecycle: segments, track starts/ends, segment sizes."""

from __future__ import annotations

import numpy as np
import pytest

from napari_track_edit.proofreading import TracksSnapshot
from napari_track_edit.proofreading.lifecycle import (
    END,
    START,
    border_distances,
    compute_segments,
    frame_window_median,
    group_median,
    segment_sizes,
    starts_and_ends,
    still_open,
)


class _Builder:
    """Nodes and edges of a small snapshot, chains added one by one."""

    def __init__(self, ndim: int = 2):
        self.ndim = ndim
        self.ids: list[int] = []
        self.times: list[int] = []
        self.pos: list[tuple[float, ...]] = []
        self.sizes: list[float] = []
        self.edges: list[tuple[int, int]] = []

    def node(self, t: int, pos, size: float = np.nan) -> int:
        node = len(self.ids) + 1
        self.ids.append(node)
        self.times.append(t)
        self.pos.append(tuple(float(p) for p in pos))
        self.sizes.append(size)
        return node

    def chain(self, t0: int, t1: int, pos, size: float = np.nan) -> list[int]:
        nodes = [self.node(t, pos, size) for t in range(t0, t1 + 1)]
        self.edges += list(zip(nodes[:-1], nodes[1:], strict=True))
        return nodes

    def snapshot(self, sizes: bool = False, **kwargs) -> TracksSnapshot:
        return TracksSnapshot.from_arrays(
            self.ids,
            self.times,
            np.asarray(self.pos, dtype=float).reshape(-1, self.ndim),
            np.zeros(len(self.ids), dtype=int),  # track ids are not used
            self.edges,
            sizes=self.sizes if sizes else None,
            **kwargs,
        )


def _permuted(snap: TracksSnapshot, seed: int) -> TracksSnapshot:
    rng = np.random.default_rng(seed)
    p = rng.permutation(len(snap.node_ids))
    q = rng.permutation(len(snap.edges))
    return TracksSnapshot.from_arrays(
        snap.node_ids[p],
        snap.times[p],
        snap.positions[p],
        snap.track_ids[p],
        snap.edges[q],
        diameters=None if snap.diameters is None else snap.diameters[p],
        sizes=None if snap.sizes is None else snap.sizes[p],
        default_diameter=snap.default_diameter,
    )


def _by_node(snap: TracksSnapshot, values: np.ndarray) -> dict[int, float]:
    return {int(n): float(v) for n, v in zip(snap.node_ids, values, strict=True)}


def _by_link(snap: TracksSnapshot, values: np.ndarray) -> dict[tuple, float]:
    return {
        (int(s), int(t)): float(v) for (s, t), v in zip(snap.edges, values, strict=True)
    }


# ---------------------------------------------------------------- segments


def _division_and_merge() -> TracksSnapshot:
    """1-2-3 divides into 4-6 and 5; 7 alone; 10 and 11 both link into 12-13."""
    return TracksSnapshot.from_arrays(
        [1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13],
        [0, 1, 2, 3, 3, 4, 2, 0, 0, 1, 2],
        np.zeros((11, 2)),
        np.zeros(11, dtype=int),
        [(1, 2), (2, 3), (3, 4), (3, 5), (4, 6), (10, 12), (11, 12), (12, 13)],
    )


def test_segments_division_and_merge():
    snap = _division_and_merge()
    seg = compute_segments(snap)
    assert _by_node(snap, seg.in_degree) == {
        1: 0, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 0, 10: 0, 11: 0, 12: 2, 13: 1,
    }  # fmt: skip
    assert _by_node(snap, seg.out_degree) == {
        1: 1, 2: 1, 3: 2, 4: 1, 5: 0, 6: 0, 7: 0, 10: 1, 11: 1, 12: 1, 13: 0,
    }  # fmt: skip
    assert seg.continuation.tolist() == [True, True, False, False, True] + [
        False,
        False,
        True,
    ]
    assert _by_node(snap, seg.node_segment) == {
        1: 1, 2: 1, 3: 1, 4: 4, 5: 5, 6: 4, 7: 7, 10: 10, 11: 11, 12: 12, 13: 12,
    }  # fmt: skip
    assert seg.ids.tolist() == [1, 4, 5, 7, 10, 11, 12]
    assert seg.length.tolist() == [3, 2, 1, 1, 1, 1, 2]
    assert seg.n_nodes.tolist() == [3, 2, 1, 1, 1, 1, 2]
    assert snap.node_ids[seg.last_row].tolist() == [3, 6, 5, 7, 10, 11, 13]
    # link segment = the snapshot's link_segments: the target's segment, except for
    # a link into a merge (10->12, 11->12), which ends its source's segment. (Before
    # lifecycle used the snapshot's segments, merge links had the target's: 12, 12.)
    assert seg.link_segments.tolist() == [1, 1, 4, 5, 4, 10, 11, 12]
    np.testing.assert_array_equal(seg.node_segment, snap.segment_ids)
    np.testing.assert_array_equal(seg.link_segments, snap.link_segments)


def test_segment_length_counts_skipped_frames():
    snap = TracksSnapshot.from_arrays(
        [1, 2, 3], [0, 3, 4], np.zeros((3, 1)), [0, 0, 0], [(1, 2), (2, 3)]
    )
    seg = compute_segments(snap)
    assert seg.ids.tolist() == [1]
    assert seg.length.tolist() == [5]
    assert seg.n_nodes.tolist() == [3]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_segments_order_independent(seed):
    snap = _division_and_merge()
    other = _permuted(snap, seed)
    a, b = compute_segments(snap), compute_segments(other)
    assert _by_node(snap, a.node_segment) == _by_node(other, b.node_segment)
    assert a.ids.tolist() == b.ids.tolist()
    assert a.length.tolist() == b.length.tolist()
    assert _by_link(snap, a.continuation) == _by_link(other, b.continuation)


# ---------------------------------------------------------------- border


def test_border_distance_2d():
    snap = TracksSnapshot.from_arrays(
        [1, 2, 3, 4],
        [0, 0, 1, 1],
        [(0, 0), (100, 40), (30, 60), (50, 50)],
        [0] * 4,
        default_diameter=10.0,
    )
    # box y 0..100, x 0..60
    np.testing.assert_allclose(border_distances(snap), [0.0, 0.0, 0.0, 1.0])
    np.testing.assert_allclose(border_distances(snap, axes=[0]), [0, 0, 3, 5])


def test_border_distance_3d_ignores_thin_axis():
    # z extent 15 < 2 diameters (20): only y and x count
    pos = [(0, 0, 0), (15, 100, 100), (5, 50, 30), (10, 20, 80)]
    snap = TracksSnapshot.from_arrays(
        [1, 2, 3, 4], [0, 0, 0, 0], pos, [0] * 4, default_diameter=10.0
    )
    np.testing.assert_allclose(border_distances(snap), [0, 0, 3, 2])
    # all axes thin: no border
    flat = TracksSnapshot.from_arrays(
        [1, 2], [0, 0], [(0, 0, 0), (1, 1, 1)], [0, 0], default_diameter=10.0
    )
    assert np.isinf(border_distances(flat)).all()


def test_border_distance_uses_frame_diameter():
    # node sizes give diameter 10 in frame 0 and 20 in frame 5 (window 0)
    snap = TracksSnapshot.from_arrays(
        [1, 2, 3, 4],
        [0, 0, 5, 5],
        [(0, 0), (100, 100), (40, 50), (50, 50)],
        [0] * 4,
        diameters=[10, 10, 20, 20],
        diameter_window=0,
    )
    np.testing.assert_allclose(border_distances(snap), [0, 0, 2, 2.5])


# ---------------------------------------------------------------- starts / ends


def _lifecycle_scene(ndim: int = 2) -> tuple[_Builder, dict[str, list[int]]]:
    """Frames 0..19, diameter 10, box 0..100 (corner tracks over the whole movie).

    S: t5..t12 at (50, 50): a start and an end (length 8).
    P: t0..t4 at (55, 50): an end (length 5) right before S.
    W: t10..t19 at (60, 50): a start (length 10) next to S.
    Q: t8..t10 at (30, 30): too short. R: t6..t15 at (5, 50): at the border.
    """
    b = _Builder(ndim)
    z = (50.0,) if ndim == 3 else ()
    for corner in [(0, 0), (0, 100), (100, 0), (100, 100)]:
        b.chain(0, 19, (*z, *corner))
    if ndim == 3:  # z extent 0..100 too
        b.chain(0, 19, (0.0, 50, 50))
        b.chain(0, 19, (100.0, 50, 50))
    nodes = {
        "S": b.chain(5, 12, (*z, 50, 50)),
        "P": b.chain(0, 4, (*z, 55, 50)),
        "W": b.chain(10, 19, (*z, 60, 50)),
        "Q": b.chain(8, 10, (*z, 30, 30)),
        "R": b.chain(6, 15, (*z, 5, 50)),
    }
    return b, nodes


@pytest.mark.parametrize("ndim", [2, 3])
def test_starts_and_ends_hand_computed(ndim):
    b, nodes = _lifecycle_scene(ndim)
    snap = b.snapshot(default_diameter=10.0)
    se = starts_and_ends(snap)
    S, P, W = nodes["S"], nodes["P"], nodes["W"]
    items = se.items()
    assert [(i.node, i.kind, i.length) for i in items] == [
        (W[0], "start", 10),
        (S[0], "start", 8),
        (S[-1], "end", 8),
        (P[-1], "end", 5),
    ]
    assert se.kinds.tolist() == [START, START, END, END]
    assert [i.segment_id for i in items] == [W[0], S[0], S[0], P[0]]
    assert [i.time for i in items] == [10, 5, 12, 4]
    np.testing.assert_allclose([i.border_distance for i in items], [4, 5, 5, 4.5])

    w_start, s_start, s_end, p_end = items
    # W's start: S at t9, t8, t7, 1 diameter away, each with one child
    assert [(c.node, c.time, c.n_children) for c in w_start.candidates] == [
        (S[2], 7, 1),
        (S[3], 8, 1),
        (S[4], 9, 1),
    ]
    np.testing.assert_allclose([c.distance for c in w_start.candidates], [1, 1, 1])
    # S's start: P's last three nodes, 0.5 D; P's end (t4) has no child
    assert [(c.node, c.time, c.n_children) for c in s_start.candidates] == [
        (P[2], 2, 1),
        (P[3], 3, 1),
        (P[4], 4, 0),
    ]
    np.testing.assert_allclose([c.distance for c in s_start.candidates], [0.5] * 3)
    # S's end: W at t13..t15, all with a parent
    assert [(c.node, c.n_parents) for c in s_end.candidates] == [
        (W[3], 1),
        (W[4], 1),
        (W[5], 1),
    ]
    # P's end: S at t5 (a start: no parent), t6, t7
    assert [(c.node, c.n_parents) for c in p_end.candidates] == [
        (S[0], 0),
        (S[1], 1),
        (S[2], 1),
    ]
    assert "track end" in s_start.describe()
    assert "track start" in p_end.describe()
    assert se.n_candidates.tolist() == [3, 3, 3, 3]


def test_starts_and_ends_parameters():
    b, nodes = _lifecycle_scene()
    snap = b.snapshot(default_diameter=10.0)
    # Q (length 3) comes in with min_length 3; R (border 0.5) with min_border 0.4
    found = set(starts_and_ends(snap, min_length=3, min_border=0.4).node_ids.tolist())
    assert {nodes["Q"][0], nodes["Q"][-1], nodes["R"][0], nodes["R"][-1]} <= found
    # radius 0.6 D: W's start (1 D from S) has no candidates, S's start keeps P
    se = starts_and_ends(snap, radius=0.6, gap_frames=1)
    items = {(i.node, i.kind): i for i in se.items()}
    assert items[(nodes["W"][0], "start")].candidates == ()
    assert [c.node for c in items[(nodes["S"][0], "start")].candidates] == [
        nodes["P"][-1]
    ]
    # edge_frames: P's start at t0 is never a start; S's start at t5 is not one
    # with edge_frames 5 (t5 > 0 + 5 is False)
    se = starts_and_ends(snap, edge_frames=5)
    assert nodes["S"][0] not in se.node_ids.tolist()


def test_starts_and_ends_merge_safe():
    # 1 (t0..) and 2 both link into 3 (two parents): 3 is not a start; segments
    # around the merge are cut there
    b = _Builder()
    for corner in [(0, 0), (0, 100), (100, 0), (100, 100)]:
        b.chain(0, 19, corner)
    a = b.chain(3, 8, (50, 50))
    c = b.chain(3, 8, (52, 50))
    after = b.chain(9, 16, (51, 50))
    b.edges += [(a[-1], after[0]), (c[-1], after[0])]
    snap = b.snapshot(default_diameter=10.0)
    seg = compute_segments(snap)
    assert seg.in_degree[snap.node_ids == after[0]].tolist() == [2]
    assert seg.node_segment[snap.node_ids == after[-1]].tolist() == [after[0]]
    items = {(i.node, i.kind) for i in starts_and_ends(snap).items()}
    assert items == {
        (a[0], "start"),
        (c[0], "start"),
        (after[-1], "end"),
    }
    assert still_open(snap, [after[0]], ["start"]).tolist() == [False]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_starts_and_ends_order_independent(seed):
    b, _ = _lifecycle_scene()
    snap = b.snapshot(default_diameter=10.0)
    assert (
        starts_and_ends(snap).items() == starts_and_ends(_permuted(snap, seed)).items()
    )


def test_still_open():
    b, nodes = _lifecycle_scene()
    snap = b.snapshot(default_diameter=10.0)
    S, P = nodes["S"], nodes["P"]
    assert still_open(snap, [S[0], S[-1], P[-1]], [START, END, "end"]).tolist() == [
        True,
        True,
        True,
    ]
    # link P's end to S's start: both are no longer open; a gone node is not either
    b.edges.append((P[-1], S[0]))
    snap2 = b.snapshot(default_diameter=10.0)
    assert still_open(snap2, [S[0], P[-1], S[-1], 999], [0, 1, 1, 1]).tolist() == [
        False,
        False,
        True,
        False,
    ]


def test_starts_and_ends_edge_cases():
    empty = TracksSnapshot.from_arrays([], [], np.zeros((0, 2)), [])
    se = starts_and_ends(empty)
    assert len(se) == 0 and se.items() == [] and se.offsets.tolist() == [0]
    single = TracksSnapshot.from_arrays([5], [3], [(1.0, 2.0)], [1])
    assert len(starts_and_ends(single)) == 0
    # no extent along any axis: no border, so a lone node is listed if allowed
    assert len(starts_and_ends(single, min_length=1, edge_frames=-1)) == 2
    # no edges: every node a one-frame segment; listed with min_length 1
    b = _Builder()
    b.node(0, (0, 0))
    b.node(5, (50, 50))
    b.node(10, (100, 100))
    snap = b.snapshot(default_diameter=10.0)
    se = starts_and_ends(snap, min_length=1, edge_frames=0)
    assert [(i.node, i.kind) for i in se.items()] == [(2, "start"), (2, "end")]
    assert still_open(empty, [1], ["start"]).tolist() == [False]


# ---------------------------------------------------------------- segment size


def test_group_median():
    groups = np.array([0, 0, 0, 1, 1, 1, 1, 2, 3])
    values = np.array([3.0, 1, 2, 4, np.nan, 1, 2, np.nan, 7])
    np.testing.assert_allclose(
        group_median(groups, values, 5), [2, 2, np.nan, 7, np.nan]
    )


def test_frame_window_median():
    times = np.array([0, 1, 2, 3, 4, 2])
    values = np.array([1.0, 2, 3, 4, 5, np.nan])
    np.testing.assert_allclose(
        frame_window_median(times, values, 1), [1.5, 2, 3, 4, 4.5, 3]
    )
    np.testing.assert_allclose(frame_window_median(times, values, 0)[:5], values[:5])


def _size_scene() -> tuple[TracksSnapshot, list[int], list[int], int]:
    """A: sizes 100, 100, 200, 100, 100 (t0..t4); B: 400 each; C: 25 at t2 alone."""
    b = _Builder()
    a = b.chain(0, 4, (0, 0))
    for node, size in zip(a, [100, 100, 200, 100, 100], strict=True):
        b.sizes[node - 1] = size
    bb = b.chain(0, 4, (50, 0), size=400)
    c = b.node(2, (0, 50), size=25)
    return b.snapshot(sizes=True), a, bb, c


def test_segment_sizes_hand_computed():
    snap, a, bb, c = _size_scene()
    result = segment_sizes(snap, window=0)
    # frame medians: 250 in t0, t1, t3, t4 (100, 400); 200 in t2 (200, 400, 25)
    vs_frame = _by_node(snap, result.node_vs_frame)
    assert vs_frame[a[0]] == pytest.approx(np.log2(100 / 250))
    assert vs_frame[a[2]] == pytest.approx(0.0)
    assert vs_frame[bb[2]] == pytest.approx(1.0)
    assert vs_frame[c] == pytest.approx(-3.0)
    track = _by_node(snap, result.node_track_size)
    assert track[a[4]] == pytest.approx(np.log2(100 / 250))  # median of 4x -1.32, 0
    assert track[bb[0]] == pytest.approx(np.log2(400 / 250))
    assert track[c] == pytest.approx(-3.0)
    np.testing.assert_allclose(
        result.segment_track_size,
        [np.log2(100 / 250), np.log2(400 / 250), -3.0],
    )
    # per link: the target's segment
    links = _by_link(snap, result.link_track_size)
    assert links[(a[0], a[1])] == pytest.approx(np.log2(100 / 250))
    # size against the segment: A's median is 100, so its t2 node is +1
    vs_seg = _by_node(snap, result.node_size_vs_segment)
    assert vs_seg[a[2]] == pytest.approx(1.0)
    assert vs_seg[a[0]] == pytest.approx(0.0)
    assert vs_seg[bb[3]] == pytest.approx(0.0)
    assert vs_seg[c] == pytest.approx(0.0)
    assert _by_link(snap, result.link_size_vs_segment)[(a[1], a[2])] == pytest.approx(
        1.0
    )
    assert result.segments.link_segments.tolist() == [a[0]] * 4 + [bb[0]] * 4


def test_segment_sizes_window_2():
    snap, a, bb, c = _size_scene()
    result = segment_sizes(snap, window=2)
    # t0: frames 0..2 -> 100, 100, 200, 400 x3, 25 -> median 200
    vs_frame = _by_node(snap, result.node_vs_frame)
    assert vs_frame[a[0]] == pytest.approx(np.log2(100 / 200))
    # t2: all 11 nodes -> sorted 25, 100 x4, 200, 400 x5 -> median 200
    assert vs_frame[c] == pytest.approx(np.log2(25 / 200))


def test_segment_sizes_division_and_merge():
    # mother 1-2 (size 200) divides into 3-4 and 5-6 (size 100); 7 and 8 (size 100)
    # merge into 9 (size 300)
    snap = TracksSnapshot.from_arrays(
        [1, 2, 3, 4, 5, 6, 7, 8, 9],
        [0, 1, 2, 3, 2, 3, 2, 2, 3],
        np.zeros((9, 2)),
        np.zeros(9, dtype=int),
        [(1, 2), (2, 3), (3, 4), (2, 5), (5, 6), (7, 9), (8, 9)],
        sizes=[200, 200, 100, 100, 100, 100, 100, 100, 300],
    )
    result = segment_sizes(snap, window=0)
    seg = result.segments
    assert seg.ids.tolist() == [1, 3, 5, 7, 8, 9]
    links = _by_link(snap, result.link_track_size)
    # division link 2->3 carries the daughter's segment value
    assert links[(2, 3)] == pytest.approx(links[(3, 4)])
    # links into the merge carry their source's segment value (the snapshot's
    # link_segments; formerly the merge node's): 7 and 8 are 100 like every node of
    # t2 (3, 5, 7, 8) -> 0
    assert links[(7, 9)] == pytest.approx(0.0)
    assert links[(8, 9)] == pytest.approx(0.0)
    # the merge node's own segment: t3 nodes 4, 6 (100) and 9 (300), median 100
    track = _by_node(snap, result.node_track_size)
    assert track[9] == pytest.approx(np.log2(300 / 100))
    assert np.isfinite(result.link_size_vs_segment).all()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_segment_sizes_order_independent(seed):
    snap, *_ = _size_scene()
    other = _permuted(snap, seed)
    a, b = segment_sizes(snap), segment_sizes(other)
    for name in ("node_vs_frame", "node_track_size", "node_size_vs_segment"):
        assert _by_node(snap, getattr(a, name)) == pytest.approx(
            _by_node(other, getattr(b, name))
        )
    for name in ("link_track_size", "link_size_vs_segment"):
        assert _by_link(snap, getattr(a, name)) == pytest.approx(
            _by_link(other, getattr(b, name))
        )


def test_segment_sizes_edge_cases():
    snap, *_ = _size_scene()
    no_sizes = TracksSnapshot.from_arrays(
        snap.node_ids, snap.times, snap.positions, snap.track_ids, snap.edges
    )
    result = segment_sizes(no_sizes)
    assert result.node_track_size.shape == (11,)
    assert np.isnan(result.node_track_size).all()
    assert np.isnan(result.link_track_size).all()
    assert result.link_size_vs_segment.shape == (8,)
    # unknown and zero sizes are NaN, not errors
    sizes = snap.sizes.copy()
    sizes[[0, 1]] = [np.nan, 0.0]
    partial = TracksSnapshot.from_arrays(
        snap.node_ids, snap.times, snap.positions, snap.track_ids, snap.edges,
        sizes=sizes,
    )  # fmt: skip
    result = segment_sizes(partial)
    assert np.isnan(result.node_vs_frame[:2]).all()
    assert np.isfinite(result.node_track_size).all()
    single = TracksSnapshot.from_arrays([5], [3], [(1.0, 2.0)], [1], sizes=[10.0])
    result = segment_sizes(single)
    assert result.node_track_size.tolist() == [0.0]
    assert result.node_size_vs_segment.tolist() == [0.0]
    assert result.link_track_size.shape == (0,)
    empty = TracksSnapshot.from_arrays([], [], np.zeros((0, 2)), [], sizes=[])
    result = segment_sizes(empty)
    assert result.node_track_size.shape == (0,)
    assert result.segment_track_size.shape == (0,)
