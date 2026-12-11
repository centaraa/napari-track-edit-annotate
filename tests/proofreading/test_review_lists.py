"""Tests for the review lists built from several scores or by direction
(proofreading.review): directions, division items, suspicious divisions, short
division cascades, possible missed divisions, segment sizes, track starts and ends.

Values are hand-computed on small scenes; the nucleus diameter is the snapshot's
default (10, no sizes for diameters), so 1 D = 10 position units.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from napari_track_edit.proofreading import (
    LinkScores,
    ReviewItem,
    TracksSnapshot,
    compute_link_scores,
    review_items,
)
from napari_track_edit.proofreading.divisions import (
    CASCADE,
    CASCADE_MESSAGE,
    DIV_CYCLE,
    DIV_SEP_MIN,
    DIV_SIZE_SUM,
)
from napari_track_edit.proofreading.review import (
    ABOVE,
    BELOW,
    BOTH,
    DIRECTIONS,
    LIFECYCLE,
    MISSED_DIVISION,
    SEGMENT_KIND,
    SUSPICIOUS,
    ReviewSettings,
    direction_of,
    exceeds,
)
from napari_track_edit.proofreading.scores import (
    AMBIGUITY,
    SIZE_RATIO,
    STEP,
    TRACK_SIZE,
)

D = 10.0  # nucleus diameter of every frame (the snapshot's default)


class _Scene:
    """Nodes and links of a small snapshot, added one by one."""

    def __init__(self):
        self.ids: list[int] = []
        self.times: list[int] = []
        self.pos: list[tuple[float, float]] = []
        self.tracks: list[int] = []
        self.sizes: list[float] = []
        self.edges: list[tuple[int, int]] = []

    def node(self, node, t, pos, track, size=100.0, parent=None) -> int:
        self.ids.append(node)
        self.times.append(t)
        self.pos.append(tuple(float(p) for p in pos))
        self.tracks.append(track)
        self.sizes.append(size)
        if parent is not None:
            self.edges.append((parent, node))
        return node

    def chain(self, first_id, t0, t1, pos, track, size=100.0, parent=None):
        nodes = []
        for k, t in enumerate(range(t0, t1 + 1)):
            nodes.append(
                self.node(first_id + k, t, pos, track, size, parent if k == 0 else None)
            )
            if k:
                self.edges.append((nodes[-2], nodes[-1]))
        return nodes

    def snapshot(self, order=None) -> TracksSnapshot:
        n = len(self.ids)
        rows = np.arange(n) if order is None else np.asarray(order)
        return TracksSnapshot.from_arrays(
            np.asarray(self.ids)[rows],
            np.asarray(self.times)[rows],
            np.asarray(self.pos, dtype=float)[rows],
            np.asarray(self.tracks)[rows],
            self.edges,
            has_scale=True,
            sizes=np.asarray(self.sizes, dtype=float)[rows],
            default_diameter=D,
        )


# ---------------------------------------------------------------- directions


def test_exceeds_by_direction():
    values = np.array([-2.0, -0.5, 0.0, 0.5, 2.0, np.nan])
    assert exceeds(values, 0.5, ABOVE).tolist() == [0, 0, 0, 1, 1, 0]
    assert exceeds(values, 0.5, BELOW).tolist() == [1, 1, 1, 0, 0, 0]
    assert exceeds(values, 0.5, BOTH).tolist() == [1, 1, 0, 1, 1, 0]
    with pytest.raises(ValueError, match="direction"):
        exceeds(values, 0.5, "sideways")


def test_directions_of_the_scores():
    assert direction_of(STEP) == ABOVE
    assert direction_of(SIZE_RATIO) == BOTH
    assert direction_of(TRACK_SIZE) == BOTH
    assert direction_of(DIV_SIZE_SUM) == BOTH
    assert direction_of(DIV_SEP_MIN) == BELOW
    assert direction_of(DIV_CYCLE) == BELOW
    assert direction_of(CASCADE) == BELOW
    assert direction_of(MISSED_DIVISION) == BELOW
    assert set(DIRECTIONS.values()) <= {ABOVE, BELOW, BOTH}


def _line() -> tuple[TracksSnapshot, LinkScores]:
    """One track 1-6 in frames 0-5; its links get the values -2, -1, 0, 1, 2."""
    scene = _Scene()
    scene.chain(1, 0, 5, (0, 0), 1)
    snapshot = scene.snapshot()
    values = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    return snapshot, LinkScores(edges=snapshot.edges, values={STEP: values})


def test_review_items_by_direction():
    snapshot, scores = _line()
    (above,) = review_items(snapshot, scores, STEP, 1.0, direction=ABOVE)
    assert above.links == ((4, 5), (5, 6))
    assert above.score == 2.0
    (below,) = review_items(snapshot, scores, STEP, -0.5, direction=BELOW)
    # below: strictly below the threshold; the item shows its lowest value
    assert below.links == ((1, 2), (2, 3))
    assert below.score == -2.0
    assert below.direction == BELOW
    assert below.severity == 2.0
    both = review_items(snapshot, scores, STEP, 2.0, max_gap=0, direction=BOTH)
    assert [item.links for item in both] == [((1, 2),), ((5, 6),)]
    assert [item.score for item in both] == [2.0, 2.0]


def test_below_items_lowest_first():
    snapshot, scores = _line()
    items = review_items(snapshot, scores, STEP, 0.5, max_gap=0, direction=BELOW)
    assert [item.score for item in items] == [-2.0, -1.0, 0.0]
    assert [item.severity for item in items] == [2.0, 1.0, 0.0]


def test_item_units_and_review_nodes():
    link_item = ReviewItem("f", 1.0, ((1, 2), (2, 3)), 1, (0, 2))
    assert link_item.units == ((1, 2), (2, 3))
    assert link_item.review_nodes == (2, 3)
    node_item = ReviewItem("f", 1.0, (), 1, (0, 2), node=7, kind="start")
    assert node_item.units == (("node", 7, "start"),)
    assert node_item.review_nodes == (7,)
    assert node_item.nodes == ()
    with_context = dataclasses.replace(node_item, context_nodes=(7, 8))
    assert with_context.nodes == (7, 8)


# ---------------------------------------------------------------- divisions


def _two_divisions() -> _Scene:
    """Division A: mother 3 (t2, track 1) into 4 and 5, 4 units (0.4 D) apart, each
    half the mother's size (size sum log2 1 = 0). Division B, far away: mother 13
    (t2, track 11) into 14 and 15, 20 units (2 D) apart, each as large as the mother
    (size sum log2 2 = 1)."""
    s = _Scene()
    s.chain(1, 0, 2, (0, 0), 1)
    s.node(4, 3, (0, 2), 2, size=50.0, parent=3)
    s.node(6, 4, (0, 2), 2, size=50.0, parent=4)
    s.node(5, 3, (0, -2), 3, size=50.0, parent=3)
    s.chain(11, 0, 2, (500, 0), 11)
    s.node(14, 3, (500, 10), 12, parent=13)
    s.node(15, 3, (500, -10), 13, parent=13)
    return s


def test_division_feature_lists_one_item_per_division():
    snapshot = _two_divisions().snapshot()
    scores = compute_link_scores(snapshot)
    (close,) = review_items(snapshot, scores, DIV_SEP_MIN, 0.75)
    assert close.links == ((3, 4), (3, 5))
    assert close.score == pytest.approx(0.4)
    assert close.direction == BELOW
    assert close.track_id == 1
    assert close.other_track_ids == (2, 3)
    assert close.time_range == (2, 3)
    (sizes,) = review_items(snapshot, scores, DIV_SIZE_SUM, 0.8)
    assert sizes.links == ((13, 14), (13, 15))
    assert sizes.score == pytest.approx(1.0)
    assert sizes.direction == BOTH
    # both divisions at a generous threshold, each its own item
    items = review_items(snapshot, scores, DIV_SEP_MIN, 100.0)
    assert sorted(item.links for item in items) == [
        ((3, 4), (3, 5)),
        ((13, 14), (13, 15)),
    ]


def test_suspicious_divisions_name_the_rules_that_fired():
    snapshot = _two_divisions().snapshot()
    scores = compute_link_scores(snapshot)
    items = review_items(snapshot, scores, SUSPICIOUS, 0.0)
    assert [item.links for item in items] == [((3, 4), (3, 5)), ((13, 14), (13, 15))]
    close, large = items
    # one rule each: score = 1 + value / threshold (threshold / value for the
    # separation)
    assert close.score == pytest.approx(1 + 0.75 / 0.4)
    assert close.note.startswith("daughters 0.40 × diameter apart (below 0.75)")
    assert "sizes" not in close.note
    assert large.score == pytest.approx(1 + 1.0 / 0.8)
    assert "daughters' sizes 2.00× the mother's" in large.note
    assert "apart" not in large.note
    # the threshold applies to the score
    assert len(review_items(snapshot, scores, SUSPICIOUS, 2.5)) == 1
    # an ambiguous division link is a rule of its own
    values = dict(scores.values)
    values[AMBIGUITY] = values[AMBIGUITY].copy()
    k = [tuple(e) for e in snapshot.edges.tolist()].index((13, 14))
    values[AMBIGUITY][k] = 4.5
    ambiguous = dataclasses.replace(scores, values=values)
    item = next(
        i
        for i in review_items(snapshot, ambiguous, SUSPICIOUS, 0.0)
        if i.links[0][0] == 13
    )
    assert item.score == pytest.approx(2 + 4.5 / 3.0)
    assert "link ambiguity 4.50 (above 3)" in item.note
    # the rules' thresholds are settings
    strict = ReviewSettings(suspicious_sep_min=0.3, suspicious_size_sum=1.5)
    assert review_items(snapshot, scores, SUSPICIOUS, 0.0, settings=strict) == []


def test_suspicious_divisions_need_a_rule():
    snapshot = _two_divisions().snapshot()
    scores = compute_link_scores(snapshot)
    loose = ReviewSettings(suspicious_sep_min=0.1, suspicious_size_sum=5.0)
    # no rule fired: nothing listed, however low the threshold
    assert review_items(snapshot, scores, SUSPICIOUS, -1000.0, settings=loose) == []


def _cascade() -> _Scene:
    """1 (t0) - 2 (t1) divides into 3 and 4 (t2); 3 divides into 5 and 6 (t3): a
    cycle of 1 frame."""
    s = _Scene()
    s.node(1, 0, (0, 0), 1)
    s.node(2, 1, (0, 0), 1, parent=1)
    s.node(3, 2, (0, 20), 2, parent=2)
    s.node(4, 2, (0, -20), 3, parent=2)
    s.node(5, 3, (0, 40), 4, parent=3)
    s.node(6, 3, (20, 20), 5, parent=3)
    s.node(7, 3, (0, -20), 3, parent=4)
    return s


def test_short_division_cascades():
    snapshot = _cascade().snapshot()
    scores = compute_link_scores(snapshot)
    (item,) = review_items(snapshot, scores, CASCADE, 5.0)
    assert item.links == ((2, 3), (2, 4), (3, 5), (3, 6))
    assert item.score == 1.0  # the shortest cycle, in frames
    assert item.direction == BELOW
    assert item.track_id == 1
    assert set(item.other_track_ids) == {2, 3, 4, 5}
    assert item.context_nodes == (2, 3)
    assert item.note == f"divisions 2 → 3 only 1 frame(s) apart: {CASCADE_MESSAGE}"
    # strictly below the threshold
    assert review_items(snapshot, scores, CASCADE, 1.0) == []
    assert len(review_items(snapshot, scores, CASCADE, 2.0)) == 1


# ---------------------------------------------------------------- missed divisions


def _shrinking() -> _Scene:
    """Track 1: 1 (t0) - 2 (t1) - 3 (t2) - 4 (t3); the nucleus halves from 2 to 3
    (log2 -1). Starts nearby: 10 (t2, 8 units = 0.8 D from 3), 20 (t3, 12 units =
    1.2 D), 30 (t2, 20 units = 2 D: too far), 40 (t1: not in t2 or t3)."""
    s = _Scene()
    s.node(1, 0, (0, 0), 1)
    s.node(2, 1, (0, 0), 1, parent=1)
    s.node(3, 2, (0, 0), 1, size=50.0, parent=2)
    s.node(4, 3, (0, 0), 1, size=50.0, parent=3)
    s.node(10, 2, (8, 0), 2, size=50.0)
    s.node(11, 3, (8, 0), 2, size=50.0, parent=10)
    s.node(20, 3, (0, 12), 3)
    s.node(30, 2, (0, -20), 4)
    s.node(40, 1, (5, 0), 5)
    return s


def test_possible_missed_divisions():
    snapshot = _shrinking().snapshot()
    scores = compute_link_scores(snapshot)
    (item,) = review_items(snapshot, scores, MISSED_DIVISION, -0.5)
    assert item.links == ((2, 3),)
    assert item.score == pytest.approx(-1.0)
    assert item.direction == BELOW
    assert item.context_nodes == (10, 20)
    assert item.other_track_ids == (2, 3)
    assert item.time_range == (1, 3)
    assert item.note == (
        "shrinks to 0.50× (log2 -1.00); track start(s) nearby that could be the "
        "second daughter: 10 (t+0, 0.8 × diameter), 20 (t+1, 1.2 × diameter)"
    )
    # strictly below the threshold
    assert review_items(snapshot, scores, MISSED_DIVISION, -1.0) == []
    # the radius is a setting
    near = ReviewSettings(missed_radius=1.0)
    (item,) = review_items(snapshot, scores, MISSED_DIVISION, -0.5, settings=near)
    assert item.context_nodes == (10,)
    far = ReviewSettings(missed_radius=2.5)
    (item,) = review_items(snapshot, scores, MISSED_DIVISION, -0.5, settings=far)
    assert item.context_nodes == (10, 20, 30)


def test_missed_division_needs_a_start_nearby():
    scene = _shrinking()
    keep = [i for i, n in enumerate(scene.ids) if n in (1, 2, 3, 4, 30, 40)]
    s = _Scene()
    for i in keep:
        s.node(scene.ids[i], scene.times[i], scene.pos[i], scene.tracks[i])
        s.sizes[-1] = scene.sizes[i]
    s.edges = [(1, 2), (2, 3), (3, 4)]
    snapshot = s.snapshot()
    scores = compute_link_scores(snapshot)
    assert review_items(snapshot, scores, MISSED_DIVISION, -0.5) == []


# ---------------------------------------------------------------- segment size


def _sizes_scene() -> _Scene:
    """Tracks 1 and 2 (size 100) and 3 (size 25) in frames 0-4; a lone node 50 of
    size 400 in frame 2. Every frame's median size is 100: track 3 is log2(1/4) =
    -2, the lone node +2."""
    s = _Scene()
    s.chain(1, 0, 4, (0, 0), 1)
    s.chain(11, 0, 4, (100, 0), 2)
    s.chain(21, 0, 4, (0, 100), 3, size=25.0)
    s.node(50, 2, (100, 100), 4, size=400.0)
    return s


def test_segment_size_items():
    snapshot = _sizes_scene().snapshot()
    scores = compute_link_scores(snapshot)
    items = review_items(snapshot, scores, TRACK_SIZE, 1.5)
    assert len(items) == 2
    small = next(item for item in items if item.links)
    lone = next(item for item in items if not item.links)
    assert small.links == ((21, 22), (22, 23), (23, 24), (24, 25))
    assert small.score == pytest.approx(2.0)
    assert small.direction == BOTH
    assert small.time_range == (0, 4)
    assert small.track_id == 3
    assert small.note.startswith("segment of 5 node(s) over 5 frame(s): its nuclei are")
    assert "0.25×" in small.note
    assert lone.node == 50
    assert lone.kind == SEGMENT_KIND
    assert lone.context_nodes == (50,)
    assert lone.review_nodes == (50,)
    assert lone.score == pytest.approx(2.0)
    assert lone.time_range == (2, 2)
    # nothing at 2.5; the segment size score switched off lists nothing
    assert review_items(snapshot, scores, TRACK_SIZE, 2.5) == []
    from napari_track_edit.proofreading import ScoreSettings

    off = compute_link_scores(snapshot, ScoreSettings(segment_size=False))
    assert off.segment_sizes is None
    assert review_items(snapshot, off, TRACK_SIZE, 0.0) == []


# ---------------------------------------------------------------- starts and ends


def _lifecycle_scene() -> _Scene:
    """Four corner tracks over frames 0-20 (the border box 0..200); track 5 starts
    at t10 in the middle (node 500, 10 D from the border); track 6 ends at t8
    next to it (node 608, 0.5 D away, 2 frames before 500)."""
    s = _Scene()
    for k, (x, y) in enumerate([(0, 0), (0, 200), (200, 0), (200, 200)]):
        s.chain(100 * (k + 1), 0, 20, (x, y), k + 1)
    s.chain(500, 10, 20, (100, 100), 5)
    s.chain(600, 0, 8, (105, 100), 6)
    return s


def test_track_starts_and_ends():
    snapshot = _lifecycle_scene().snapshot()
    scores = compute_link_scores(snapshot)
    items = review_items(snapshot, scores, LIFECYCLE, 5.0)
    assert [(i.node, i.kind, i.score) for i in items] == [
        (500, "start", 11.0),
        (608, "end", 9.0),
    ]
    start, end = items
    assert start.links == ()
    # candidates nearest first, then by node id: 607 (t7) and 608 (t8) of track 6
    assert start.context_nodes == (500, 607, 608)
    assert start.review_nodes == (500,)
    assert start.units == (("node", 500, "start"),)
    assert start.time_range == (7, 10)
    assert start.track_id == 5
    assert start.note.startswith(
        "start of a 11-frame segment; candidate parents: 607 (t-3, 0.5 × diameter, "
        "has 1 child), 608 (t-2, 0.5 × diameter, track end)"
    )
    assert start.note.endswith("10.0 × diameter from the border")
    assert end.time_range == (8, 11)
    assert end.context_nodes == (608, 500, 501)
    # the threshold is the shortest segment listed
    assert [i.node for i in review_items(snapshot, scores, LIFECYCLE, 10.0)] == [500]
    # settings: candidates only 1 frame away -> none for either
    near = ReviewSettings(gap_frames=1)
    for item in review_items(snapshot, scores, LIFECYCLE, 5.0, settings=near):
        assert item.context_nodes == (item.node,)
    # far from the border only
    inner = ReviewSettings(min_border=10.0)
    assert review_items(snapshot, scores, LIFECYCLE, 5.0, settings=inner) == []


# ---------------------------------------------------------------- order


@pytest.mark.parametrize(
    ("scene", "feature", "threshold"),
    [
        (_two_divisions, SUSPICIOUS, 0.0),
        (_two_divisions, DIV_SEP_MIN, 100.0),
        (_cascade, CASCADE, 5.0),
        (_shrinking, MISSED_DIVISION, -0.5),
        (_sizes_scene, TRACK_SIZE, 1.0),
        (_lifecycle_scene, LIFECYCLE, 1.0),
    ],
)
@pytest.mark.parametrize("seed", range(3))
def test_lists_do_not_depend_on_row_or_edge_order(scene, feature, threshold, seed):
    rng = np.random.default_rng(seed)
    snapshot = scene().snapshot()
    built = scene()
    built.edges = [built.edges[i] for i in rng.permutation(len(built.edges))]
    shuffled = built.snapshot(order=rng.permutation(len(built.ids)))

    def key(items):
        return sorted(
            (repr(item.units), round(item.score, 9), item.note, item.context_nodes)
            for item in items
        )

    a = review_items(snapshot, compute_link_scores(snapshot), feature, threshold)
    b = review_items(shuffled, compute_link_scores(shuffled), feature, threshold)
    assert a
    assert key(a) == key(b)
