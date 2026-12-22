"""Tests for proofreading.problems: the problems of a review item (one icon each),
their severity, the pattern hints, and the mapping of every "List by" option to its
icons. No Qt."""

from __future__ import annotations

import math

import numpy as np
import pytest

from napari_track_edit.proofreading import (
    ReviewItem,
    TracksSnapshot,
    compute_link_scores,
    review_items,
)
from napari_track_edit.proofreading.divisions import CASCADE, DIV_SEP_MIN, DIV_SIZE_SUM
from napari_track_edit.proofreading.problems import (
    AMBIGUITY_KIND,
    BAD,
    CASCADE_KIND,
    DIV_SEP_KIND,
    DIV_SIZE_KIND,
    END_KIND_ICON,
    KINDS,
    MISSED_KIND,
    NORMAL,
    NOTABLE,
    REL_STEP_KIND,
    SEGMENT_KIND,
    SIZE_KIND,
    SKIP_KIND,
    START_KIND_ICON,
    STEP_KIND,
    SWAP_KIND,
    VALUE_SEPARATOR,
    Problem,
    ProblemContext,
    jump_back,
    longest_flicker,
    severity,
    size_flicker,
    with_z,
)
from napari_track_edit.proofreading.review import (
    ABOVE,
    BELOW,
    BOTH,
    LIFECYCLE,
    MISSED_DIVISION,
    SUSPICIOUS,
    ReviewSettings,
)
from napari_track_edit.proofreading.score_info import (
    LIST_KEYS,
    SCORE_INFO,
    default_thresholds,
)
from napari_track_edit.proofreading.scores import (
    AMBIGUITY,
    REL_STEP,
    REL_STEP_Z,
    SCORE,
    SIZE_RATIO,
    SIZE_Z,
    STEP,
    STEP_Z,
    SWAP,
    TRACK_SIZE,
    LinkScores,
)

# ---------------------------------------------------------------- severity


@pytest.mark.parametrize(
    ("value", "threshold", "direction", "expected"),
    [
        # above: bad at the threshold, notable within a third before it
        (3.0, 3.0, ABOVE, BAD),
        (9.1, 3.0, ABOVE, BAD),
        (2.0, 3.0, ABOVE, NOTABLE),
        (1.99, 3.0, ABOVE, NORMAL),
        (-5.0, 3.0, ABOVE, NORMAL),
        (math.inf, 3.0, ABOVE, BAD),
        (0.0, 0.0, ABOVE, BAD),  # a threshold of 0 lists everything from 0
        (-0.1, 0.0, ABOVE, NORMAL),  # and has no notable range
        # below: bad under the threshold, notable within a third above it
        (0.4, 0.75, BELOW, BAD),
        (0.75, 0.75, BELOW, NOTABLE),
        (0.99, 0.75, BELOW, NOTABLE),
        (1.0, 0.75, BELOW, NORMAL),
        (-math.inf, 0.75, BELOW, BAD),
        (-0.6, -0.5, BELOW, BAD),  # a negative threshold (missed divisions)
        (-0.4, -0.5, BELOW, NOTABLE),
        (-0.3, -0.5, BELOW, NORMAL),
        # both: |value| against the threshold
        (1.46, 0.5, BOTH, BAD),
        (-1.43, 0.5, BOTH, BAD),
        (0.4, 0.5, BOTH, NOTABLE),
        (-0.34, 0.5, BOTH, NOTABLE),
        (0.1, 0.5, BOTH, NORMAL),
        (-math.inf, 0.5, BOTH, BAD),
    ],
)
def test_severity(value, threshold, direction, expected):
    assert severity(value, threshold, direction) == expected


def test_severity_of_nan_is_none():
    for direction in (ABOVE, BELOW, BOTH):
        assert severity(math.nan, 1.0, direction) is None


def test_severity_bad_is_what_the_list_picks():
    """BAD is exactly review.exceeds: an item is never listed with a grey icon."""
    from napari_track_edit.proofreading.review import exceeds

    values = np.linspace(-3, 3, 61)
    for direction in (ABOVE, BELOW, BOTH):
        for threshold in (-1.0, 0.0, 0.5, 2.0):
            picked = exceeds(values, threshold, direction)
            bad = [severity(v, threshold, direction) == BAD for v in values]
            assert picked.tolist() == bad


# ---------------------------------------------------------------- patterns


def test_longest_flicker_the_users_example():
    """Three links of one track alternate x2.76 / x0.37 / x2.81: a flicker."""
    ratios = [0.0, 0.02, math.log2(2.76), math.log2(0.37), math.log2(2.81), -0.01]
    run = longest_flicker(ratios, centre=2)
    assert run == pytest.approx(ratios[2:5])
    # from any of the three
    assert longest_flicker(ratios, centre=4) == pytest.approx(ratios[2:5])
    text = size_flicker(run)
    assert text.startswith("Size flickers between frames (×2.76, ×0.37, ×2.81)")
    assert "segmentation alternates" in text


def test_flicker_needs_alternating_strong_changes():
    up = math.log2(2.0)
    # one jump alone, or two in the same direction: no flicker
    assert longest_flicker([0.0, up, 0.0], 1) == []
    assert longest_flicker([up, up], 0) == []
    # weak changes (below x1.41) do not count
    assert longest_flicker([0.3, -0.3, 0.3], 1) == []
    # NaN breaks a run
    assert longest_flicker([up, math.nan, -up], 0) == []
    # up and back down once: a jump, not a flicker
    run = longest_flicker([0.0, up, -up, 0.0], 1)
    assert len(run) == 2
    assert size_flicker(run).startswith("Size jumps and comes back the next frame")
    assert size_flicker([]) == ""
    assert longest_flicker([], 0) == []
    assert longest_flicker([up], 5) == []


def test_jump_back():
    d = 10.0
    assert jump_back([0, 0], [0, 20], [0, 1], d)  # out 20 and back
    assert not jump_back([0, 0], [0, 20], [0, 22], d)  # out and on
    assert not jump_back([0, 0], [0, 2], [0, 0], d)  # a wobble, not a jump


# ---------------------------------------------------------------- a scene

N_FRAMES = 14
SIZE = 100.0  # area of a normal nucleus, µm²: diameter about 11 µm


class _Scene:
    """Nodes and links added track by track."""

    def __init__(self):
        self.ids, self.times, self.pos, self.tracks, self.sizes = [], [], [], [], []
        self.edges: list[tuple[int, int]] = []

    def node(self, t, y, x, track, size=SIZE) -> int:
        node = len(self.ids) + 1
        self.ids.append(node)
        self.times.append(t)
        self.pos.append([y, x])
        self.tracks.append(track)
        self.sizes.append(size)
        return node

    def track(self, track, y, frames, sizes=None, xs=None, parent=None) -> list[int]:
        """A track over these frames moving +2 µm/frame in x."""
        nodes = []
        for i, t in enumerate(frames):
            x = xs[i] if xs is not None else 10.0 + 2.0 * t
            size = sizes[i] if sizes is not None else SIZE
            node = self.node(t, y, x, track, size)
            if nodes:
                self.edges.append((nodes[-1], node))
            elif parent is not None:
                self.edges.append((parent, node))
            nodes.append(node)
        return nodes

    def snapshot(self, has_scale: bool = True) -> TracksSnapshot:
        sizes = np.asarray(self.sizes)
        return TracksSnapshot.from_arrays(
            self.ids,
            self.times,
            self.pos,
            self.tracks,
            self.edges,
            has_scale=has_scale,
            diameters=np.sqrt(4 * sizes / np.pi),
            sizes=sizes,
            default_diameter=11.0,
        )


#: The flickering track's sizes (the user's example: x2.76, x0.37, x2.81, ...).
FLICKER = [SIZE] * 4 + [276.0, 102.0, 287.0] + [SIZE] * 7


def _scene() -> tuple[TracksSnapshot, dict]:
    """Every kind of problem in one movie, each far from the others.

    - track 1: the size flickers at frames 4-6 (x2.76, x0.37, x2.81, x0.35);
    - track 2: a jump out (+40 µm) and back at frame 6;
    - tracks 3 and 4, 6 µm apart: their links from frame 6 to 7 are swapped;
    - track 5 divides at frame 4 into daughters 2 µm apart and too small, and one
      daughter divides again at frame 6 (a cascade);
    - track 8 shrinks to a third at frame 7 with a track start next to it;
    - track 10 ends at frame 6 and track 11 starts 8 µm on at frame 9 (a gap);
    - track 12 is a small fragment (a third of the usual size) all along.
    - plenty of normal tracks around, for the drift and the frame sizes.
    """
    s = _Scene()
    frames = range(N_FRAMES)
    found = {}
    found["flicker"] = s.track(1, 0.0, frames, sizes=FLICKER)
    xs = [10.0 + 2.0 * t for t in frames]
    xs[6] += 40.0
    found["jump"] = s.track(2, 40.0, frames, xs=xs)
    a = s.track(3, 80.0, range(7))
    b = s.track(4, 86.0, range(7))
    # frame 7 on: track 3 goes on where track 4 would be and vice versa
    a2 = s.track(3, 86.0, range(7, N_FRAMES), parent=a[-1])
    b2 = s.track(4, 80.0, range(7, N_FRAMES), parent=b[-1])
    found["swap"] = (a, b, a2, b2)
    mother = s.track(5, 140.0, range(5))
    d1 = s.track(6, 141.0, range(5, N_FRAMES), sizes=[20.0] * 9, parent=mother[-1])
    d2 = s.track(7, 139.0, range(5, 7), sizes=[20.0] * 2, parent=mother[-1])
    s.track(13, 136.0, range(7, N_FRAMES), parent=d2[-1])
    s.track(14, 142.0, range(7, N_FRAMES), parent=d2[-1])
    found["division"] = (mother, d1, d2)
    shrink = s.track(8, 200.0, frames, sizes=[SIZE] * 8 + [33.0] * 6)
    start = s.track(9, 203.0, range(8, N_FRAMES), sizes=[33.0] * 6)
    found["missed"] = (shrink, start)
    end = s.track(10, 260.0, range(7))
    late = s.track(
        11, 260.0, range(9, N_FRAMES), xs=[10 + 2.0 * t + 2 for t in range(9, N_FRAMES)]
    )
    found["gap"] = (end, late)
    found["fragment"] = s.track(12, 300.0, frames, sizes=[30.0] * N_FRAMES)
    for k in range(6):
        s.track(20 + k, 340.0 + 40 * k, frames)
    return s.snapshot(), found


@pytest.fixture(scope="module")
def scene():
    snapshot, found = _scene()
    scores = compute_link_scores(snapshot)
    context = ProblemContext(snapshot, scores, default_thresholds())
    return snapshot, scores, context, found


def _all_problems(context, item) -> list[Problem]:
    return [p for row in context.rows(item) for p in row.problems]


def _primary_kinds(context, item) -> set[str]:
    return {p.kind for p in _all_problems(context, item) if p.primary}


# a threshold per list that lists the scene's problems (BAD at it)
LOW = {
    SCORE: 3.0,
    STEP_Z: 3.0,
    STEP: 15.0,
    SIZE_Z: 3.0,
    SIZE_RATIO: 0.5,
    SWAP: 1.0,
    REL_STEP_Z: 3.0,
    REL_STEP: 0.5,
    AMBIGUITY: 1.2,
    TRACK_SIZE: 1.0,
    LIFECYCLE: 3.0,
    SUSPICIOUS: 1.0,
    DIV_SEP_MIN: 0.75,
    DIV_SIZE_SUM: 0.5,
    CASCADE: 5.0,
    MISSED_DIVISION: -0.5,
}
#: The kinds the item's primary icons must include, per list.
EXPECTED_PRIMARY = {
    STEP_Z: {STEP_KIND},
    STEP: {STEP_KIND},
    SIZE_Z: {SIZE_KIND},
    SIZE_RATIO: {SIZE_KIND},
    SWAP: {SWAP_KIND},
    REL_STEP_Z: {REL_STEP_KIND},
    REL_STEP: {REL_STEP_KIND},
    AMBIGUITY: {AMBIGUITY_KIND},
    TRACK_SIZE: {SEGMENT_KIND},
    DIV_SEP_MIN: {DIV_SEP_KIND},
    DIV_SIZE_SUM: {DIV_SIZE_KIND},
    CASCADE: {CASCADE_KIND},
    MISSED_DIVISION: {MISSED_KIND, SIZE_KIND},
}


def test_every_list_option_is_mapped():
    assert set(LOW) == set(LIST_KEYS)
    assert set(EXPECTED_PRIMARY) | {SCORE, LIFECYCLE, SUSPICIOUS} == set(LIST_KEYS)


@pytest.mark.parametrize("key", LIST_KEYS)
def test_items_of_every_list_get_their_primary_icon(scene, key):
    snapshot, scores, _, _ = scene
    thresholds = default_thresholds() | {key: LOW[key]}
    context = ProblemContext(
        snapshot,
        scores,
        thresholds,
        review_settings=ReviewSettings(lifecycle_radius=3.0),
    )
    items = review_items(
        snapshot,
        scores,
        key,
        LOW[key],
        direction=SCORE_INFO[key].direction,
        settings=ReviewSettings(lifecycle_radius=3.0),
    )
    assert items, f"the scene has no {key} item"
    for item in items:
        problems = _all_problems(context, item)
        kinds = _primary_kinds(context, item)
        assert {p.kind for p in problems} <= set(KINDS)
        if key == SCORE:
            assert kinds & {STEP_KIND, SIZE_KIND, REL_STEP_KIND}
        elif key == LIFECYCLE:
            assert kinds == {START_KIND_ICON if item.kind == "start" else END_KIND_ICON}
            assert item.is_node_item
        elif key == SUSPICIOUS:
            assert kinds & {DIV_SEP_KIND, DIV_SIZE_KIND, AMBIGUITY_KIND}
        else:
            assert EXPECTED_PRIMARY[key] <= kinds, (key, item, kinds)
        # the listed score's own icon is at or over its threshold, so red
        for p in problems:
            if p.primary and p.kind != SEGMENT_KIND:
                assert p.severity == BAD, (key, p)
            assert p.tooltip.startswith(p.caption), p.tooltip
            assert isinstance(p.value_text, str)


def test_flicker_item_has_size_icons_and_the_hint(scene):
    snapshot, scores, context, found = scene
    items = review_items(snapshot, scores, SIZE_RATIO, 0.5)
    nodes = found["flicker"]
    (item,) = [i for i in items if i.links[0][0] in nodes]
    rows = context.rows(item)
    link_rows = [r for r in rows if r.link is not None]
    assert [r.link for r in link_rows] == list(item.links)
    sizes = [next(p for p in r.problems if p.kind == SIZE_KIND) for r in link_rows]
    # the size change and its z-score
    quantities = [p.value_text.split(VALUE_SEPARATOR)[0] for p in sizes]
    assert quantities == ["×2.8", "×0.37", "×2.8", "×0.35"]
    assert all(VALUE_SEPARATOR + "z " in p.value_text for p in sizes)
    assert all(p.severity == BAD and p.primary for p in sizes)
    assert sizes[0].param("ratio") == pytest.approx(math.log2(2.76))
    assert "Size jumps to 2.76× the previous nucleus" in sizes[0].tooltip
    assert "merge" in sizes[0].tooltip
    assert "Size drops to 0.37×" in sizes[1].tooltip
    (hint,) = context.hints(item)
    assert hint.startswith("Size flickers between frames (×2.76, ×0.37, ×2.81, ×0.35)")
    assert link_rows[0].frames == "t 3→4"


def test_jump_item_has_step_icon_with_the_steps_around_and_the_hint(scene):
    snapshot, scores, context, found = scene
    items = review_items(snapshot, scores, STEP_Z, 3.0)
    nodes = found["jump"]
    (item,) = [i for i in items if i.links[0][1] in nodes]
    row = context.link_row(item, item.links[0])
    step = next(p for p in row.problems if p.kind == STEP_KIND)
    assert step.primary and step.severity == BAD
    # the real step with its unit, then its z-score
    assert step.value_text.startswith("42.0 µm" + VALUE_SEPARATOR + "z ")
    assert step.tooltip.startswith("Step: step length 42.0 µm/frame")
    # the steps before and after are the track's normal 2 µm/frame
    assert step.param("prev") == pytest.approx(2.0)
    assert step.param("step") == pytest.approx(math.hypot(40.0 + 2.0, 0.0))
    assert step.param("reference") == pytest.approx(2.0)
    assert "µm/frame" in step.tooltip
    assert any(h.startswith("Jumps out and back: node") for h in context.hints(item))


def test_swap_icon_crosses(scene):
    snapshot, scores, context, found = scene
    (item,) = review_items(snapshot, scores, SWAP, 1.0)
    row = context.link_row(item, item.links[0])
    swap = next(p for p in row.problems if p.kind == SWAP_KIND)
    assert swap.primary and swap.severity == BAD
    # the targets lie swapped along the line between the sources
    assert swap.param("a1") > swap.param("b1")
    assert "second colour" in swap.tooltip


def test_rel_step_icon_has_the_drift(scene):
    snapshot, scores, context, found = scene
    items = review_items(snapshot, scores, REL_STEP, 0.5)
    (item,) = [i for i in items if i.links[0][1] in found["jump"]]
    row = context.link_row(item, item.links[0])
    rel = next(p for p in row.problems if p.kind == REL_STEP_KIND)
    # the neighbours drift +2 µm/frame in x: about 0.18 diameters per frame
    assert rel.param("dx") == pytest.approx(2.0 / 11.28, rel=0.05)
    assert rel.param("dy") == pytest.approx(0.0, abs=1e-6)
    assert rel.param("mx") > 3.0
    quantity, z = rel.value_text.split(VALUE_SEPARATOR)
    assert quantity.endswith(" d/f") and z.startswith("z ")
    assert rel.tooltip.startswith("Rel. step (relative step): ")


def test_division_items_show_the_division(scene):
    snapshot, scores, _, found = scene
    context = ProblemContext(snapshot, scores, default_thresholds() | LOW)
    mother = found["division"][0][-1]
    for key, kind in ((DIV_SEP_MIN, DIV_SEP_KIND), (DIV_SIZE_SUM, DIV_SIZE_KIND)):
        items = review_items(snapshot, scores, key, LOW[key])
        (item,) = [i for i in items if i.links[0][0] == mother]
        own = context.item_row(item)
        assert own is not None and own.link is None
        assert own.label == f"Division of {mother}"
        problem = next(p for p in own.problems if p.kind == kind)
        assert problem.primary and problem.severity == BAD
    # division links get no step or size icon (long and halving by nature)
    row = context.link_row(item, item.links[0])
    assert not {p.kind for p in row.problems} & {STEP_KIND, SIZE_KIND, REL_STEP_KIND}


def test_suspicious_division_outlines_the_rules_that_fired(scene):
    snapshot, scores, _, found = scene
    context = ProblemContext(snapshot, scores, default_thresholds())
    mother = found["division"][0][-1]
    items = review_items(snapshot, scores, SUSPICIOUS, 1.0)
    (item,) = [i for i in items if i.links[0][0] == mother]
    own = context.item_row(item)
    primary = {p.kind for p in own.problems if p.primary}
    assert primary == {DIV_SEP_KIND, DIV_SIZE_KIND}


def test_cascade_missed_division_and_gap_items(scene):
    snapshot, scores, context, found = scene
    (cascade,) = review_items(snapshot, scores, CASCADE, 5.0)
    own = context.item_row(cascade)
    problem = own.problems[0]  # the primary problem first
    assert (problem.kind, problem.value_text) == (CASCADE_KIND, "2 f")
    assert problem.param("cycle") == 2 and problem.param("threshold") == 5

    (missed,) = review_items(snapshot, scores, MISSED_DIVISION, -0.5)
    problem = context.item_row(missed).problems[0]
    assert problem.kind == MISSED_KIND
    assert problem.value_text == "×0.33"
    # 3 µm away, in the nucleus diameter of the frame
    assert problem.param("distance") == pytest.approx(3.0 / snapshot.diameter_at(8))

    items = review_items(
        snapshot, scores, LIFECYCLE, 3.0, settings=ReviewSettings(lifecycle_radius=3.0)
    )
    end_node = found["gap"][0][-1]
    (end,) = [i for i in items if i.node == end_node]
    own = context.item_row(end)
    (problem,) = own.problems
    assert problem.kind == END_KIND_ICON
    assert own.label == f"End {end_node}"
    # the start 3 frames later, 0.7 diameters away, is a free candidate (a start)
    assert problem.param("n") >= 1
    assert problem.param("dt0") == 3
    assert problem.param("free0") == 1


def test_segment_items_and_one_node_segments(scene):
    snapshot, scores, context, found = scene
    items = review_items(snapshot, scores, TRACK_SIZE, 1.0)
    (item,) = [i for i in items if i.links and i.links[0][0] in found["fragment"]]
    own = context.item_row(item)
    problem = next(p for p in own.problems if p.kind == SEGMENT_KIND)
    assert problem.primary and problem.severity == BAD
    assert problem.param("value") < -1.0
    assert problem.param("n") == N_FRAMES
    # a segment of one node is an item about its node
    node_item = ReviewItem(
        feature=TRACK_SIZE,
        score=1.7,
        links=(),
        track_id=1,
        time_range=(0, 0),
        node=found["fragment"][0],
        kind="segment",
    )
    own = context.item_row(node_item)
    assert own.label == f"Node {found['fragment'][0]}"
    assert own.problems[0].kind == SEGMENT_KIND
    # the node's own value (signed), not the item's |score|
    assert own.problems[0].param("value") < 0


def test_unscored_link_and_skip(scene):
    snapshot, scores, context, _ = scene
    item = ReviewItem(
        feature=STEP, score=1.0, links=((1, 99999),), track_id=1, time_range=(0, 1)
    )
    (row,) = context.rows(item)
    assert not row.scored and row.problems == ()
    # a link that skips a frame
    s = _Scene()
    a = s.node(0, 0, 0, 1)
    b = s.node(2, 0, 4, 1)
    s.edges.append((a, b))
    snap = s.snapshot()
    ctx = ProblemContext(snap, compute_link_scores(snap), default_thresholds())
    item = ReviewItem(
        feature=STEP, score=2.0, links=((a, b),), track_id=1, time_range=(0, 2)
    )
    row = ctx.link_row(item, (a, b))
    skip = next(p for p in row.problems if p.kind == SKIP_KIND)
    assert skip.value_text == "+1 f"
    assert skip.severity == NOTABLE


def test_scores_not_aligned_with_the_snapshot(scene):
    """Scores in another order than the snapshot's links are looked up."""
    snapshot, scores, _, found = scene
    order = np.arange(len(scores.edges))[::-1]
    shuffled = LinkScores(
        edges=scores.edges[order],
        values={k: v[order] for k, v in scores.values.items()},
    )
    context = ProblemContext(snapshot, shuffled, default_thresholds())
    assert not context.aligned
    items = review_items(snapshot, scores, SIZE_RATIO, 0.5)
    (item,) = [i for i in items if i.links[0][0] in found["flicker"]]
    row = context.link_row(item, item.links[0])
    size = next(p for p in row.problems if p.kind == SIZE_KIND)
    assert size.value_text.split(VALUE_SEPARATOR)[0] == "×2.8"
    # the drift is not used without aligned scores: the arrow of the nucleus only
    rel = next(p for p in row.problems if p.kind == REL_STEP_KIND)
    assert math.isnan(rel.param("dx"))


def test_captions_and_values_with_z():
    assert {k: Problem(k, NORMAL, False, "", "").caption for k in KINDS} == {
        STEP_KIND: "Step",
        REL_STEP_KIND: "Rel. step",
        SIZE_KIND: "Size",
        SWAP_KIND: "Swap",
        AMBIGUITY_KIND: "Ambiguity",
        SKIP_KIND: "Skipped",
        SEGMENT_KIND: "Segment",
        DIV_SEP_KIND: "Daughters",
        DIV_SIZE_KIND: "Daughter sizes",
        CASCADE_KIND: "Cascade",
        MISSED_KIND: "Missed div.",
        START_KIND_ICON: "Start",
        END_KIND_ICON: "End",
    }
    assert with_z("6.2 µm", 4.94) == "6.2 µm · z 4.9"
    assert with_z("6.2 µm", math.nan) == "6.2 µm"
    assert with_z("", 6.35) == with_z("–", 6.35) == "z 6.3"
    assert with_z("", math.nan) == ""


def test_step_value_in_pixels_without_a_scale():
    """The step's unit is px for tracks without a voxel size, as in Details."""
    s = _Scene()
    a = s.node(0, 0, 0, 1)
    b = s.node(1, 0, 6, 1)
    s.edges.append((a, b))
    snap = s.snapshot(has_scale=False)
    ctx = ProblemContext(snap, compute_link_scores(snap), default_thresholds())
    item = ReviewItem(
        feature=STEP, score=6.0, links=((a, b),), track_id=1, time_range=(0, 1)
    )
    step = next(p for p in ctx.link_row(item, (a, b)).problems if p.kind == STEP_KIND)
    assert step.value_text.startswith("6.0 px")
    assert "µm" not in step.value_text and "px/frame" in step.tooltip


def test_shown_by_default():
    normal = Problem(STEP_KIND, NORMAL, False, "", "")
    assert not normal.shown
    assert Problem(STEP_KIND, NORMAL, True, "", "").shown
    assert Problem(STEP_KIND, NOTABLE, False, "", "").shown


def test_one_item_is_fast(scene):
    """Reading one item's problems is a few lookups (the panel: < 5 ms)."""
    import time

    snapshot, scores, context, _ = scene
    items = review_items(snapshot, scores, SCORE, 3.0)
    start = time.perf_counter()
    for item in items:
        context.rows(item)
        context.hints(item)
    per_item = (time.perf_counter() - start) / len(items)
    assert per_item < 0.005
