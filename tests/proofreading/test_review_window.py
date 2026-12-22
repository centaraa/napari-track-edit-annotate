"""The frame window of the review lists (review_items(..., frames=...)).

Rule (see the review module docstring): an item is listed when one of its links has
its target frame inside the window, and then whole; a node-level item by its node's
frame; a "Segment size" item when any node of its segment is inside. The window only
picks items: an item inside is the same as without a window, in the same order.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_invariants import _scored

from napari_track_edit.proofreading import (
    TracksSnapshot,
    compute_link_scores,
    review_items,
)
from napari_track_edit.proofreading.divisions import (
    CASCADE,
    DIV_SEP_MIN,
    DIV_SIZE_SUM,
)
from napari_track_edit.proofreading.review import (
    BELOW,
    LIFECYCLE,
    MISSED_DIVISION,
    SUSPICIOUS,
    ReviewSettings,
    direction_of,
    in_frames,
    link_target_times,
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
    ScoreSettings,
)

#: Every "List by" option, with a threshold that lists many items.
LISTS = {
    SCORE: -100.0,
    STEP_Z: -100.0,
    STEP: 0.0,
    SIZE_Z: -100.0,
    SIZE_RATIO: 0.0,
    SWAP: 0.0,
    REL_STEP_Z: -100.0,
    REL_STEP: 0.0,
    AMBIGUITY: 0.0,
    TRACK_SIZE: 0.0,
    LIFECYCLE: 1.0,
    SUSPICIOUS: 0.0,
    DIV_SEP_MIN: 1000.0,
    DIV_SIZE_SUM: 0.0,
    CASCADE: 1000.0,
    MISSED_DIVISION: 10.0,
}

#: Rules that fire often, so that the lists built from several scores have items.
LOOSE = ReviewSettings(
    suspicious_sep_min=1000.0,
    missed_radius=1000.0,
    edge_frames=0,
    min_border=0.0,
    lifecycle_radius=1000.0,
)


def _inside(snapshot: TracksSnapshot, item, frames) -> bool:
    """The rule, computed independently of review.py."""
    rows = {int(n): r for r, n in enumerate(snapshot.node_ids)}
    first, last = frames

    def ok(node) -> bool:
        return first <= int(snapshot.times[rows[int(node)]]) <= last

    if item.is_node_item:
        return ok(item.node)
    if item.feature == TRACK_SIZE:
        # the segment the item's links belong to (TracksSnapshot.link_segments)
        segment = {
            (int(s), int(t)): int(g)
            for (s, t), g in zip(
                snapshot.edges.tolist(), snapshot.link_segments, strict=True
            )
        }[item.links[0]]
        nodes = snapshot.node_ids[snapshot.segment_ids == segment]
        return any(ok(n) for n in nodes)
    return any(ok(t) for _, t in item.links)


def _windows(snapshot: TracksSnapshot):
    t0, t1 = int(snapshot.times.min()), int(snapshot.times.max())
    mid = (t0 + t1) // 2
    return [(t0 + 2, t1 - 3), (mid, mid), (mid, t1 + 10), (t1 + 5, t1 + 9), (0, t1)]


@pytest.mark.parametrize("merges", [False, True])
@pytest.mark.parametrize("feature", list(LISTS))
def test_window_picks_items_by_rule(feature, merges):
    """For every list: the windowed list is the full list's items inside the
    window, unchanged and in the same order; the full list without a window."""
    counts = {"inside": 0, "outside": 0, "partly": 0}
    for seed in range(10):
        _, snapshot, settings, scores = _scored(seed, merges=merges)
        threshold = LISTS[feature]
        kwargs = {
            "direction": direction_of(feature),
            "settings": LOOSE,
        }
        full = review_items(snapshot, scores, feature, threshold, **kwargs)
        assert (
            review_items(snapshot, scores, feature, threshold, frames=None, **kwargs)
            == full
        )
        for frames in _windows(snapshot):
            windowed = review_items(
                snapshot, scores, feature, threshold, frames=frames, **kwargs
            )
            expected = [item for item in full if _inside(snapshot, item, frames)]
            assert windowed == expected, (seed, frames)
            counts["inside"] += len(windowed)
            counts["outside"] += len(full) - len(windowed)
            # items kept whole though partly outside
            counts["partly"] += sum(
                1
                for item in windowed
                if item.links
                and not all(
                    frames[0] <= t <= frames[1]
                    for t in link_target_times(snapshot, np.array(item.links))
                )
            )
    assert counts["inside"] > 0, f"{feature}: nothing listed inside any window"
    assert counts["outside"] > 0, f"{feature}: the window never left anything out"


def test_partly_inside_item_is_kept_whole():
    """A jump out and back (two links, one item) at the window's first frame: the
    item is listed with both links; one frame later it is not listed."""
    xs = [0, 0, 0, 0, 30, 0, 0, 0, 0, 0]
    n = len(xs)
    snapshot = TracksSnapshot.from_arrays(
        node_ids=np.arange(1, n + 1),
        times=np.arange(n),
        positions=np.array([[0.0, float(x)] for x in xs]),
        track_ids=np.ones(n, dtype=int),
        edges=[(i, i + 1) for i in range(1, n)],
        has_scale=True,
        default_diameter=10.0,
    )
    scores = compute_link_scores(snapshot, ScoreSettings())
    full = review_items(snapshot, scores, STEP, 10.0)
    assert [item.links for item in full] == [((4, 5), (5, 6))]  # targets: frames 4, 5
    assert review_items(snapshot, scores, STEP, 10.0, frames=(5, 9)) == full
    assert review_items(snapshot, scores, STEP, 10.0, frames=(0, 4)) == full
    assert review_items(snapshot, scores, STEP, 10.0, frames=(6, 9)) == []
    assert review_items(snapshot, scores, STEP, 10.0, frames=(0, 3)) == []


def test_helpers():
    assert in_frames([1, 2, 3, 4], (2, 3)).tolist() == [False, True, True, False]
    assert in_frames([1, 2], None).tolist() == [True, True]
    _, snapshot, _, scores = _scored(3)
    times = link_target_times(snapshot, scores.edges)
    rows = snapshot.rows_of(scores.edges[:, 1])
    assert np.array_equal(times, snapshot.times[rows])
    # in another order, and a link to a node that is not in the snapshot
    edges = np.vstack([scores.edges[::-1], [[1, -12345]]])
    times = link_target_times(snapshot, edges)
    assert times[-1] == -1
    assert np.array_equal(times[:-1], snapshot.times[rows][::-1])


def test_direction_below_with_window():
    """A "below" list keeps its order (lowest first) inside the window."""
    _, snapshot, _, scores = _scored(5)
    full = review_items(snapshot, scores, DIV_SEP_MIN, 1000.0)
    t1 = int(snapshot.times.max())
    windowed = review_items(snapshot, scores, DIV_SEP_MIN, 1000.0, frames=(0, t1))
    assert windowed == full
    assert all(item.direction == BELOW for item in windowed)
