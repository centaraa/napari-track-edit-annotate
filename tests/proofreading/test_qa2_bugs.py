"""QA round 2 (bug hunter): reproduced bugs of the proofreading modules (no Qt), as
regression tests.

Each test reproduced a bug found in QA round 2; all of them are fixed, so these are
now regression tests.
"""

from __future__ import annotations

import numpy as np

from napari_track_edit.proofreading import (
    TracksSnapshot,
    compute_link_scores,
    review_items,
)
from napari_track_edit.proofreading.compare import compare
from napari_track_edit.proofreading.divisions import DIV_SIZE_ASYM, DIV_SIZE_SUM
from napari_track_edit.proofreading.review import MISSED_DIVISION, SUSPICIOUS
from napari_track_edit.proofreading.scores import SIZE_RATIO


def _snapshot(ids, times, positions, edges, sizes, node_order=None, edge_order=None):
    """A snapshot (diameter 10 everywhere), rows and links in the given order."""
    ids, times, positions, sizes = (
        np.asarray(v) for v in (ids, times, positions, sizes)
    )
    rows = np.arange(len(ids)) if node_order is None else np.asarray(node_order)
    links = list(edges)
    if edge_order is not None:
        links = [links[k] for k in edge_order]
    return TracksSnapshot.from_arrays(
        node_ids=ids[rows],
        times=times[rows],
        positions=positions[rows],
        track_ids=ids[rows],
        edges=links,
        has_scale=True,
        sizes=sizes[rows].astype(float),
        diameters=np.full(len(ids), 10.0),
        default_diameter=10.0,
    )


# ------------------------------------------------------------------ compare


def test_compare_original_without_links():
    """An original without any link (e.g. detections only, tracked by hand
    afterwards) and a corrected version with links: compare raises IndexError at
    compare.py:690 (``src_o[np.maximum(row_o, 0)]`` indexes an empty array)
    instead of labelling both links "added". The dialog then shows "Could not load
    or compare"."""
    ids, times = [1, 2, 3], [0, 1, 2]
    positions = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]
    original = _snapshot(ids, times, positions, [], [100, 100, 100])
    corrected = _snapshot(ids, times, positions, [(1, 2), (2, 3)], [100, 100, 100])
    result = compare(original, corrected, features=False)
    assert result.links["status"].tolist() == ["added", "added"]
    assert result.summary()["links_added"] == 2


# ------------------------------------------------------------------ list order


def _two_tied_divisions(node_order=None, edge_order=None) -> TracksSnapshot:
    """Two identical divisions far apart, daughters 0.2 diameters apart: the same
    "Suspicious divisions" score."""
    ids, times, positions, sizes, edges = [], [], [], [], []
    for mother, x in ((10, 0.0), (20, 100.0)):
        ids += [mother, mother + 1, mother + 2]
        times += [0, 1, 1]
        positions += [[x, 0.0], [x + 1.0, 0.0], [x - 1.0, 0.0]]
        sizes += [100, 50, 50]
        edges += [(mother, mother + 1), (mother, mother + 2)]
    return _snapshot(ids, times, positions, edges, sizes, node_order, edge_order)


def test_suspicious_division_order_does_not_depend_on_row_order():
    """Items with the same score keep the order of the mothers' snapshot rows
    (review.py:609 np.unique over source rows, then a stable sort by score at
    review.py:678), so the list (and "Next to fix") changes order when only the
    order of nodes/links changes, e.g. after an undo re-adds a link at the end."""
    a = _two_tied_divisions()
    b = _two_tied_divisions(node_order=[3, 4, 5, 0, 1, 2], edge_order=[2, 3, 0, 1])
    first = review_items(a, compute_link_scores(a), SUSPICIOUS, 2.0)
    second = review_items(b, compute_link_scores(b), SUSPICIOUS, 2.0)
    assert len(first) == 2
    assert first[0].score == second[0].score == first[1].score
    assert [item.links for item in first] == [item.links for item in second]


def _two_tied_missed_divisions(node_order=None, edge_order=None) -> TracksSnapshot:
    """Two tracks whose nucleus halves (log2 -1, with integer pixel counts a
    common tie) with a track start next to the shrunk node."""
    ids, times, positions, sizes, edges = [], [], [], [], []
    for first, x in ((100, 0.0), (200, 300.0)):
        ids += [first, first + 1, first + 2, first + 50]
        times += [0, 1, 2, 2]
        positions += [[x, 0.0], [x, 0.0], [x, 0.0], [x + 5.0, 0.0]]
        sizes += [100, 100, 50, 50]
        edges += [(first, first + 1), (first + 1, first + 2)]
    return _snapshot(ids, times, positions, edges, sizes, node_order, edge_order)


def test_missed_division_order_does_not_depend_on_edge_order():
    """Items with the same size ratio keep the order of the links in
    snapshot.edges (review.py:729 loop over links, stable sort at review.py:762)."""
    a = _two_tied_missed_divisions()
    b = _two_tied_missed_divisions(
        node_order=[4, 5, 6, 7, 0, 1, 2, 3], edge_order=[2, 3, 0, 1]
    )
    first = review_items(a, compute_link_scores(a), MISSED_DIVISION, -0.5)
    second = review_items(b, compute_link_scores(b), MISSED_DIVISION, -0.5)
    assert len(first) == 2
    assert first[0].score == first[1].score == -1.0
    assert [item.links for item in first] == [item.links for item in second]


# ------------------------------------------------------------------ merges


def test_division_into_a_merge_node_has_no_size_features():
    """Mother 1 divides into 2 and 3; a person merged cell 4 into 3 (3 has two
    parents and holds both nuclei). The link 1 -> 3 gets no size ratio (the merged
    node's size is not the change of one nucleus), but qc_div_size_sum and
    qc_div_size_asym of the division are computed with node 3's merged size
    (divisions.py:208-217), so "Daughter sizes vs mother" and "Suspicious
    divisions" judge a division by a size that is not the daughter's."""
    snapshot = _snapshot(
        [1, 2, 3, 4],
        [0, 1, 1, 0],
        [[0.0, 0.0], [0.0, -3.0], [0.0, 3.0], [0.0, 8.0]],
        [(1, 2), (1, 3), (4, 3)],
        [100, 50, 100, 50],
    )
    scores = compute_link_scores(snapshot)
    k = [tuple(e) for e in snapshot.edges.tolist()].index((1, 3))
    assert np.isnan(scores.values[SIZE_RATIO][k])
    assert np.isnan(scores.values[DIV_SIZE_SUM][k])
    assert np.isnan(scores.values[DIV_SIZE_ASYM][k])
