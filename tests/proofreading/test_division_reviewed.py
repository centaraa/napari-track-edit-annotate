"""qc_division_reviewed (a division confirmed as a whole) in the review lists, the
comparison (checked_division) and the tuning's "checked only" precision."""

from __future__ import annotations

import numpy as np
import pandas as pd
from funtracks.data_model import Tracks
from funtracks.user_actions import UserDeleteEdge
from funtracks.utils.tracksdata_utils import create_empty_graph

from napari_track_edit.proofreading import ReviewItem, TracksSnapshot
from napari_track_edit.proofreading.compare import (
    NODE_REVIEW_COLUMNS,
    Comparison,
    compare,
    node_reviews,
)
from napari_track_edit.proofreading.divisions import (
    CASCADE,
    DIV_SEP_MIN,
    DIV_SIZE_SUM,
    DIVISION_FEATURES,
)
from napari_track_edit.proofreading.marks import DIVISION, apply_marks, plan_marks
from napari_track_edit.proofreading.review import (
    DIVISION_LISTS,
    LIFECYCLE,
    MISSED_DIVISION,
    SUSPICIOUS,
)
from napari_track_edit.proofreading.scores import STEP, TRACK_SIZE
from napari_track_edit.proofreading.storage import DIVISION_REVIEWED
from napari_track_edit.proofreading.tuning import (
    DIVISION_KIND,
    LINK_KIND,
    ItemCounts,
    Tuner,
    add_to_library,
    count_items,
    load_library,
)

# id -> (t, y, x): 1 -> 2 divides into 3 and 4 (kept); 3 -> 5 -> 6 divides again
# into 7 and 8 (kept, a short cascade); 11 -> 12 -> 13 a plain track
NODES = {
    1: (0, 50.0, 0.0),
    2: (1, 50.0, 2.0),
    3: (2, 45.0, 4.0),
    4: (2, 55.0, 4.0),
    5: (3, 45.0, 6.0),
    6: (4, 45.0, 8.0),
    7: (5, 42.0, 10.0),
    8: (5, 48.0, 10.0),
    11: (0, 90.0, 0.0),
    12: (1, 90.0, 2.0),
    13: (2, 90.0, 4.0),
}
EDGES = [(1, 2), (2, 3), (2, 4), (3, 5), (5, 6), (6, 7), (6, 8), (11, 12), (12, 13)]


def _snapshot() -> TracksSnapshot:
    ids = list(NODES)
    t, y, x = (np.array([NODES[i][k] for i in ids]) for k in range(3))
    return TracksSnapshot.from_arrays(
        ids,
        t,
        np.column_stack([y, x]),
        track_ids=[1] * 8 + [2] * 3,
        edges=EDGES,
        has_scale=True,
        default_diameter=10.0,
    )


def _tracks() -> Tracks:
    graph = create_empty_graph(node_attributes=["pos"], ndim=3)
    graph.bulk_add_nodes(
        nodes=[{"t": t, "pos": [y, x], "solution": True} for t, y, x in NODES.values()],
        indices=list(NODES),
    )
    graph.bulk_add_edges(
        [{"source_id": s, "target_id": t, "solution": True} for s, t in EDGES]
    )
    graph._update_metadata(shape=(6, 100, 100))
    return Tracks(graph=graph, ndim=3, time_attr="t")


def _item(feature: str, *links, context=()) -> ReviewItem:
    return ReviewItem(
        feature=feature,
        score=1.0,
        links=tuple(links),
        track_id=1,
        time_range=(0, 0),
        context_nodes=tuple(context),
    )


# ------------------------------------------------------------------ review


def test_division_lists():
    assert {SUSPICIOUS, CASCADE, *DIVISION_FEATURES} == DIVISION_LISTS
    assert {DIV_SEP_MIN, DIV_SIZE_SUM} <= DIVISION_LISTS
    assert MISSED_DIVISION not in DIVISION_LISTS
    assert LIFECYCLE not in DIVISION_LISTS


def test_item_divisions():
    links = ((2, 3), (2, 4))
    for feature in (SUSPICIOUS, DIV_SEP_MIN, DIV_SIZE_SUM):
        assert _item(feature, *links).divisions == (2,)
    # a cascade: its divisions (context nodes), not every link's source
    cascade = _item(CASCADE, *links, (3, 5), (5, 6), (6, 7), (6, 8), context=(2, 6))
    assert cascade.divisions == (2, 6)
    for feature in (STEP, TRACK_SIZE, MISSED_DIVISION, LIFECYCLE):
        assert _item(feature, *links).divisions == ()


# ------------------------------------------------------------------ compare


def test_checked_division_column_and_summary():
    tracks = _tracks()
    apply_marks(tracks, plan_marks(tracks, [4], DIVISION), True)
    assert NODE_REVIEW_COLUMNS["checked_division"] == DIVISION_REVIEWED
    reviews = node_reviews(tracks)
    assert reviews["checked_division"].tolist() == [2]
    result = compare(_snapshot(), tracks)
    flagged = set(result.nodes.loc[result.nodes["checked_division"], "node_id"])
    assert flagged == {2}
    # the daughters' incoming links count as checked
    assert set(result.nodes.loc[result.nodes["checked"], "node_id"]) == {3, 4}
    summary = result.summary()
    assert summary["checked_divisions"] == 1
    assert summary["checked_nodes"] == 2
    # from snapshots, with the ids given
    again = compare(_snapshot(), _snapshot(), node_reviewed=reviews, reviewed=[3, 4])
    columns = ["node_id", "checked", *NODE_REVIEW_COLUMNS]
    pd.testing.assert_frame_equal(again.nodes[columns], result.nodes[columns])
    # a daughter whose link is not checked: the flag alone does not confirm it
    partial = compare(_snapshot(), _snapshot(), node_reviewed=reviews, reviewed=[3])
    assert not partial.nodes["checked_division"].any()
    assert partial.summary()["checked_divisions"] == 0
    # the division gone in the corrected version: not confirmed either
    tracks._set_nodes_attrs([2], {DIVISION_REVIEWED: [True]})
    UserDeleteEdge(tracks, (2, 4))
    gone = compare(_snapshot(), tracks)
    assert not gone.nodes["checked_division"].any()
    # a table written before the column: counted as none
    old = Comparison(
        links=result.links, nodes=result.nodes.drop(columns="checked_division")
    )
    assert old.summary()["checked_divisions"] == 0


# ------------------------------------------------------------------ tuning


def _movie(tmp_path, reviewed, confirmed):
    """The movie with no correction, with these daughters' links reviewed and
    these mothers flagged (qc_division_reviewed)."""
    result = compare(
        _snapshot(),
        _snapshot(),
        reviewed=reviewed,
        node_reviewed={"checked_division": confirmed},
    )
    folder = tmp_path / "library"
    add_to_library(result, folder, "movie")
    return Tuner(load_library(folder)).movies[0]


def _cascade(divisions) -> ReviewItem:
    """The cascade 2 -> (3, 4), 3 -> 5 -> 6 -> (7, 8), with these divisions."""
    links = ((2, 3), (2, 4), (3, 5), (5, 6), (6, 7), (6, 8))
    return _item(CASCADE, *links, context=divisions)


def test_checked_division_is_a_reliable_negative(tmp_path):
    """Both divisions confirmed (flag and daughters): the cascade, whose links 3 ->
    5 -> 6 are not reviewed, is a checked negative; so is each division."""
    movie = _movie(tmp_path, reviewed=[3, 4, 7, 8], confirmed=[2, 6])
    assert movie.checked_division.sum() == 2
    first = _item(SUSPICIOUS, (2, 3), (2, 4))
    second = _item(SUSPICIOUS, (6, 7), (6, 8))
    assert count_items(movie, [first, second], SUSPICIOUS) == ItemCounts(
        items=2, hits=0, checked_negatives=2, covered=0, positives=0
    )
    for feature in (DIV_SEP_MIN, DIV_SIZE_SUM):
        assert count_items(movie, [first], feature).checked_negatives == 1
    cascade = _cascade((2, 6))
    assert count_items(movie, [cascade], CASCADE).checked_negatives == 1
    # given only the kind, the item's own list tells its divisions
    assert count_items(movie, [cascade], DIVISION_KIND).checked_negatives == 1


def test_division_needs_all_its_daughters_reviewed(tmp_path):
    """Division 6 is flagged but its daughter 8 is not reviewed: not confirmed, so
    the cascade holding it is not checked; division 2 alone still is."""
    movie = _movie(tmp_path, reviewed=[3, 4, 7], confirmed=[2, 6])
    assert movie.checked_division.sum() == 1
    assert count_items(movie, [_cascade((2, 6))], CASCADE).checked_negatives == 0
    assert count_items(movie, [_cascade((2,))], CASCADE).checked_negatives == 1


def test_checked_division_does_not_check_link_lists(tmp_path):
    """A link list's item is checked by qc_reviewed on its targets only."""
    movie = _movie(tmp_path, reviewed=[3, 4], confirmed=[2])
    assert count_items(movie, [_item(STEP, (3, 5))], LINK_KIND).checked_negatives == 0
