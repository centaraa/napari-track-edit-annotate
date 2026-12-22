"""Tests for napari_track_edit.proofreading.compare: labels from an original and a
corrected tracking, for synthetic edits with hand-checked results."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import polars as pl
import pytest
import tracksdata as td
from funtracks.data_model import Tracks
from funtracks.user_actions import (
    UserAddEdge,
    UserAddNode,
    UserDeleteEdge,
    UserDeleteNodes,
    UserMergeNodes,
)
from funtracks.user_actions.user_update_segmentation import UserUpdateSegmentation
from funtracks.utils.tracksdata_utils import create_empty_graph
from tracksdata.nodes._mask import Mask

from napari_track_edit.proofreading import TracksSnapshot
from napari_track_edit.proofreading import compare as compare_module
from napari_track_edit.proofreading.compare import (
    ADDED,
    CORRECTED_KEY,
    DELETED,
    KEPT,
    NODE_REVIEW_COLUMNS,
    REMOVED,
    REVIEWED_KEY,
    CompareError,
    CompareSettings,
    Comparison,
    all_features_on,
    compare,
    node_reviews,
    original_link_features,
    reviewed_nodes,
)
from napari_track_edit.proofreading.scores import FEATURES, LinkScores, ScoreSettings
from napari_track_edit.proofreading.storage import (
    DIVISION_REVIEWED,
    END_REVIEWED,
    NODE_REVIEWED,
    PARENT0,
    SEVERAL_PARENTS,
    START_REVIEWED,
)

MASK = td.DEFAULT_ATTR_KEYS.MASK
BBOX = td.DEFAULT_ATTR_KEYS.BBOX

# 2D + time, frames 0-4, every node a 10 x 10 square (area 100, diameter 11.3):
#   track A: 1-2-3-4-5 at y=20;  track B: 11-12-13-14-15 at y=100
#   division: 21 - 22 < 23 - 25 (y=150) and 24 - 26 (y=170), frames 0-3
#   start 31-32-33 (frames 2-4) and a lone end 30 (frame 1), both at y=60, x=150
#   fragment 41 (frame 2), touching node 13 on its right
#   (y, x, t) of the top-left corner of each node's square:
NODES = {
    **{1 + t: (20, 20 + 2 * t, t) for t in range(5)},
    **{11 + t: (100, 20 + 2 * t, t) for t in range(5)},
    21: (160, 100, 0),
    22: (160, 100, 1),
    23: (150, 100, 2),
    24: (170, 100, 2),
    25: (150, 100, 3),
    26: (170, 100, 3),
    30: (60, 150, 1),
    31: (60, 150, 2),
    32: (60, 150, 3),
    33: (60, 150, 4),
    41: (100, 34, 2),
}
EDGES = [
    (1, 2),
    (2, 3),
    (3, 4),
    (4, 5),
    (11, 12),
    (12, 13),
    (13, 14),
    (14, 15),
    (21, 22),
    (22, 23),
    (22, 24),
    (23, 25),
    (24, 26),
    (31, 32),
    (32, 33),
]


def _box(y: int, x: int, h: int = 10, w: int = 10) -> tuple[Mask, np.ndarray]:
    bbox = np.array([y, x, y + h, x + w], dtype=np.int64)
    return Mask(np.ones((h, w), dtype=bool), bbox=bbox), bbox


def make_graph(extra_edges=()) -> td.graph.BaseGraph:
    graph = create_empty_graph(node_attributes=["pos", MASK, BBOX], ndim=3)
    nodes = []
    for y, x, t in NODES.values():
        mask, bbox = _box(y, x)
        nodes.append(
            {
                "t": t,
                "pos": [y + 4.5, x + 4.5],
                "solution": True,
                MASK: mask,
                BBOX: bbox,
            }
        )
    graph.bulk_add_nodes(nodes=nodes, indices=list(NODES))
    graph.bulk_add_edges(
        [
            {"source_id": s, "target_id": t, "solution": True}
            for s, t in [*EDGES, *extra_edges]
        ]
    )
    graph._update_metadata(shape=(5, 200, 200))
    return graph


def make_tracks(extra_edges=()) -> Tracks:
    tracks = Tracks(graph=make_graph(extra_edges), ndim=3, time_attr="t")
    tracks.enable_features(["area"])
    return tracks


@pytest.fixture
def original() -> Tracks:
    return make_tracks()


@pytest.fixture
def corrected() -> Tracks:
    return make_tracks()


def _node(result: Comparison, node_id: int) -> pd.Series:
    rows = result.nodes[result.nodes["node_id"] == node_id]
    assert len(rows) == 1
    return rows.iloc[0]


def _link(result: Comparison, source: int, target: int) -> pd.Series:
    links = result.links
    rows = links[(links["source"] == source) & (links["target"] == target)]
    assert len(rows) == 1
    return rows.iloc[0]


def _flagged(result: Comparison, column: str) -> set[int]:
    nodes = result.nodes
    return set(nodes.loc[nodes[column].astype(bool), "node_id"].tolist())


def _status(result: Comparison, status: str) -> set[tuple[int, int]]:
    links = result.links[result.links["status"] == status]
    return set(zip(links["source"], links["target"], strict=True))


# ------------------------------------------------------------ no change


def test_unchanged(original, corrected):
    result = compare(original, corrected)
    assert len(result.links) == len(EDGES)
    assert (result.links["status"] == KEPT).all()
    assert len(result.nodes) == len(NODES)
    assert (result.nodes["status"] == KEPT).all()
    for column in (
        "resegmented",
        "parent_changed",
        "children_changed",
        "division_added",
        "division_removed",
        "start_joined",
        "end_extended",
        "merge_added",
        "fragment_merged",
        "split",
        "checked",
    ):
        assert not result.nodes[column].any(), column
    assert (result.nodes["checked_by"] == "").all()
    assert np.allclose(result.nodes["size_log2"], 0.0)
    # starts after frame 0 and ends before frame 4 of the original
    assert _flagged(result, "is_start") == {30, 31, 41}
    assert _flagged(result, "is_end") == {25, 26, 30, 41}
    assert _link(result, 22, 23)["kind_original"] == "division"
    assert _link(result, 2, 3)["kind_original"] == "continuation"
    # the original's features are joined: a step of 2 px per frame
    assert _link(result, 2, 3)["qc_step"] == pytest.approx(2.0)
    assert _node(result, 3)["in_step"] == pytest.approx(2.0)
    assert np.isnan(_node(result, 1)["in_step"])  # no parent
    summary = result.summary()
    assert summary["links_kept"] == len(EDGES)
    assert summary["links_removed"] == summary["links_added"] == 0
    assert summary["starts"] == 3 and summary["ends"] == 4


# ------------------------------------------------------------ links


def test_delete_link(original, corrected):
    UserDeleteEdge(corrected, (2, 3))
    result = compare(original, corrected)
    assert _status(result, REMOVED) == {(2, 3)}
    assert _status(result, ADDED) == set()
    link = _link(result, 2, 3)
    # cut, not replaced: 3 has no parent in the corrected version
    assert link["unlinked"] and not link["relinked"]
    assert not link["endpoint_deleted"] and not link["source_relinked"]
    assert link["target_parent_changed"] and link["source_children_changed"]
    assert _flagged(result, "parent_changed") == {3}
    assert _flagged(result, "children_changed") == {2}
    assert _flagged(result, "start_joined") == set()
    summary = result.summary()
    assert summary["unlinked_continuation"] == summary["unlinked"] == 1
    assert summary["relinked"] == 0


def test_join_start_to_end(original, corrected):
    UserAddEdge(corrected, (30, 31))
    result = compare(original, corrected)
    assert _status(result, ADDED) == {(30, 31)}
    assert _flagged(result, "start_joined") == {31}
    assert _flagged(result, "end_extended") == {30}
    link = _link(result, 30, 31)
    assert link["target_start_joined"] and link["source_end_extended"]
    assert link["kind_original"] == "" and link["kind_corrected"] == "continuation"
    assert np.isnan(link["qc_step"])  # not in the original: no features
    summary = result.summary()
    assert summary["starts_joined"] == 1 and summary["ends_extended"] == 1


def test_relink_two_tracks(original, corrected):
    for edge in [(3, 4), (13, 14)]:
        UserDeleteEdge(corrected, edge)
    for edge in [(3, 14), (13, 4)]:
        UserAddEdge(corrected, edge)
    result = compare(original, corrected)
    assert _status(result, REMOVED) == {(3, 4), (13, 14)}
    assert _status(result, ADDED) == {(3, 14), (13, 4)}
    removed = result.links[result.links["status"] == REMOVED]
    assert removed["relinked"].all() and not removed["unlinked"].any()
    assert removed["source_relinked"].all()
    assert _flagged(result, "parent_changed") == {4, 14}
    assert _flagged(result, "children_changed") == {3, 13}
    assert _flagged(result, "start_joined") == set()
    summary = result.summary()
    assert summary["relinked"] == summary["relinked_continuation"] == 2
    assert summary["unlinked"] == 0


def test_relink_one_side(original, corrected):
    """3 -> 4 replaced by 3 -> 32 (32's parent 31 removed): the target of 3 -> 4 is
    left without a parent (unlinked, but its source got another child), while
    31 -> 32 was replaced (relinked, its source got no other child)."""
    for edge in [(3, 4), (31, 32)]:
        UserDeleteEdge(corrected, edge)
    UserAddEdge(corrected, (3, 32))
    result = compare(original, corrected)
    cut, replaced = _link(result, 3, 4), _link(result, 31, 32)
    assert cut["unlinked"] and not cut["relinked"] and cut["source_relinked"]
    assert replaced["relinked"] and not replaced["unlinked"]
    assert not replaced["source_relinked"]
    summary = result.summary()
    assert summary["relinked"] == summary["unlinked"] == 1
    assert summary["unlinked_source_relinked"] == 1


def test_removed_links_have_one_category(original):
    result = compare(original, _edited(make_tracks()))
    links = result.links
    categories = links[["relinked", "unlinked", "endpoint_deleted"]].sum(axis=1)
    assert (categories[links["status"] == REMOVED] == 1).all()
    assert (categories[links["status"] != REMOVED] == 0).all()
    assert not links.loc[links["status"] != REMOVED, "source_relinked"].any()


# ------------------------------------------------------------ nodes


def test_delete_node(original, corrected):
    UserDeleteNodes(corrected, [3])  # funtracks bridges the gap with 2 -> 4
    result = compare(original, corrected)
    assert _node(result, 3)["status"] == DELETED
    assert _status(result, REMOVED) == {(2, 3), (3, 4)}
    assert _status(result, ADDED) == {(2, 4)}
    removed = result.links[result.links["status"] == REMOVED]
    assert removed["endpoint_deleted"].all()
    assert not (removed["relinked"] | removed["unlinked"]).any()
    assert removed["target_status"].tolist() == [DELETED, KEPT]
    assert not _node(result, 3)["fragment_merged"]  # no neighbour grew
    assert _flagged(result, "parent_changed") == {4}
    summary = result.summary()
    assert summary["nodes_deleted"] == 1 and summary["deleted_tracklets"] == 1


def test_add_node(original, corrected):
    mask, bbox = _box(185, 185)
    attrs = {"t": 3, "pos": [189.5, 189.5], corrected.features.tracklet_key: 99}
    UserAddNode(corrected, node=50, attributes=attrs, mask=mask)
    result = compare(original, corrected)
    node = _node(result, 50)
    assert node["status"] == ADDED
    assert node["in_degree_original"] == -1 and node["in_degree_corrected"] == 0
    assert node["split_from"] == -1  # nothing shrank
    assert np.isnan(node["size_log2"]) and np.isnan(node["in_step"])
    assert node["size_corrected"] == pytest.approx(100.0)
    assert result.summary()["nodes_added"] == 1


# ------------------------------------------------------------ divisions


def test_add_division(original, corrected):
    UserAddEdge(corrected, (2, 31))  # 31 was a start in frame 2
    result = compare(original, corrected)
    assert _flagged(result, "division_added") == {2}
    assert _flagged(result, "start_joined") == {31}
    assert _link(result, 2, 31)["kind_corrected"] == "division"
    kept = _link(result, 2, 3)
    assert kept["status"] == KEPT and kept["source_division_added"]
    assert (kept["kind_original"], kept["kind_corrected"]) == (
        "continuation",
        "division",
    )
    assert result.summary()["division_added_from_1_child"] == 1


def test_remove_division(original, corrected):
    UserDeleteEdge(corrected, (22, 24))
    result = compare(original, corrected)
    assert _flagged(result, "division_removed") == {22}
    assert _flagged(result, "division_added") == set()
    assert _flagged(result, "parent_changed") == {24}
    link = _link(result, 22, 24)
    assert link["status"] == REMOVED and link["unlinked"]  # 24 starts a track now
    assert result.summary()["unlinked_division"] == 1
    assert link["source_division_removed"]
    kept = _link(result, 22, 23)
    assert (kept["kind_original"], kept["kind_corrected"]) == (
        "division",
        "continuation",
    )


# ------------------------------------------------------------ segmentation


def test_merge_fragments(original, corrected):
    track_id = corrected.get_nodes_attr([13], corrected.features.tracklet_key)[0]
    UserMergeNodes(corrected, [13, 41], track_ids=track_id)
    result = compare(original, corrected)
    fragment, into = _node(result, 41), _node(result, 13)
    assert fragment["status"] == DELETED
    assert fragment["fragment_merged"] and fragment["merged_into"] == 13
    assert into["status"] == KEPT and into["resegmented"]
    assert into["size_log2"] == pytest.approx(1.0)  # 100 -> 200
    assert into["moved"] == pytest.approx(5.0 / into["diameter"])
    assert _flagged(result, "fragment_merged") == {41}
    assert result.summary()["fragments_merged"] == 1


def test_split_node(original, corrected):
    mask, _ = _box(100, 24, 10, 5)  # left half of node 13 (frame 2) gets label 70
    UserUpdateSegmentation(
        corrected, new_value=70, updated_pixels=[(mask, 2, 13)], current_track_id=99
    )
    result = compare(original, corrected)
    split, new = _node(result, 13), _node(result, 70)
    assert new["status"] == ADDED and new["t"] == 2
    assert split["size_log2"] == pytest.approx(-1.0)  # 100 -> 50
    assert split["split"] and split["split_into"] == 70
    assert new["split_from"] == 13
    assert split["moved"] == pytest.approx(2.5 / split["diameter"])
    assert _flagged(result, "split") == {13}
    summary = result.summary()
    assert summary["split"] == 1 and summary["added_split_from"] == 1


# ------------------------------------------------------------ merges


def test_merge_added(original):
    """A node with two parents, built directly with tracksdata (funtracks refuses
    to add a second parent)."""
    merged = make_tracks(extra_edges=[(30, 32)])  # 32 already has parent 31
    result = compare(original, merged)
    assert _flagged(result, "merge_added") == {32}
    assert _flagged(result, "end_extended") == {30}
    assert _flagged(result, "division_added") == set()
    assert _link(result, 30, 32)["kind_corrected"] == "merge"
    assert _link(result, 31, 32)["kind_corrected"] == "merge"
    assert _link(result, 31, 32)["status"] == KEPT
    assert result.summary()["merges_added"] == 1
    # a second parent that also has another child: division and merge at once
    both = compare(original, make_tracks(extra_edges=[(3, 14)]))
    assert _flagged(both, "division_added") == {3}
    assert _link(both, 3, 14)["kind_corrected"] == "division+merge"


def test_original_with_two_parents(corrected):
    """A merge in the original: no crash, the merge node gets no in_* features."""
    merged = make_tracks(extra_edges=[(3, 14)])
    result = compare(merged, corrected)
    assert _status(result, REMOVED) == {(3, 14)}
    assert _node(result, 14)["in_degree_original"] == 2
    assert np.isnan(_node(result, 14)["in_step"])
    assert _flagged(result, "merge_added") == set()
    assert _link(result, 3, 14)["kind_original"] == "division+merge"
    # 14 keeps its other original parent 13: no new parent, so unlinked
    assert _link(result, 3, 14)["unlinked"]


def test_ignores_stored_original_parents(corrected):
    """compare takes the parents from the links, not from qc_parent0 (-3 for a
    merge node) or any other stored baseline."""
    from napari_track_edit.proofreading.storage import set_baseline

    merged = make_tracks(extra_edges=[(3, 14)])
    expected = compare(merged, corrected)
    assert set_baseline(merged)
    assert merged.get_nodes_attr([14], PARENT0)[0] == SEVERAL_PARENTS
    merged._set_nodes_attrs([4, 5], {PARENT0: [999, 999]})  # stale values
    result = compare(merged, corrected)
    assert np.isnan(_node(result, 14)["in_step"])
    assert _node(result, 4)["in_step"] == pytest.approx(2.0)
    pd.testing.assert_frame_equal(result.links, expected.links)
    pd.testing.assert_frame_equal(result.nodes[expected.nodes.columns], expected.nodes)


# ------------------------------------------------------------ annotations


def test_checked_from_corrected(original, corrected):
    UserDeleteEdge(corrected, (2, 3))
    graph = corrected.graph_solution
    graph.add_node_attr_key(REVIEWED_KEY, pl.Boolean, False)
    graph.update_node_attrs(attrs={REVIEWED_KEY: [True, True]}, node_ids=[3, 14])
    result = compare(original, corrected)
    assert _flagged(result, "checked") == {3, 14}
    assert _node(result, 3)["checked_by"] == "qc_reviewed"
    assert _link(result, 2, 3)["checked"]  # the removed link into a checked node
    assert _link(result, 2, 3)["checked_by"] == "qc_reviewed"
    assert not _link(result, 1, 2)["checked"]
    assert _link(result, 1, 2)["checked_by"] == ""
    # the same from snapshots, with the reviewed ids given
    snapshots = [TracksSnapshot.from_tracks(t) for t in (original, corrected)]
    again = compare(*snapshots, reviewed=np.array([3, 14]))
    pd.testing.assert_frame_equal(again.nodes, result.nodes)


def _set_flag(tracks: Tracks, key: str, nodes: list[int]) -> None:
    graph = tracks.graph_solution
    graph.add_node_attr_key(key, pl.Boolean, False)
    graph.update_node_attrs(attrs={key: [True] * len(nodes)}, node_ids=nodes)


def test_checked_by_legacy_corrected_flag(original, corrected):
    """The legacy ``corrected`` flag counts as checked, next to qc_reviewed."""
    UserDeleteNodes(corrected, [41])
    _set_flag(corrected, REVIEWED_KEY, [3, 14])
    _set_flag(corrected, CORRECTED_KEY, [14, 24, 33])
    result = compare(original, corrected)
    assert _flagged(result, "checked") == {3, 14, 24, 33}
    by = dict(zip(result.nodes["node_id"], result.nodes["checked_by"], strict=True))
    assert (by[3], by[14], by[24], by[33], by[1]) == (
        "qc_reviewed",
        "both",
        "corrected",
        "corrected",
        "",
    )
    assert _link(result, 22, 24)["checked_by"] == "corrected"
    summary = result.summary()
    assert summary["checked_nodes"] == 4
    assert summary["checked_qc_reviewed"] == 2
    assert summary["checked_corrected"] == 3
    # only the corrected version's flags count: on the original they are ignored
    _set_flag(original, CORRECTED_KEY, [1, 2])
    assert _flagged(compare(original, corrected), "checked") == {3, 14, 24, 33}
    # from snapshots, with the ids given
    snapshots = [TracksSnapshot.from_tracks(t) for t in (original, corrected)]
    again = compare(*snapshots, reviewed=[3, 14], corrected_flags=[14, 24, 33])
    pd.testing.assert_frame_equal(again.nodes, result.nodes)


def test_flag_values(corrected):
    """Flags stored as text or numbers (e.g. from a CSV import) are read as such."""
    graph = corrected.graph_solution
    graph.add_node_attr_key(CORRECTED_KEY, pl.String, "")
    nodes = [1, 2, 3, 4, 5]
    graph.update_node_attrs(
        attrs={CORRECTED_KEY: ["True", "false", "0", "1", "no"]}, node_ids=nodes
    )
    assert set(reviewed_nodes(corrected, CORRECTED_KEY).tolist()) == {1, 4}
    graph.add_node_attr_key("as_float", pl.Float64, 0.0)
    graph.update_node_attrs(
        attrs={"as_float": [1.0, float("nan"), 0.0, 2.0, 0.0]}, node_ids=nodes
    )
    assert set(reviewed_nodes(corrected, "as_float").tolist()) == {1, 4}


def test_deleted_node_is_not_checked(original, corrected):
    """A flag on a node id the corrected version no longer has does not count."""
    UserDeleteNodes(corrected, [3])
    snapshots = [TracksSnapshot.from_tracks(t) for t in (original, corrected)]
    result = compare(*snapshots, corrected_flags=[3, 4])
    assert _flagged(result, "checked") == {4}
    assert _node(result, 3)["checked_by"] == ""


def test_node_level_reviews(original, corrected):
    """qc_start_reviewed / qc_end_reviewed / qc_node_reviewed give their own node
    columns and counts; they do not make the node's incoming link checked."""
    UserDeleteNodes(corrected, [33])
    _set_flag(corrected, START_REVIEWED, [31])
    _set_flag(corrected, END_REVIEWED, [30])
    _set_flag(corrected, NODE_REVIEWED, [30])
    assert NODE_REVIEW_COLUMNS == {
        "checked_start": START_REVIEWED,
        "checked_end": END_REVIEWED,
        "checked_node": NODE_REVIEWED,
        "checked_division": DIVISION_REVIEWED,
    }
    result = compare(original, corrected)
    assert _flagged(result, "checked_start") == {31}
    assert _flagged(result, "checked_end") == {30}
    assert _flagged(result, "checked_node") == {30}
    assert _flagged(result, "checked") == set()
    assert not result.links["checked"].any()
    summary = result.summary()
    assert (
        summary["checked_starts"],
        summary["checked_ends"],
        summary["checked_one_node_segments"],
        summary["checked_nodes"],
    ) == (1, 1, 1, 0)
    # from snapshots, with the ids given (a missing column is empty)
    reviews = node_reviews(corrected)
    assert {k: v.tolist() for k, v in reviews.items()} == {
        "checked_start": [31],
        "checked_end": [30],
        "checked_node": [30],
        "checked_division": [],
    }
    snapshots = [TracksSnapshot.from_tracks(t) for t in (original, corrected)]
    again = compare(*snapshots, node_reviewed=reviews)
    pd.testing.assert_frame_equal(again.nodes, result.nodes)
    # a flag on a deleted node (33) does not count
    partial = compare(*snapshots, node_reviewed={"checked_end": [30, 33]})
    assert _flagged(partial, "checked_end") == {30}
    assert _flagged(partial, "checked_start") == set()
    assert node_reviews(snapshots[1])["checked_start"].tolist() == []


# ------------------------------------------------------------ errors


def test_different_dimensions():
    flat = _snap([(1, 0, 0, 0), (2, 1, 0, 1)], edges=[(1, 2)])
    deep = TracksSnapshot.from_arrays(
        node_ids=[1, 2],
        times=[0, 1],
        positions=np.zeros((2, 3)),
        track_ids=[1, 1],
        edges=[(1, 2)],
        has_scale=True,
        default_diameter=10.0,
    )
    with pytest.raises(CompareError, match="space dimensions"):
        compare(flat, deep, features=False)


def test_no_shared_node_ids():
    original = _snap([(1, 0, 0, 0), (2, 1, 0, 1)], edges=[(1, 2)])
    other = _snap([(5, 0, 0, 0), (6, 1, 0, 1)], edges=[(5, 6)])
    with pytest.raises(CompareError, match="no node id in common"):
        compare(original, other, features=False)
    assert issubclass(CompareError, ValueError)


@pytest.mark.parametrize("side", ["original", "corrected version"])
def test_link_to_a_missing_node(side):
    good = _snap([(1, 0, 0, 0), (2, 1, 0, 1)], edges=[(1, 2)])
    bad = _snap([(1, 0, 0, 0), (2, 1, 0, 1)], edges=[(1, 2), (2, 9)])
    pair = (bad, good) if side == "original" else (good, bad)
    with pytest.raises(CompareError, match=f"The {side} has a link 2 -> 9"):
        compare(*pair, features=False)


@pytest.mark.parametrize("features", [False, True])
def test_original_without_links(features):
    """Detections only in the original (no link at all): every link is added."""
    rows = [(1, 0, 0, 0), (2, 1, 0, 1), (3, 2, 0, 2)]
    result = compare(
        _snap(rows), _snap(rows, edges=[(1, 2), (2, 3)]), features=features
    )
    assert result.links["status"].tolist() == [ADDED, ADDED]
    assert result.links["kind_original"].tolist() == ["", ""]
    assert _flagged(result, "start_joined") == {2, 3}
    summary = result.summary()
    assert (summary["links_added"], summary["nodes_kept"]) == (2, 3)
    assert result.warnings == []


@pytest.mark.parametrize("original_edges", [[], [(1, 2)]])
def test_feature_columns_are_always_the_same(original_edges):
    """Training tables line up: every scores.FEATURES key (and its in_* node
    column) is there, NaN for an original without links; features=False only
    leaves them out."""
    rows = [(1, 0, 0, 0), (2, 1, 0, 1), (3, 2, 0, 2)]
    corrected = _snap(rows, edges=[(1, 2), (2, 3)])
    reference = compare(_snap(rows, edges=[(1, 2), (2, 3)]), corrected)
    result = compare(_snap(rows, edges=original_edges), corrected)
    assert list(result.links.columns) == list(reference.links.columns)
    assert list(result.nodes.columns) == list(reference.nodes.columns)
    in_columns = ["in_" + key.removeprefix("qc_") for key in FEATURES]
    assert set(FEATURES) <= set(result.links.columns)
    assert set(in_columns) <= set(result.nodes.columns)
    if not original_edges:
        assert result.links[list(FEATURES)].isna().all().all()
        assert result.nodes[in_columns].isna().all().all()
        assert result.links[list(FEATURES)].dtypes.eq(np.float64).all()
    bare = compare(_snap(rows, edges=original_edges), corrected, features=False)
    assert not set(FEATURES) & set(bare.links.columns)
    assert not set(in_columns) & set(bare.nodes.columns)


# ------------------------------------------------------------ features


def test_features_join_every_link_value(original, corrected, monkeypatch):
    """New features are joined whatever their name; values that are not one per
    link are left out; a feature named like a label column is renamed."""
    real = compare_module.compute_link_scores

    def more_scores(snapshot, settings=None, *args, **kwargs):
        scores = real(snapshot, settings, *args, **kwargs)
        n = len(scores.edges)
        values = dict(scores.values)
        values["qc_new_feature"] = np.arange(n, dtype=float)
        values["qc_per_frame"] = np.zeros(n + 3)  # not per link
        values["status"] = np.ones(n)  # a link label's name
        values["qc_frame_range"] = np.ones(n)  # in_frame_range: a node label's name
        return LinkScores(edges=scores.edges, values=values)

    monkeypatch.setattr(compare_module, "compute_link_scores", more_scores)
    snapshot = TracksSnapshot.from_tracks(original)
    table = original_link_features(snapshot)
    assert "qc_new_feature" in table and "qc_per_frame" not in table
    for key in ("qc_rel_step", "qc_rel_step_z", "qc_ambiguity", "qc_score"):
        assert key in table, key
    result = compare(original, corrected)
    assert "qc_new_feature" in result.links and "in_new_feature" in result.nodes
    assert set(result.links["status"]) == {KEPT}
    assert (result.links["feature_status"] == 1.0).all()
    assert "in_feature_status" in result.nodes
    assert result.nodes["in_frame_range"].dtype == bool
    assert "in_feature_frame_range" in result.nodes
    assert "in_rel_step" in result.nodes and "in_ambiguity" in result.nodes


# ------------------------------------------------------------ thresholds


def _snap(rows, edges=(), sizes=None) -> TracksSnapshot:
    """Snapshot from (node_id, t, y, x) rows; diameter 10 in every frame."""
    rows = np.asarray(rows, dtype=float)
    return TracksSnapshot.from_arrays(
        node_ids=rows[:, 0].astype(int),
        times=rows[:, 1].astype(int),
        positions=rows[:, 2:],
        track_ids=rows[:, 0].astype(int),
        edges=edges,
        has_scale=True,
        sizes=sizes,
        default_diameter=10.0,
    )


@pytest.mark.parametrize(
    ("growth", "merged"),
    [(50.0, True), (40.0, False), (150.0, True), (160.0, False)],
)
def test_fragment_growth_tolerance(growth, merged):
    """Kept node 1 (size 100) next to deleted fragment 2 (size 100, 6 px away):
    merged when the growth lies within 0.5x-1.5x the fragment's size."""
    original = _snap([(1, 0, 0, 0), (2, 0, 0, 6)], sizes=[100.0, 100.0])
    corrected = _snap([(1, 0, 0, 3)], sizes=[100.0 + growth])
    result = compare(original, corrected, features=False)
    assert _node(result, 2)["fragment_merged"] == merged
    assert _node(result, 2)["merged_into"] == (1 if merged else -1)


def test_fragment_too_far():
    """A deleted node more than 1 diameter (10) from the grown node."""
    original = _snap([(1, 0, 0, 0), (2, 0, 0, 11)], sizes=[100.0, 100.0])
    corrected = _snap([(1, 0, 0, 3)], sizes=[200.0])
    result = compare(original, corrected, features=False)
    assert not _node(result, 2)["fragment_merged"]


def test_fragment_needs_same_frame():
    original = _snap([(1, 0, 0, 0), (2, 1, 0, 6)], sizes=[100.0, 100.0])
    corrected = _snap([(1, 0, 0, 3)], sizes=[200.0])
    result = compare(original, corrected, features=False)
    assert not _node(result, 2)["fragment_merged"]


def test_two_fragments_into_one():
    """Two fragments of 50 merged into node 1, which grew by 100."""
    original = _snap(
        [(1, 0, 0, 0), (2, 0, 0, 6), (3, 0, 6, 0)], sizes=[100.0, 50.0, 50.0]
    )
    corrected = _snap([(1, 0, 2, 2)], sizes=[200.0])
    result = compare(original, corrected, features=False)
    assert _flagged(result, "fragment_merged") == {2, 3}


@pytest.mark.parametrize(
    ("size", "shift", "resegmented"),
    [
        (100.0, 0.0, False),
        (120.0, 0.0, False),  # log2 1.2 = 0.26
        (125.0, 0.0, True),  # log2 1.25 = 0.32
        (80.0, 0.0, True),  # log2 0.8 = -0.32
        (100.0, 2.4, False),  # 0.24 diameters
        (100.0, 2.6, True),  # 0.26 diameters
    ],
)
def test_resegmented_thresholds(size, shift, resegmented):
    original = _snap([(1, 0, 0, 0)], sizes=[100.0])
    corrected = _snap([(1, 0, 0, shift)], sizes=[size])
    result = compare(original, corrected, features=False)
    assert _node(result, 1)["resegmented"] == resegmented


def test_split_needs_shrink_and_neighbour():
    """Node 1 shrank (log2 -1) with added node 9 within 1 D; node 2 shrank too
    little (log2 -0.26) for added node 8 next to it to count."""
    original = _snap([(1, 0, 0, 0), (2, 0, 50, 0)], sizes=[100.0, 100.0])
    corrected = _snap(
        [(1, 0, 0, 0), (2, 0, 50, 0), (9, 0, 0, 8), (8, 0, 50, 8)],
        sizes=[50.0, 120.0 / 1.44, 50.0, 30.0],
    )
    result = compare(original, corrected, features=False)
    assert _flagged(result, "split") == {1}
    assert _node(result, 9)["split_from"] == 1
    assert _node(result, 8)["split_from"] == -1


def test_settings_change_thresholds():
    original = _snap([(1, 0, 0, 0)], sizes=[100.0])
    corrected = _snap([(1, 0, 0, 0)], sizes=[120.0])
    loose = compare(original, corrected, features=False)
    strict = compare(
        original,
        corrected,
        features=False,
        settings=CompareSettings(resegment_log2=0.2),
    )
    assert not _node(loose, 1)["resegmented"]
    assert _node(strict, 1)["resegmented"]


def test_without_sizes():
    """No size feature: size labels are off, moves still count."""
    original = _snap([(1, 0, 0, 0), (2, 0, 0, 6), (3, 0, 40, 0)])
    corrected = _snap([(1, 0, 0, 3), (3, 0, 40, 0)])
    result = compare(original, corrected, features=False)
    assert _flagged(result, "resegmented") == {1}  # moved 0.3 D
    assert _flagged(result, "fragment_merged") == set()
    assert np.isnan(_node(result, 1)["size_log2"])


def test_id_in_other_frame_is_not_the_same_node():
    original = _snap([(1, 0, 0, 0), (2, 1, 0, 0)], edges=[(1, 2)])
    corrected = _snap([(1, 0, 0, 0), (2, 3, 0, 0)], edges=[(1, 2)])
    with pytest.warns(UserWarning, match="different frames"):
        result = compare(original, corrected, features=False)
    assert result.warnings == [
        (
            "1 node ids are in different frames in the two versions: treated as "
            "deleted and added nodes"
        )
    ]
    rows = result.nodes[result.nodes["node_id"] == 2]
    assert rows["status"].tolist() == [DELETED, ADDED]
    assert rows["t"].tolist() == [1, 3]
    assert sorted(result.links["status"]) == [ADDED, REMOVED]
    removed = result.links[result.links["status"] == REMOVED].iloc[0]
    assert removed["t_target"] == 1 and removed["endpoint_deleted"]


# ------------------------------------------------------------ invariants


def _edited(tracks: Tracks) -> Tracks:
    """Several edits at once."""
    track_id = tracks.get_nodes_attr([13], tracks.features.tracklet_key)[0]
    UserMergeNodes(tracks, [13, 41], track_ids=track_id)
    UserDeleteEdge(tracks, (22, 24))
    UserAddEdge(tracks, (30, 31))
    UserDeleteNodes(tracks, [3])
    return tracks


def _shuffled(snapshot: TracksSnapshot, seed: int) -> TracksSnapshot:
    rng = np.random.default_rng(seed)
    rows = rng.permutation(len(snapshot.node_ids))
    edges = snapshot.edges[rng.permutation(len(snapshot.edges))]
    return TracksSnapshot.from_arrays(
        snapshot.node_ids[rows],
        snapshot.times[rows],
        snapshot.positions[rows],
        snapshot.track_ids[rows],
        edges,
        has_scale=snapshot.has_scale,
        diameters=snapshot.diameters[rows],
        sizes=snapshot.sizes[rows],
        default_diameter=snapshot.default_diameter,
    )


def test_order_independent(original):
    snap_o = TracksSnapshot.from_tracks(original)
    snap_c = TracksSnapshot.from_tracks(_edited(make_tracks()))
    expected = compare(snap_o, snap_c)
    for seed in range(3):
        result = compare(_shuffled(snap_o, seed), _shuffled(snap_c, seed + 10))
        pd.testing.assert_frame_equal(result.links, expected.links)
        pd.testing.assert_frame_equal(result.nodes, expected.nodes)
    # every link and node of either version has exactly one row
    pairs = {tuple(e) for e in snap_o.edges.tolist()} | {
        tuple(e) for e in snap_c.edges.tolist()
    }
    assert len(expected.links) == len(pairs)
    ids = set(snap_o.node_ids.tolist()) | set(snap_c.node_ids.tolist())
    assert len(expected.nodes) == len(ids)
    assert expected.nodes["node_id"].is_unique


def test_edits_together(original):
    result = compare(original, _edited(make_tracks()))
    assert _flagged(result, "fragment_merged") == {41}
    assert _flagged(result, "division_removed") == {22}
    assert _flagged(result, "start_joined") == {31}
    assert _flagged(result, "end_extended") == {30}
    assert set(result.nodes.loc[result.nodes["status"] == DELETED, "node_id"]) == {
        3,
        41,
    }


def test_features_ignore_switches(original, corrected, monkeypatch):
    """Every feature is computed, whatever the session switched off; the other
    parameters are kept."""
    switches = [
        f.name
        for f in dataclasses.fields(ScoreSettings)
        if isinstance(getattr(ScoreSettings(), f.name), bool)
    ]
    assert {"step", "size", "swap", "rel_step", "ambiguity"} <= set(switches)
    off = dataclasses.replace(
        ScoreSettings(), window=5, neighbour=2.0, **dict.fromkeys(switches, False)
    )
    on = all_features_on(off)
    assert all(getattr(on, name) is True for name in switches)
    assert (on.window, on.neighbour, on.combine) == (5, 2.0, off.combine)
    used = []
    real = compare_module.compute_link_scores

    def spy(snapshot, settings=None, *args, **kwargs):
        used.append(settings)
        return real(snapshot, settings, *args, **kwargs)

    monkeypatch.setattr(compare_module, "compute_link_scores", spy)
    result = compare(original, corrected, score_settings=off)
    assert used == [on]
    assert _link(result, 2, 3)["qc_step"] == pytest.approx(2.0)
    for key in ("qc_step", "qc_rel_step", "qc_ambiguity"):
        assert result.links[key].notna().any(), key


# ------------------------------------------------------------ output


@pytest.mark.parametrize("suffix", [".parquet", ".csv"])
def test_save(original, corrected, tmp_path, suffix):
    UserDeleteEdge(corrected, (2, 3))
    result = compare(original, corrected)
    links_path, nodes_path = result.save(tmp_path / f"table{suffix}")
    assert links_path.name == f"table_links{suffix}"
    assert nodes_path.name == f"table_nodes{suffix}"
    read = pd.read_csv if suffix == ".csv" else pd.read_parquet
    links, nodes = read(links_path), read(nodes_path)
    assert len(links) == len(result.links) and len(nodes) == len(result.nodes)
    assert links.loc[links["unlinked"], ["source", "target"]].values.tolist() == [
        [2, 3]
    ]
    assert set(nodes["checked_by"].fillna("")) == {""}


def test_save_rejects_unknown_format(original, corrected, tmp_path):
    with pytest.raises(ValueError, match="parquet or .csv"):
        compare(original, corrected, features=False).save(tmp_path / "t.xlsx")


# ------------------------------------------------------------ frame window


def test_frame_window(original, corrected):
    """in_window: nodes by their frame, links by their target's; the summary
    counts only the window, unless asked not to."""
    UserDeleteEdge(corrected, (2, 3))  # 3: frame 2
    result = compare(original, corrected, frames=(3, 4))
    nodes, links = result.nodes, result.links
    assert result.frames == (3, 4) and result.window == (3, 4)
    assert (nodes["in_window"] == (nodes["in_frame_range"] & (nodes["t"] >= 3))).all()
    assert (
        links["in_window"] == (links["in_frame_range"] & (links["t_target"] >= 3))
    ).all()
    assert not _link(result, 2, 3)["in_window"]
    assert result.summary()["unlinked"] == 0
    assert result.summary(in_window=False)["unlinked"] == 1
    assert result.summary()["links_kept"] == int(
        ((links["status"] == KEPT) & links["in_window"]).sum()
    )
    # the whole movie: in_window is in_frame_range
    whole = compare(original, corrected)
    assert whole.frames is None
    assert (whole.nodes["in_window"] == whole.nodes["in_frame_range"]).all()
    assert whole.summary()["unlinked"] == 1
    # the versions are kept on the comparison
    assert isinstance(whole.original, TracksSnapshot)
    assert isinstance(whole.corrected, TracksSnapshot)


def test_frame_window_outside_the_movie(original, corrected):
    result = compare(original, corrected, frames=(50, 60))
    assert not result.nodes["in_window"].any() and result.window is None
    assert result.summary()["links_kept"] == 0


def test_tables_without_in_window(original, corrected):
    """Tables written before the frame window: in_frame_range is used."""
    result = compare(original, corrected)
    old = Comparison(
        links=result.links.drop(columns="in_window"),
        nodes=result.nodes.drop(columns="in_window"),
    )
    assert old.summary() == result.summary()
    assert old.window == result.window


@pytest.mark.parametrize("frames", [(3, 1), (1.5, 2), (1, 2, 3), (True, 2), "ab"])
def test_bad_frames(original, corrected, frames):
    with pytest.raises(ValueError):
        compare(original, corrected, frames=frames)


def test_check_and_stored_frames(tmp_path):
    from funtracks.import_export import export_to_geff

    from napari_track_edit.proofreading.compare import check_frames
    from napari_track_edit.proofreading.geff_meta import (
        read_frame_window as stored_frames,
    )
    from napari_track_edit.proofreading.geff_meta import write_frame_window

    assert check_frames(None) is None
    assert check_frames([2.0, 5]) == (2, 5)
    export_to_geff(make_tracks(), tmp_path / "g")
    geff = tmp_path / "g" / "tracks.geff"
    assert stored_frames(geff) is None
    write_frame_window(geff, (1, 3))
    assert stored_frames(geff) == (1, 3)
    assert stored_frames(tmp_path / "missing") is None
