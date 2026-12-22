"""Tests for napari_track_edit.proofreading.storage: link scores and review results as
features of the tracks, and the original links (qc_parent0) as ground truth."""

from __future__ import annotations

import math

import numpy as np
import pytest
import tracksdata as td
from funtracks.actions import (
    AddEdge,
    AddNode,
    DeleteEdge,
    DeleteNode,
    UpdateNodeAttrs,
    UpdateNodeSeg,
    UpdateTrackIDs,
)
from funtracks.data_model import Tracks
from funtracks.user_actions import (
    UserAddEdge,
    UserAddNode,
    UserDeleteEdge,
    UserDeleteNodes,
)
from funtracks.utils.tracksdata_utils import create_empty_graph

from napari_track_edit.proofreading import (
    FEATURES,
    LinkScores,
    TracksSnapshot,
    compute_link_scores,
)
from napari_track_edit.proofreading.scores import SCORE, STEP, STEP_Z
from napari_track_edit.proofreading.storage import (
    CHANGED,
    INTERESTING,
    KEPT,
    NEW,
    NEW_NODE,
    NO_PARENT,
    NODE_FEATURES,
    NOTE,
    PARENT0,
    QC_FEATURES,
    REVIEWED,
    SEVERAL_PARENTS,
    UNRECORDED,
    _edge_arrays,
    _pair_index,
    ensure_features,
    existing_links,
    existing_nodes,
    fix_defaults,
    is_structural,
    link_status,
    node_key,
    node_values,
    parents_of,
    set_baseline,
    set_nodes,
    write_edge_scores,
    write_link_scores,
    write_node_scores,
)

ALL_NODES = list(range(1, 9))
ALL_EDGES = [(1, 2), (2, 3), (3, 4), (5, 6), (6, 7), (7, 8)]


@pytest.fixture
def tracks() -> Tracks:
    """Two straight 2D tracks of 4 frames each: nodes 1-4 at y=10, 5-8 at y=60."""
    graph = create_empty_graph(node_attributes=["pos"], ndim=3)
    nodes, indices, edges = [], [], []
    node_id = 1
    for y in (10.0, 60.0):
        for t in range(4):
            nodes.append({"t": t, "pos": [y, 10.0 + t], "solution": True})
            indices.append(node_id)
            if t > 0:
                edges.append(
                    {"source_id": node_id - 1, "target_id": node_id, "solution": True}
                )
            node_id += 1
    graph.bulk_add_nodes(nodes=nodes, indices=indices)
    graph.bulk_add_edges(edges)
    graph._update_metadata(shape=(4, 100, 100))
    return Tracks(graph=graph, ndim=3, time_attr="t")


def _values(tracks: Tracks, key: str, nodes=None) -> dict[int, object]:
    nodes = ALL_NODES if nodes is None else list(nodes)
    return dict(zip(nodes, tracks.get_nodes_attr(nodes, key), strict=True))


def _edge_values(tracks: Tracks, key: str, edges=None) -> dict[tuple, float]:
    edges = ALL_EDGES if edges is None else list(edges)
    return {edge: tracks.get_edge_attr(edge, key) for edge in edges}


def _scores(edges, offset: float = 0.0) -> LinkScores:
    """Made-up scores: link k gets k + 1 + offset for every feature (times 10 for
    the second feature, and so on), so every value is different."""
    edges = np.array(edges, dtype=np.int64).reshape(-1, 2)
    base = np.arange(1, len(edges) + 1, dtype=float) + offset
    return LinkScores(
        edges=edges, values={f: base * 10**i for i, f in enumerate(FEATURES)}
    )


def _written(result) -> dict[str, dict[int, float]]:
    """write_link_scores' (nodes, values) as {node attribute: {node: value}}."""
    nodes, values = result
    return {
        key: dict(
            zip(np.asarray(nodes).tolist(), np.asarray(column).tolist(), strict=True)
        )
        for key, column in values.items()
    }


def _n_undo(tracks: Tracks) -> int:
    return len(tracks.action_history.undo_stack)


def _add_node(tracks: Tracks, node: int = 100, t: int = 2) -> None:
    attrs = {"t": t, "pos": [90.0, 90.0], tracks.features.tracklet_key: 99}
    UserAddNode(tracks, node=node, attributes=attrs)


# ------------------------------------------------------------ features


def test_node_key():
    assert node_key(STEP_Z) == "qc_in_step_z"
    assert node_key(SCORE) == "qc_in_score"
    assert [node_key(f) for f in NODE_FEATURES] == [
        "qc_in_step",
        "qc_in_step_z",
        "qc_in_size_ratio",
        "qc_in_size_z",
        "qc_in_swap",
        "qc_in_rel_step",
        "qc_in_rel_step_z",
        "qc_in_ambiguity",
        "qc_in_track_size",
        "qc_in_div_size_sum",
        "qc_in_div_sep_min",
        "qc_in_score",
    ]
    assert set(NODE_FEATURES) <= set(FEATURES)
    # classifier-only features are edge attributes only (main-thread write cost)
    assert set(FEATURES) - set(NODE_FEATURES) == {
        "qc_size_vs_segment",
        "qc_div_children",
        "qc_div_size_asym",
        "qc_div_sep_max",
        "qc_div_cycle",
        "qc_skip",
    }


def test_qc_features():
    for feature in FEATURES:
        assert QC_FEATURES[feature][:2] == ("edge", "float")
        if feature in NODE_FEATURES:
            assert QC_FEATURES[node_key(feature)][:2] == ("node", "float")
        else:
            assert node_key(feature) not in QC_FEATURES
    assert QC_FEATURES[PARENT0] == ("node", "int", NEW_NODE, False)
    assert QC_FEATURES[REVIEWED] == ("node", "bool", False, True)
    assert QC_FEATURES[INTERESTING] == ("node", "bool", False, True)
    assert QC_FEATURES[NOTE] == ("node", "str", "", True)
    assert all(key.startswith("qc_") for key in QC_FEATURES)


def test_ensure_features(tracks):
    added = ensure_features(tracks)

    # qc_parent0 only comes with a baseline
    assert added == [key for key in QC_FEATURES if key != PARENT0]
    assert PARENT0 not in tracks.features
    assert "qc_parents0" not in QC_FEATURES
    for key, (feature_type, value_type, _default, manual) in QC_FEATURES.items():
        if key == PARENT0:
            continue
        feature = tracks.features[key]
        assert feature["feature_type"] == feature_type
        assert feature["value_type"] == value_type
        assert feature.get("manual_annotation", False) == manual
    nodes_default = _values(tracks, REVIEWED)
    assert not any(nodes_default.values())
    assert all(math.isnan(v) for v in _values(tracks, node_key(SCORE)).values())
    assert all(math.isnan(v) for v in _edge_values(tracks, SCORE).values())
    # the second time: nothing to add
    assert ensure_features(tracks) == []
    # nothing in the undo history
    assert _n_undo(tracks) == 0


def test_ensure_features_keeps_existing(tracks):
    tracks.add_feature(
        REVIEWED,
        {
            "feature_type": "node",
            "value_type": "bool",
            "num_values": 1,
            "display_name": "Reviewed by me",
            "default_value": False,
        },
    )
    added = ensure_features(tracks)
    assert REVIEWED not in added
    assert tracks.features[REVIEWED]["display_name"] == "Reviewed by me"


def test_existing_nodes(tracks):
    UserDeleteNodes(tracks, [3])
    assert existing_nodes(tracks, [4, 3, 1, 4, np.int64(1), 99]) == [4, 1]
    assert existing_nodes(tracks, []) == []


def test_set_nodes_and_node_values(tracks):
    # without the features: their defaults
    assert node_values(tracks, [1, 2], REVIEWED) == [False, False]
    assert node_values(tracks, [1], PARENT0) == [NEW_NODE]
    assert node_values(tracks, [1], NOTE) == [""]

    UserDeleteNodes(tracks, [3])
    written = set_nodes(tracks, [2, 3, 4, 2], REVIEWED, True)

    assert written == [2, 4]
    assert _values(tracks, REVIEWED, [1, 2, 4]) == {1: False, 2: True, 4: True}
    assert node_values(tracks, [4, 1], REVIEWED) == [True, False]
    set_nodes(tracks, [5], NOTE, "look µ")
    assert node_values(tracks, [5], NOTE) == ["look µ"]
    assert _n_undo(tracks) == 1  # the deletion only


# ------------------------------------------------------------ baseline


def test_parents_of_all(tracks):
    assert parents_of(tracks) == {
        1: NO_PARENT,
        2: 1,
        3: 2,
        4: 3,
        5: NO_PARENT,
        6: 5,
        7: 6,
        8: 7,
    }
    UserDeleteEdge(tracks, (2, 3))
    assert parents_of(tracks)[3] == NO_PARENT


def test_parents_of(tracks):
    assert parents_of(tracks, [3, 1, 99]) == {3: 2, 1: NO_PARENT}
    assert parents_of(tracks, []) == {}
    UserDeleteNodes(tracks, [3])
    assert parents_of(tracks, [3, 4]) == {4: parents_of(tracks)[4]}
    assert 3 not in parents_of(tracks)


def test_parents_of_without_edges():
    graph = create_empty_graph(node_attributes=["pos"], ndim=3)
    graph.bulk_add_nodes(
        nodes=[{"t": 0, "pos": [1.0, 1.0], "solution": True}], indices=[7]
    )
    graph._update_metadata(shape=(1, 10, 10))
    tracks = Tracks(graph=graph, ndim=3, time_attr="t")
    assert parents_of(tracks) == {7: NO_PARENT}
    assert set_baseline(tracks)
    assert tracks.get_node_attr(7, PARENT0) == NO_PARENT


def test_baseline_written_once_and_kept(tracks):
    assert set_baseline(tracks) is True
    expected = {1: -1, 2: 1, 3: 2, 4: 3, 5: -1, 6: 5, 7: 6, 8: 7}
    assert _values(tracks, PARENT0) == expected
    assert tracks.features[PARENT0]["value_type"] == "int"
    assert _n_undo(tracks) == 0

    UserDeleteEdge(tracks, (2, 3))
    # the second call is a no-op: the original parent stays
    assert set_baseline(tracks) is False
    assert _values(tracks, PARENT0) == expected
    assert link_status(tracks, [3]) == {3: CHANGED}


def test_baseline_recorded_after_annotations_were_added_first(tracks):
    # e.g. the widget's Reviewed/Interesting buttons before the first run
    set_nodes(tracks, [1], INTERESTING, True)
    assert PARENT0 not in tracks.features

    assert set_baseline(tracks) is True

    assert _values(tracks, PARENT0, [1, 2, 3]) == {1: -1, 2: 1, 3: 2}
    assert PARENT0 in tracks.features
    assert tracks.features[PARENT0]["feature_type"] == "node"
    UserDeleteEdge(tracks, (2, 3))
    assert link_status(tracks, [3]) == {3: CHANGED}


def test_baseline_from_snapshot(tracks):
    snapshot = TracksSnapshot.from_tracks(tracks)
    # edits after the snapshot (during a run) are not part of the original
    UserDeleteEdge(tracks, (2, 3))
    UserDeleteNodes(tracks, [8])
    _add_node(tracks)

    assert set_baseline(tracks, snapshot) is True

    nodes = [1, 2, 3, 4, 5, 6, 7, 100]
    assert _values(tracks, PARENT0, nodes) == {
        1: -1,
        2: 1,
        3: 2,
        4: 3,
        5: -1,
        6: 5,
        7: 6,
        100: NEW_NODE,
    }
    assert link_status(tracks) == {
        **dict.fromkeys([1, 2, 4, 5, 6, 7], KEPT),
        3: CHANGED,
        100: NEW,
    }
    # a later snapshot changes nothing
    assert set_baseline(tracks, TracksSnapshot.from_tracks(tracks)) is False
    assert tracks.get_node_attr(3, PARENT0) == 2


def test_new_nodes_get_new_node(tracks):
    set_baseline(tracks)
    _add_node(tracks)
    assert tracks.get_node_attr(100, PARENT0) == NEW_NODE
    assert link_status(tracks, [100]) == {100: NEW}


# ------------------------------------------------------------ link status


def test_link_status_without_baseline(tracks):
    assert link_status(tracks) == {}
    assert link_status(tracks, [1, 2]) == {}


def test_link_status_kept(tracks):
    set_baseline(tracks)
    assert link_status(tracks) == dict.fromkeys(ALL_NODES, KEPT)
    # given nodes: deleted ones and repeats left out
    assert link_status(tracks, [3, 3, 99, np.int64(5)]) == {3: KEPT, 5: KEPT}
    assert link_status(tracks, []) == {}


def test_link_status_delete_edge_undo_redo(tracks):
    set_baseline(tracks)

    UserDeleteEdge(tracks, (2, 3))
    status = link_status(tracks)
    assert status[3] == CHANGED
    assert {n for n, s in status.items() if s != KEPT} == {3}

    assert tracks.undo()
    assert link_status(tracks) == dict.fromkeys(ALL_NODES, KEPT)

    assert tracks.redo()
    assert link_status(tracks)[3] == CHANGED

    # adding the link back by hand is the original link again
    UserAddEdge(tracks, (2, 3))
    assert link_status(tracks) == dict.fromkeys(ALL_NODES, KEPT)


def test_link_status_other_parent(tracks):
    set_baseline(tracks)
    UserDeleteEdge(tracks, (2, 3))
    UserDeleteEdge(tracks, (6, 7))
    UserAddEdge(tracks, (2, 7))

    status = link_status(tracks)
    assert {n for n, s in status.items() if s == CHANGED} == {3, 7}

    for _ in range(3):
        assert tracks.undo()
    assert link_status(tracks) == dict.fromkeys(ALL_NODES, KEPT)
    for _ in range(3):
        assert tracks.redo()
    assert {n for n, s in link_status(tracks).items() if s == CHANGED} == {3, 7}


def test_link_status_parent_where_there_was_none(tracks):
    UserDeleteEdge(tracks, (5, 6))
    set_baseline(tracks)
    assert tracks.get_node_attr(6, PARENT0) == NO_PARENT
    assert link_status(tracks, [6]) == {6: KEPT}

    UserAddEdge(tracks, (5, 6))
    assert link_status(tracks, [6]) == {6: CHANGED}


def test_link_status_delete_nodes_undo(tracks):
    set_baseline(tracks)

    UserDeleteNodes(tracks, [3])
    status = link_status(tracks)
    # the deleted node is left out; its child lost its original parent
    assert 3 not in status
    assert status[4] == CHANGED
    assert link_status(tracks, [3, 4]) == {4: CHANGED}

    assert tracks.undo()
    assert link_status(tracks) == dict.fromkeys(ALL_NODES, KEPT)
    assert tracks.redo()
    assert 3 not in link_status(tracks)


def test_link_status_new_node_and_undo(tracks):
    set_baseline(tracks)
    _add_node(tracks)
    assert link_status(tracks)[100] == NEW
    assert tracks.undo()
    assert 100 not in link_status(tracks)
    assert tracks.redo()
    assert link_status(tracks)[100] == NEW


def test_link_status_with_given_parents(tracks):
    set_baseline(tracks)
    parents = parents_of(tracks)
    parents[3] = 7
    assert link_status(tracks, [3, 4], parents) == {3: CHANGED, 4: KEPT}


# ------------------------------------------------------------ writing scores


def test_write_link_scores(tracks):
    set_baseline(tracks)
    scores = _scores(ALL_EDGES)

    nodes, values = write_link_scores(tracks, scores)
    written = _written((nodes, values))

    assert sorted(nodes.tolist()) == [2, 3, 4, 6, 7, 8]
    for i, feature in enumerate(FEATURES):
        expected = {edge: (k + 1) * 10**i for k, edge in enumerate(ALL_EDGES)}
        assert _edge_values(tracks, feature) == pytest.approx(expected)
        if feature not in NODE_FEATURES:
            assert node_key(feature) not in written
            continue
        node_expected = {t: v for (_, t), v in expected.items()}
        assert _values(tracks, node_key(feature), node_expected) == pytest.approx(
            node_expected
        )
        assert written[node_key(feature)] == pytest.approx(node_expected)
    # roots have no incoming link: NaN
    assert math.isnan(tracks.get_node_attr(1, node_key(STEP)))
    assert set(written) == {node_key(f) for f in NODE_FEATURES}
    assert _n_undo(tracks) == 0


def test_write_link_scores_link_gone_since_the_snapshot(tracks):
    """A link deleted after it was scored (e.g. while the scoring ran): no edge to
    write to, but it is the node's original link, so the node gets its qc_in_*."""
    set_baseline(tracks)
    scores = _scores(ALL_EDGES)
    UserDeleteEdge(tracks, (2, 3))

    written = _written(write_link_scores(tracks, scores))

    assert tracks.get_node_attr(3, node_key(STEP)) == pytest.approx(2.0)
    assert written[node_key(STEP)][3] == pytest.approx(2.0)
    assert tracks.get_edge_attr((3, 4), STEP) == pytest.approx(3.0)
    assert tracks.get_node_attr(4, node_key(STEP)) == pytest.approx(3.0)


def test_changed_node_keeps_original_link_values(tracks):
    set_baseline(tracks)
    write_link_scores(tracks, _scores(ALL_EDGES))
    original = _values(tracks, node_key(STEP), [3, 7])
    assert original == pytest.approx({3: 2.0, 7: 5.0})

    UserDeleteEdge(tracks, (2, 3))
    UserDeleteEdge(tracks, (6, 7))
    UserAddEdge(tracks, (2, 7))
    new_edges = [(1, 2), (2, 7), (3, 4), (5, 6), (7, 8)]
    written = _written(write_link_scores(tracks, _scores(new_edges, offset=100.0)))

    # the new link has its scores on the edge ...
    assert tracks.get_edge_attr((2, 7), STEP) == pytest.approx(102.0)
    # ... but node 7 keeps the scores of its original link 6->7
    assert _values(tracks, node_key(STEP), [3, 7]) == pytest.approx(original)
    assert 7 not in written[node_key(STEP)]
    # kept links get the new values
    assert tracks.get_node_attr(4, node_key(STEP)) == pytest.approx(103.0)
    assert written[node_key(STEP)] == pytest.approx(
        {2: 101.0, 4: 103.0, 6: 104.0, 8: 105.0}
    )

    # undo: the original links are back, and get the values of a new run again
    for _ in range(3):
        assert tracks.undo()
    write_link_scores(tracks, _scores(ALL_EDGES, offset=200.0))
    assert _values(tracks, node_key(STEP), [3, 7]) == pytest.approx(
        {3: 202.0, 7: 205.0}
    )


def test_write_link_scores_new_node(tracks):
    set_baseline(tracks)
    _add_node(tracks, node=100, t=2)
    # link the new node into track 1: 2 -> 100 instead of 2 -> 3
    UserDeleteEdge(tracks, (2, 3))
    UserAddEdge(tracks, (2, 100))

    written = _written(write_link_scores(tracks, _scores([(1, 2), (2, 100)])))

    # the user's link to a new node is scored on the edge, but the node gets no
    # qc_in_*: it had no original link
    assert tracks.get_edge_attr((2, 100), STEP) == pytest.approx(2.0)
    assert math.isnan(tracks.get_node_attr(100, node_key(STEP)))
    assert written[node_key(STEP)] == pytest.approx({2: 1.0})


def test_write_link_scores_from_a_run(tracks):
    set_baseline(tracks)
    snapshot = TracksSnapshot.from_tracks(tracks)
    scores = compute_link_scores(snapshot)
    write_link_scores(tracks, scores)
    # straight tracks: one pixel per frame
    assert _edge_values(tracks, STEP) == pytest.approx(dict.fromkeys(ALL_EDGES, 1.0))
    assert _values(tracks, node_key(STEP), [2, 3, 4, 6, 7, 8]) == pytest.approx(
        dict.fromkeys([2, 3, 4, 6, 7, 8], 1.0)
    )


def test_write_empty_scores_adds_features(tracks):
    empty = LinkScores(edges=np.zeros((0, 2), dtype=np.int64))
    nodes, values = write_link_scores(tracks, empty)
    assert len(nodes) == 0
    assert values == {}
    assert all(key in tracks.features for key in QC_FEATURES if key != PARENT0)


def test_write_link_scores_none_left(tracks):
    set_baseline(tracks)
    UserDeleteEdge(tracks, (2, 3))
    UserAddEdge(tracks, (6, 3))
    # neither link is its target's original one (3's was 2 -> 3, 7's 6 -> 7)
    nodes, values = write_link_scores(tracks, _scores([(6, 3), (2, 7)]))
    assert len(nodes) == 0
    assert values == {}


def test_write_link_scores_without_edges(tracks):
    set_baseline(tracks)
    for edge in ALL_EDGES:
        UserDeleteEdge(tracks, edge)
    nodes, _ = write_link_scores(tracks, _scores([(1, 2), (9, 2)]))
    # no edge to write to; node 2 still gets the values of its original link
    assert nodes.tolist() == [2]
    assert tracks.get_node_attr(2, node_key(STEP)) == pytest.approx(1.0)


def test_writes_are_outside_undo_history(tracks):
    set_baseline(tracks)
    UserDeleteEdge(tracks, (2, 3))
    write_link_scores(tracks, _scores([(1, 2), (3, 4)]))
    set_nodes(tracks, [4], REVIEWED, True)

    assert _n_undo(tracks) == 1
    # undo undoes the user's own edit
    assert tracks.undo()
    assert tracks.graph_solution.has_edge(2, 3)
    assert tracks.get_node_attr(4, REVIEWED)


# ------------------------------------------------------------ edge arrays


def _edge_triples(ids, sources, targets) -> set[tuple[int, int, int]]:
    return set(zip(ids.tolist(), sources.tolist(), targets.tolist(), strict=True))


def _edge_attrs_triples(tracks: Tracks) -> set[tuple[int, int, int]]:
    keys = td.DEFAULT_ATTR_KEYS
    df = tracks.graph_solution.edge_attrs(
        attr_keys=[keys.EDGE_ID, keys.EDGE_SOURCE, keys.EDGE_TARGET]
    )
    return _edge_triples(
        df[keys.EDGE_ID].to_numpy(),
        df[keys.EDGE_SOURCE].to_numpy(),
        df[keys.EDGE_TARGET].to_numpy(),
    )


def test_edge_arrays_fast_path_equals_edge_attrs(tracks, monkeypatch):
    # edits change the order of the edges
    UserDeleteEdge(tracks, (2, 3))
    UserDeleteEdge(tracks, (6, 7))
    UserAddEdge(tracks, (2, 7))
    graph = tracks.graph_solution
    calls = []
    original = type(graph).edge_attrs
    monkeypatch.setattr(
        type(graph),
        "edge_attrs",
        lambda self, *a, **k: calls.append(1) or original(self, *a, **k),
    )

    ids, sources, targets = _edge_arrays(tracks)

    assert calls == []  # the fast path
    assert ids.dtype == np.int64
    assert len(ids) == len(sources) == len(targets) == 5
    monkeypatch.undo()
    assert _edge_triples(ids, sources, targets) == _edge_attrs_triples(tracks)


def test_edge_arrays_fallback_when_ids_do_not_match(tracks, monkeypatch):
    graph = tracks.graph_solution
    expected = _edge_attrs_triples(tracks)
    calls = []
    original = type(graph).edge_attrs
    monkeypatch.setattr(
        type(graph),
        "edge_attrs",
        lambda self, *a, **k: calls.append(1) or original(self, *a, **k),
    )
    monkeypatch.setattr(type(graph), "edge_id", lambda self, s, t: -12345)

    ids, sources, targets = _edge_arrays(tracks)

    assert calls == [1]
    assert _edge_triples(ids, sources, targets) == expected


def test_edge_arrays_fallback_when_edge_id_fails(tracks, monkeypatch):
    graph = tracks.graph_solution

    def fail(self, s, t):
        raise RuntimeError("no edge id")

    monkeypatch.setattr(type(graph), "edge_id", fail)
    ids, sources, targets = _edge_arrays(tracks)
    monkeypatch.undo()
    assert _edge_triples(ids, sources, targets) == _edge_attrs_triples(tracks)


def test_edge_arrays_without_edges(tracks):
    for edge in ALL_EDGES:
        UserDeleteEdge(tracks, edge)
    ids, sources, targets = _edge_arrays(tracks)
    assert len(ids) == len(sources) == len(targets) == 0


def test_write_link_scores_uses_fallback(tracks, monkeypatch):
    set_baseline(tracks)
    graph = tracks.graph_solution
    monkeypatch.setattr(type(graph), "edge_id", lambda self, s, t: -12345)
    write_link_scores(tracks, _scores(ALL_EDGES))
    monkeypatch.undo()
    assert _edge_values(tracks, STEP) == pytest.approx(
        {edge: k + 1 for k, edge in enumerate(ALL_EDGES)}
    )


# ------------------------------------------------------------ is_structural


def _bare(cls, **attrs):
    """An action object without applying it."""
    action = object.__new__(cls)
    for key, value in attrs.items():
        setattr(action, key, value)
    return action


def test_is_structural(tracks):
    for cls in (
        AddEdge,
        DeleteEdge,
        AddNode,
        DeleteNode,
        UpdateNodeSeg,
        UpdateTrackIDs,
    ):
        assert is_structural(tracks, _bare(cls))
    features = tracks.features
    assert is_structural(tracks, _bare(UpdateNodeAttrs, new_attrs={"pos": [1, 2]}))
    assert is_structural(
        tracks, _bare(UpdateNodeAttrs, new_attrs={features.time_key: 1})
    )
    assert is_structural(
        tracks, _bare(UpdateNodeAttrs, new_attrs={features.tracklet_key: 3})
    )
    assert not is_structural(tracks, _bare(UpdateNodeAttrs, new_attrs={NOTE: "a"}))
    assert not is_structural(
        tracks, _bare(UpdateNodeAttrs, new_attrs={REVIEWED: True, "area": 3.0})
    )
    # anything else counts as structural, to be safe
    assert is_structural(tracks, object())


def test_pair_index_with_huge_ids():
    big = 2**40
    reference = np.array([[big, big + 1], [big + 1, big + 2], [3, 4]])
    query = np.array([[big + 1, big + 2], [big, big + 2], [3, 4], [4, 3]])
    assert _pair_index(query, reference).tolist() == [1, -1, 2, -1]
    assert _pair_index(query[:0], reference).tolist() == []
    assert _pair_index(query, reference[:0]).tolist() == [-1] * 4


# ------------------------------------------------------------ geff


def _write_and_read(tracks: Tracks, path) -> Tracks:
    from funtracks.import_export import import_from_geff

    from napari_track_edit.import_export.geff_io import write_geff_over

    write_geff_over(tracks, path)
    return import_from_geff(path)


def test_geff_round_trip(tracks, tmp_path):
    set_baseline(tracks)
    UserDeleteEdge(tracks, (6, 7))
    write_link_scores(
        tracks, _scores([(1, 2), (2, 3), (3, 4), (5, 6), (7, 8)], offset=0.5)
    )
    set_nodes(tracks, [2, 4], REVIEWED, True)
    set_nodes(tracks, [5], INTERESTING, True)
    set_nodes(tracks, [3], NOTE, "split? µm → ok")

    loaded = _write_and_read(tracks, tmp_path / "tracks.geff")

    for key, (feature_type, _, _, manual) in QC_FEATURES.items():
        assert key in loaded.features, key
        assert loaded.features[key]["feature_type"] == feature_type
        assert bool(loaded.features[key].get("manual_annotation", False)) == manual
    edges = [(1, 2), (2, 3), (3, 4), (5, 6), (7, 8)]
    for feature in FEATURES:
        assert _edge_values(loaded, feature, edges) == pytest.approx(
            _edge_values(tracks, feature, edges)
        )
        if feature not in NODE_FEATURES:
            continue
        key = node_key(feature)
        assert _values(loaded, key) == pytest.approx(_values(tracks, key), nan_ok=True)
    assert _values(loaded, PARENT0) == {
        1: -1,
        2: 1,
        3: 2,
        4: 3,
        5: -1,
        6: 5,
        7: 6,
        8: 7,
    }
    assert {n: bool(v) for n, v in _values(loaded, REVIEWED).items()} == {
        n: n in (2, 4) for n in ALL_NODES
    }
    assert {n: bool(v) for n, v in _values(loaded, INTERESTING).items()} == {
        n: n == 5 for n in ALL_NODES
    }
    assert loaded.get_node_attr(3, NOTE) == "split? µm → ok"
    assert loaded.get_node_attr(4, NOTE) == ""

    # the ground truth survives: 7 lost its original link
    assert link_status(loaded) == {n: CHANGED if n == 7 else KEPT for n in ALL_NODES}
    # the baseline is not written again, and nothing needs adding
    assert set_baseline(loaded) is False
    assert ensure_features(loaded) == []
    assert _values(loaded, PARENT0)[7] == 6


def test_new_nodes_after_geff_reload(tracks, tmp_path):
    set_baseline(tracks)
    loaded = _write_and_read(tracks, tmp_path / "tracks.geff")
    # the next run (set_baseline) makes nodes added from then on new
    assert set_baseline(loaded) is False

    _add_node(loaded)

    assert loaded.get_node_attr(100, PARENT0) == NEW_NODE
    assert link_status(loaded, [100]) == {100: NEW}


def test_fix_defaults_after_geff_reload(tracks, tmp_path):
    set_baseline(tracks)
    write_link_scores(tracks, _scores(ALL_EDGES))
    loaded = _write_and_read(tracks, tmp_path / "tracks.geff")

    fix_defaults(loaded)

    for key, (_, _, default, _) in QC_FEATURES.items():
        got = loaded.features[key]["default_value"]
        if isinstance(default, float) and math.isnan(default):
            assert math.isnan(got), key
        else:
            assert got == default, key
    _add_node(loaded)
    assert loaded.get_node_attr(100, PARENT0) == NEW_NODE
    assert math.isnan(loaded.get_node_attr(100, node_key(STEP)))
    assert loaded.get_node_attr(100, REVIEWED) in (False, 0)
    # a new link has no scores yet
    UserDeleteEdge(loaded, (2, 3))
    UserAddEdge(loaded, (2, 100))
    assert math.isnan(loaded.get_edge_attr((2, 100), STEP))
    # twice is fine
    fix_defaults(loaded)
    assert loaded.features[PARENT0]["default_value"] == NEW_NODE


def test_fix_defaults_without_qc_features(tracks):
    fix_defaults(tracks)
    assert not any(key in tracks.features for key in QC_FEATURES)


# ------------------------------------------------------------ writing only changes


def _count_edge_writes(tracks, monkeypatch) -> list[int]:
    """Record how many edges each update_edge_attrs call writes."""
    calls: list[int] = []
    graph = tracks.graph_full
    original = graph.update_edge_attrs

    def counting(*args, **kwargs):
        calls.append(len(kwargs["edge_ids"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(graph, "update_edge_attrs", counting)
    return calls


def test_write_edge_scores_writes_only_changed_links(tracks, monkeypatch):
    """Regression: a live update after an edit wrote every link's six attributes;
    now only the links whose values differ from what is in the graph."""
    calls = _count_edge_writes(tracks, monkeypatch)
    scores = _scores(ALL_EDGES)
    in_graph = write_edge_scores(tracks, scores)
    assert calls == [len(ALL_EDGES)]

    changed = LinkScores(
        edges=scores.edges.copy(),
        values={k: v.copy() for k, v in scores.values.items()},
    )
    changed.values[STEP][1] = 99.0  # link (2, 3)
    in_graph = write_edge_scores(tracks, changed, previous=in_graph)
    assert calls[-1] == 1
    assert tracks.get_edge_attr((2, 3), STEP) == pytest.approx(99.0)
    # nothing changed: nothing written
    write_edge_scores(tracks, changed, previous=in_graph)
    assert len(calls) == 2


def test_write_edge_scores_rewrites_links_that_were_gone(tracks, monkeypatch):
    """A link deleted and restored by undo is written again, even with the same
    values: what the graph holds for it is not known."""
    scores = _scores(ALL_EDGES)
    in_graph = write_edge_scores(tracks, scores)
    UserDeleteEdge(tracks, (2, 3))
    in_graph = write_edge_scores(tracks, scores, previous=in_graph)
    assert (2, 3) not in {tuple(e) for e in in_graph.edges.tolist()}
    assert tracks.undo()
    calls = _count_edge_writes(tracks, monkeypatch)
    write_edge_scores(tracks, scores, previous=in_graph)
    assert calls == [1]
    assert tracks.get_edge_attr((2, 3), STEP) == pytest.approx(2.0)


def test_write_node_scores_only_original_links(tracks):
    """qc_in_* only where the scored link's source is the node's qc_parent0."""
    set_baseline(tracks)
    UserDeleteEdge(tracks, (6, 7))
    UserAddEdge(tracks, (2, 7))
    nodes, _ = write_node_scores(tracks, _scores([(1, 2), (2, 7), (6, 7)]))
    # (2, 7) is a user's link, (6, 7) the original one of node 7 (gone now)
    assert sorted(nodes.tolist()) == [2, 7]
    assert tracks.get_node_attr(7, node_key(STEP)) == pytest.approx(3.0)
    # no baseline: nothing
    fresh = _scores([(1, 2)])
    del tracks.features[PARENT0]
    assert len(write_node_scores(tracks, fresh)[0]) == 0


# ------------------------------------------------------------ gaps


def test_edge_arrays_fallback_when_counts_differ(tracks, monkeypatch):
    """edge_ids() and edge_list() of different lengths: the slow path."""
    graph = tracks.graph_solution
    expected = _edge_attrs_triples(tracks)
    original = type(graph).edge_ids
    monkeypatch.setattr(type(graph), "edge_ids", lambda self: original(self)[:-1])

    ids, sources, targets = _edge_arrays(tracks)

    assert _edge_triples(ids, sources, targets) == expected


def test_baseline_from_snapshot_whose_nodes_are_all_gone(tracks):
    """Every node of the run's snapshot deleted meanwhile: the column is added, but
    there is nothing to record; nodes made since are new (-2)."""
    snapshot = TracksSnapshot.from_tracks(tracks)
    UserDeleteNodes(tracks, ALL_NODES)
    _add_node(tracks, node=100)

    assert set_baseline(tracks, snapshot)

    assert PARENT0 in tracks.features
    assert tracks.get_node_attr(100, PARENT0) == NEW_NODE
    assert link_status(tracks) == {100: NEW}


def test_index_in_empty():
    from napari_track_edit.proofreading.storage import _index_in

    assert _index_in(np.array([], dtype=np.int64), np.array([1, 2])).tolist() == []
    assert _index_in(np.array([1, 2]), np.array([], dtype=np.int64)).tolist() == [
        -1,
        -1,
    ]
    assert _index_in(np.array([5, 2, 9]), np.array([2, 5])).tolist() == [1, 0, -1]


def test_write_link_scores_without_nodes(tracks):
    """nodes=False (a live update): only the links, the nodes' qc_in_* untouched."""
    set_baseline(tracks)
    nodes, values = write_link_scores(tracks, _scores(ALL_EDGES), nodes=False)

    assert len(nodes) == 0
    assert values == {}
    assert _edge_values(tracks, STEP)[(2, 3)] == pytest.approx(2.0)
    assert all(math.isnan(v) for v in _values(tracks, node_key(STEP)).values())


def test_set_nodes_only_deleted_nodes(tracks):
    """Nodes that no longer exist are skipped; with none left nothing is written,
    but the columns are there."""
    UserDeleteNodes(tracks, [3])
    assert set_nodes(tracks, [3, 999], REVIEWED, True) == []
    assert REVIEWED in tracks.features
    assert not any(_values(tracks, REVIEWED, [1, 2, 4]).values())


def test_node_values_default_without_feature(tracks):
    assert NOTE not in tracks.features
    assert node_values(tracks, [1, 2], NOTE) == ["", ""]
    assert node_values(tracks, [1], PARENT0) == [NEW_NODE]
    assert math.isnan(node_values(tracks, [1], node_key(STEP))[0])


# ------------------------------------------------------------------ merges


def _merge_tracks() -> Tracks:
    """1 -> 2 and 3 -> 4 merge into 5 -> 6; 7 -> 8 on its own. Built directly with
    tracksdata: funtracks refuses a second parent, but a loaded graph can have one."""
    times = {1: 0, 2: 1, 3: 0, 4: 1, 5: 2, 6: 3, 7: 0, 8: 1}
    graph = create_empty_graph(node_attributes=["pos"], ndim=3)
    graph.bulk_add_nodes(
        nodes=[
            {"t": t, "pos": [float(n), float(n)], "solution": True}
            for n, t in times.items()
        ],
        indices=list(times),
    )
    graph.bulk_add_edges(
        [
            {"source_id": s, "target_id": t, "solution": True}
            for s, t in [(1, 2), (2, 5), (3, 4), (4, 5), (5, 6), (7, 8)]
        ]
    )
    graph._update_metadata(shape=(4, 20, 20))
    return Tracks(graph=graph, ndim=3, time_attr="t")


def test_parents_of_a_merge_node_are_several_not_one_picked():
    tracks = _merge_tracks()
    assert parents_of(tracks) == {
        1: NO_PARENT,
        2: 1,
        3: NO_PARENT,
        4: 3,
        5: SEVERAL_PARENTS,
        6: 5,
        7: NO_PARENT,
        8: 7,
    }
    assert parents_of(tracks, [5, 6]) == {5: SEVERAL_PARENTS, 6: 5}


@pytest.mark.parametrize("from_snapshot", [True, False])
def test_baseline_of_a_merge_node_and_its_status(from_snapshot):
    """The merge node's qc_parent0 is SEVERAL_PARENTS, from the snapshot or the
    graph. Which parents it had is not recorded: while it has several, its status
    is "unrecorded"; one of them removed is a change."""
    tracks = _merge_tracks()
    snapshot = TracksSnapshot.from_tracks(tracks) if from_snapshot else None
    assert set_baseline(tracks, snapshot)
    assert _values(tracks, PARENT0, [5, 6, 2]) == {5: SEVERAL_PARENTS, 6: 5, 2: 1}
    assert "qc_parents0" not in tracks.features
    status = link_status(tracks)
    assert status[5] == UNRECORDED
    assert set(status.values()) == {KEPT, UNRECORDED}
    tracks.graph_solution.remove_edge(2, 5)
    status = link_status(tracks)
    assert status[5] == CHANGED
    assert status[6] == KEPT
    # another node of frame 1 instead: several parents again, which ones is unknown
    tracks.graph_solution.add_edge(8, 5, {"solution": True})
    assert link_status(tracks, [5]) == {5: UNRECORDED}


def test_a_second_parent_is_a_change():
    tracks = _merge_tracks()
    tracks.graph_solution.remove_edge(4, 5)
    set_baseline(tracks)
    assert _values(tracks, PARENT0, [5]) == {5: 2}
    tracks.graph_solution.add_edge(4, 5, {"solution": True})
    assert link_status(tracks, [5]) == {5: CHANGED}


def test_qc_in_not_written_for_a_merge_node():
    """A merge node has no single original link: its qc_in_* stay NaN, while both
    links into it keep their scores as edge attributes."""
    tracks = _merge_tracks()
    snapshot = TracksSnapshot.from_tracks(tracks)
    set_baseline(tracks, snapshot)
    scores = compute_link_scores(snapshot)
    nodes, _ = write_link_scores(tracks, scores)
    assert 5 not in nodes.tolist()
    assert set(nodes.tolist()) == {2, 4, 6, 8}
    assert math.isnan(_values(tracks, node_key(STEP), [5])[5])
    edges = _edge_values(tracks, STEP, [(2, 5), (4, 5)])
    assert all(np.isfinite(v) for v in edges.values())


def test_existing_links_by_set_membership():
    tracks = _merge_tracks()
    links = [(2, 5), (4, 5), (5, 6), (1, 5), (6, 5), (99, 100)]
    assert existing_links(tracks, links).tolist() == [
        True,
        True,
        True,
        False,
        False,
        False,
    ]
    assert existing_links(tracks, []).shape == (0,)
    tracks.graph_solution.remove_edge(2, 5)
    assert existing_links(tracks, [(2, 5), (4, 5)]).tolist() == [False, True]


def test_merge_baseline_survives_a_geff_round_trip(tmp_path):
    tracks = _merge_tracks()
    set_baseline(tracks, TracksSnapshot.from_tracks(tracks))
    loaded = _write_and_read(tracks, tmp_path / "merge.geff")
    assert _values(loaded, PARENT0, [5, 6]) == {5: SEVERAL_PARENTS, 6: 5}
    assert link_status(loaded, [5]) == {5: UNRECORDED}
    loaded.graph_solution.remove_edge(4, 5)
    assert link_status(loaded, [5]) == {5: CHANGED}
