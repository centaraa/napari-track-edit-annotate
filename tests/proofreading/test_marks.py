"""Tests for napari_track_edit.proofreading.marks: review marks on selected nodes
(starts, ends, nodes, divisions)."""

from __future__ import annotations

import pytest
from funtracks.data_model import Tracks
from funtracks.user_actions import UserAddEdge, UserDeleteEdge, UserDeleteNodes
from funtracks.utils.tracksdata_utils import create_empty_graph

from napari_track_edit.proofreading.marks import (
    DIVISION,
    END,
    KINDS,
    MARK_KEYS,
    NODE,
    START,
    _neighbours,
    apply_marks,
    confirmed_divisions,
    is_marked,
    mark_text,
    nothing_text,
    plan_all,
    plan_marks,
    skipped_text,
)
from napari_track_edit.proofreading.storage import (
    DIVISION_REVIEWED,
    END_REVIEWED,
    NODE_REVIEWED,
    QC_FEATURES,
    REVIEWED,
    START_REVIEWED,
    current_links,
    ensure_features,
    node_values,
)

#: (node, t): track A 1-2-3, 3 divides into 4 and 5, 4-6; a lone node 10; track B
#: 20-21, 21 divides into 22 and 23, 22 divides at once into 24 and 25.
NODES = [
    (1, 0),
    (2, 1),
    (3, 2),
    (4, 3),
    (5, 3),
    (6, 4),
    (10, 2),
    (20, 0),
    (21, 1),
    (22, 2),
    (23, 2),
    (24, 3),
    (25, 3),
]
EDGES = [
    (1, 2),
    (2, 3),
    (3, 4),
    (3, 5),
    (4, 6),
    (20, 21),
    (21, 22),
    (21, 23),
    (22, 24),
    (22, 25),
]
ALL = [n for n, _ in NODES]


@pytest.fixture
def tracks() -> Tracks:
    graph = create_empty_graph(node_attributes=["pos"], ndim=3)
    graph.bulk_add_nodes(
        nodes=[
            {"t": t, "pos": [10.0 + 7 * i, 10.0 + 3 * t], "solution": True}
            for i, (_, t) in enumerate(NODES)
        ],
        indices=[n for n, _ in NODES],
    )
    graph.bulk_add_edges(
        [{"source_id": s, "target_id": t, "solution": True} for s, t in EDGES]
    )
    graph._update_metadata(shape=(5, 200, 100))
    return Tracks(graph=graph, ndim=3, time_attr="t")


def test_division_reviewed_is_a_manual_bool_annotation():
    assert QC_FEATURES[DIVISION_REVIEWED] == ("node", "bool", False, True)
    assert MARK_KEYS == {
        START: START_REVIEWED,
        END: END_REVIEWED,
        NODE: NODE_REVIEWED,
        DIVISION: DIVISION_REVIEWED,
    }


def test_ensure_features_adds_division_reviewed(tracks):
    added = ensure_features(tracks)
    assert DIVISION_REVIEWED in added
    feature = tracks.features[DIVISION_REVIEWED]
    assert feature["manual_annotation"] is True
    assert feature["default_value"] is False
    assert node_values(tracks, ALL, DIVISION_REVIEWED) == [False] * len(ALL)


def test_neighbours_from_the_graph_and_from_the_links(tracks):
    nodes = [3, 4, 10, 21]
    from_graph = _neighbours(tracks, nodes)
    from_links = _neighbours(tracks, nodes, current_links(tracks))
    for a, b in zip(from_graph, from_links, strict=True):
        assert {k: sorted(v) for k, v in a.items()} == {
            k: sorted(v) for k, v in b.items()
        }
    parents, children = from_graph
    assert parents == {3: [2], 4: [3], 10: [], 21: [20]}
    assert sorted(children[3]) == [4, 5]
    assert _neighbours(tracks, []) == ({}, {})


def test_which_nodes_each_mark_applies_to(tracks):
    plans = plan_all(tracks, ALL)
    assert set(plans) == set(KINDS)
    assert set(plans[START].nodes) == {1, 10, 20}
    assert set(plans[END].nodes) == {5, 6, 10, 23, 24, 25}
    # any node: its segmentation and size
    assert plans[NODE].nodes == tuple(ALL)
    assert set(plans[DIVISION].nodes) == {3, 21, 22}
    assert set(plans[DIVISION].daughters) == {4, 5, 22, 23, 24, 25}
    for kind in KINDS:
        plan = plans[kind]
        assert plan.selected == len(ALL)
        assert plan.skipped == len(ALL) - _applicable(kind)
        assert plan.missing == 0
        assert plan == plan_marks(tracks, ALL, kind)


def _applicable(kind: str) -> int:
    """Selected nodes each kind applies to, for the full selection."""
    return {
        START: 3,
        END: 6,
        NODE: len(ALL),
        # every node but 1, 2, 6, 10, 20 is a dividing node or a daughter
        DIVISION: len(ALL) - 5,
    }[kind]


@pytest.mark.parametrize(
    ("selected", "mothers", "daughters", "skipped"),
    [
        ([3], [3], [4, 5], 0),  # the mother
        ([4], [3], [4, 5], 0),  # a daughter: its mother's division
        ([4, 5, 3], [3], [4, 5], 0),  # one division, counted once
        ([22], [22], [24, 25], 0),  # divides itself: its own division
        ([23], [21], [22, 23], 0),
        ([1, 2, 6, 10], [], [], 4),
        ([1, 4, 24], [3, 22], [4, 5, 24, 25], 1),
    ],
)
def test_division_from_mother_or_daughter(
    tracks, selected, mothers, daughters, skipped
):
    plan = plan_marks(tracks, selected, DIVISION)
    assert list(plan.nodes) == mothers
    assert sorted(plan.daughters) == daughters
    assert plan.skipped == skipped
    assert bool(plan) == bool(mothers)


def test_mark_and_unmark_starts(tracks):
    plan = plan_marks(tracks, [1, 2, 3, 10], START)
    assert plan.nodes == (1, 10)
    assert plan.skipped == 2
    assert not is_marked(tracks, plan)
    written = apply_marks(tracks, plan, True)
    assert written == {START_REVIEWED: [1, 10]}
    assert node_values(tracks, [1, 2, 10], START_REVIEWED) == [True, False, True]
    assert is_marked(tracks, plan)
    assert mark_text(plan, True) == (
        "2 track starts marked reviewed (qc_start_reviewed); 2 nodes skipped: they "
        "have a parent."
    )
    apply_marks(tracks, plan, False)
    assert node_values(tracks, [1, 10], START_REVIEWED) == [False, False]
    assert mark_text(plan, False) == (
        "2 track starts unmarked (qc_start_reviewed); 2 nodes skipped: they have a "
        "parent."
    )


def test_mark_texts_singular_and_without_skips(tracks):
    plan = plan_marks(tracks, [6], END)
    assert mark_text(plan, True) == "1 track end marked reviewed (qc_end_reviewed)."
    plan = plan_marks(tracks, [10, 4, 4], NODE)
    assert plan.nodes == (10, 4) and plan.skipped == 0
    assert mark_text(plan, True) == "2 nodes marked reviewed (qc_node_reviewed)."
    assert mark_text(plan_marks(tracks, [3], NODE), False) == (
        "1 node unmarked (qc_node_reviewed)."
    )
    plan = plan_marks(tracks, [1], END)
    assert not plan
    assert (
        nothing_text(plan) == "No track end selected; 1 node skipped: it has children."
    )


def test_mark_and_unmark_a_division(tracks):
    ensure_features(tracks)
    # a daughter link reviewed on its own before
    apply_marks(tracks, plan_marks(tracks, [5], END), True)
    tracks._set_nodes_attrs([5], {REVIEWED: [True]})
    plan = plan_marks(tracks, [4], DIVISION)
    assert not is_marked(tracks, plan)
    written = apply_marks(tracks, plan, True)
    assert written == {DIVISION_REVIEWED: [3], REVIEWED: [4, 5]}
    assert node_values(tracks, [3], DIVISION_REVIEWED) == [True]
    assert node_values(tracks, [4, 5], REVIEWED) == [True, True]
    assert is_marked(tracks, plan)
    assert mark_text(plan, True) == (
        "1 division marked reviewed (qc_division_reviewed on its mother, qc_reviewed "
        "on 2 daughters)."
    )
    # a daughter unmarked on its own: pressing again completes the division
    tracks._set_nodes_attrs([5], {REVIEWED: [False]})
    assert not is_marked(tracks, plan)
    apply_marks(tracks, plan, True)
    assert is_marked(tracks, plan)
    # unmarking clears both, also the daughter reviewed before
    apply_marks(tracks, plan, False)
    assert node_values(tracks, [3], DIVISION_REVIEWED) == [False]
    assert node_values(tracks, [4, 5], REVIEWED) == [False, False]
    assert mark_text(plan, False) == (
        "1 division unmarked (qc_division_reviewed cleared on its mother, "
        "qc_reviewed cleared on 2 daughters)."
    )
    # its end mark is a different flag and stays
    assert node_values(tracks, [5], END_REVIEWED) == [True]


def test_two_divisions_text(tracks):
    plan = plan_marks(tracks, [3, 23, 1], DIVISION)
    assert mark_text(plan, True) == (
        "2 divisions marked reviewed (qc_division_reviewed on the mothers, "
        "qc_reviewed on 4 daughters); 1 node skipped: it is neither a dividing "
        "node nor a daughter."
    )


def test_deleted_nodes_in_the_selection(tracks):
    UserDeleteNodes(tracks, [10])
    plan = plan_marks(tracks, [10, 1, 1], START)
    assert plan.nodes == (1,)
    assert plan.missing == 1
    assert plan.selected == 1
    assert skipped_text(plan) == "1 selected node no longer exists"
    plan = plan_marks(tracks, [10], START)
    assert not plan
    assert nothing_text(plan) == (
        "No track start selected; 1 selected node no longer exists."
    )
    # nothing selected, or a node that never existed
    empty = plan_marks(tracks, [], DIVISION)
    assert (empty.nodes, empty.skipped, empty.missing) == ((), 0, 0)
    unknown = plan_marks(tracks, [999], DIVISION)
    assert (unknown.nodes, unknown.skipped, unknown.missing) == ((), 0, 1)


def test_marks_follow_edits(tracks):
    """After a daughter link is cut, the division is gone and the daughter is a
    start: the plans follow the graph now."""
    UserDeleteEdge(tracks, (3, 5))
    assert not plan_marks(tracks, [3], DIVISION)
    assert plan_marks(tracks, [5], START).nodes == (5,)
    # "Node reviewed" does not depend on the links
    assert plan_marks(tracks, [4], NODE).nodes == (4,)


def test_confirmed_divisions(tracks):
    """A division counts as confirmed while its mother is flagged, it divides and
    every current daughter has qc_reviewed."""
    assert confirmed_divisions(tracks, [3, 21, 999]) == {3: False, 21: False}
    apply_marks(tracks, plan_marks(tracks, [3, 23], DIVISION), True)
    assert confirmed_divisions(tracks, [3, 21]) == {3: True, 21: True}
    # a daughter unmarked on its own: the mother's flag stays, the division opens
    tracks._set_nodes_attrs([5], {REVIEWED: [False]})
    assert node_values(tracks, [3], DIVISION_REVIEWED) == [True]
    assert confirmed_divisions(tracks, [3]) == {3: False}
    tracks._set_nodes_attrs([5], {REVIEWED: [True]})
    # a daughter relinked later (3 -> 10 instead of 3 -> 5), not reviewed: open
    # again, nothing cleared
    UserDeleteEdge(tracks, (3, 5))
    UserAddEdge(tracks, (3, 10))
    assert confirmed_divisions(tracks, [3], current_links(tracks)) == {3: False}
    assert node_values(tracks, [3], DIVISION_REVIEWED) == [True]
    tracks._set_nodes_attrs([10], {REVIEWED: [True]})
    assert confirmed_divisions(tracks, [3]) == {3: True}
    # no division any more (a daughter link cut): not confirmed
    UserDeleteEdge(tracks, (3, 10))
    assert confirmed_divisions(tracks, [3]) == {3: False}
