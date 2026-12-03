"""Tests for napari_track_edit.proofreading.recording: the net changes a person makes
to the tracks, as sent by Tracks.action_applied, so that an edit and its undo cancel."""

from __future__ import annotations

import numpy as np
import pytest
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
    UserUpdateNodesAttrs,
)
from funtracks.utils.tracksdata_utils import create_empty_graph
from tracksdata.nodes._mask import Mask

from napari_track_edit.proofreading.annotations import QC_NOTE, ensure_qc_features
from napari_track_edit.proofreading.recording import (
    ChangeTracker,
    is_structural,
    structural_keys,
)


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


class _Recorder:
    """Feeds every action of the tracks to a ChangeTracker, as the widget does.

    ``open_flag`` is the flag index the actions are attributed to.
    """

    def __init__(self, tracks: Tracks):
        self.tracker = ChangeTracker(tracks)
        self.open_flag: int | None = None
        self.actions: list = []
        self.returned: list[bool] = []
        tracks.action_applied.connect(self._on_action)

    def _on_action(self, action) -> None:
        self.actions.append(action)
        self.returned.append(self.tracker.apply(action, self.open_flag))

    def changes(self) -> dict[int, list[tuple[str, int | None]]]:
        return self.tracker.net_changes()

    def texts(self) -> dict[int, list[str]]:
        return {
            node: [text for text, _ in items] for node, items in self.changes().items()
        }


@pytest.fixture
def recorder(tracks) -> _Recorder:
    return _Recorder(tracks)


def _mask_action(node: int, bbox: list[int], added: bool, shape=None) -> UpdateNodeSeg:
    """An UpdateNodeSeg as funtracks sends it, without applying it to the tracks."""
    ndim = len(bbox) // 2
    if shape is None:
        shape = tuple(bbox[i + ndim] - bbox[i] for i in range(ndim))
    action = object.__new__(UpdateNodeSeg)
    action.node = node
    action.mask = Mask(np.ones(shape, dtype=bool), bbox=np.array(bbox, dtype=np.int64))
    action.added = added
    return action


# ---------------------------------------------------------------- structural


def test_structural_keys(tracks):
    keys = structural_keys(tracks)
    features = tracks.features
    assert keys == {features.time_key, features.tracklet_key, "pos"}
    assert None not in keys


def test_is_structural(tracks):
    def bare(cls, **attrs):
        action = object.__new__(cls)
        for key, value in attrs.items():
            setattr(action, key, value)
        return action

    for cls in (
        AddEdge,
        DeleteEdge,
        AddNode,
        DeleteNode,
        UpdateNodeSeg,
        UpdateTrackIDs,
    ):
        assert is_structural(tracks, bare(cls))
    assert is_structural(tracks, bare(UpdateNodeAttrs, new_attrs={"pos": [1, 2]}))
    time_key = tracks.features.time_key
    assert is_structural(tracks, bare(UpdateNodeAttrs, new_attrs={time_key: 1}))
    assert not is_structural(tracks, bare(UpdateNodeAttrs, new_attrs={QC_NOTE: "a"}))
    assert not is_structural(tracks, object())


def test_annotation_edit_is_not_recorded(tracks, recorder):
    ensure_qc_features(tracks)
    UserUpdateNodesAttrs(tracks=tracks, nodes=[3], attrs={QC_NOTE: ["a"]})

    assert recorder.actions
    assert not any(is_structural(tracks, a) for a in recorder.actions)
    assert recorder.returned == [False] * len(recorder.actions)
    assert recorder.changes() == {}


# ---------------------------------------------------------------- links


def test_delete_edge(tracks, recorder):
    UserDeleteEdge(tracks, (2, 3))

    assert {type(a) for a in recorder.actions} == {DeleteEdge, UpdateTrackIDs}
    # track id changes follow from the link change: not reported on their own
    assert recorder.texts() == {2: ["removed link 2→3"], 3: ["removed link 2→3"]}
    assert all(type(node) is int for node in recorder.changes())
    for action, returned in zip(recorder.actions, recorder.returned, strict=True):
        assert returned == isinstance(action, DeleteEdge)


def test_track_id_change_is_not_reported(tracks, recorder):
    # funtracks protects the track id, so build the action without applying it
    action = object.__new__(UpdateTrackIDs)
    action.start_node = 6
    assert not recorder.tracker.apply(action, open_flag=1)
    assert recorder.changes() == {}


def test_delete_and_add_edge_by_hand_cancel(tracks, recorder):
    UserDeleteEdge(tracks, (6, 7))
    assert recorder.texts() == {6: ["removed link 6→7"], 7: ["removed link 6→7"]}

    UserAddEdge(tracks, (6, 7))

    assert recorder.changes() == {}
    assert recorder.tracker.edges == {(6, 7): 0}


def test_add_edge(tracks, recorder):
    UserDeleteEdge(tracks, (2, 3))
    recorder.tracker = ChangeTracker(tracks)  # start after the deletion

    UserAddEdge(tracks, (2, 3))

    assert recorder.texts() == {2: ["added link 2→3"], 3: ["added link 2→3"]}


def test_undo_and_redo_delete_edge(tracks, recorder):
    UserDeleteEdge(tracks, (2, 3))
    removed = {2: ["removed link 2→3"], 3: ["removed link 2→3"]}
    assert recorder.texts() == removed

    assert tracks.undo()
    assert tracks.graph_solution.has_edge(2, 3)
    assert recorder.changes() == {}

    assert tracks.redo()
    assert recorder.texts() == removed

    assert tracks.undo()
    assert recorder.changes() == {}


def test_undo_add_edge(tracks, recorder):
    UserDeleteEdge(tracks, (2, 3))
    UserAddEdge(tracks, (2, 3))
    assert tracks.undo()  # the link is gone again
    assert recorder.texts() == {2: ["removed link 2→3"], 3: ["removed link 2→3"]}
    assert tracks.undo()
    assert recorder.changes() == {}


# ---------------------------------------------------------------- nodes


def test_delete_nodes_and_undo(tracks, recorder):
    UserDeleteNodes(tracks, [4])

    assert {type(a) for a in recorder.actions} == {DeleteEdge, DeleteNode}
    assert recorder.texts() == {
        3: ["removed link 3→4"],
        4: ["removed link 3→4", "deleted node 4"],
    }

    assert tracks.undo()
    assert tracks.graph_solution.has_node(4)
    assert recorder.changes() == {}

    assert tracks.redo()
    assert recorder.texts()[4] == ["removed link 3→4", "deleted node 4"]


def test_delete_two_nodes_and_undo(tracks, recorder):
    UserDeleteNodes(tracks, [2, 3])
    assert set(recorder.changes()) == {1, 2, 3, 4}
    assert tracks.undo()
    assert recorder.changes() == {}


def test_add_node_and_undo(tracks, recorder):
    track_key = tracks.features.tracklet_key
    attrs = {"t": 2, "pos": [90.0, 90.0], track_key: 99}

    UserAddNode(tracks, node=100, attributes=attrs)

    assert recorder.texts() == {100: ["added node 100"]}
    assert tracks.undo()
    assert recorder.changes() == {}


# ---------------------------------------------------------------- positions


def _move(tracks: Tracks, node: int, position: list[float]) -> None:
    UserUpdateNodesAttrs(tracks=tracks, nodes=[node], attrs={"pos": [position]})


def test_move_node(tracks, recorder):
    _move(tracks, 3, [12.0, 14.0])

    assert [type(a) for a in recorder.actions] == [UpdateNodeAttrs]
    assert recorder.returned == [True]
    assert recorder.texts() == {3: ["moved"]}
    # the value before the first change is kept
    assert recorder.tracker.attrs_before[3]["pos"] == pytest.approx([10.0, 12.0])


def test_move_node_and_undo(tracks, recorder):
    _move(tracks, 3, [12.0, 14.0])
    _move(tracks, 3, [15.0, 14.0])

    assert tracks.undo()
    assert recorder.texts() == {3: ["moved"]}
    assert tracks.undo()
    assert recorder.changes() == {}

    assert tracks.redo()
    assert recorder.texts() == {3: ["moved"]}


def test_move_node_back_by_hand(tracks, recorder):
    _move(tracks, 3, [12.0, 14.0])
    _move(tracks, 3, [10.0, 12.0])  # where it was
    assert recorder.changes() == {}


def test_move_below_tolerance(tracks, recorder):
    recorder.tracker.tolerance = 0.01
    _move(tracks, 3, [10.0, 12.001])
    assert recorder.changes() == {}
    _move(tracks, 3, [10.0, 12.1])
    assert recorder.texts() == {3: ["moved"]}


def test_moved_then_deleted_node(tracks, recorder):
    _move(tracks, 4, [12.0, 14.0])
    UserDeleteNodes(tracks, [4])
    # the deletion is what is left of the changes to node 4
    assert recorder.texts()[4] == ["removed link 3→4", "deleted node 4"]


# ---------------------------------------------------------------- masks


def test_mask_voxels_cancel():
    tracker = ChangeTracker(tracks=None)
    # paint a 2 x 3 block and erase it again
    assert tracker.apply(_mask_action(5, [10, 20, 12, 23], added=True))
    assert sum(tracker.masks[5].values()) == 6
    assert (10, 20) in tracker.masks[5]
    assert (11, 22) in tracker.masks[5]
    assert tracker.net_changes() == {5: [("edited mask", None)]}

    assert tracker.apply(_mask_action(5, [10, 20, 12, 23], added=False))
    assert tracker.masks[5] == {}
    assert tracker.net_changes() == {}


def test_mask_partial_erase_is_a_change():
    tracker = ChangeTracker(tracks=None)
    tracker.apply(_mask_action(5, [10, 20, 12, 23], added=True))
    # erase one row of it: three voxels are left painted
    tracker.apply(_mask_action(5, [10, 20, 11, 23], added=False))
    assert dict(tracker.masks[5]) == {(11, 20): 1, (11, 21): 1, (11, 22): 1}
    assert tracker.net_changes() == {5: [("edited mask", None)]}

    # erasing voxels that were there before: negative counts are changes too
    tracker = ChangeTracker(tracks=None)
    tracker.apply(_mask_action(6, [0, 0, 1, 1], added=False))
    assert dict(tracker.masks[6]) == {(0, 0): -1}
    assert tracker.net_changes() == {6: [("edited mask", None)]}


def test_mask_voxels_3d():
    tracker = ChangeTracker(tracks=None)
    tracker.apply(_mask_action(2, [1, 2, 3, 3, 4, 5], added=True))
    assert sum(tracker.masks[2].values()) == 8
    assert (2, 3, 4) in tracker.masks[2]
    tracker.apply(_mask_action(2, [1, 2, 3, 3, 4, 5], added=False))
    assert tracker.net_changes() == {}


def test_mask_of_added_node_is_not_reported_twice():
    tracker = ChangeTracker(tracks=None)
    tracker.nodes[7] = 1  # added during proofreading
    tracker.apply(_mask_action(7, [0, 0, 2, 2], added=True))
    assert tracker.net_changes() == {7: [("added node 7", None)]}


def _bare(cls, node: int):
    action = object.__new__(cls)
    action.node = node
    return action


def test_mask_of_deleted_node_is_not_reported():
    # a node that was there before is painted on and then deleted: the deletion
    # is the net change
    tracker = ChangeTracker(tracks=None)
    tracker.apply(_mask_action(7, [0, 0, 2, 2], added=True))
    tracker.apply(_bare(DeleteNode, 7))
    assert tracker.net_changes() == {7: [("deleted node 7", None)]}


@pytest.mark.xfail(
    reason=(
        "recording.py:171 ChangeTracker.net_changes reports 'edited mask' for a node "
        "whose add and delete cancelled out (nodes count 0) but that was painted on "
        "in between: the node no longer exists, yet the change is attributed to the "
        "open flag, which the widget then marks 'corrected'"
    ),
    strict=True,
)
def test_added_painted_and_deleted_node_is_no_change():
    # a new node is painted (AddNode), painted on more (UpdateNodeSeg) and deleted
    # again (funtracks deletes a node without an UpdateNodeSeg)
    tracker = ChangeTracker(tracks=None)
    tracker.apply(_bare(AddNode, 100), open_flag=0)
    tracker.apply(_mask_action(100, [0, 0, 2, 2], added=True), open_flag=0)
    tracker.apply(_bare(DeleteNode, 100), open_flag=0)
    assert tracker.net_changes() == {}


# ---------------------------------------------------------------- attribution


def test_attribution_to_open_flag(tracks, recorder):
    recorder.open_flag = 2
    UserDeleteEdge(tracks, (2, 3))
    recorder.open_flag = None
    _move(tracks, 6, [60.0, 20.0])

    assert recorder.changes() == {
        2: [("removed link 2→3", 2)],
        3: [("removed link 2→3", 2)],
        6: [("moved", None)],
    }


def test_attribution_stays_with_first_flag(tracks, recorder):
    recorder.open_flag = 0
    _move(tracks, 3, [12.0, 14.0])
    recorder.open_flag = 1
    _move(tracks, 3, [13.0, 14.0])
    assert recorder.changes() == {3: [("moved", 0)]}


def test_attribution_after_undo_and_redo(tracks, recorder):
    recorder.open_flag = 4
    UserDeleteEdge(tracks, (6, 7))
    tracks.undo()
    recorder.open_flag = None
    tracks.redo()
    # the link was first changed while flag 4 was open
    assert recorder.changes()[6] == [("removed link 6→7", 4)]


def test_changes_before_tracker_are_not_seen(tracks):
    UserDeleteEdge(tracks, (2, 3))
    recorder = _Recorder(tracks)
    assert recorder.changes() == {}
    tracks.undo()  # undoing an edit made before: an added link
    assert recorder.texts() == {2: ["added link 2→3"], 3: ["added link 2→3"]}
