"""Tests for the ProofreadingWidget: running checks in the background, stepping
through the flags and recording what the user did as qc_* node features.

Outcomes are written from the net changes the user makes after a run, once the edit is
done (a QTimer with 0 delay), so the tests wait a moment (qtbot.wait) after each edit.
"""

from __future__ import annotations

import math
import threading

import pytest
from funtracks.data_model import Tracks
from funtracks.user_actions import (
    UserAddEdge,
    UserDeleteEdge,
    UserDeleteNodes,
    UserUpdateNodesAttrs,
)
from funtracks.utils.tracksdata_utils import create_empty_graph
from qtpy.QtCore import Qt

from napari_track_edit.application_menus import proofreading_widget
from napari_track_edit.application_menus.proofreading_widget import (
    _OUTCOME,
    _REASON,
    COLUMNS,
    ProofreadingWidget,
)
from napari_track_edit.data_views.views_coordinator.groups import CollectionWidget
from napari_track_edit.data_views.views_coordinator.tracks_viewer import TracksViewer
from napari_track_edit.proofreading import Flag, Proofreader, TracksSnapshot
from napari_track_edit.proofreading.annotations import (
    ACCEPTED,
    CORRECTED,
    MISSED,
    QC_FEATURES,
    QC_INTERESTING,
    QC_NOTE,
    QC_OUTCOME,
    QC_SCORE,
    ensure_qc_features,
    write_outcome,
)
from napari_track_edit.proofreading.base import check_stop

N_FRAMES = 11
# x positions per frame (1 px/frame, y fixed per track)
JUMP_BACK_XS = [10, 11, 12, 13, 14, 34, 16, 17, 18, 19, 20]  # out at frame 5, back
STEP_XS = [10, 11, 12, 13, 14, 45, 46, 47, 48, 49, 50]  # 31 px further from frame 5

# The two flags of _tracks_with_jumps with voxel size 1 and diameter 10 px:
STEP_ANCHOR, STEP_EDGE = 17, (16, 17)
JUMP_BACK_ANCHOR, JUMP_BACK_NODES = 6, (5, 6, 7)
UNFLAGGED_EDGE = (1, 2)
WAIT = 50  # ms for the deferred label update


def _tracks_with_jumps(scale=None) -> Tracks:
    """2D tracks (no segmentation) with two tracks far apart that each have one jump.

    Track at y=20: out 20 px at frame 5 and back at frame 6 (nodes 1-11).
    Track at y=80: a 31 px step at frame 5 that never returns (nodes 12-22).
    With voxel size 1 and a diameter of 10 px (shortest jump 0.5 × 10 = 5 px) that is
    two Jump flags and no Close tracks flag: the step (nodes 16, 17, anchor 17) and
    the jump-and-back (nodes 5, 6, 7, anchor 6).
    """
    graph = create_empty_graph(node_attributes=["pos"], ndim=3)
    nodes, indices, edges = [], [], []
    node_id = 1
    for y, xs in ((20.0, JUMP_BACK_XS), (80.0, STEP_XS)):
        for t, x in enumerate(xs):
            nodes.append({"t": t, "pos": [y, float(x)], "solution": True})
            indices.append(node_id)
            if t > 0:
                edges.append(
                    {"source_id": node_id - 1, "target_id": node_id, "solution": True}
                )
            node_id += 1
    graph.bulk_add_nodes(nodes=nodes, indices=indices)
    graph.bulk_add_edges(edges)
    graph._update_metadata(shape=(N_FRAMES, 100, 100))
    return Tracks(graph=graph, ndim=3, time_attr="t", scale=scale)


def _add_num_pixels(tracks: Tracks, value: float) -> None:
    """Give every node a num_pixels feature with this value."""
    tracks.add_feature(
        "num_pixels",
        {
            "feature_type": "node",
            "value_type": "float",
            "num_values": 1,
            "display_name": "num_pixels",
            "default_value": 0.0,
        },
    )
    nodes = [int(n) for n in tracks.graph_solution.node_ids()]
    tracks._set_nodes_attrs(nodes, {"num_pixels": [value] * len(nodes)})


def _make_widget(make_napari_viewer, qtbot, tracks: Tracks | None):
    viewer = make_napari_viewer()
    tracks_viewer = TracksViewer.get_instance(viewer)
    if tracks is not None:
        tracks_viewer.update_tracks(tracks, name="tracks")
    widget = ProofreadingWidget(viewer)
    qtbot.addWidget(widget)
    return widget, tracks_viewer


def _pixel_units(widget) -> None:
    """Voxel size 1 and a diameter of 10 px everywhere: distances in pixels."""
    for spin in widget.voxel_spins:
        spin.setValue(1.0)
    widget.per_frame.setChecked(False)
    widget.diameter.setValue(10.0)


@pytest.fixture
def widget_with_tracks(make_napari_viewer, qtbot):
    widget, tracks_viewer = _make_widget(
        make_napari_viewer, qtbot, _tracks_with_jumps()
    )
    _pixel_units(widget)
    return widget, tracks_viewer


@pytest.fixture
def after_run(widget_with_tracks, qtbot):
    """A widget after a finished run: the two flags, recording on."""
    widget, tracks_viewer = widget_with_tracks
    _run(widget, qtbot)
    assert len(widget.flags) == 2
    return widget, tracks_viewer, tracks_viewer.tracks


def _run(widget, qtbot) -> None:
    widget.run()
    qtbot.waitUntil(lambda: not widget.running, timeout=10000)


def _selected_row(widget) -> int | None:
    rows = widget.table.selectionModel().selectedRows()
    return rows[0].row() if rows else None


def _row_of(widget, flag: Flag) -> int:
    """Table row that shows a flag."""
    rows = [r for r in range(widget.table.rowCount()) if widget.flag_at_row(r) == flag]
    assert len(rows) == 1
    return rows[0]


def _flag_with_anchor(widget, anchor: int) -> Flag:
    (flag,) = [flag for flag in widget.flags if flag.anchor_nodes == (anchor,)]
    return flag


def _outcome(widget, anchor: int) -> str:
    """Outcome shown in the table for the flag with this anchor node."""
    return widget.outcome_at_row(_row_of(widget, _flag_with_anchor(widget, anchor)))


def _select_flag(widget, anchor: int) -> None:
    widget.table.selectRow(_row_of(widget, _flag_with_anchor(widget, anchor)))


def _label(tracks: Tracks, node: int) -> tuple[str, str]:
    return tracks.get_node_attr(node, QC_OUTCOME), tracks.get_node_attr(node, QC_NOTE)


def _attr(tracks: Tracks, nodes, key: str) -> dict[int, object]:
    nodes = list(nodes)
    return dict(zip(nodes, tracks.get_nodes_attr(nodes, key), strict=True))


def _decided_nodes(tracks: Tracks) -> dict[int, str]:
    """All nodes with an outcome."""
    if QC_OUTCOME not in tracks.features:
        return {}
    nodes = [int(n) for n in tracks.graph_solution.node_ids()]
    return {n: v for n, v in _attr(tracks, nodes, QC_OUTCOME).items() if v}


def _edit(qtbot, action, *args, **kwargs) -> None:
    """Make an edit and let the deferred label update run."""
    action(*args, **kwargs)
    qtbot.wait(WAIT)


def _undo(qtbot, tracks: Tracks) -> None:
    assert tracks.undo()
    qtbot.wait(WAIT)


def _redo(qtbot, tracks: Tracks) -> None:
    assert tracks.redo()
    qtbot.wait(WAIT)


STEP_NOTE = "Jump: removed link 16→17"


# ------------------------------------------------------------------ voxel size


def test_voxel_size_2d_without_scale(make_napari_viewer, qtbot):
    widget, _ = _make_widget(make_napari_viewer, qtbot, _tracks_with_jumps())
    z, y, x = widget.voxel_spins
    assert z.isHidden()
    assert not y.isHidden()
    assert not x.isHidden()
    assert all(spin.isEnabled() for spin in widget.voxel_spins)
    assert widget.voxel_label.text() == "Voxel size (y, x)"
    assert widget.voxel_size() == pytest.approx((0.26, 0.26))

    y.setValue(0.5)
    x.setValue(0.25)
    assert widget.voxel_size() == pytest.approx((0.5, 0.25))


def test_voxel_size_3d(
    make_napari_viewer, qtbot, solution_tracks_3d_without_segmentation
):
    widget, _ = _make_widget(
        make_napari_viewer, qtbot, solution_tracks_3d_without_segmentation
    )
    assert not any(spin.isHidden() for spin in widget.voxel_spins)
    assert all(spin.isEnabled() for spin in widget.voxel_spins)
    assert widget.voxel_label.text() == "Voxel size (z, y, x)"
    assert widget.voxel_size() == pytest.approx((1.0, 0.26, 0.26))


def test_voxel_size_without_tracks(make_napari_viewer, qtbot):
    widget, _ = _make_widget(make_napari_viewer, qtbot, None)
    assert widget.voxel_label.text() == "Voxel size (z, y, x)"
    assert not any(spin.isHidden() for spin in widget.voxel_spins)
    assert widget.voxel_size() == pytest.approx((1.0, 0.26, 0.26))


def test_voxel_size_from_scale(make_napari_viewer, qtbot):
    widget, tracks_viewer = _make_widget(
        make_napari_viewer, qtbot, _tracks_with_jumps(scale=[1.0, 2.0, 3.0])
    )
    _, y, x = widget.voxel_spins
    assert not any(spin.isEnabled() for spin in widget.voxel_spins)
    assert (y.value(), x.value()) == pytest.approx((2.0, 3.0))
    assert widget.voxel_size() == pytest.approx((2.0, 3.0))
    assert widget.voxel_label.text() == "Voxel size (y, x)"
    assert widget.voxel_label.toolTip() == "The voxel size of the tracks."

    # tracks without a scale: the boxes can be edited again
    tracks_viewer.update_tracks(_tracks_with_jumps(), name="other")
    assert all(spin.isEnabled() for spin in widget.voxel_spins)
    y.setValue(0.5)
    assert widget.voxel_size()[0] == pytest.approx(0.5)


@pytest.mark.parametrize("typed", [None, 0.5])
def test_voxel_size_of_user_comes_back_after_scaled_tracks(
    make_napari_viewer, qtbot, typed
):
    widget, tracks_viewer = _make_widget(
        make_napari_viewer, qtbot, _tracks_with_jumps()
    )
    if typed is not None:
        widget.voxel_spins[1].setValue(typed)
    expected = (typed or 0.26, 0.26)

    tracks_viewer.update_tracks(_tracks_with_jumps(scale=[1.0, 2.0, 3.0]), name="s")
    assert widget.voxel_size() == pytest.approx((2.0, 3.0))
    tracks_viewer.update_tracks(_tracks_with_jumps(), name="plain")

    assert widget.voxel_size() == pytest.approx(expected)


def test_voxel_size_of_user_comes_back_3d(
    make_napari_viewer, qtbot, graph_3d_without_segmentation
):
    widget, tracks_viewer = _make_widget(
        make_napari_viewer,
        qtbot,
        Tracks(graph=graph_3d_without_segmentation, ndim=4, time_attr="t"),
    )
    widget.voxel_spins[0].setValue(2.0)

    scaled = Tracks(
        graph=graph_3d_without_segmentation.filter().subgraph().detach(),
        ndim=4,
        time_attr="t",
        scale=[1.0, 3.0, 0.5, 0.5],
    )
    tracks_viewer.update_tracks(scaled, name="scaled")
    assert widget.voxel_size() == pytest.approx((3.0, 0.5, 0.5))
    assert [spin.value() for spin in widget.voxel_spins] == pytest.approx(
        [3.0, 0.5, 0.5]
    )
    # 2D tracks next: the z box keeps the user's value too
    tracks_viewer.update_tracks(_tracks_with_jumps(), name="plain 2d")
    assert widget.voxel_spins[0].value() == pytest.approx(2.0)
    assert widget.voxel_size() == pytest.approx((0.26, 0.26))


def test_default_voxel_size_scales_distances(make_napari_viewer, qtbot):
    widget, _ = _make_widget(make_napari_viewer, qtbot, _tracks_with_jumps())
    widget.per_frame.setChecked(False)
    widget.diameter.setValue(10.0)
    # 20 and 31 px at 0.26 µm/px are 5.2 and 8.1 µm: still over 0.5 × 10 µm
    _run(widget, qtbot)
    assert len(widget.flags) == 2
    assert "8.1 µm" in _flag_with_anchor(widget, STEP_ANCHOR).reason

    # at 0.1 µm/px both are under 5 µm
    for spin in widget.voxel_spins:
        spin.setValue(0.1)
    _run(widget, qtbot)
    assert widget.flags == []


# ------------------------------------------------------------------ diameter


def test_diameter_set_from_data(make_napari_viewer, qtbot):
    tracks = _tracks_with_jumps()
    _add_num_pixels(tracks, 100.0)
    widget, _ = _make_widget(make_napari_viewer, qtbot, tracks)
    # set quietly when the tracks are loaded, with the default voxel size: 100 px of
    # 0.26² µm², a circle of that area
    expected = math.sqrt(4 * 100 * 0.26**2 / math.pi)
    assert widget.diameter.value() == pytest.approx(expected, abs=0.01)

    for spin in widget.voxel_spins:
        spin.setValue(0.5)
    widget.diameter_button.click()

    # 100 px of 0.25 µm² are 25 µm²
    expected = math.sqrt(4 * 25 / math.pi)
    assert widget.diameter.value() == pytest.approx(expected, abs=0.01)
    assert widget.status.text() == (
        f"Nucleus diameter: {expected:.1f} µm in frame 0, {expected:.1f} µm in frame "
        f"10; median {expected:.1f} µm."
    )


def test_diameter_from_data_without_counts(widget_with_tracks):
    widget, _ = widget_with_tracks
    widget.diameter.setValue(12.0)
    widget.set_diameter_from_data()
    assert widget.diameter.value() == pytest.approx(12.0)
    assert widget.status.text() == "The tracks have no num_pixels or area to use."


def test_diameter_from_data_without_tracks(make_napari_viewer, qtbot):
    widget, _ = _make_widget(make_napari_viewer, qtbot, None)
    widget.diameter.setValue(12.0)
    widget.set_diameter_from_data()
    assert widget.diameter.value() == pytest.approx(12.0)
    assert widget.status.text() == ""


def _capture_snapshots(monkeypatch) -> list[tuple[dict, TracksSnapshot]]:
    """Record the arguments and result of each TracksSnapshot.from_tracks call."""
    calls: list[tuple[dict, TracksSnapshot]] = []
    original = TracksSnapshot.from_tracks

    def from_tracks(tracks, **kwargs):
        snapshot = original(tracks, **kwargs)
        calls.append((kwargs, snapshot))
        return snapshot

    monkeypatch.setattr(
        proofreading_widget.TracksSnapshot, "from_tracks", staticmethod(from_tracks)
    )
    return calls


@pytest.mark.parametrize("per_frame", [True, False])
def test_per_frame_checkbox_passed_to_snapshot(
    widget_with_tracks, qtbot, monkeypatch, per_frame
):
    widget, _ = widget_with_tracks
    calls = _capture_snapshots(monkeypatch)
    widget.per_frame.setChecked(per_frame)
    widget.diameter.setValue(12.0)
    widget.voxel_spins[2].setValue(0.5)

    _run(widget, qtbot)

    ((kwargs, _),) = calls
    assert kwargs["diameter_per_frame"] is per_frame
    assert kwargs["default_diameter"] == pytest.approx(12.0)
    assert kwargs["voxel_size"] == pytest.approx((1.0, 0.5))


@pytest.mark.parametrize(("per_frame", "n_flags"), [(True, 0), (False, 2)])
def test_per_frame_diameter_changes_flags(
    make_napari_viewer, qtbot, monkeypatch, per_frame, n_flags
):
    # nuclei of 100 px diameter: the jumps (20 and 31 px) are under 0.5 diameters
    tracks = _tracks_with_jumps()
    _add_num_pixels(tracks, math.pi * 50**2)
    widget, _ = _make_widget(make_napari_viewer, qtbot, tracks)
    calls = _capture_snapshots(monkeypatch)
    for spin in widget.voxel_spins:
        spin.setValue(1.0)
    widget.diameter.setValue(10.0)  # used only when per frame is off
    widget.per_frame.setChecked(per_frame)

    _run(widget, qtbot)

    ((_, snapshot),) = calls
    expected = 100.0 if per_frame else 10.0
    assert snapshot.diameter_at(5) == pytest.approx(expected)
    assert len(widget.flags) == n_flags


def test_proofreaders_from_settings(widget_with_tracks):
    widget, _ = widget_with_tracks
    widget.jump_window.setValue(4)
    widget.jump_factor.setValue(3.0)
    widget.jump_min.setValue(0.7)
    widget.close_dist.setValue(0.8)
    widget.far_dist.setValue(2.0)
    widget.min_close_frames.setValue(3)
    widget.flank_frames.setValue(5)
    widget.duplicate_dist.setValue(0.0)

    jump, close = widget.proofreaders()

    # distances stay in nucleus diameters: the snapshot knows the diameter
    assert (jump.window, jump.factor, jump.min_step) == pytest.approx((4, 3.0, 0.7))
    assert (close.close, close.far) == pytest.approx((0.8, 2.0))
    assert (close.min_close_frames, close.flank_frames) == (3, 5)
    assert close.duplicate is None

    widget.duplicate_dist.setValue(0.5)
    _, close = widget.proofreaders()
    assert close.duplicate == pytest.approx(0.5)

    widget.jump_box.setChecked(False)
    assert [p.name for p in widget.proofreaders()] == ["Close tracks"]


def test_qc_features_are_not_groups(widget_with_tracks):
    _, tracks_viewer = widget_with_tracks
    tracks = tracks_viewer.tracks
    ensure_qc_features(tracks)
    write_outcome(tracks, [1], ACCEPTED)
    tracks.add_feature(
        "my_group",
        {
            "feature_type": "node",
            "value_type": "bool",
            "num_values": 1,
            "display_name": "my_group",
            "default_value": False,
        },
    )

    groups = CollectionWidget(tracks_viewer)
    groups.retrieve_existing_groups()

    names = [
        groups.collection_list.itemWidget(groups.collection_list.item(i)).name.text()
        for i in range(groups.collection_list.count())
    ]
    assert names == ["my_group"]
    assert QC_INTERESTING in tracks.features


# ------------------------------------------------------------------ running


def test_run_fills_table(widget_with_tracks, qtbot):
    widget, _ = widget_with_tracks
    assert [
        widget.table.horizontalHeaderItem(i).text() for i in range(len(COLUMNS))
    ] == ["Score", "Check", "Frames", "Tracks", "Reason", "Outcome"]
    _run(widget, qtbot)

    assert len(widget.flags) == 2
    assert widget.table.rowCount() == len(widget.flags)
    assert {flag.detector for flag in widget.flags} == {"Jump"}
    # most suspicious first: the step (31 / 5) before the jump-and-back (20 / 5)
    assert [flag.score for flag in widget.flags] == pytest.approx([31 / 5, 20 / 5])
    assert [flag.anchor_nodes for flag in widget.flags] == [
        (STEP_ANCHOR,),
        (JUMP_BACK_ANCHOR,),
    ]
    for row in range(widget.table.rowCount()):
        flag = widget.flag_at_row(row)
        assert widget.table.item(row, _REASON).text() == flag.reason
        assert widget.outcome_at_row(row) == ""
    assert {widget.flag_at_row(r) for r in range(2)} == set(widget.flags)
    assert widget.progress_bar.value() == 100
    assert widget.status.text() == "2 flags. Click one to go to it."
    assert widget.run_button.isEnabled()
    assert not widget.stop_button.isEnabled()
    assert widget.open_label.text() == ""


def test_run_adds_no_undo_entries(after_run):
    _, _, tracks = after_run
    assert all(key in tracks.features for key in QC_FEATURES)
    assert tracks.action_history.undo_stack == []
    assert _decided_nodes(tracks) == {}


def test_selecting_row_selects_flag_nodes(after_run):
    widget, tracks_viewer, _ = after_run

    for row in range(widget.table.rowCount()):
        widget.table.selectRow(row)
        flag = widget.flag_at_row(row)
        assert set(tracks_viewer.selected_nodes.as_list) == set(flag.nodes)

    assert _flag_with_anchor(widget, JUMP_BACK_ANCHOR).nodes == JUMP_BACK_NODES
    assert _flag_with_anchor(widget, STEP_ANCHOR).nodes == STEP_EDGE


def test_run_writes_scores(widget_with_tracks, qtbot):
    widget, tracks_viewer = widget_with_tracks
    tracks = tracks_viewer.tracks
    assert QC_SCORE not in tracks.features
    _run(widget, qtbot)

    expected: dict[int, float] = {}
    for flag in widget.flags:
        for node in flag.nodes:
            expected[node] = max(expected.get(node, 0.0), flag.score)
    nodes = [int(n) for n in tracks.graph_solution.node_ids()]
    scores = _attr(tracks, nodes, QC_SCORE)
    assert {n: s for n, s in scores.items() if n in expected} == pytest.approx(expected)
    assert all(scores[n] == 0.0 for n in nodes if n not in expected)
    # writing the scores does not make the flags out of date
    assert widget.status.text().startswith("2 flags")

    # with nothing flagged, the old scores go back to 0
    widget.jump_factor.setValue(100.0)
    _run(widget, qtbot)
    assert widget.flags == []
    assert set(_attr(tracks, nodes, QC_SCORE).values()) == {0.0}


def test_run_without_tracks(make_napari_viewer, qtbot):
    widget, _ = _make_widget(make_napari_viewer, qtbot, None)
    widget.run()
    assert not widget.running
    assert widget.status.text() == "Load tracks first."
    assert widget.flags == []
    # navigation and marking on an empty table do nothing
    widget.done_and_next()
    widget.go_to_next(forward=False)
    widget.mark_selection(ACCEPTED)
    assert widget.status.text() == "Select nodes first."
    widget.status.setText("")
    widget.toggle_interesting()
    assert widget.status.text() == "Select nodes first."


def test_run_with_all_checks_off(widget_with_tracks):
    widget, _ = widget_with_tracks
    widget.jump_box.setChecked(False)
    widget.close_box.setChecked(False)
    assert widget.proofreaders() == []
    widget.run()
    assert not widget.running
    assert widget.status.text() == "Turn on at least one check."


def test_nothing_flagged(widget_with_tracks, qtbot):
    widget, tracks_viewer = widget_with_tracks
    widget.jump_factor.setValue(100.0)
    _run(widget, qtbot)
    assert widget.flags == []
    assert widget.table.rowCount() == 0
    assert widget.status.text() == "Nothing flagged with these settings."
    # the columns are there for the Table all the same
    assert all(key in tracks_viewer.tracks.features for key in QC_FEATURES)


def test_frames_column_sorts_numerically(widget_with_tracks):
    widget, _ = widget_with_tracks
    flags = [Flag("Jump", 1.0, "", (1,), 1, (t, t + 1), (1,)) for t in (9, 100, 10)]
    widget._set_flags(flags)
    widget.table.sortItems(2)  # Frames, ascending
    shown = [widget.flag_at_row(row).time_range[0] for row in range(3)]
    assert shown == [9, 10, 100]


# ------------------------------------------------------------------ outcomes


def test_done_and_next_without_edits_accepts(after_run, qtbot):
    widget, _, tracks = after_run
    first, second = widget.flag_at_row(0), widget.flag_at_row(1)

    widget.table.selectRow(0)
    assert widget.open_label.text() == (
        "Flag open, no changes: 'Done && next' saves it as 'accepted'."
    )
    widget.done_button.click()

    assert widget.outcome_at_row(_row_of(widget, first)) == ACCEPTED
    assert _label(tracks, first.anchor_nodes[0]) == (ACCEPTED, "")
    # only the anchor is decided, the other nodes of the flag are not
    assert _decided_nodes(tracks) == {first.anchor_nodes[0]: ACCEPTED}
    # on to the next flag without an outcome
    assert widget.flag_at_row(_selected_row(widget)) == second
    assert widget.open_label.text().startswith("Flag open, no changes")

    widget.done_and_next()
    assert widget.outcome_at_row(_row_of(widget, second)) == ACCEPTED
    assert widget.status.text() == "All flags have an outcome."
    assert tracks.action_history.undo_stack == []


def test_edit_in_open_flag_is_corrected(after_run, qtbot):
    widget, _, tracks = after_run
    _select_flag(widget, STEP_ANCHOR)

    _edit(qtbot, UserDeleteEdge, tracks, STEP_EDGE)

    assert _outcome(widget, STEP_ANCHOR) == CORRECTED
    assert _label(tracks, 17) == (CORRECTED, STEP_NOTE)
    assert _label(tracks, 16) == (CORRECTED, STEP_NOTE)
    assert _decided_nodes(tracks) == {16: CORRECTED, 17: CORRECTED}
    assert widget.open_label.text() == (
        "Flag open, changed: removed link 16→17. It is saved as 'corrected'."
    )
    assert _outcome(widget, JUMP_BACK_ANCHOR) == ""

    # Done keeps it corrected and goes on
    widget.done_and_next()
    assert _outcome(widget, STEP_ANCHOR) == CORRECTED
    assert _label(tracks, 17) == (CORRECTED, STEP_NOTE)
    assert widget.flag_at_row(_selected_row(widget)).anchor_nodes == (JUMP_BACK_ANCHOR,)


def test_undo_and_redo_of_edit_in_open_flag(after_run, qtbot):
    widget, _, tracks = after_run
    _select_flag(widget, STEP_ANCHOR)
    _edit(qtbot, UserDeleteEdge, tracks, STEP_EDGE)
    assert _outcome(widget, STEP_ANCHOR) == CORRECTED

    _undo(qtbot, tracks)

    assert tracks.graph_solution.has_edge(*STEP_EDGE)
    assert _outcome(widget, STEP_ANCHOR) == ""
    assert _label(tracks, 17) == ("", "")
    assert _label(tracks, 16) == ("", "")
    assert widget.open_label.text().startswith("Flag open, no changes")

    _redo(qtbot, tracks)

    assert _outcome(widget, STEP_ANCHOR) == CORRECTED
    assert _label(tracks, 17) == (CORRECTED, STEP_NOTE)
    assert _label(tracks, 16) == (CORRECTED, STEP_NOTE)

    # undone again, then Done: nothing changed, so accepted
    _undo(qtbot, tracks)
    widget.done_and_next()
    assert _outcome(widget, STEP_ANCHOR) == ACCEPTED
    assert _decided_nodes(tracks) == {17: ACCEPTED}
    # the labels are bookkeeping: they add nothing to undo
    assert len(tracks.action_history.undo_stack) == 1


def test_delete_and_add_back_by_hand_is_no_change(after_run, qtbot):
    widget, _, tracks = after_run
    _select_flag(widget, JUMP_BACK_ANCHOR)

    _edit(qtbot, UserDeleteEdge, tracks, (5, 6))
    assert _outcome(widget, JUMP_BACK_ANCHOR) == CORRECTED
    _edit(qtbot, UserAddEdge, tracks, (5, 6))

    assert _outcome(widget, JUMP_BACK_ANCHOR) == ""
    assert _decided_nodes(tracks) == {}
    assert widget.open_label.text().startswith("Flag open, no changes")


def test_later_edit_turns_accepted_into_corrected(after_run, qtbot):
    widget, _, tracks = after_run
    _select_flag(widget, STEP_ANCHOR)
    widget.done_and_next()
    assert _outcome(widget, STEP_ANCHOR) == ACCEPTED
    widget.table.clearSelection()  # no flag open

    _edit(qtbot, UserDeleteEdge, tracks, STEP_EDGE)

    # the edit touches the flag's nodes
    assert _outcome(widget, STEP_ANCHOR) == CORRECTED
    assert _label(tracks, 17) == (CORRECTED, STEP_NOTE)
    assert _outcome(widget, JUMP_BACK_ANCHOR) == ""

    # undone: accepted again, as the person had decided
    _undo(qtbot, tracks)
    assert _outcome(widget, STEP_ANCHOR) == ACCEPTED
    assert _label(tracks, 17) == (ACCEPTED, "")
    assert _decided_nodes(tracks) == {17: ACCEPTED}


def test_unflagged_edit_is_missed_and_undo_removes_it(after_run, qtbot):
    widget, _, tracks = after_run

    _edit(qtbot, UserDeleteEdge, tracks, UNFLAGGED_EDGE)

    assert _label(tracks, 1) == (MISSED, "removed link 1→2")
    assert _label(tracks, 2) == (MISSED, "removed link 1→2")
    assert _decided_nodes(tracks) == {1: MISSED, 2: MISSED}
    # no flag is affected
    assert [widget.outcome_at_row(r) for r in range(2)] == ["", ""]

    _undo(qtbot, tracks)

    assert _decided_nodes(tracks) == {}
    assert _label(tracks, 1) == ("", "")


def test_edit_attributed_to_open_flag(after_run, qtbot):
    # nodes 1 and 2 are in no flag, but the edit was made with the step flag open
    widget, _, tracks = after_run
    _select_flag(widget, STEP_ANCHOR)

    _edit(qtbot, UserDeleteEdge, tracks, UNFLAGGED_EDGE)

    assert _label(tracks, 1) == (CORRECTED, "Jump: removed link 1→2")
    # the flag's anchor is corrected too, with the check's name as note
    assert _label(tracks, STEP_ANCHOR) == (CORRECTED, "Jump")
    assert _outcome(widget, STEP_ANCHOR) == CORRECTED
    assert _outcome(widget, JUMP_BACK_ANCHOR) == ""

    _undo(qtbot, tracks)
    assert _decided_nodes(tracks) == {}
    assert _outcome(widget, STEP_ANCHOR) == ""


def test_deleting_flag_anchor_corrects_flag(after_run, qtbot):
    widget, _, tracks = after_run
    _select_flag(widget, STEP_ANCHOR)
    _edit(qtbot, UserDeleteNodes, tracks, [STEP_ANCHOR])
    # the anchor is gone: the flag was dealt with by deleting it
    assert _outcome(widget, STEP_ANCHOR) == CORRECTED
    assert _label(tracks, 16)[0] == CORRECTED
    assert "deleted node 17" not in _label(tracks, 16)[1]
    assert "removed link 16→17" in _label(tracks, 16)[1]


def test_selecting_other_row_keeps_edits_and_leaves_undecided(after_run, qtbot):
    widget, _, tracks = after_run
    _select_flag(widget, STEP_ANCHOR)
    _edit(qtbot, UserDeleteEdge, tracks, STEP_EDGE)
    _select_flag(widget, JUMP_BACK_ANCHOR)
    assert _outcome(widget, STEP_ANCHOR) == CORRECTED

    # going on without Done: the flag stays undecided
    _select_flag(widget, STEP_ANCHOR)
    assert _outcome(widget, JUMP_BACK_ANCHOR) == ""
    assert JUMP_BACK_ANCHOR not in _decided_nodes(tracks)


def test_record_edits_off(after_run, qtbot):
    widget, _, tracks = after_run
    widget.record_edits.setChecked(False)
    _select_flag(widget, STEP_ANCHOR)

    _edit(qtbot, UserDeleteEdge, tracks, STEP_EDGE)
    _edit(qtbot, UserDeleteEdge, tracks, UNFLAGGED_EDGE)

    assert _decided_nodes(tracks) == {}
    # Done on a flag without recorded changes accepts it
    widget.done_and_next()
    assert _outcome(widget, STEP_ANCHOR) == ACCEPTED


def test_annotation_edit_is_not_recorded(after_run, qtbot):
    widget, _, tracks = after_run
    _edit(
        qtbot, UserUpdateNodesAttrs, tracks=tracks, nodes=[1], attrs={QC_NOTE: ["look"]}
    )
    assert _decided_nodes(tracks) == {}
    assert _label(tracks, 1) == ("", "look")
    assert "out of date" not in widget.status.text()


def test_table_value_is_not_overridden(after_run, qtbot):
    widget, _, tracks = after_run
    # the person sets a value in the Table first
    _edit(
        qtbot,
        UserUpdateNodesAttrs,
        tracks=tracks,
        nodes=[STEP_ANCHOR],
        attrs={QC_OUTCOME: [ACCEPTED], QC_NOTE: ["fine"]},
    )
    assert _outcome(widget, STEP_ANCHOR) == ACCEPTED

    _select_flag(widget, STEP_ANCHOR)
    _edit(qtbot, UserDeleteEdge, tracks, STEP_EDGE)

    # their value stays; the other node of the edit gets the automatic label
    assert _label(tracks, STEP_ANCHOR) == (ACCEPTED, "fine")
    assert _label(tracks, 16) == (CORRECTED, STEP_NOTE)
    assert _outcome(widget, STEP_ANCHOR) == ACCEPTED

    # and Done does not change it either
    widget.done_and_next()
    assert _label(tracks, STEP_ANCHOR) == (ACCEPTED, "fine")


def test_value_marked_by_hand_after_edit_is_kept_on_undo(after_run, qtbot):
    widget, tracks_viewer, tracks = after_run
    _select_flag(widget, STEP_ANCHOR)
    _edit(qtbot, UserDeleteEdge, tracks, STEP_EDGE)
    tracks_viewer.selected_nodes.add_list([STEP_ANCHOR], append=False)
    widget.accept_selection_button.click()
    assert _label(tracks, STEP_ANCHOR) == (ACCEPTED, f"{STEP_NOTE}; marked by hand")

    _undo(qtbot, tracks)

    # the automatic label of 16 is taken back, the person's value of 17 stays
    assert _label(tracks, 16) == ("", "")
    assert _label(tracks, STEP_ANCHOR) == (ACCEPTED, f"{STEP_NOTE}; marked by hand")


def test_table_edit_updates_outcome_column(after_run, qtbot):
    widget, _, tracks = after_run

    def set_outcome(value):
        UserUpdateNodesAttrs(
            tracks=tracks, nodes=[JUMP_BACK_ANCHOR], attrs={QC_OUTCOME: [value]}
        )

    set_outcome(ACCEPTED)
    assert _outcome(widget, JUMP_BACK_ANCHOR) == ACCEPTED
    set_outcome(MISSED)
    assert _outcome(widget, JUMP_BACK_ANCHOR) == CORRECTED
    set_outcome(" Accepted")  # typed by hand
    assert _outcome(widget, JUMP_BACK_ANCHOR) == ACCEPTED
    set_outcome("")
    assert _outcome(widget, JUMP_BACK_ANCHOR) == ""
    assert _outcome(widget, STEP_ANCHOR) == ""
    assert "out of date" not in widget.status.text()


@pytest.mark.parametrize("order", [Qt.AscendingOrder, Qt.DescendingOrder])
def test_outcomes_follow_graph_when_sorted_by_outcome(after_run, order):
    widget, _, tracks = after_run
    widget.table.sortItems(_OUTCOME, order)

    # one edit changes both flags
    UserUpdateNodesAttrs(
        tracks=tracks,
        nodes=[JUMP_BACK_ANCHOR, STEP_ANCHOR],
        attrs={QC_OUTCOME: [ACCEPTED, CORRECTED]},
    )

    assert _outcome(widget, JUMP_BACK_ANCHOR) == ACCEPTED
    assert _outcome(widget, STEP_ANCHOR) == CORRECTED


def test_go_to_next_skips_rows_with_outcome(after_run):
    widget, _, tracks = after_run
    write_outcome(tracks, [widget.flag_at_row(0).anchor_nodes[0]], ACCEPTED)
    widget.refresh_outcomes()
    assert widget.outcome_at_row(0) == ACCEPTED

    widget.table.clearSelection()
    widget.go_to_next(forward=True)
    assert _selected_row(widget) == 1
    widget.go_to_next(forward=True)  # wraps around, past row 0, back to 1
    assert _selected_row(widget) == 1
    widget.go_to_next(forward=False)
    assert _selected_row(widget) == 1
    widget.previous_button.click()
    assert _selected_row(widget) == 1


def test_next_and_previous_without_selection(after_run):
    widget, _, _ = after_run
    widget.table.clearSelection()
    widget.go_to_next(forward=True)
    assert _selected_row(widget) == 0
    widget.table.clearSelection()
    widget.go_to_next(forward=False)
    assert _selected_row(widget) == widget.table.rowCount() - 1


def test_second_run_keeps_earlier_outcomes(after_run, qtbot):
    widget, _, tracks = after_run
    _select_flag(widget, STEP_ANCHOR)
    widget.done_and_next()  # accepted; the jump-back flag is open now
    _edit(qtbot, UserDeleteEdge, tracks, (6, 7))
    assert _outcome(widget, JUMP_BACK_ANCHOR) == CORRECTED

    _run(widget, qtbot)

    # the jump-back is now a step change; its anchor is still corrected
    assert _label(tracks, STEP_ANCHOR) == (ACCEPTED, "")
    assert _outcome(widget, STEP_ANCHOR) == ACCEPTED
    assert _label(tracks, JUMP_BACK_ANCHOR)[0] == CORRECTED
    # the new run records from scratch: undoing the old edit is not taken back
    _undo(qtbot, tracks)
    assert _label(tracks, JUMP_BACK_ANCHOR)[0] == CORRECTED


def test_edit_after_run_makes_flags_out_of_date(after_run, qtbot):
    widget, _, tracks = after_run
    _edit(qtbot, UserDeleteNodes, tracks, [1])
    assert len(widget.flags) == 2
    assert widget.table.rowCount() == 2
    assert "out of date" in widget.status.text()


def test_refresh_without_edit_keeps_flags(after_run):
    widget, tracks_viewer, _ = after_run
    tracks_viewer.tracks_updated.emit(True)
    assert len(widget.flags) == 2
    assert widget.table.rowCount() == 2
    # only edits of the tracks (actions) can make the flags out of date
    assert widget.status.text().startswith("2 flags")


# ------------------------------------------------------------------ selection


def _select_nodes(tracks_viewer, nodes) -> None:
    tracks_viewer.selected_nodes.add_list(list(nodes), append=False)


def test_mark_selection(after_run):
    widget, tracks_viewer, tracks = after_run
    _select_nodes(tracks_viewer, [JUMP_BACK_ANCHOR, 1])

    widget.accept_selection_button.click()

    assert _decided_nodes(tracks) == {1: ACCEPTED, JUMP_BACK_ANCHOR: ACCEPTED}
    assert tracks.get_node_attr(1, QC_NOTE) == "marked by hand"
    assert widget.status.text() == "2 nodes marked as accepted."
    assert _outcome(widget, JUMP_BACK_ANCHOR) == ACCEPTED

    widget.correct_selection_button.click()
    assert _decided_nodes(tracks) == {1: CORRECTED, JUMP_BACK_ANCHOR: CORRECTED}
    assert _outcome(widget, JUMP_BACK_ANCHOR) == CORRECTED
    assert widget.status.text() == "2 nodes marked as corrected."
    assert tracks.action_history.undo_stack == []


def test_mark_selection_without_selection(widget_with_tracks):
    widget, tracks_viewer = widget_with_tracks
    tracks_viewer.selected_nodes.reset()
    widget.mark_selection(ACCEPTED)
    assert widget.status.text() == "Select nodes first."


def test_selection_buttons(widget_with_tracks, monkeypatch):
    widget, _ = widget_with_tracks
    marked = []
    monkeypatch.setattr(widget, "mark_selection", marked.append)
    widget.accept_selection_button.click()
    widget.correct_selection_button.click()
    assert marked == [ACCEPTED, CORRECTED]


def test_toggle_interesting(widget_with_tracks):
    widget, tracks_viewer = widget_with_tracks
    tracks = tracks_viewer.tracks

    def interesting():
        return {n: bool(v) for n, v in _attr(tracks, [1, 2, 3], QC_INTERESTING).items()}

    # works without a run: the columns are added
    _select_nodes(tracks_viewer, [1, 2])
    widget.interesting_button.click()
    assert interesting() == {1: True, 2: True, 3: False}
    assert widget.status.text() == "2 nodes marked as interesting."

    # not all marked: all are marked
    _select_nodes(tracks_viewer, [2, 3])
    widget.toggle_interesting()
    assert interesting() == {1: True, 2: True, 3: True}

    # all marked: unmarked
    widget.toggle_interesting()
    assert interesting() == {1: True, 2: False, 3: False}
    assert widget.status.text() == "2 nodes unmarked as interesting."
    assert _decided_nodes(tracks) == {}
    assert tracks.action_history.undo_stack == []


# ------------------------------------------------------------------ tracks


def test_switching_tracks_writes_pending_labels_to_old_tracks(
    after_run, qtbot, solution_tracks_2d
):
    widget, tracks_viewer, old_tracks = after_run
    _select_flag(widget, STEP_ANCHOR)
    # edit, and switch before the deferred update has run
    UserDeleteEdge(old_tracks, STEP_EDGE)
    UserDeleteEdge(old_tracks, UNFLAGGED_EDGE)

    tracks_viewer.update_tracks(solution_tracks_2d, name="other")
    qtbot.wait(WAIT)

    assert widget.flags == []
    assert widget.table.rowCount() == 0
    assert widget.status.text() == "Other tracks are shown. Run again to check them."
    # the labels went to the old tracks
    assert _label(old_tracks, STEP_ANCHOR) == (CORRECTED, STEP_NOTE)
    assert _label(old_tracks, 1) == (CORRECTED, "Jump: removed link 1→2")
    # and nothing to the new ones (they share node ids)
    assert _decided_nodes(solution_tracks_2d) == {}
    # a flag of the old tracks can't select anything any more
    tracks_viewer.selected_nodes.reset()
    widget.show_flag(_flag_stub())
    assert tracks_viewer.selected_nodes.as_list == []
    # edits of the old tracks are no longer followed
    _undo(qtbot, old_tracks)
    assert _label(old_tracks, 1) == (CORRECTED, "Jump: removed link 1→2")
    # nor of the new ones until the next run
    _edit(qtbot, UserDeleteEdge, solution_tracks_2d, (3, 4))
    assert _decided_nodes(solution_tracks_2d) == {}


def test_cleanup_writes_pending_labels_and_stops_following(after_run, qtbot):
    widget, tracks_viewer, tracks = after_run
    _select_flag(widget, STEP_ANCHOR)
    UserDeleteEdge(tracks, STEP_EDGE)

    widget.cleanup()  # before the deferred update

    assert _label(tracks, STEP_ANCHOR) == (CORRECTED, STEP_NOTE)
    # no longer followed: later edits are not recorded
    _edit(qtbot, UserDeleteEdge, tracks, UNFLAGGED_EDGE)
    assert _label(tracks, 1) == ("", "")
    widget.status.setText("unchanged")
    tracks_viewer.tracks_updated.emit(True)
    assert widget.status.text() == "unchanged"


# ------------------------------------------------------------------ run and stop


def _flag_stub() -> Flag:
    return Flag(
        detector="Jump",
        score=2.0,
        reason="",
        nodes=(1, 2),
        focus_node=1,
        time_range=(0, 1),
        track_ids=(1,),
    )


class _WaitForStop(Proofreader):
    """Blocks until asked to stop (or 10 s pass), so Stop can be tested reliably."""

    name = "Wait"

    def __init__(self):
        self.started = threading.Event()

    def run(self, snapshot, progress=None, should_stop=None):
        self.started.set()
        for _ in range(1000):
            check_stop(should_stop)
            threading.Event().wait(0.01)
        return []


def _start_waiting_run(widget, monkeypatch) -> _WaitForStop:
    waiting = _WaitForStop()
    monkeypatch.setattr(widget, "proofreaders", lambda: [waiting])
    widget.run()
    assert waiting.started.wait(5)
    return waiting


class _WaitForRelease(Proofreader):
    """Blocks until released, then returns one flag on nodes 1 and 2."""

    name = "Release"

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

    def run(self, snapshot, progress=None, should_stop=None):
        self.started.set()
        assert self.release.wait(10)
        return [_flag_stub()]


def _start_release_run(widget, monkeypatch) -> _WaitForRelease:
    waiting = _WaitForRelease()
    monkeypatch.setattr(widget, "proofreaders", lambda: [waiting])
    widget.run()
    assert waiting.started.wait(5)
    return waiting


class _Failing(Proofreader):
    name = "Failing"

    def run(self, snapshot, progress=None, should_stop=None):
        raise ValueError("boom")


def test_stop(widget_with_tracks, qtbot, monkeypatch):
    widget, _ = widget_with_tracks
    with qtbot.capture_exceptions() as exceptions:
        _start_waiting_run(widget, monkeypatch)
        assert widget.running
        assert not widget.run_button.isEnabled()
        assert widget.stop_button.isEnabled()

        # a second Run while running does nothing
        worker = widget._worker
        widget.run()
        assert widget._worker is worker

        widget.stop_button.click()
        qtbot.waitUntil(lambda: not widget.running, timeout=5000)

    assert exceptions == []
    assert widget.status.text() == "Stopped."
    assert widget.flags == []
    assert widget.run_button.isEnabled()
    assert not widget.stop_button.isEnabled()

    # a stopped run does not stop the next one
    monkeypatch.undo()
    _run(widget, qtbot)
    assert len(widget.flags) == 2


def test_edits_after_stop_are_not_recorded(after_run, qtbot, monkeypatch):
    widget, _, tracks = after_run
    with qtbot.capture_exceptions():
        _start_waiting_run(widget, monkeypatch)
        widget.stop()
        qtbot.waitUntil(lambda: not widget.running, timeout=5000)

    _edit(qtbot, UserDeleteEdge, tracks, UNFLAGGED_EDGE)
    _edit(qtbot, UserDeleteEdge, tracks, STEP_EDGE)

    assert _decided_nodes(tracks) == {}
    assert widget.status.text() == "Stopped."


def test_failing_check(widget_with_tracks, qtbot, monkeypatch):
    widget, tracks_viewer = widget_with_tracks
    monkeypatch.setattr(widget, "proofreaders", lambda: [_Failing()])
    with qtbot.capture_exceptions() as exceptions:
        widget.run()
        qtbot.waitUntil(lambda: not widget.running, timeout=5000)

    assert [type(e[1]) for e in exceptions] == [ValueError]
    assert widget.status.text() == "The check failed: boom"
    assert widget.flags == []
    # nothing recorded afterwards
    _edit(qtbot, UserDeleteEdge, tracks_viewer.tracks, UNFLAGGED_EDGE)
    assert _decided_nodes(tracks_viewer.tracks) == {}


def test_edits_during_run_are_not_recorded(widget_with_tracks, qtbot, monkeypatch):
    widget, tracks_viewer = widget_with_tracks
    tracks = tracks_viewer.tracks
    waiting = _start_release_run(widget, monkeypatch)

    # the user edits during the run, on the nodes of the flag the run will return
    _edit(qtbot, UserDeleteEdge, tracks, UNFLAGGED_EDGE)
    waiting.release.set()
    qtbot.waitUntil(lambda: not widget.running, timeout=5000)
    qtbot.wait(WAIT)

    assert len(widget.flags) == 1
    assert widget.outcome_at_row(0) == ""
    assert _decided_nodes(tracks) == {}
    assert "out of date" in widget.status.text()
    # current behaviour: recording starts when the run returns, so undoing the edit
    # made during the run counts as adding the link, a change on the flag
    _undo(qtbot, tracks)
    assert widget.outcome_at_row(0) == CORRECTED
    assert _label(tracks, 1) == (CORRECTED, "Jump: added link 1→2")


def test_edits_after_run_are_recorded(widget_with_tracks, qtbot, monkeypatch):
    widget, tracks_viewer = widget_with_tracks
    tracks = tracks_viewer.tracks
    waiting = _start_release_run(widget, monkeypatch)
    waiting.release.set()
    qtbot.waitUntil(lambda: not widget.running, timeout=5000)

    _edit(qtbot, UserDeleteEdge, tracks, (3, 4))

    assert _decided_nodes(tracks) == {3: MISSED, 4: MISSED}
    assert widget.outcome_at_row(0) == ""


def test_annotation_edit_during_run_keeps_flags_up_to_date(
    widget_with_tracks, qtbot, monkeypatch
):
    widget, tracks_viewer = widget_with_tracks
    tracks = tracks_viewer.tracks
    ensure_qc_features(tracks)
    waiting = _start_release_run(widget, monkeypatch)
    UserUpdateNodesAttrs(tracks=tracks, nodes=[3], attrs={QC_NOTE: ["look"]})
    waiting.release.set()
    qtbot.waitUntil(lambda: not widget.running, timeout=5000)
    assert widget.status.text() == "1 flags. Click one to go to it."


def test_other_tracks_loaded_during_run(
    widget_with_tracks, qtbot, monkeypatch, solution_tracks_2d
):
    widget, tracks_viewer = widget_with_tracks
    old_tracks = tracks_viewer.tracks
    waiting = _start_release_run(widget, monkeypatch)

    tracks_viewer.update_tracks(solution_tracks_2d, name="other")
    waiting.release.set()
    qtbot.waitUntil(lambda: not widget.running, timeout=5000)

    assert widget.status.text() == "Other tracks were loaded during the run. Run again."
    assert widget.flags == []
    # neither tracks are recorded
    _edit(qtbot, UserDeleteEdge, old_tracks, (3, 4))
    _edit(qtbot, UserDeleteEdge, solution_tracks_2d, (3, 4))
    assert _decided_nodes(old_tracks) == {}
    assert _decided_nodes(solution_tracks_2d) == {}


def test_cleanup_stops_run_and_disconnects(after_run, qtbot, monkeypatch):
    widget, tracks_viewer, _ = after_run
    _start_waiting_run(widget, monkeypatch)
    worker = widget._worker

    widget.cleanup()

    assert widget._stop_event.is_set()
    widget.status.setText("unchanged")
    tracks_viewer.tracks_updated.emit(True)
    assert widget.status.text() == "unchanged"
    # the worker stops on its own; its results no longer reach the widget
    qtbot.waitUntil(lambda: not worker.is_running, timeout=5000)
    qtbot.wait(WAIT)
    assert widget.status.text() == "unchanged"
