"""Tests for the ProofreadingWidget: running checks in the background and stepping
through the flags."""

from __future__ import annotations

import threading

import pytest
from funtracks.data_model import Tracks
from funtracks.utils.tracksdata_utils import create_empty_graph
from qtpy.QtCore import Qt

from napari_track_edit.application_menus.proofreading_widget import (
    _DONE,
    _REASON,
    ProofreadingWidget,
)
from napari_track_edit.data_views.views_coordinator.tracks_viewer import TracksViewer
from napari_track_edit.proofreading import Flag, Proofreader
from napari_track_edit.proofreading.base import check_stop

N_FRAMES = 11
# x positions per frame (1 px/frame, y fixed per track)
JUMP_BACK_XS = [10, 11, 12, 13, 14, 34, 16, 17, 18, 19, 20]  # out at frame 5, back
STEP_XS = [10, 11, 12, 13, 14, 45, 46, 47, 48, 49, 50]  # 31 px further from frame 5


def _tracks_with_jumps() -> Tracks:
    """2D tracks (no segmentation) with two tracks far apart that each have one jump.

    Track at y=20: out 20 px at frame 5 and back at frame 6 (nodes 1-11).
    Track at y=80: a 31 px step at frame 5 that never returns (nodes 12-22).
    With the widget's defaults (diameter 10, so shortest jump 5 px) that is two Jump
    flags and no Close tracks flag.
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
    return Tracks(graph=graph, ndim=3, time_attr="t")


@pytest.fixture
def widget_with_tracks(make_napari_viewer, qtbot):
    viewer = make_napari_viewer()
    tracks_viewer = TracksViewer.get_instance(viewer)
    tracks_viewer.update_tracks(_tracks_with_jumps(), name="jumps")
    widget = ProofreadingWidget(viewer)
    qtbot.addWidget(widget)
    return widget, tracks_viewer


def _run(widget, qtbot) -> None:
    widget.run()
    qtbot.waitUntil(lambda: not widget.running, timeout=10000)


def _selected_row(widget) -> int | None:
    rows = widget.table.selectionModel().selectedRows()
    return rows[0].row() if rows else None


def test_units_follow_tracks(make_napari_viewer, qtbot, widget_with_tracks):
    widget, _ = widget_with_tracks
    assert widget.diameter.suffix() == " px"  # no voxel size

    empty = ProofreadingWidget(make_napari_viewer())
    qtbot.addWidget(empty)
    assert empty.diameter.suffix() == " µm"


def test_run_fills_table(widget_with_tracks, qtbot):
    widget, _ = widget_with_tracks
    _run(widget, qtbot)

    assert len(widget.flags) == 2
    assert widget.table.rowCount() == len(widget.flags)
    assert {flag.detector for flag in widget.flags} == {"Jump"}
    # most suspicious first: the step (31 / 5) before the jump-and-back (20 / 5)
    assert [flag.score for flag in widget.flags] == pytest.approx([31 / 5, 20 / 5])
    for row in range(widget.table.rowCount()):
        flag = widget.flag_at_row(row)
        assert widget.table.item(row, _REASON).text() == flag.reason
        assert not widget.is_done(row)
    assert {widget.flag_at_row(r) for r in range(2)} == set(widget.flags)
    assert widget.progress_bar.value() == 100
    assert widget.status.text().startswith("2 flags")
    assert widget.run_button.isEnabled()
    assert not widget.stop_button.isEnabled()


def test_selecting_row_selects_flag_nodes(widget_with_tracks, qtbot):
    widget, tracks_viewer = widget_with_tracks
    _run(widget, qtbot)

    for row in range(widget.table.rowCount()):
        widget.table.selectRow(row)
        flag = widget.flag_at_row(row)
        assert set(tracks_viewer.selected_nodes.as_list) == set(flag.nodes)

    # the jump-and-back flag has the nodes at frames 4, 5 and 6 of the first track
    jump_back = min(widget.flags, key=lambda flag: flag.score)
    assert jump_back.nodes == (5, 6, 7)


def test_done_and_next(widget_with_tracks, qtbot):
    widget, _ = widget_with_tracks
    _run(widget, qtbot)

    widget.table.selectRow(0)
    widget.done_and_next()
    assert widget.is_done(0)
    assert not widget.is_done(1)
    assert _selected_row(widget) == 1

    widget.done_and_next()
    assert widget.is_done(1)
    assert widget.status.text() == "All flags are done."

    # unticking one: Next goes back to it
    widget.table.item(0, _DONE).setCheckState(Qt.Unchecked)
    widget.go_to_next()
    assert _selected_row(widget) == 0


def test_next_and_previous_without_selection(widget_with_tracks, qtbot):
    widget, _ = widget_with_tracks
    _run(widget, qtbot)

    widget.table.clearSelection()
    widget.go_to_next(forward=True)
    assert _selected_row(widget) == 0
    widget.table.clearSelection()
    widget.go_to_next(forward=False)
    assert _selected_row(widget) == widget.table.rowCount() - 1


def test_run_without_tracks(make_napari_viewer, qtbot):
    widget = ProofreadingWidget(make_napari_viewer())
    qtbot.addWidget(widget)
    widget.run()
    assert not widget.running
    assert widget.status.text() == "Load tracks first."
    assert widget.flags == []
    # navigation on an empty table does nothing
    widget.done_and_next()
    widget.go_to_next(forward=False)


def test_run_with_all_checks_off(widget_with_tracks):
    widget, _ = widget_with_tracks
    widget.jump_box.setChecked(False)
    widget.close_box.setChecked(False)
    assert widget.proofreaders() == []
    widget.run()
    assert not widget.running
    assert widget.status.text() == "Turn on at least one check."


def test_proofreaders_use_diameter(widget_with_tracks):
    widget, _ = widget_with_tracks
    widget.diameter.setValue(20.0)
    widget.duplicate_dist.setValue(0.0)
    jump, close = widget.proofreaders()
    assert jump.min_step == pytest.approx(0.5 * 20.0)
    assert close.close_dist == pytest.approx(1.0 * 20.0)
    assert close.far_dist == pytest.approx(1.5 * 20.0)
    assert close.duplicate_dist is None


def test_nothing_flagged(widget_with_tracks, qtbot):
    widget, _ = widget_with_tracks
    widget.jump_factor.setValue(100.0)
    _run(widget, qtbot)
    assert widget.flags == []
    assert widget.table.rowCount() == 0
    assert widget.status.text() == "Nothing flagged with these settings."


def test_loading_other_tracks_clears_flags(
    widget_with_tracks, qtbot, solution_tracks_2d
):
    widget, tracks_viewer = widget_with_tracks
    _run(widget, qtbot)
    assert widget.flags

    tracks_viewer.update_tracks(solution_tracks_2d, name="other")

    assert widget.flags == []
    assert widget.table.rowCount() == 0
    assert "Other tracks" in widget.status.text()
    # a flag of the old tracks can't select anything any more
    tracks_viewer.selected_nodes.clear()
    widget.show_flag(_flag_stub())
    assert tracks_viewer.selected_nodes.as_list == []


def test_tracks_changed_keeps_flags(widget_with_tracks, qtbot):
    widget, tracks_viewer = widget_with_tracks
    _run(widget, qtbot)

    tracks_viewer.tracks_updated.emit(True)

    assert len(widget.flags) == 2
    assert widget.table.rowCount() == 2
    assert "out of date" in widget.status.text()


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


def test_stop(widget_with_tracks, qtbot, monkeypatch):
    widget, _ = widget_with_tracks
    with qtbot.capture_exceptions():
        _start_waiting_run(widget, monkeypatch)
        assert widget.running
        assert not widget.run_button.isEnabled()
        assert widget.stop_button.isEnabled()

        # a second Run while running does nothing
        worker = widget._worker
        widget.run()
        assert widget._worker is worker

        widget.stop()
        qtbot.waitUntil(lambda: not widget.running, timeout=5000)

    assert widget.status.text() == "Stopped."
    assert widget.flags == []
    assert widget.run_button.isEnabled()
    assert not widget.stop_button.isEnabled()


def test_stop_button_then_run_again(widget_with_tracks, qtbot, monkeypatch):
    widget, _ = widget_with_tracks
    with qtbot.capture_exceptions():
        _start_waiting_run(widget, monkeypatch)
        widget.stop_button.click()
        qtbot.waitUntil(lambda: not widget.running, timeout=5000)

    # a stopped run does not stop the next one
    monkeypatch.undo()
    _run(widget, qtbot)
    assert len(widget.flags) == 2


def test_stop_raises_nothing_in_event_loop(widget_with_tracks, qtbot, monkeypatch):
    widget, _ = widget_with_tracks
    with qtbot.capture_exceptions() as exceptions:
        _start_waiting_run(widget, monkeypatch)
        widget.stop()
        qtbot.waitUntil(lambda: not widget.running, timeout=5000)
    assert widget.status.text() == "Stopped."
    assert exceptions == []


class _WaitForRelease(Proofreader):
    """Blocks until released, then returns one flag."""

    name = "Release"

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

    def run(self, snapshot, progress=None, should_stop=None):
        self.started.set()
        assert self.release.wait(10)
        return [_flag_stub()]


def test_edit_during_run_marks_flags_out_of_date(
    widget_with_tracks, qtbot, monkeypatch
):
    widget, tracks_viewer = widget_with_tracks
    waiting = _WaitForRelease()
    monkeypatch.setattr(widget, "proofreaders", lambda: [waiting])
    widget.run()
    assert waiting.started.wait(5)

    tracks_viewer.tracks_updated.emit(True)  # the user edits during the run
    waiting.release.set()
    qtbot.waitUntil(lambda: not widget.running, timeout=5000)

    assert len(widget.flags) == 1
    assert "out of date" in widget.status.text()


def test_cleanup_stops_run_and_disconnects(widget_with_tracks, qtbot, monkeypatch):
    widget, tracks_viewer = widget_with_tracks
    _run(widget, qtbot)
    _start_waiting_run(widget, monkeypatch)

    widget.cleanup()

    assert widget._stop_event.is_set()
    widget.status.setText("unchanged")
    tracks_viewer.tracks_updated.emit(True)
    assert widget.status.text() == "unchanged"
    # the worker stops on its own; its results no longer reach the widget
    worker = widget._worker
    qtbot.waitUntil(lambda: not worker.is_running, timeout=5000)


def test_frames_column_sorts_numerically(widget_with_tracks):
    widget, _ = widget_with_tracks
    flags = [Flag("Jump", 1.0, "", (1,), 1, (t, t + 1), (1,)) for t in (9, 100, 10)]
    widget._set_flags(flags)
    widget.table.sortItems(2)  # Frames, ascending
    shown = [widget.flag_at_row(row).time_range[0] for row in range(3)]
    assert shown == [9, 10, 100]
