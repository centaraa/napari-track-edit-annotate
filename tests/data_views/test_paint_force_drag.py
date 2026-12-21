"""Real mouse drags on the tracks layers that end in an InvalidActionError.

napari emits a Labels paint event when the stroke ends, from inside the drag
generator it is still running (``draw`` commits its staged history when its
``block_history`` context closes), and a Points data event from inside its ``add``
generator. A modal dialog opened from those events spins a nested event loop. When
that loop delivers a mouse move to the canvas (napari throttles mouse moves through a
timer, so the last move of a stroke is usually still pending), napari calls ``next()``
on the generator that is executing: "ValueError: generator already executing".

These tests drive the real Qt canvas and fake the force dialog with one that spins a
nested event loop and moves the mouse, as the real dialog does.
"""

import time

import numpy as np
import pytest
from funtracks.exceptions import InvalidActionError
from funtracks.user_actions import UserDeleteNode
from qtpy.QtCore import QEvent, QPointF, Qt
from qtpy.QtGui import QMouseEvent
from qtpy.QtWidgets import QApplication

from napari_track_edit.data_views.views.layers import track_labels, track_points
from napari_track_edit.data_views.views_coordinator import tracks_viewer as tv_module
from napari_track_edit.data_views.views_coordinator.tracks_viewer import (
    FORCE_ASKS_FOR_DIVISIONS_TEXT,
    TracksViewer,
)
from napari_track_edit.data_views.views_coordinator.user_dialogs import (
    explain_add_node_conflict,
)

pytestmark = pytest.mark.qt_viewer

#: a spot at t=0 that no node of graph_2d covers (node 1 covers y, x in 30:71)
PATH = [(10, 10), (10, 12), (10, 14)]


@pytest.fixture(autouse=True)
def clear_viewer_layers(viewer):
    yield
    viewer.layers.clear()


def _send_mouse(widget, kind, pos: QPointF, buttons) -> None:
    # vispy drops a mouse move that comes less than 10 ms after the previous one
    time.sleep(0.03)
    button = Qt.NoButton if kind == QEvent.MouseMove else Qt.LeftButton
    event = QMouseEvent(
        kind,
        pos,
        QPointF(widget.mapToGlobal(pos.toPoint())),
        button,
        buttons,
        Qt.NoModifier,
    )
    QApplication.sendEvent(widget, event)
    # napari throttles mouse moves through a timer, so let the event loop run
    QApplication.processEvents()


def _canvas_pos(viewer, layer, data_yx) -> QPointF:
    """Canvas position (logical pixels) of a (y, x) data coordinate of a 2D layer."""

    canvas = viewer.window._qt_viewer.canvas
    visual = canvas.layer_to_visual[layer]
    transform = visual.node.get_transform("visual", "canvas")
    x, y = transform.map([data_yx[1], data_yx[0]])[:2]
    ratio = canvas.native.devicePixelRatioF()
    return QPointF(x / ratio, y / ratio)


def _drag(viewer, layer, path) -> None:
    """A left-button press, moves through the given (y, x) data coordinates, and a
    release, sent to the Qt canvas."""

    native = viewer.window._qt_viewer.canvas.native
    points = [_canvas_pos(viewer, layer, p) for p in path]
    _send_mouse(native, QEvent.MouseButtonPress, points[0], Qt.LeftButton)
    for point in points[1:]:
        _send_mouse(native, QEvent.MouseMove, point, Qt.LeftButton)
    _send_mouse(native, QEvent.MouseButtonRelease, points[-1], Qt.NoButton)


def _show(viewer, tracks, time_point):
    tracks_viewer = TracksViewer.get_instance(viewer)
    tracks_viewer.update_tracks(tracks=tracks, name="test")
    viewer.window._qt_viewer.canvas.native.resize(400, 400)
    viewer.reset_view()
    step = list(viewer.dims.current_step)
    step[0] = time_point
    viewer.dims.current_step = step
    tracks_viewer.force = False
    return tracks_viewer


def _paint_setup(viewer, tracks, time_point, track_id):
    tracks_viewer = _show(viewer, tracks, time_point)
    layer = tracks_viewer.tracking_layers.seg_layer
    viewer.layers.selection.active = layer
    layer.mode = "paint"
    layer.brush_size = 3
    tracks_viewer.selected_track = track_id
    # a label that is not in the graph yet, so the stroke adds a node to track_id
    layer.selected_label = tracks.get_next_node_id()
    assert tracks_viewer.selected_track == track_id
    return tracks_viewer, layer


class _FakeForceDialog:
    """Stands in for confirm_force_operation. Like the real dialog, it runs a nested
    event loop, during which the mouse moves over the canvas."""

    def __init__(self, viewer, qtbot, layer, answer, on_show=None):
        self.viewer = viewer
        self.qtbot = qtbot
        self.layer = layer
        self.answer = answer
        self.on_show = on_show
        self.calls = []

    def __call__(self, message):
        self.calls.append(
            {"message": message, "dragging": bool(self.layer._mouse_drag_gen)}
        )
        if self.on_show is not None:
            self.on_show()
        native = self.viewer.window._qt_viewer.canvas.native
        _send_mouse(native, QEvent.MouseMove, QPointF(5, 5), Qt.NoButton)
        self.qtbot.wait(30)
        return self.answer


class _Notifications:
    """Records the infos and warnings that TracksViewer shows."""

    def __init__(self, monkeypatch):
        self.infos = []
        self.warnings = []
        monkeypatch.setattr(tv_module, "show_info", self.infos.append)
        monkeypatch.setattr(tv_module, "show_warning", self.warnings.append)


def _downstream_report(new_node: int) -> str:
    """The report for forcing a new cell of track 2 at t=0 in graph_2d."""

    return (
        "Forced: deleted the division link 1 → 2 (cell 1 no longer divides; cell 2 now "
        f"follows cell {new_node}; track 2 now starts at cell {new_node} in frame 0). "
        "Press Z (Undo) to undo it."
    )


def _graph_state(tracks):
    return (
        sorted(int(n) for n in tracks.graph_solution.node_ids()),
        sorted(tuple(int(v) for v in e) for e in tracks.graph_solution.edge_list()),
        len(tracks.action_history.undo_stack),
        len(tracks.action_history.redo_stack),
    )


@pytest.mark.parametrize(
    "answer",
    [(False, False), (True, False), (True, True)],
    ids=["no", "yes", "yes-always"],
)
def test_force_question_after_a_rejected_stroke(
    viewer, solution_tracks_2d, qtbot, monkeypatch, answer
):
    """Downstream division: track 2 starts at t=1 as a daughter of node 1, which
    divides into nodes 2 and 3. A stroke that adds a cell of track 2 at t=0 is rejected
    (forceable). The stroke is reverted right away and the question comes after the
    drag, without a ValueError. Forcing applies it once, as one undoable action."""

    tracks = solution_tracks_2d
    tracks_viewer, layer = _paint_setup(viewer, tracks, time_point=0, track_id=2)
    new_node = int(layer.selected_label)
    before = _graph_state(tracks)

    def check_reverted():
        # when the question comes, the stroke is gone from the layer and from its
        # undo history, and the tracks are untouched
        assert np.asarray(layer.data[0])[PATH[1]] == 0
        assert not layer._undo_history
        assert _graph_state(tracks) == before

    dialog = _FakeForceDialog(viewer, qtbot, layer, answer, on_show=check_reverted)
    monkeypatch.setattr(track_labels, "confirm_force_operation", dialog)
    notifications = _Notifications(monkeypatch)

    with qtbot.capture_exceptions() as exceptions:
        _drag(viewer, layer, PATH)
        qtbot.waitUntil(lambda: bool(dialog.calls), timeout=2000)
        qtbot.wait(50)

    assert [e[1] for e in exceptions] == []
    assert len(dialog.calls) == 1
    assert not dialog.calls[0]["dragging"]
    message = dialog.calls[0]["message"]
    assert (
        "track 2 only starts in frame 1 (cell 2), a daughter of cell 1 (track 1)"
        in message
    )
    assert "removes the division link 1 -> 2" in message
    assert "press M" in message
    assert "downstream division of parent detected" in message  # funtracks' text

    assert tracks_viewer.force is answer[1]
    # "Yes, always" after a question about deleting a division link covers those
    assert tracks_viewer.force_division_links is answer[1]
    if not answer[0]:
        assert _graph_state(tracks) == before
        assert np.asarray(layer.data[0])[PATH[1]] == 0
        assert tracks_viewer.last_forced_edit is None
        assert notifications.warnings == []
        return

    # the forced edit is reported, as an info since the user was asked
    report = _downstream_report(new_node)
    assert tracks_viewer.last_forced_edit.text == report
    assert tracks_viewer.last_forced_edit.deleted_division_links == ((1, 2),)
    assert report in notifications.infos
    assert notifications.warnings == []

    # forced: the new cell starts track 2, node 1 no longer divides
    assert tracks.graph_solution.has_node(new_node)
    assert tracks.get_time(new_node) == 0
    assert tracks.get_track_id(new_node) == 2
    assert tracks.graph_solution.has_edge(new_node, 2)
    assert not tracks.graph_solution.has_edge(1, 2)
    assert tracks.graph_solution.has_edge(1, 3)
    assert np.asarray(layer.data[0])[PATH[1]] == new_node
    # one action in the history, which undo reverts completely
    assert len(tracks.action_history.undo_stack) == before[2] + 1
    tracks_viewer.undo()
    nodes, edges, _, _ = _graph_state(tracks)
    assert (nodes, edges) == before[:2]
    assert tracks.get_track_id(3) == 3


def test_non_forceable_error_after_a_stroke(
    viewer, solution_tracks_2d, qtbot, monkeypatch
):
    """A stroke rejected for good is reverted, with a warning and without a dialog."""

    tracks = solution_tracks_2d
    _tracks_viewer, layer = _paint_setup(viewer, tracks, time_point=0, track_id=2)
    before = _graph_state(tracks)

    def refuse(*args, **kwargs):
        raise InvalidActionError("not allowed", forceable=False)

    monkeypatch.setattr(track_labels, "UserUpdateSegmentation", refuse)
    dialog = _FakeForceDialog(viewer, qtbot, layer, (True, False))
    monkeypatch.setattr(track_labels, "confirm_force_operation", dialog)

    with (
        qtbot.capture_exceptions() as exceptions,
        pytest.warns(UserWarning, match="not allowed"),
    ):
        _drag(viewer, layer, PATH)
        qtbot.wait(50)

    assert [e[1] for e in exceptions] == []
    assert dialog.calls == []
    assert _graph_state(tracks) == before
    assert np.asarray(layer.data[0])[PATH[1]] == 0
    assert not layer._undo_history


def test_always_force_applies_without_asking(
    viewer, solution_tracks_2d, qtbot, monkeypatch
):
    """With "Yes, always" chosen before for a division link, the stroke is forced
    right away, and reported with a warning: it deleted a division link unasked."""

    tracks = solution_tracks_2d
    tracks_viewer, layer = _paint_setup(viewer, tracks, time_point=0, track_id=2)
    tracks_viewer.set_force(True, division_links=True)
    new_node = int(layer.selected_label)
    history = len(tracks.action_history.undo_stack)
    dialog = _FakeForceDialog(viewer, qtbot, layer, (False, False))
    monkeypatch.setattr(track_labels, "confirm_force_operation", dialog)
    notifications = _Notifications(monkeypatch)

    with qtbot.capture_exceptions() as exceptions:
        _drag(viewer, layer, PATH)
        qtbot.wait(50)

    assert [e[1] for e in exceptions] == []
    assert dialog.calls == []
    assert tracks.graph_solution.has_edge(new_node, 2)
    assert not tracks.graph_solution.has_edge(1, 2)
    assert np.asarray(layer.data[0])[PATH[1]] == new_node
    assert len(tracks.action_history.undo_stack) == history + 1
    assert tracks_viewer.force

    report = _downstream_report(new_node)
    assert tracks_viewer.last_forced_edit.text == report
    assert notifications.warnings == [
        f"{report} Forced without asking: 'Stop forcing' in the Editing widget."
    ]

    # one undo reverts it, as the report says
    tracks_viewer.undo()
    assert tracks.graph_solution.has_edge(1, 2)
    assert not tracks.graph_solution.has_node(new_node)


@pytest.mark.parametrize(
    "answer", [(True, False), (True, True)], ids=["yes", "yes-always"]
)
def test_force_mode_still_asks_before_deleting_a_division_link(
    viewer, solution_tracks_2d, qtbot, monkeypatch, answer
):
    """Forcing switched on deliberately does not cover division links: the stroke
    still asks (after the drag), saying why. "Yes" keeps that, "Yes, always" extends
    force mode to division links."""

    tracks = solution_tracks_2d
    tracks_viewer, layer = _paint_setup(viewer, tracks, time_point=0, track_id=2)
    tracks_viewer.set_force(True)
    assert not tracks_viewer.force_division_links
    new_node = int(layer.selected_label)
    dialog = _FakeForceDialog(viewer, qtbot, layer, answer)
    monkeypatch.setattr(track_labels, "confirm_force_operation", dialog)
    notifications = _Notifications(monkeypatch)

    with qtbot.capture_exceptions() as exceptions:
        _drag(viewer, layer, PATH)
        qtbot.waitUntil(lambda: bool(dialog.calls), timeout=2000)
        qtbot.wait(50)

    assert [e[1] for e in exceptions] == []
    assert len(dialog.calls) == 1
    assert not dialog.calls[0]["dragging"]
    assert dialog.calls[0]["message"].endswith(FORCE_ASKS_FOR_DIVISIONS_TEXT)
    assert tracks_viewer.force  # answering never switches it off
    assert tracks_viewer.force_division_links is answer[1]
    assert tracks.graph_solution.has_edge(new_node, 2)
    assert notifications.infos == [_downstream_report(new_node)]
    assert notifications.warnings == []


def test_force_is_dropped_when_the_tracks_changed(
    viewer, solution_tracks_2d, qtbot, monkeypatch
):
    """If the tracks are edited between the stroke and the question, the stored paint
    no longer applies: it is dropped with a warning instead of asking."""

    tracks = solution_tracks_2d
    _tracks_viewer, layer = _paint_setup(viewer, tracks, time_point=0, track_id=2)
    queued = []
    monkeypatch.setattr(track_labels, "run_after_mouse_event", queued.append)
    dialog = _FakeForceDialog(viewer, qtbot, layer, (True, False))
    monkeypatch.setattr(track_labels, "confirm_force_operation", dialog)
    warnings_shown = []
    monkeypatch.setattr(track_labels, "show_warning", warnings_shown.append)

    _drag(viewer, layer, PATH)
    assert len(queued) == 1

    UserDeleteNode(tracks, 6)  # any edit
    before = _graph_state(tracks)
    queued[0]()

    assert dialog.calls == []
    assert warnings_shown and "changed" in warnings_shown[0]
    assert _graph_state(tracks) == before


def test_force_question_after_adding_a_point(
    viewer, solution_tracks_2d_without_segmentation, qtbot, monkeypatch
):
    """Same for a click that adds a point to the TrackPoints layer (napari's "add" is
    a drag generator too)."""

    tracks = solution_tracks_2d_without_segmentation
    tracks_viewer = _show(viewer, tracks, time_point=0)
    layer = tracks_viewer.tracking_layers.points_layer
    viewer.layers.selection.active = layer
    layer.mode = "add"
    tracks_viewer.selected_track = 2
    before = _graph_state(tracks)

    dialog = _FakeForceDialog(viewer, qtbot, layer, (True, False))
    monkeypatch.setattr(track_points, "confirm_force_operation", dialog)
    notifications = _Notifications(monkeypatch)

    with qtbot.capture_exceptions() as exceptions:
        _drag(viewer, layer, [(10, 10)])
        qtbot.waitUntil(lambda: bool(dialog.calls), timeout=2000)
        qtbot.wait(50)

    assert [e[1] for e in exceptions] == []
    assert len(dialog.calls) == 1
    assert not dialog.calls[0]["dragging"]
    assert "removes the division link 1 -> 2" in dialog.calls[0]["message"]
    assert "before adding the point" in dialog.calls[0]["message"]

    new_nodes = set(_graph_state(tracks)[0]) - set(before[0])
    assert len(new_nodes) == 1
    new_node = new_nodes.pop()
    assert tracks.get_track_id(new_node) == 2
    assert tracks.graph_solution.has_edge(new_node, 2)
    assert not tracks.graph_solution.has_edge(1, 2)
    assert len(tracks.action_history.undo_stack) == before[2] + 1
    assert notifications.infos == [_downstream_report(new_node)]


def test_always_force_adds_a_point_without_asking(
    viewer, solution_tracks_2d_without_segmentation, qtbot, monkeypatch
):
    """In force mode that covers division links, a rejected point is forced in the
    mouse event itself, without a question, and reported with a warning."""

    tracks = solution_tracks_2d_without_segmentation
    tracks_viewer = _show(viewer, tracks, time_point=0)
    tracks_viewer.set_force(True, division_links=True)
    layer = tracks_viewer.tracking_layers.points_layer
    viewer.layers.selection.active = layer
    layer.mode = "add"
    tracks_viewer.selected_track = 2
    before = _graph_state(tracks)
    dialog = _FakeForceDialog(viewer, qtbot, layer, (False, False))
    monkeypatch.setattr(track_points, "confirm_force_operation", dialog)
    notifications = _Notifications(monkeypatch)

    with qtbot.capture_exceptions() as exceptions:
        _drag(viewer, layer, [(10, 10)])
        qtbot.wait(50)

    assert [e[1] for e in exceptions] == []
    assert dialog.calls == []
    new_nodes = set(_graph_state(tracks)[0]) - set(before[0])
    assert len(new_nodes) == 1
    new_node = new_nodes.pop()
    assert tracks.graph_solution.has_edge(new_node, 2)
    assert len(tracks.action_history.undo_stack) == before[2] + 1
    assert notifications.infos == []
    unasked = " Forced without asking: 'Stop forcing' in the Editing widget."
    assert notifications.warnings == [_downstream_report(new_node) + unasked]


def test_explain_upstream_division(solution_tracks_2d):
    """Track 1 ends with the division of node 1 at t=0: a cell of track 1 at t=2
    conflicts with it, and forcing removes both daughter links."""

    error = InvalidActionError(
        "Cannot add node here - upstream division event detected.", forceable=True
    )
    message = explain_add_node_conflict(
        solution_tracks_2d, error, time=2, track_id=1, node=7
    )
    assert "cell 7 in frame 2 would continue track 1" in message
    assert "cell 1 in frame 0 divides into cells 2 and 3" in message
    assert "removes both division links of cell 1" in message
    assert message.endswith(f"(funtracks: {error})")


def test_explain_falls_back_to_the_original_message(solution_tracks_2d):
    error = InvalidActionError("something else", forceable=True)
    assert (
        explain_add_node_conflict(solution_tracks_2d, error, time=0, track_id=2)
        == "something else"
    )
