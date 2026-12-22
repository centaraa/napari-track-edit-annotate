"""[M] and napari's "new" label button on a TrackLabels layer, through real Qt input.

test_keybindings.py calls ``keymap[M]`` directly. These tests send real key presses
and button clicks, so they also cover how napari dispatches them: the layer's
instance keymap must win over napari's ``napari:new_label`` class binding, and the
"new" button in the layer controls (which napari wires straight to its own
``new_label``) must start a new track as well. napari's ``new_label`` keeps the
selected label on a lazy segmentation (and on a numpy one picks max + 1 without a
track id), so the next stroke would paint onto an existing cell.
"""

import numpy as np
import pytest
from napari.layers import Labels
from napari.layers.labels import _labels_key_bindings
from napari.utils.key_bindings import coerce_keybinding
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QPushButton

from napari_track_edit.data_views.views_coordinator.tracks_viewer import TracksViewer

# These tests need napari's Qt viewer, see the viewer fixture in conftest.py.
pytestmark = pytest.mark.qt_viewer

M = coerce_keybinding("m")


@pytest.fixture(autouse=True)
def clear_viewer_layers(viewer):
    """Clear viewer layers between tests."""
    yield
    viewer.layers.clear()


@pytest.fixture
def napari_new_label_calls(monkeypatch):
    """Record every run of napari's own new_label, by key or by button."""

    calls = []
    original = Labels.class_keymap[M]

    def spy(layer):
        calls.append(layer)
        return original(layer)

    monkeypatch.setitem(Labels.class_keymap, M, spy)
    monkeypatch.setattr(
        _labels_key_bindings, "show_info", lambda message: calls.append(message)
    )
    return calls


def _setup(viewer, tracks, numpy_seg: bool):
    """Show the tracks, select node 3 (track 2) at t=2 and return the layer."""

    tracks_viewer = TracksViewer.get_instance(viewer)
    tracks_viewer.update_tracks(tracks=tracks, name="test")
    seg_layer = tracks_viewer.tracking_layers.seg_layer
    if numpy_seg:
        seg_layer.data = np.asarray(seg_layer.data[:])
        assert isinstance(seg_layer.data, np.ndarray)
    else:
        assert not isinstance(seg_layer.data, np.ndarray)
    viewer.layers.selection.active = seg_layer
    viewer.dims.set_current_step(0, 2)
    seg_layer.selected_label = 3
    assert tracks_viewer.selected_track == 2
    return tracks_viewer, seg_layer


def _new_label_button(viewer, seg_layer) -> QPushButton:
    """napari's "new" button in the layer's controls. Older napari versions (e.g.
    0.7, the lowest supported) have none, and TrackLabels.own_new_label_button then
    does nothing: skip, since clicking a missing widget kills the Qt process."""
    controls = viewer.window._qt_viewer.controls.widgets[seg_layer]
    button = controls.findChild(QPushButton, "newLabelButton")
    if button is None:
        pytest.skip("this napari version has no 'new' label button")
    return button


def _assert_new_track(tracks_viewer, seg_layer, next_node_id):
    assert seg_layer.selected_label == next_node_id
    assert tracks_viewer.selected_track not in tracks_viewer.tracks.track_id_to_node
    assert tracks_viewer.selected_track not in (0, 2)


@pytest.mark.parametrize("mode", ["paint", "erase"])
@pytest.mark.parametrize("numpy_seg", [False, True], ids=["lazy", "numpy"])
@pytest.mark.parametrize("target", ["canvas", "qt_viewer"])
def test_m_key_press_starts_a_new_track(
    viewer,
    qtbot,
    solution_tracks_3d_with_division,
    napari_new_label_calls,
    mode,
    numpy_seg,
    target,
):
    tracks_viewer, seg_layer = _setup(
        viewer, solution_tracks_3d_with_division, numpy_seg
    )
    seg_layer.mode = mode
    next_node_id = tracks_viewer.tracks.get_next_node_id()

    qt_viewer = viewer.window._qt_viewer
    widget = qt_viewer.canvas.native if target == "canvas" else qt_viewer
    qtbot.keyClick(widget, Qt.Key_M)

    assert napari_new_label_calls == []
    _assert_new_track(tracks_viewer, seg_layer, next_node_id)
    assert seg_layer.mode == mode


@pytest.mark.parametrize("numpy_seg", [False, True], ids=["lazy", "numpy"])
def test_new_label_button_starts_a_new_track(
    viewer, qtbot, solution_tracks_3d_with_division, napari_new_label_calls, numpy_seg
):
    tracks_viewer, seg_layer = _setup(
        viewer, solution_tracks_3d_with_division, numpy_seg
    )
    seg_layer.mode = "paint"
    next_node_id = tracks_viewer.tracks.get_next_node_id()

    qtbot.mouseClick(_new_label_button(viewer, seg_layer), Qt.LeftButton)

    assert napari_new_label_calls == []
    _assert_new_track(tracks_viewer, seg_layer, next_node_id)


def test_painting_after_new_label_button_adds_a_cell(
    viewer, qtbot, solution_tracks_3d_with_division, napari_new_label_calls
):
    """The stroke after "new" must add a node, not grow the selected cell."""

    tracks_viewer, seg_layer = _setup(
        viewer, solution_tracks_3d_with_division, numpy_seg=False
    )
    seg_layer.mode = "paint"
    next_node_id = tracks_viewer.tracks.get_next_node_id()
    area_of_3 = int((np.asarray(seg_layer.data[2]) == 3).sum())

    qtbot.mouseClick(_new_label_button(viewer, seg_layer), Qt.LeftButton)
    seg_layer.brush_size = 3
    seg_layer.paint((2, 60, 50, 20), seg_layer.selected_label)  # outside every cell

    assert napari_new_label_calls == []
    assert tracks_viewer.tracks.graph_solution.has_node(next_node_id)
    assert int((np.asarray(seg_layer.data[2]) == 3).sum()) == area_of_3
