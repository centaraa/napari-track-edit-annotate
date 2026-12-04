"""Regression tests for bugs found in the proofreading tabs (Proofreading, Proofreading
settings) and their shared ProofreadingSession. Each test failed before its fix.

Scoring runs in a background thread; tests that need to act while it runs replace
compute_link_scores with one that waits until released (see _Waiting).
"""

from __future__ import annotations

import json
import math
import threading

import numpy as np
import pytest
from funtracks.data_model import Tracks
from funtracks.import_export import export_to_geff, import_from_geff
from funtracks.user_actions import UserAddEdge, UserAddNode, UserDeleteEdge
from funtracks.utils.tracksdata_utils import create_empty_graph
from qtpy.QtCore import Qt

from napari_track_edit.application_menus import proofreading_session
from napari_track_edit.application_menus.proofreading_session import (
    DEFAULT_DIAMETER,
    THRESHOLD_RANGE,
    ProofreadingSession,
)
from napari_track_edit.application_menus.proofreading_settings_widget import (
    ProofreadingSettingsWidget,
)
from napari_track_edit.application_menus.proofreading_widget import (
    _TRACK,
    COLUMNS,
    ProofreadingWidget,
)
from napari_track_edit.data_views.views_coordinator.tracks_viewer import TracksViewer
from napari_track_edit.import_export.geff_io import write_geff_over
from napari_track_edit.proofreading import (
    ReviewItem,
    TracksSnapshot,
    compute_link_scores,
)
from napari_track_edit.proofreading.scores import SCORE, STEP, STEP_Z, SWAP
from napari_track_edit.proofreading.storage import (
    NEW_NODE,
    PARENT0,
    REVIEWED,
    node_key,
    node_values,
    set_baseline,
    write_link_scores,
)

N_FRAMES = 11
JUMP_BACK_XS = [10, 11, 12, 13, 14, 34, 16, 17, 18, 19, 20]  # out at frame 5, back
STEP_XS = [10, 11, 12, 13, 14, 45, 46, 47, 48, 49, 50]  # 31 px further from frame 5
N_LINKS = 20


def _tracks_with_jumps(scale=None) -> Tracks:
    """2D tracks: at y=20 a jump out and back (nodes 1-11), at y=80 a step (12-22)."""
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


_SESSIONS: list[ProofreadingSession] = []


@pytest.fixture(autouse=True)
def _close_sessions(make_napari_viewer, qtbot):
    """Stop the sessions' background scoring after a test, before its viewers go."""
    yield
    for session in _SESSIONS:
        session.close()
        qtbot.waitUntil(lambda s=session: not s.running, timeout=10000)
    _SESSIONS.clear()


def _pixel_units(session: ProofreadingSession) -> None:
    for i in range(3):
        session.set_voxel(i, 1.0)
    session.set_option("per_frame", False)
    session.set_option("diameter", 10.0)


def _viewer(make_napari_viewer, tracks: Tracks | None):
    viewer = make_napari_viewer()
    if tracks is not None:
        TracksViewer.get_instance(viewer).update_tracks(tracks, name="tracks")
    return viewer


def _session(make_napari_viewer, tracks=None, live=False) -> ProofreadingSession:
    viewer = _viewer(make_napari_viewer, tracks)
    session = ProofreadingSession.get_instance(viewer)
    _SESSIONS.append(session)
    session.live = live
    _pixel_units(session)
    return session


def _widget(make_napari_viewer, qtbot, tracks=None, viewer=None) -> ProofreadingWidget:
    viewer = viewer or _viewer(make_napari_viewer, tracks)
    widget = ProofreadingWidget(viewer)
    _SESSIONS.append(widget.session)
    widget.live.setChecked(False)
    qtbot.addWidget(widget)
    return widget


def _settings_widget(qtbot, viewer) -> ProofreadingSettingsWidget:
    widget = ProofreadingSettingsWidget(viewer)
    _SESSIONS.append(widget.session)
    qtbot.addWidget(widget)
    return widget


def _run(session, qtbot, live=False) -> None:
    session.run(live=live)
    qtbot.waitUntil(lambda: not session.running, timeout=10000)


@pytest.fixture
def after_run(make_napari_viewer, qtbot):
    """A Proofreading tab after a scoring: two items, the step first (selected)."""
    widget = _widget(make_napari_viewer, qtbot, _tracks_with_jumps())
    _pixel_units(widget.session)
    _run(widget.session, qtbot)
    assert widget.model.rowCount() == 2
    return widget


class _Waiting:
    """Stands in for compute_link_scores: blocks until stopped or released."""

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.real = proofreading_session.compute_link_scores

    def __call__(self, snapshot, settings, progress=None, should_stop=None):
        self.started.set()
        for _ in range(1000):
            if should_stop is not None and should_stop():
                raise proofreading_session.ScoringStopped
            if self.release.wait(0.01):
                return self.real(snapshot, settings)
        raise AssertionError("never released")


def _start_waiting_run(session, monkeypatch, live=False) -> _Waiting:
    waiting = _Waiting()
    monkeypatch.setattr(proofreading_session, "compute_link_scores", waiting)
    session.run(live=live)
    assert waiting.started.wait(5)
    return waiting


def _record(signal) -> list:
    calls: list = []
    signal.connect(lambda *args: calls.append(args))
    return calls


def _geff_with_axes_scale(tracks: Tracks, path, scale) -> object:
    """Export tracks to a geff whose space axes declare this scale."""
    export_to_geff(tracks, path, overwrite=True, save_segmentation=False)
    store = path / "tracks.geff" if (path / "tracks.geff").exists() else path
    attrs_file = store / ".zattrs"
    if not attrs_file.exists():
        attrs_file = store / "zarr.json"
    attrs = json.loads(attrs_file.read_text())
    geff = attrs["geff"] if "geff" in attrs else attrs["attributes"]["geff"]
    space = [ax for ax in geff["axes"] if ax["type"] == "space"]
    for ax, value in zip(space, scale, strict=True):
        ax["scale"] = value
    attrs_file.write_text(json.dumps(attrs))
    return store


# ---------------------------------------------------------------- bug 1: sorting


def test_sorting_keeps_the_selected_item(after_run, qtbot):
    """Sorting the full list kept the selection on the row number: "Links correct"
    then marked another item than the one shown in the panel."""
    widget = after_run
    widget.show_list.setChecked(True)
    widget.table.selectRow(0)
    shown = widget.model.items[0]
    panel = widget.item_label.text()
    other = widget.model.items[1]
    # sort by track so that the shown item moves to the other row
    order = Qt.DescendingOrder if shown.track_id < other.track_id else Qt.AscendingOrder
    widget.table.sortByColumn(_TRACK, order)
    assert widget.model.items[1] == shown

    row = widget._selected_row()
    assert row == 1
    assert widget.model.items[row] == shown
    assert widget.item_label.text() == panel
    assert widget.position_label.text().startswith("Item 2 of 2")

    widget.correct_button.click()
    tracks = widget.session.run_tracks
    assert all(node_values(tracks, list(shown.targets), REVIEWED))
    assert not any(node_values(tracks, list(other.targets), REVIEWED))


# ------------------------------------------------- bug 2: qc defaults after loading


def test_qc_defaults_restored_without_proofreading_tab(make_napari_viewer, tmp_path):
    """A geff with qc_* columns shown without a proofreading tab: new nodes got
    qc_parent0 = -1 (an original root) and scores of 0.0 instead of -2 and NaN."""
    tracks = _tracks_with_jumps()
    snapshot = TracksSnapshot.from_tracks(tracks)
    set_baseline(tracks, snapshot)
    write_link_scores(tracks, compute_link_scores(snapshot))
    write_geff_over(tracks, tmp_path / "tracks.geff")
    loaded = import_from_geff(tmp_path / "tracks.geff")

    viewer = make_napari_viewer()
    tracks_viewer = TracksViewer.get_instance(viewer)
    tracks_viewer.update_tracks(loaded, name="loaded")
    assert getattr(tracks_viewer, "_proofreading_session", None) is None

    track_key = loaded.features.tracklet_key
    for node, t in ((100, 3), (101, 4)):
        UserAddNode(
            loaded,
            node=node,
            attributes={"t": t, "pos": [50.0, 50.0], track_key: node},
        )
    UserAddEdge(loaded, (100, 101))
    assert loaded.get_node_attr(101, PARENT0) == NEW_NODE
    assert math.isnan(loaded.get_node_attr(101, node_key(SCORE)))
    assert math.isnan(loaded.get_edge_attr((100, 101), SCORE))


# --------------------------------------------- bug 3: positions already in µm


def test_geff_axes_scale_not_applied_twice(make_napari_viewer, qtbot, tmp_path):
    """A geff whose axes declare a scale: funtracks puts the positions in µm on
    import but the tracks get no scale, and the scoring multiplied them by the
    voxel size again."""
    store = _geff_with_axes_scale(_tracks_with_jumps(), tmp_path / "g", [2.0, 0.5])
    loaded = import_from_geff(store)
    assert loaded.scale is None

    viewer = make_napari_viewer()
    widget = _widget(make_napari_viewer, qtbot, viewer=viewer)
    settings = _settings_widget(qtbot, viewer)
    session = widget.session
    tracks_viewer = TracksViewer.get_instance(viewer)
    tracks_viewer.tracks_list._add_loaded((loaded, "scaled", store))
    assert tracks_viewer.tracks is loaded

    assert session.positions_in_world
    # the axes scale is the voxel size of the nuclei's pixels
    assert session.voxel_size() == pytest.approx((2.0, 0.5))
    assert settings.positions_in_world.isChecked()
    assert settings.voxel_label.text() == "Voxel size for node sizes (y, x)"

    _run(session, qtbot)
    rows = {int(n): i for i, n in enumerate(session.snapshot.node_ids)}
    np.testing.assert_allclose(
        session.snapshot.positions[rows[17]], loaded.get_positions([17])[0]
    )
    # the 31 px step is 31 × 0.5 µm, not 31 × 0.5 × 0.5
    assert loaded.get_edge_attr((16, 17), STEP) == pytest.approx(31 * 0.5)


def test_user_can_say_positions_are_in_um(make_napari_viewer, qtbot):
    """Tracks without a scale whose positions are µm already (e.g. a geff saved
    again, which no longer declares the scale): the user ticks the box."""
    viewer = _viewer(make_napari_viewer, _tracks_with_jumps())
    settings = _settings_widget(qtbot, viewer)
    session = settings.session
    session.live = False
    assert not session.positions_in_world
    assert settings.positions_in_world.isVisibleTo(settings)
    assert settings.voxel_label.text() == "Voxel size for scoring (y, x)"

    settings.positions_in_world.setChecked(True)
    assert session.positions_in_world
    assert settings.voxel_label.text() == "Voxel size for node sizes (y, x)"
    _run(session, qtbot)
    assert session.tracks.get_edge_attr((16, 17), STEP) == pytest.approx(31.0)
    # tracks with a scale: the box is not offered
    session.tracks_viewer.update_tracks(
        _tracks_with_jumps(scale=[1.0, 2.0, 2.0]), name="scaled"
    )
    assert not settings.positions_in_world.isVisibleTo(settings)


# ------------------------------------- bugs 4, 5, 11: changes made while scoring


def test_settings_changed_during_first_run_score_again(
    make_napari_viewer, qtbot, monkeypatch
):
    session = _session(make_napari_viewer, _tracks_with_jumps())
    waiting = _start_waiting_run(session, monkeypatch)
    session.update_settings(window=1, min_reference=1)
    messages = _record(session.message)
    waiting.release.set()
    qtbot.waitUntil(
        lambda: not session.running and session.last_was_live, timeout=10000
    )
    assert messages[0] == (
        (
            f"{N_LINKS} links scored. Original links recorded (qc_parent0). "
            "Settings changed while scoring; scoring again."
        ),
    )
    fresh = compute_link_scores(session.snapshot, session.settings)
    np.testing.assert_allclose(
        session.scores.values[STEP_Z], fresh.values[STEP_Z], equal_nan=True
    )


def test_stop_does_not_score_again(make_napari_viewer, qtbot, monkeypatch):
    session = _session(make_napari_viewer, _tracks_with_jumps(), live=True)
    _run(session, qtbot)
    scores = session.scores
    _start_waiting_run(session, monkeypatch, live=True)
    session.update_settings(window=2)  # while scoring
    UserDeleteEdge(session.tracks, (1, 2))  # and an edit
    messages = _record(session.message)
    running = _record(session.running_changed)
    session.stop()
    qtbot.waitUntil(lambda: not session.running, timeout=5000)
    qtbot.wait(800)
    assert running == [(False,)]
    assert messages == [("Scoring stopped.",)]
    assert session.scores is scores


# ------------------------------------- bug 6: edits during the first scoring


def test_link_edited_during_first_run_gets_qc_in(
    make_napari_viewer, qtbot, monkeypatch
):
    session = _session(make_napari_viewer, _tracks_with_jumps())
    tracks = session.tracks
    waiting = _start_waiting_run(session, monkeypatch)
    UserDeleteEdge(tracks, (16, 17))
    waiting.release.set()
    qtbot.waitUntil(lambda: not session.running, timeout=10000)

    assert tracks.get_node_attr(17, PARENT0) == 16
    index = [tuple(e) for e in session.scores.edges.tolist()].index((16, 17))
    assert tracks.get_node_attr(17, node_key(STEP)) == pytest.approx(
        session.scores.values[STEP][index]
    )


# ------------------------------------- bug 7: shared z-score settings


def test_step_switch_does_not_lock_shared_settings(make_napari_viewer, qtbot):
    viewer = _viewer(make_napari_viewer, _tracks_with_jumps())
    settings = _settings_widget(qtbot, viewer)
    settings.step_box.setChecked(False)
    assert settings.window.isEnabled()
    assert settings.min_reference.isEnabled()
    assert settings.session.settings.size


def test_min_reference_at_most_twice_the_window(make_napari_viewer, qtbot):
    """More reference links than 2 × window gave every link a NaN z-score."""
    viewer = _viewer(make_napari_viewer, None)
    settings = _settings_widget(qtbot, viewer)
    settings.min_reference.setValue(6)
    settings.window.setValue(2)
    assert settings.min_reference.maximum() == 4
    assert settings.min_reference.value() == 4
    assert settings.session.settings.min_reference == 4
    assert settings.session.settings.window == 2


# ------------------------------------- bug 8: dragging a histogram line


def test_dragging_line_keeps_progress_and_range(after_run, qtbot):
    widget = after_run
    settings = _settings_widget(qtbot, widget.viewer)
    done = widget.model.items[0]
    widget.links_correct_and_next()  # item 0 reviewed, item 1 selected
    selected = widget.model.items[widget._selected_row()]

    histogram = settings.histograms[SCORE]
    histogram.line.setValue(2.9)
    histogram.line.sigPositionChangeFinished.emit(histogram.line)

    assert widget.threshold.value() == pytest.approx(2.9)
    assert widget.model.items[widget._selected_row()] == selected
    assert widget.model.status[widget.model.items.index(done)] == "reviewed"

    histogram.line.setValue(5000.0)
    histogram.line.sigPositionChangeFinished.emit(histogram.line)
    assert widget.session.thresholds[SCORE] == THRESHOLD_RANGE[1]
    assert histogram.line.value() == pytest.approx(THRESHOLD_RANGE[1])
    assert widget.threshold.value() == pytest.approx(THRESHOLD_RANGE[1])


# ------------------------------------- bug 9: diameter of other tracks


def test_diameter_not_carried_over_to_tracks_without_sizes(make_napari_viewer, qtbot):
    tracks = _tracks_with_jumps()
    _add_num_pixels(tracks, 400.0)
    viewer = _viewer(make_napari_viewer, tracks)
    settings = _settings_widget(qtbot, viewer)
    session = settings.session
    assert session.diameter != pytest.approx(DEFAULT_DIAMETER)
    session.tracks_viewer.update_tracks(_tracks_with_jumps(), name="no sizes")
    assert session.diameter == pytest.approx(DEFAULT_DIAMETER)
    assert settings.diameter.value() == pytest.approx(DEFAULT_DIAMETER)


# ------------------------------------- bug 12 and reopened tabs


def test_reopened_tabs_show_the_session_state(make_napari_viewer, qtbot, monkeypatch):
    session = _session(make_napari_viewer, _tracks_with_jumps())
    session.set_option("per_frame", False)
    waiting = _start_waiting_run(session, monkeypatch)
    widget = _widget(make_napari_viewer, qtbot, viewer=session.viewer)
    settings = _settings_widget(qtbot, session.viewer)
    assert not widget.run_button.isEnabled()
    assert widget.stop_button.isEnabled()
    assert not settings.diameter_window.isEnabled()
    waiting.release.set()
    qtbot.waitUntil(lambda: not session.running, timeout=10000)
    assert widget.run_button.isEnabled()


# ------------------------------------- proofreader: closing and cleanup


def test_viewer_close_closes_the_session(make_napari_viewer, qtbot, monkeypatch):
    viewer = _viewer(make_napari_viewer, _tracks_with_jumps())
    session = ProofreadingSession.get_instance(viewer)
    _SESSIONS.append(session)
    tracks = session.tracks
    waiting = _start_waiting_run(session, monkeypatch)
    viewer.window._qt_window.destroyed.emit()
    assert session._closed
    waiting.release.set()
    qtbot.waitUntil(lambda: not session.running, timeout=10000)
    # the result is not written to the tracks of a closed viewer
    assert session.scores is None
    assert PARENT0 not in tracks.features
    assert not session._rescore_timer.isActive()


def test_deferred_status_refresh_after_cleanup(after_run, qtbot, monkeypatch):
    widget = after_run
    calls = []
    monkeypatch.setattr(widget, "refresh_status", lambda: calls.append(1))
    widget._on_tracks_updated()
    widget.cleanup()
    qtbot.wait(20)
    assert calls == []


# ------------------------------------- proofreader: cheap updates


def test_voxel_change_does_not_read_the_graph(make_napari_viewer, monkeypatch):
    tracks = _tracks_with_jumps()
    _add_num_pixels(tracks, 400.0)
    session = _session(make_napari_viewer, tracks)
    reads = []
    real = proofreading_session.raw_node_sizes
    monkeypatch.setattr(
        proofreading_session,
        "raw_node_sizes",
        lambda *a: reads.append(1) or real(*a),
    )
    session.set_option("diameter", 12.5)  # typed by the user
    session.set_voxel(2, 0.5)
    session.set_option("diameter_window", 4)
    assert reads == []
    assert session.diameter == pytest.approx(12.5)  # a typed diameter is kept
    assert session.frame_diameters
    # Recompute reads the sizes again and measures the diameter
    session.measure_diameters(quiet=False)
    assert reads == [1]
    assert session.diameter != pytest.approx(12.5)


def test_live_update_writes_only_changed_links(make_napari_viewer, qtbot, monkeypatch):
    session = _session(make_napari_viewer, _tracks_with_jumps(), live=True)
    _run(session, qtbot)
    graph = session.tracks.graph_full
    written = []
    real = graph.update_edge_attrs

    def counting(*args, **kwargs):
        written.append(len(kwargs["edge_ids"]))
        return real(*args, **kwargs)

    monkeypatch.setattr(graph, "update_edge_attrs", counting)
    scores = session.scores
    UserDeleteEdge(session.tracks, (1, 2))
    qtbot.waitUntil(
        lambda: session.scores is not scores and not session.running, timeout=10000
    )
    assert len(written) == 1
    assert 0 < written[0] < N_LINKS - 1


# ------------------------------------- design decisions and texts


def test_threshold_applies_while_typing(after_run, qtbot):
    widget = after_run
    widget.threshold.setValue(30.0)  # no Enter, no focus change
    qtbot.waitUntil(
        lambda: widget.session.thresholds[SCORE] == pytest.approx(30.0), timeout=2000
    )
    assert widget.model.rowCount() == 1


def test_threshold_box_shows_the_unit(after_run):
    widget = after_run
    assert widget.threshold.suffix() == ""
    widget.review_by.setCurrentIndex(widget.review_by.findData(STEP))
    assert widget.threshold.suffix() == " µm/frame"


def test_texts(after_run):
    widget = after_run
    assert COLUMNS[_TRACK] == "Track(s)"
    assert widget.stop_button.toolTip() == (
        "Stop the scoring. Scores from an earlier scoring of these tracks are kept."
    )
    assert "only for each node's original link" in widget.run_button.toolTip()


def test_panel_escapes_rich_text(after_run):
    widget = after_run
    item = ReviewItem(SWAP, 2.0, ((5, 6), (16, 17)), 1, (4, 5), other_track_ids=(2,))
    widget.model.set_items([item])
    widget.table.selectRow(0)
    text = widget.item_label.text()
    assert "Tracks 1 &amp; 2" in text
    assert " & " not in text


# ------------------------------------- geff axes scale: every way tracks are loaded


def _no_error_dialogs(monkeypatch) -> None:
    """A modal error dialog would block the test: fail on it instead."""
    from napari_track_edit.data_views.views_coordinator import tracks_list

    def fail(parent, title, text):
        raise AssertionError(text)

    monkeypatch.setattr(tracks_list.QMessageBox, "critical", fail)


def test_sample_tracks_geff_axes_scale_recorded(qtbot, tmp_path, monkeypatch):
    """An example geff whose axes declare a scale: recorded like a loaded geff, so
    that proofreading does not scale its positions again."""
    from napari_track_edit.data_views.views_coordinator import tracks_list
    from napari_track_edit.proofreading.snapshot import positions_axes_scale

    store = _geff_with_axes_scale(_tracks_with_jumps(), tmp_path / "g", [2.0, 0.5])
    monkeypatch.setattr(
        tracks_list, "sample_tracks_path", lambda name, reporthook=None: store
    )
    _no_error_dialogs(monkeypatch)
    widget = tracks_list.TracksList()
    qtbot.addWidget(widget)
    with qtbot.waitSignal(widget.tracks_loaded) as blocker:
        widget.load_sample_tracks("example")

    loaded = blocker.args[0]
    assert loaded.scale is None
    assert positions_axes_scale(loaded) == (2.0, 0.5)


def test_loading_survives_a_failing_axes_scale_check(qtbot, tmp_path, monkeypatch):
    """Reading the geff's axes must never break a load."""
    from napari_track_edit.data_views.views_coordinator import tracks_list
    from napari_track_edit.proofreading import snapshot
    from napari_track_edit.proofreading.snapshot import positions_axes_scale

    store = _geff_with_axes_scale(_tracks_with_jumps(), tmp_path / "g", [2.0, 0.5])
    loaded = import_from_geff(store)

    def broken(tracks, path):
        raise RuntimeError("unreadable metadata")

    monkeypatch.setattr(snapshot, "record_geff_axes_scale", broken)
    _no_error_dialogs(monkeypatch)
    widget = tracks_list.TracksList()
    qtbot.addWidget(widget)
    with qtbot.waitSignal(widget.tracks_loaded):
        widget._add_loaded((loaded, "scaled", store))

    assert widget.tracks_list.count() == 1
    assert positions_axes_scale(loaded) is None


def test_tracks_without_a_source_path_get_no_axes_scale(qtbot, tmp_path):
    """Tracks that do not come from a file (e.g. a database): nothing recorded, so
    their positions are taken as pixels."""
    from napari_track_edit.data_views.views_coordinator import tracks_list
    from napari_track_edit.proofreading.snapshot import positions_axes_scale

    store = _geff_with_axes_scale(_tracks_with_jumps(), tmp_path / "g", [2.0, 0.5])
    loaded = import_from_geff(store)
    widget = tracks_list.TracksList()
    qtbot.addWidget(widget)
    widget._add_loaded((loaded, "no path", None))
    assert widget.tracks_list.count() == 1
    assert positions_axes_scale(loaded) is None
