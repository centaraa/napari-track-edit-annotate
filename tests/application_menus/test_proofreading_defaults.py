"""The user's proofreading defaults and the frames to proofread, in the GUI.

- Defaults (proofreading.user_defaults): saved on change (debounced), loaded by a
  new session, damaged / old / invalid files, "Reset to defaults". The config dir is
  redirected for every test (tests/conftest.py: user_config_dir).
- Frames to proofread (proofreading.geff_meta): the controls of the settings tab, the
  label of the Proofreading tab, the lists and histograms limited to the window, and
  the window kept in the geff through save, reload and export.
"""

from __future__ import annotations

import gc
import json

import numpy as np
import pytest
import zarr
from funtracks.data_model import Tracks
from funtracks.import_export import import_from_geff
from funtracks.utils.tracksdata_utils import create_empty_graph
from qtpy.QtCore import QEvent
from qtpy.QtWidgets import QApplication, QDialog, QMessageBox

from napari_track_edit.application_menus.proofreading_session import (
    DEFAULT_VOXEL_SIZE,
    SCORE_INFO,
    ProofreadingSession,
)
from napari_track_edit.application_menus.proofreading_settings_widget import (
    ProofreadingSettingsWidget,
    counted_values,
)
from napari_track_edit.application_menus.proofreading_widget import (
    NOTHING_LISTED,
    ProofreadingWidget,
)
from napari_track_edit.data_views.views_coordinator.tracks_viewer import TracksViewer
from napari_track_edit.import_export.geff_io import write_geff_over
from napari_track_edit.import_export.menus import export_dialog
from napari_track_edit.proofreading import ReviewSettings, ScoreSettings
from napari_track_edit.proofreading.geff_meta import (
    NAMESPACE,
    SECTION,
    get_frame_window,
    read_frame_window,
    set_frame_window,
)
from napari_track_edit.proofreading.review import SUSPICIOUS
from napari_track_edit.proofreading.scores import (
    SCORE,
    STEP,
    STEP_Z,
    SWAP,
    TRACK_SIZE,
)
from napari_track_edit.proofreading.user_defaults import (
    SCHEMA_VERSION,
    read_user_defaults,
    settings_path,
)

N_FRAMES = 11
JUMP_BACK_XS = [10, 11, 12, 13, 14, 34, 16, 17, 18, 19, 20]
STEP_XS = [10, 11, 12, 13, 14, 45, 46, 47, 48, 49, 50]


def _tracks() -> Tracks:
    """2D tracks: a jump out and back at frame 5 (nodes 1-11) and a 31 px step into
    frame 5 (nodes 12-22)."""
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


_SESSIONS: list[ProofreadingSession] = []


@pytest.fixture(autouse=True)
def _close_sessions(make_napari_viewer, qtbot):
    """Stop the sessions' background scoring after a test, before its viewers go."""
    yield
    for session in _SESSIONS:
        session.close()
        qtbot.waitUntil(lambda s=session: not s.running, timeout=10000)
    _SESSIONS.clear()
    # Destroy this test's widgets now (their pyqtgraph histograms included), not
    # whenever the garbage collector next runs: a histogram destroyed during a
    # later test's event processing gets events for its deleted parts (an access
    # violation in pyqtgraph's LabelItem / InfiniteLine). Closing leaves the
    # deletes to deleteLater, which only the event loop runs (see
    # tests/data_views/conftest.py).
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    gc.collect()


def _app(make_napari_viewer, qtbot, tracks: Tracks | None = None):
    """A viewer with both tabs (and the tracks in the list, shown)."""
    viewer = make_napari_viewer()
    tracks_viewer = TracksViewer.get_instance(viewer)
    if tracks is not None:
        tracks_viewer.tracks_list.add_tracks(tracks, "tracks")
    settings = ProofreadingSettingsWidget(viewer)
    widget = ProofreadingWidget(viewer)
    qtbot.addWidget(settings)
    qtbot.addWidget(widget)
    session = settings.session
    _SESSIONS.append(session)
    return session, settings, widget, tracks_viewer


def _score(session, qtbot) -> None:
    session.user_voxel = [1.0, 1.0, 1.0]
    session.per_frame = False
    session.diameter = 10.0
    session.run()
    qtbot.waitUntil(lambda: not session.running, timeout=30000)
    assert session.scores is not None


def _stored() -> dict:
    return json.loads(settings_path().read_text(encoding="utf-8"))


def _answer(monkeypatch, answer) -> None:
    monkeypatch.setattr(QMessageBox, "question", lambda *_a, **_k: answer)


# ---------------------------------------------------------------- defaults


def test_settings_saved_and_loaded_by_a_new_session(make_napari_viewer, qtbot):
    session, _, _, _ = _app(make_napari_viewer, qtbot)
    assert not settings_path().exists()
    session.update_settings(window=5, swap=False, combine=(STEP_Z,), step_floor=0.2)
    session.set_threshold(SCORE, 4.5)
    session.set_threshold(SUSPICIOUS, 3.0)
    session.update_review_settings(missed_radius=2.5, border_yx_only=True)
    session.set_voxel(0, 2.0)
    session.set_option("per_frame", False)
    session.set_option("diameter_window", 4)
    session.set_live(False)
    assert not settings_path().exists()  # debounced
    qtbot.waitUntil(settings_path().exists, timeout=5000)
    stored = _stored()
    assert stored["version"] == SCHEMA_VERSION
    assert stored["score_settings"]["window"] == 5
    assert stored["thresholds"][SCORE] == 4.5

    session2, settings2, widget2, _ = _app(make_napari_viewer, qtbot)
    assert session2 is not session
    assert session2.defaults_message is None
    assert session2.settings == ScoreSettings(
        window=5, swap=False, combine=(STEP_Z,), step_floor=0.2
    )
    assert session2.thresholds[SCORE] == 4.5
    assert session2.thresholds[SUSPICIOUS] == 3.0
    assert session2.review_settings == ReviewSettings(
        missed_radius=2.5, border_yx_only=True
    )
    assert session2.user_voxel == [2.0, *DEFAULT_VOXEL_SIZE[1:]]
    assert session2.per_frame is False
    assert session2.diameter_window == 4
    assert session2.live is False
    # and the tabs show them
    assert settings2.window.value() == 5
    assert not settings2.swap_box.isChecked()
    assert settings2.step_floor.value() == pytest.approx(0.2)
    assert [k for k, c in settings2.combine_checks.items() if c.isChecked()] == [STEP_Z]
    assert settings2.histograms[SCORE].line.value() == pytest.approx(4.5)
    assert settings2.threshold_spins[SUSPICIOUS].value() == 3.0
    assert settings2.missed_radius.value() == pytest.approx(2.5)
    assert settings2.border_yx_only.isChecked()
    assert settings2.voxel_spins[0].value() == pytest.approx(2.0)
    assert not settings2.per_frame.isChecked()
    assert settings2.diameter_window.value() == 4
    assert not widget2.live.isChecked()
    assert widget2.threshold.value() == pytest.approx(4.5)


def test_close_saves_a_pending_change(make_napari_viewer, qtbot):
    session, _, _, _ = _app(make_napari_viewer, qtbot)
    session.set_threshold(SCORE, 6.0)
    assert not settings_path().exists()
    session.close()
    assert _stored()["thresholds"][SCORE] == 6.0


def test_the_frame_window_and_typed_diameter_are_not_defaults(
    make_napari_viewer, qtbot
):
    session, _, _, _ = _app(make_napari_viewer, qtbot, _tracks())
    session.set_frame_window((2, 8))
    session.set_option("diameter", 25.0)
    session.save_defaults()
    assert set(_stored()) == {
        "version",
        "score_settings",
        "review_settings",
        "thresholds",
        "voxel_size",
        "per_frame",
        "diameter_window",
        "live",
        "tuning_library",
        "tuning_target",
    }


@pytest.mark.parametrize("content", ["{not json", "[1, 2]", "\x00\x01"])
def test_damaged_file_gives_defaults_and_a_message(make_napari_viewer, qtbot, content):
    settings_path().write_text(content, encoding="utf-8")
    session, settings, _, _ = _app(make_napari_viewer, qtbot)
    assert session.settings == ScoreSettings()
    assert session.thresholds == {k: i.threshold for k, i in SCORE_INFO.items()}
    assert session.defaults_message
    assert settings.status.text() == session.defaults_message
    # the next change writes a good file
    session.set_threshold(SCORE, 4.0)
    session.save_defaults()
    assert _stored()["thresholds"][SCORE] == 4.0


def test_missing_file_gives_defaults_without_message(make_napari_viewer, qtbot):
    session, settings, _, _ = _app(make_napari_viewer, qtbot)
    assert session.settings == ScoreSettings()
    assert session.review_settings == ReviewSettings()
    assert session.user_voxel == list(DEFAULT_VOXEL_SIZE)
    assert session.live and session.per_frame
    assert session.defaults_message is None
    assert settings.status.text() == ""


def test_invalid_values_keep_their_defaults(make_napari_viewer, qtbot):
    settings_path().write_text(
        json.dumps(
            {
                "version": SCHEMA_VERSION,
                "score_settings": {"window": 2, "min_reference": 9},  # > 2 * window
                "review_settings": {"gap_frames": -3, "min_border": 2.0},
                "thresholds": {SCORE: "high", TRACK_SIZE: 5000, "unknown": 1.0},
                "voxel_size": [0.0, 1.0, 1.0],
                "per_frame": "yes",
                "diameter_window": 3,
                "something_new": {"a": 1},
            }
        ),
        encoding="utf-8",
    )
    session, settings, _, _ = _app(make_napari_viewer, qtbot)
    assert session.settings == ScoreSettings()
    assert session.review_settings == ReviewSettings(min_border=2.0)
    assert session.thresholds[SCORE] == SCORE_INFO[SCORE].threshold
    assert session.thresholds[TRACK_SIZE] == 1000.0  # clamped to its range
    assert "unknown" not in session.thresholds
    assert session.user_voxel == list(DEFAULT_VOXEL_SIZE)
    assert session.per_frame is True
    assert session.diameter_window == 3
    message = session.defaults_message
    for name in ("score_settings", "gap_frames", "thresholds.qc_score", "voxel_size"):
        assert name in message
    assert settings.status.text() == message


@pytest.mark.parametrize(
    ("version", "message"), [(0, False), (None, False), (99, True)]
)
def test_other_versions(make_napari_viewer, qtbot, version, message):
    data = {"thresholds": {SCORE: 5.0}, "live": False}
    if version is not None:
        data["version"] = version
    settings_path().write_text(json.dumps(data), encoding="utf-8")
    session, _, _, _ = _app(make_napari_viewer, qtbot)
    assert session.thresholds[SCORE] == 5.0
    assert session.live is False
    assert bool(session.defaults_message) is message


def test_reset_to_defaults(make_napari_viewer, qtbot, monkeypatch):
    session, settings, widget, _ = _app(make_napari_viewer, qtbot, _tracks())
    session.set_frame_window((2, 8))
    settings.window.setValue(6)
    settings.swap_box.setChecked(False)
    settings.combine_checks[STEP_Z].setChecked(False)
    settings.suspicious_sep.setValue(1.5)
    settings.threshold_spins[SUSPICIOUS].setValue(4.0)
    settings.per_frame.setChecked(False)
    settings.voxel_spins[1].setValue(0.5)
    widget.live.setChecked(False)
    session.set_threshold(SCORE, 7.0)
    assert session.settings != ScoreSettings()

    _answer(monkeypatch, QMessageBox.No)
    settings.reset_button.click()
    assert session.settings.window == 6  # not reset

    _answer(monkeypatch, QMessageBox.Yes)
    settings.reset_button.click()
    assert session.settings == ScoreSettings()
    assert session.review_settings == ReviewSettings()
    assert session.thresholds == {k: i.threshold for k, i in SCORE_INFO.items()}
    assert session.user_voxel == list(DEFAULT_VOXEL_SIZE)
    assert session.per_frame and session.live
    assert session.frame_window == (2, 8)  # belongs to the tracks
    # the tabs show the defaults
    assert settings.window.value() == ScoreSettings().window
    assert settings.swap_box.isChecked()
    assert all(c.isChecked() for c in settings.combine_checks.values())
    assert settings.suspicious_sep.value() == ReviewSettings().suspicious_sep_min
    assert (
        settings.threshold_spins[SUSPICIOUS].value() == SCORE_INFO[SUSPICIOUS].threshold
    )
    assert settings.per_frame.isChecked()
    assert settings.voxel_spins[1].value() == pytest.approx(DEFAULT_VOXEL_SIZE[1])
    assert settings.histograms[SCORE].line.value() == SCORE_INFO[SCORE].threshold
    assert widget.live.isChecked()
    assert widget.threshold.value() == SCORE_INFO[SCORE].threshold
    assert "defaults" in settings.status.text()
    # and saved so at once
    stored = _stored()
    assert stored["score_settings"]["window"] == ScoreSettings().window
    assert stored["thresholds"][SCORE] == SCORE_INFO[SCORE].threshold


def test_reset_scores_again(make_napari_viewer, qtbot, monkeypatch):
    session, settings, _, _ = _app(make_napari_viewer, qtbot, _tracks())
    session.update_settings(swap=False)
    _score(session, qtbot)
    assert np.all(session.scores.values[SWAP] == 0)  # switched off
    _answer(monkeypatch, QMessageBox.Yes)
    settings.reset_button.click()
    assert session.settings.swap
    assert session._rescore_timer.isActive() or session.running
    qtbot.waitUntil(
        lambda: not session._rescore_timer.isActive() and not session.running,
        timeout=30000,
    )
    assert session.last_was_live


# ---------------------------------------------------------------- frame window


def _step_box(settings, qtbot, box, value) -> None:
    """Set a frame box as the arrows do, and wait for the debounced window."""
    box.setValue(value)
    qtbot.waitUntil(lambda: not settings._window_timer.isActive(), timeout=2000)


def test_window_controls(make_napari_viewer, qtbot):
    session, settings, widget, _ = _app(make_napari_viewer, qtbot, _tracks())
    assert settings.whole_movie.isChecked()
    assert not settings.window_from.isEnabled()
    assert (settings.window_from.value(), settings.window_to.value()) == (0, 10)
    assert widget.window_label.text() == "Frames to proofread: whole movie"

    settings.whole_movie.setChecked(False)
    assert session.frame_window == (0, 10)
    assert settings.window_from.isEnabled() and settings.window_to.isEnabled()
    _step_box(settings, qtbot, settings.window_from, 3)
    assert session.frame_window == (3, 10)
    assert widget.window_label.text() == "Frames to proofread: frames 3–10"
    _step_box(settings, qtbot, settings.window_to, 2)  # before "from": "from" follows
    assert session.frame_window == (2, 2)
    assert settings.window_from.value() == 2
    _step_box(settings, qtbot, settings.window_to, 6)
    _step_box(settings, qtbot, settings.window_from, 8)  # after "to": "to" follows
    assert session.frame_window == (8, 8)

    settings.whole_movie.setChecked(True)
    assert session.frame_window is None
    assert not settings.window_from.isEnabled()
    assert widget.window_label.text() == "Frames to proofread: whole movie"
    # unticked again: back to the frames used last for these tracks
    settings.whole_movie.setChecked(False)
    assert session.frame_window == (8, 8)
    assert (settings.window_from.value(), settings.window_to.value()) == (8, 8)
    settings.whole_movie.setChecked(True)

    # set elsewhere (e.g. a script): the controls follow
    session.set_frame_window((4, 9))
    assert not settings.whole_movie.isChecked()
    assert (settings.window_from.value(), settings.window_to.value()) == (4, 9)
    assert get_frame_window(session.tracks) == (4, 9)


def test_window_steps_are_debounced(make_napari_viewer, qtbot):
    """Stepping a frame box lists again once, shortly after the last step; Enter (or
    leaving the box) lists at once."""
    session, settings, _, _ = _app(make_napari_viewer, qtbot, _tracks())
    settings.whole_movie.setChecked(False)
    changes = []
    session.frame_window_changed.connect(lambda: changes.append(session.frame_window))
    for value in (1, 2, 3):
        settings.window_from.setValue(value)
    assert session.frame_window == (0, 10) and changes == []
    qtbot.waitUntil(lambda: changes == [(3, 10)], timeout=2000)
    settings.window_to.setValue(7)
    settings.window_to.editingFinished.emit()  # Enter
    assert changes == [(3, 10), (3, 7)]
    assert not settings._window_timer.isActive()


def test_window_outside_the_movie_is_kept_with_a_warning(make_napari_viewer, qtbot):
    session, settings, _, _ = _app(make_napari_viewer, qtbot, _tracks())
    assert settings.window_warning.isHidden()
    session.set_frame_window((50, 60))  # the tracks have frames 0-10
    assert session.frame_window == (50, 60)
    assert not settings.window_warning.isHidden()
    assert "0–10" in settings.window_warning.text()
    session.set_frame_window((5, 60))  # partly inside: fine
    assert settings.window_warning.isHidden()
    assert "database" in settings.window_from.toolTip()


def test_window_without_tracks(make_napari_viewer, qtbot):
    session, settings, widget, _ = _app(make_napari_viewer, qtbot)
    assert not settings.whole_movie.isEnabled()
    session.set_frame_window((1, 2))  # no tracks: nothing to set it on
    assert session.frame_window is None
    assert widget.window_label.text() == "Frames to proofread: whole movie"


def test_window_per_tracks(make_napari_viewer, qtbot):
    """Each tracks object keeps its own window; showing other tracks shows theirs."""
    first, second = _tracks(), _tracks()
    session, settings, widget, tracks_viewer = _app(make_napari_viewer, qtbot, first)
    session.set_frame_window((2, 5))
    tracks_viewer.tracks_list.add_tracks(second, "second")  # selected: shown
    assert session.tracks is second
    assert session.frame_window is None
    assert settings.whole_movie.isChecked()
    session.set_frame_window((6, 7))
    tracks_viewer.tracks_list.tracks_list.setCurrentRow(0)
    assert session.tracks is first
    assert session.frame_window == (2, 5)
    assert widget.window_label.text() == "Frames to proofread: frames 2–5"
    assert get_frame_window(second) == (6, 7)


def test_window_filters_list_and_histograms(make_napari_viewer, qtbot):
    session, settings, widget, _ = _app(make_napari_viewer, qtbot, _tracks())
    _score(session, qtbot)
    widget.review_by.setCurrentIndex(widget.review_by.findData(STEP))
    widget.threshold.setValue(10.0)
    widget._on_threshold_edited()
    full = list(widget.model.items)
    # the jump out (into frame 5) and back (into 6) is one item; the step into 5
    assert sorted(item.links for item in full) == [((5, 6), (6, 7)), ((16, 17),)]
    histogram = settings.histograms[STEP]
    assert len(histogram.values) == 20

    session.set_frame_window((6, 10))  # only the jump back is inside: whole item
    assert [item.links for item in widget.model.items] == [((5, 6), (6, 7))]
    assert len(histogram.values) == 10  # links into frames 6-10, both tracks
    assert "(frames 6–10)" in histogram.label.text()
    assert "1 of 10 links (frames 6–10)" in histogram.label.text()

    session.set_frame_window((7, 10))
    assert widget.model.items == []
    assert widget.position_label.text().startswith(NOTHING_LISTED)
    assert "frames 7–10" in widget.position_label.text()
    assert len(histogram.values) == 8

    session.set_frame_window(None)
    assert sorted(item.links for item in widget.model.items) == sorted(
        item.links for item in full
    )
    assert len(histogram.values) == 20
    assert "frames" not in histogram.label.text()


def test_counted_values_in_window(make_napari_viewer, qtbot):
    """The histograms count values inside the window: links by their target frame,
    segments by their nodes."""
    session, _, _, _ = _app(make_napari_viewer, qtbot, _tracks())
    _score(session, qtbot)
    scores, snapshot = session.scores, session.snapshot
    all_steps = counted_values(scores, STEP)
    assert len(all_steps) == 20
    assert np.array_equal(counted_values(scores, STEP, snapshot, None), all_steps)
    inside = counted_values(scores, STEP, snapshot, (1, 1))
    assert len(inside) == 2
    # without the snapshot the window cannot be applied: everything
    assert len(counted_values(scores, STEP, None, (1, 1))) == 20
    segments = counted_values(scores, TRACK_SIZE)
    assert len(counted_values(scores, TRACK_SIZE, snapshot, (3, 3))) == len(segments)
    assert len(counted_values(scores, TRACK_SIZE, snapshot, (50, 60))) == 0


# ---------------------------------------------------------------- geff


def _geff_extra(path) -> dict:
    return dict(zarr.open_group(str(path), mode="r").attrs["geff"]["extra"])


def _save(tracks_viewer, folder, name="saved"):
    tracks_list = tracks_viewer.tracks_list
    tracks_list._confirm_overwrite = lambda _path: True  # no dialog
    tracks_list.save_dir_line.setText(str(folder))
    tracks_list.save_name_line.setText(name)
    tracks_list.save_tracks(tracks_list.tracks_list.currentItem())
    return folder / f"{name}.geff"


def test_window_saved_and_reloaded(make_napari_viewer, qtbot, tmp_path):
    session, settings, widget, tracks_viewer = _app(
        make_napari_viewer, qtbot, _tracks()
    )
    path = _save(tracks_viewer, tmp_path, "no_window")
    assert read_frame_window(path) is None
    assert NAMESPACE not in _geff_extra(path)

    from napari_track_edit.proofreading.geff_meta import get_geff_path

    session.set_frame_window((2, 8))
    path = _save(tracks_viewer, tmp_path)
    assert read_frame_window(path) == (2, 8)
    # the geff the tracks were saved to (recorded in a library of corrected movies)
    assert get_geff_path(session.tracks) == path
    extra = _geff_extra(path)
    assert extra[NAMESPACE][SECTION] == {"frames": [2, 8], "version": 1}
    assert "version" in extra["funtracks"]  # funtracks' own entry kept
    assert "features" in extra["funtracks"]

    tracks_viewer.tracks_list.load_tracks_from_path(path)
    loaded = session.tracks
    assert loaded is not None and get_frame_window(loaded) == (2, 8)
    assert get_geff_path(loaded) == path
    # edited since loaded: the geff no longer holds these tracks (until saved)
    from funtracks.user_actions import UserDeleteEdge

    edge = tuple(int(v) for v in next(iter(loaded.graph.edge_list())))
    UserDeleteEdge(loaded, edge)
    assert get_geff_path(loaded) is None
    assert get_geff_path(loaded, edited=True) == path
    assert session.frame_window == (2, 8)
    assert not settings.whole_movie.isChecked()
    assert (settings.window_from.value(), settings.window_to.value()) == (2, 8)
    assert widget.window_label.text() == "Frames to proofread: frames 2–8"

    # saved again over the same store: still there; whole movie: removed
    _save(tracks_viewer, tmp_path)
    assert read_frame_window(path) == (2, 8)
    assert get_geff_path(loaded) == path  # saved: up to date again
    session.set_frame_window(None)
    _save(tracks_viewer, tmp_path)
    assert read_frame_window(path) is None
    assert "version" in _geff_extra(path)["funtracks"]


@pytest.mark.parametrize("stored", [[9, 2], "2-8", None, [1, 2, 3]])
def test_missing_or_invalid_window_loads_as_whole_movie(
    make_napari_viewer, qtbot, tmp_path, stored
):
    path = tmp_path / "tracks.geff"
    write_geff_over(_tracks(), path)
    if stored is not None:
        root = zarr.open_group(str(path), mode="r+")
        geff = dict(root.attrs["geff"])
        geff["extra"] = {**geff["extra"], NAMESPACE: {SECTION: {"frames": stored}}}
        root.attrs["geff"] = geff
    session, settings, _, tracks_viewer = _app(make_napari_viewer, qtbot)
    tracks_viewer.tracks_list.load_tracks_from_path(path)
    assert session.tracks is not None
    assert session.frame_window is None
    assert settings.whole_movie.isChecked()


def test_export_to_geff_keeps_window(make_napari_viewer, qtbot, tmp_path, monkeypatch):
    """Export as geff: the window goes into the exported tracks.geff."""
    tracks = _tracks()
    set_frame_window(tracks, (3, 7))
    folder = tmp_path / "export_geff.zarr"

    class TypeDialog:
        def __init__(self, *_a, **_k):
            self.export_type = "GEFF"
            self.save_segmentation = False
            self.seg_file_format = "zarr"
            self.seg_label_attr = None
            self.rebind = False

        def exec_(self):
            return QDialog.Accepted

    class FileDialog:
        AnyFile = AcceptSave = None

        def __init__(self, *_a, **_k):
            pass

        def __getattr__(self, _name):
            return lambda *_a, **_k: None

        def exec_(self):
            return True

        def selectedFiles(self):  # noqa: N802 - Qt's name
            return [str(folder)]

    monkeypatch.setattr(export_dialog, "ExportTypeDialog", TypeDialog)
    monkeypatch.setattr(export_dialog, "QFileDialog", FileDialog)
    assert export_dialog.ExportDialog.show_export_dialog(None, tracks, "t", None)
    assert read_frame_window(folder) == (3, 7)
    assert read_frame_window(folder / "tracks.geff") == (3, 7)
    reloaded = import_from_geff(folder / "tracks.geff")
    assert len(reloaded.graph_solution.node_ids()) == 22

    # without a window nothing is added
    folder2 = tmp_path / "export2.zarr"
    folder = folder2
    assert export_dialog.ExportDialog.show_export_dialog(None, _tracks(), "t", None)
    assert read_frame_window(folder2) is None
    assert NAMESPACE not in _geff_extra(folder2 / "tracks.geff")


def test_window_follows_tracks_switched_to_a_database(
    make_napari_viewer, qtbot, monkeypatch
):
    """An export that switches the row to new (database) tracks keeps the window."""
    session, _, _, tracks_viewer = _app(make_napari_viewer, qtbot, _tracks())
    session.set_frame_window((1, 4))
    replacement = _tracks()
    monkeypatch.setattr(
        "napari_track_edit.data_views.views_coordinator.tracks_list."
        "ExportDialog.show_export_dialog",
        lambda *_a, **_k: replacement,
    )
    tracks_list = tracks_viewer.tracks_list
    tracks_list.show_export_dialog(tracks_list.tracks_list.currentItem())
    assert session.tracks is replacement
    assert session.frame_window == (1, 4)


def test_write_failure_warns_but_saves(
    make_napari_viewer, qtbot, tmp_path, monkeypatch
):
    from napari_track_edit.proofreading import geff_meta

    session, _, _, tracks_viewer = _app(make_napari_viewer, qtbot, _tracks())
    session.set_frame_window((1, 4))

    def broken(*_a):
        raise OSError("read-only")

    monkeypatch.setattr(geff_meta, "write_frame_window", broken)
    with pytest.warns(UserWarning, match="frames to proofread"):
        path = _save(tracks_viewer, tmp_path)
    assert (path / "nodes").exists()


def test_a_failed_save_is_said_once(make_napari_viewer, qtbot, tmp_path, monkeypatch):
    from napari_track_edit.proofreading import user_defaults

    session, settings, _, _ = _app(make_napari_viewer, qtbot, _tracks())
    blocker = tmp_path / "blocker"
    blocker.write_text("a file where the config folder should be")
    monkeypatch.setattr(user_defaults, "config_dir", lambda: blocker / "sub")
    said = []
    session.defaults_save_failed.connect(said.append)
    session.update_settings(window=4)
    assert not session.save_defaults()
    assert len(said) == 1
    assert "could not be saved" in settings.status.text()
    session.update_settings(window=5)
    assert not session.save_defaults()
    assert len(said) == 1  # once until a save succeeds again
    monkeypatch.setattr(user_defaults, "config_dir", lambda: tmp_path / "ok")
    assert session.save_defaults()
    assert read_user_defaults()[0]["score_settings"]["window"] == 5


def test_other_tracks_do_not_list_the_old_scores_again(make_napari_viewer, qtbot):
    """Showing other tracks drops the scores before the window of the new tracks is
    announced, so the list is not built again with scores of the old tracks."""
    first, second = _tracks(), _tracks()
    session, _, widget, tracks_viewer = _app(make_napari_viewer, qtbot, first)
    _score(session, qtbot)
    seen = []
    session.frame_window_changed.connect(lambda: seen.append(session.scores))
    built = []
    original = widget.update_review_list
    widget.update_review_list = lambda *a, **k: (
        built.append(session.scores),
        original(*a, **k),
    )
    tracks_viewer.tracks_list.add_tracks(second, "second")  # selected: shown
    assert session.tracks is second
    assert seen and all(scores is None for scores in seen)
    assert all(scores is None for scores in built)
    assert "Other tracks are shown" in widget.status.text()
