"""QA round 3: reproduced bugs of the tuning section, Add to library... and the saved
settings, in the GUI. Each test describes the expected behaviour and is marked
xfail(strict=True) until the bug is fixed."""

from __future__ import annotations

import pytest
from qtpy.QtWidgets import QMessageBox
from test_tuning_section import _comparison, _row

from napari_track_edit.application_menus.compare_dialog import CompareSummaryDialog
from napari_track_edit.application_menus.proofreading_session import (
    ProofreadingSession,
)
from napari_track_edit.application_menus.tuning_section import TuningSection
from napari_track_edit.data_views.views_coordinator.tracks_viewer import TracksViewer
from napari_track_edit.proofreading.scores import STEP
from napari_track_edit.proofreading.tuning import add_to_library
from napari_track_edit.proofreading.user_defaults import read_user_defaults

_SESSIONS: list[ProofreadingSession] = []


@pytest.fixture(autouse=True)
def _close_sessions(make_napari_viewer, qtbot):
    yield
    for session in _SESSIONS:
        session.close()
    _SESSIONS.clear()


@pytest.fixture
def library(tmp_path):
    folder = tmp_path / "library"
    for k, name in enumerate(("Pos7", "Pos12")):
        add_to_library(_comparison(2 + k), folder, name, corrected_path="c.geff")
    return folder


@pytest.fixture
def no_messages(monkeypatch):
    for kind in ("warning", "information", "critical"):
        monkeypatch.setattr(QMessageBox, kind, staticmethod(lambda *a, **k: None))


def _session(make_napari_viewer) -> ProofreadingSession:
    session = ProofreadingSession.get_instance(make_napari_viewer())
    _SESSIONS.append(session)
    return session


def _section(session, qtbot, folder) -> TuningSection:
    session.set_library_folder(str(folder))
    section = TuningSection(session)
    qtbot.addWidget(section)
    return section


def _wait(section, qtbot) -> None:
    qtbot.waitUntil(lambda: not section.running, timeout=60000)


def test_settings_changed_during_tuning_are_noticed(make_napari_viewer, qtbot, library):
    session = _session(make_napari_viewer)
    section = _section(session, qtbot, library)
    assert section.start()
    session.update_settings(window=session.settings.window + 1)
    _wait(section, qtbot)
    # spec (QA3 decisions, proofreader #5): the result for the old settings is
    # dropped, and the status says why
    assert section.result is None
    assert "settings changed" in section.status.text()
    # tuned again with the settings unchanged: kept
    assert section.start()
    _wait(section, qtbot)
    assert section.result is not None
    assert section.status.text().startswith("Tuned on 2 movie(s)")


def test_result_of_a_previous_library_is_dropped(
    make_napari_viewer, qtbot, library, tmp_path
):
    session = _session(make_napari_viewer)
    section = _section(session, qtbot, library)
    other = tmp_path / "other"
    add_to_library(_comparison(4), other, "Pos99")
    assert section.start()
    session.set_library_folder(str(other))
    _wait(section, qtbot)
    assert section.result is None or section.result.folder == other


def test_add_to_the_remembered_library_shows_the_new_movie(
    make_napari_viewer, qtbot, library, tmp_path, no_messages
):
    session = _session(make_napari_viewer)
    section = _section(session, qtbot, library)
    assert section.movie_table.rowCount() == 2
    dialog = CompareSummaryDialog(
        _comparison(4), tmp_path / "Pos14.geff", (1.0, 1.0), session=session
    )
    qtbot.addWidget(dialog)
    assert dialog.add_to_library(session.library_folder, "Pos14") is not None
    assert section.movie_table.rowCount() == 3


def test_current_marker_for_a_zero_threshold(make_napari_viewer, qtbot, library):
    session = _session(make_napari_viewer)
    session.set_threshold(STEP, 0.0)
    section = _section(session, qtbot, library)
    assert section.start()
    _wait(section, qtbot)
    section.table.selectRow(_row(section, STEP))
    table = section.result.curves[STEP].table
    assert (table["threshold"] == 0.0).any()
    x, _y = section.current_point.getData()
    assert x is not None and len(x) == 1


def test_two_sessions_do_not_revert_each_others_saved_changes(
    make_napari_viewer, qtbot, tmp_path
):
    viewer = make_napari_viewer()
    first = ProofreadingSession.get_instance(viewer)
    second = ProofreadingSession(viewer, TracksViewer.get_instance(viewer))
    _SESSIONS.extend([first, second])
    first.set_threshold(STEP, 42.0)
    assert first.save_defaults()
    second.set_library_folder(str(tmp_path))
    assert second.save_defaults()
    stored = read_user_defaults()[0]
    assert stored["tuning_library"] == str(tmp_path)
    assert stored["thresholds"][STEP] == 42.0
