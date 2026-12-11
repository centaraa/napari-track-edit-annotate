"""Tests for the "Tune from corrected movies" section of the Proofreading settings tab
(tuning_section.TuningSection): a small library of synthetic comparisons in
tmp_path, the library folder picked with a monkeypatched folder dialog."""

from __future__ import annotations

import threading

import numpy as np
import pytest
from qtpy.QtWidgets import QFileDialog, QMessageBox

from napari_track_edit.application_menus import tuning_section
from napari_track_edit.application_menus.proofreading_session import (
    ProofreadingSession,
)
from napari_track_edit.application_menus.proofreading_settings_widget import (
    ProofreadingSettingsWidget,
)
from napari_track_edit.application_menus.tuning_section import (
    COL_APPLY,
    COL_CURRENT,
    COL_LIST,
    COL_RECALL,
    COL_RECALL_ALL,
    COL_SUGGESTED,
    COL_WARNINGS,
    RECALL_TARGET,
    TuningSection,
    format_threshold,
)
from napari_track_edit.proofreading import TracksSnapshot
from napari_track_edit.proofreading.compare import compare
from napari_track_edit.proofreading.review import LIFECYCLE
from napari_track_edit.proofreading.scores import STEP, ScoringStopped
from napari_track_edit.proofreading.tuning import (
    HIT_DEFINITIONS,
    TUNABLE_LISTS,
    add_to_library,
)
from napari_track_edit.proofreading.user_defaults import read_user_defaults

N_FRAMES = 8


def _snapshot(edges, ids) -> TracksSnapshot:
    """Three straight tracks (2D + time), 2 µm per frame: ids 1-8, 11-18, 21-28."""
    ids = list(ids)
    t = np.array([i % 10 - 1 for i in ids])
    y = np.array([20.0 * (i // 10) for i in ids])
    x = 2.0 * t
    return TracksSnapshot.from_arrays(
        ids,
        t,
        np.column_stack([y, x]),
        track_ids=[i // 10 for i in ids],
        edges=edges,
        has_scale=True,
        default_diameter=10.0,
    )


def _comparison(swap_at: int):
    """The original swaps tracks 1 and 2 after frame swap_at; corrected fixes it."""
    ids = [first + t for first in (1, 11, 21) for t in range(N_FRAMES)]
    straight = [
        (first + t, first + t + 1) for first in (1, 11, 21) for t in range(N_FRAMES - 1)
    ]
    a, b = 1 + swap_at, 11 + swap_at
    original = [e for e in straight if e not in ((a, a + 1), (b, b + 1))]
    original += [(a, b + 1), (b, a + 1)]
    return compare(_snapshot(original, ids), _snapshot(straight, ids))


@pytest.fixture
def library(tmp_path):
    folder = tmp_path / "library"
    for k, name in enumerate(("Pos7", "Pos12")):
        add_to_library(_comparison(2 + k), folder, name, corrected_path="c.geff")
    return folder


_SESSIONS: list[ProofreadingSession] = []


@pytest.fixture(autouse=True)
def _close_sessions(make_napari_viewer, qtbot):
    yield
    for session in _SESSIONS:
        session.close()
    _SESSIONS.clear()


def _section(make_napari_viewer, qtbot, folder=None) -> TuningSection:
    viewer = make_napari_viewer()
    session = ProofreadingSession.get_instance(viewer)
    _SESSIONS.append(session)
    if folder is not None:
        session.library_folder = str(folder)
    section = TuningSection(session)
    qtbot.addWidget(section)
    return section


def _pick(monkeypatch, folder) -> list:
    asked: list = []

    def get_dir(*args, **kwargs):
        asked.append(args)
        return str(folder)

    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(get_dir))
    return asked


def _tune(section, qtbot) -> None:
    assert section.start()
    assert section.running and not section.tune_button.isEnabled()
    assert section.cancel_button.isEnabled()
    qtbot.waitUntil(lambda: not section.running, timeout=60000)


def _row(section, key) -> int:
    for row in range(section.table.rowCount()):
        if section.table.item(row, COL_LIST).data(tuning_section.Qt.UserRole) == key:
            return row
    raise KeyError(key)


# ------------------------------------------------------------------ library


def test_no_library_chosen(make_napari_viewer, qtbot):
    section = _section(make_napari_viewer, qtbot)
    assert section.folder_label.text() == "none chosen"
    assert "Choose a library folder" in section.movies_label.text()
    assert not section.tune_button.isEnabled()
    assert not section.apply_all_button.isEnabled()
    assert not section.start()
    assert "Choose a library folder first" in section.status.text()


def test_choose_folder_shows_and_remembers_the_movies(
    make_napari_viewer, qtbot, library, monkeypatch
):
    section = _section(make_napari_viewer, qtbot)
    asked = _pick(monkeypatch, library)
    section.choose_button.click()
    assert len(asked) == 1
    session = section.session
    assert session.library_folder == str(library)
    session.save_defaults()
    assert read_user_defaults()[0]["tuning_library"] == str(library)
    assert section.movie_table.rowCount() == 2
    assert section.movie_table.item(0, 0).text() == "Pos12"
    assert section.movie_table.item(0, 1).text() == "whole movie"
    assert section.movie_table.item(0, 2).text()  # the date
    assert "c.geff" in section.movie_table.item(0, 0).toolTip()
    assert section.movies_label.text() == "2 usable movie(s)"
    assert section.tune_button.isEnabled()
    # cancelled: the folder stays
    _pick(monkeypatch, "")
    section.choose_folder()
    assert session.library_folder == str(library)


def test_the_remembered_folder_is_shown(make_napari_viewer, qtbot, library):
    section = _section(make_napari_viewer, qtbot, library)
    assert section.folder_label.text() == str(library)
    assert section.movie_table.rowCount() == 2


def test_invalid_and_empty_library(make_napari_viewer, qtbot, tmp_path):
    folder = tmp_path / "broken_library"
    (folder / "broken").mkdir(parents=True)
    (folder / "broken" / "comparison.json").write_text("{nope", encoding="utf-8")
    (folder / "not_an_entry").mkdir()
    section = _section(make_napari_viewer, qtbot, folder)
    assert section.movie_table.rowCount() == 1
    assert section.movie_table.item(0, 1).text() == "cannot be used"
    assert section.movie_table.item(0, 0).toolTip()  # why
    assert "0 usable movie(s), 1 that cannot be used" in section.movies_label.text()
    assert not section.tune_button.isEnabled()
    assert not section.start()
    assert "no usable movie" in section.status.text()
    # an empty folder, a missing one
    (tmp_path / "empty").mkdir()
    section.choose_folder(str(tmp_path / "empty"))
    assert section.movie_table.rowCount() == 0
    assert "Add to library" in section.movies_label.text()
    section.choose_folder(str(tmp_path / "missing"))
    assert "cannot be read" in section.movies_label.text()
    assert not section.start()
    assert "does not exist" in section.status.text()


def test_remove_a_movie(make_napari_viewer, qtbot, library, monkeypatch):
    section = _section(make_napari_viewer, qtbot, library)
    assert not section.remove_button.isEnabled()  # nothing selected
    section.movie_table.selectRow(1)
    assert section.remove_button.isEnabled()
    answers = [QMessageBox.No]
    monkeypatch.setattr(
        QMessageBox, "question", staticmethod(lambda *a, **k: answers[-1])
    )
    section.remove_button.click()
    assert (library / "Pos7").is_dir()
    answers.append(QMessageBox.Yes)
    section.movie_table.selectRow(1)
    section.remove_button.click()
    assert not (library / "Pos7").exists() and (library / "Pos12").is_dir()
    assert section.movie_table.rowCount() == 1


# ------------------------------------------------------------------ tuning


def test_tune_and_apply(make_napari_viewer, qtbot, library):
    section = _section(make_napari_viewer, qtbot, library)
    session = section.session
    session.set_threshold(STEP, 9.0)
    _tune(section, qtbot)
    assert section.result is not None, section.status.text()
    assert "Tuned on 2 movie(s)" in section.status.text()
    assert section.result.current[STEP] == 9.0  # the session's thresholds
    assert section.table.rowCount() == len(TUNABLE_LISTS)
    row = _row(section, STEP)
    s = section.suggestions[STEP]
    assert s.target == "items_per_movie" and s.target_value == 10
    assert section.table.item(row, COL_CURRENT).text() == "9.00 µm/frame"
    assert section.table.item(row, COL_SUGGESTED).text() == format_threshold(
        STEP, s.threshold
    )
    assert section.table.item(row, COL_RECALL).text().endswith("%")
    assert section.table.item(row, COL_RECALL_ALL).text().endswith("%")
    assert section.table.item(_row(section, LIFECYCLE), COL_RECALL_ALL).text() == ""
    # the tooltips say per list which corrections count
    assert "links relinked or cut" in section.table.item(row, COL_RECALL).toolTip()
    assert "removed in any way" in section.table.item(row, COL_RECALL_ALL).toolTip()
    lifecycle = section.table.item(_row(section, LIFECYCLE), COL_RECALL).toolTip()
    assert "track starts joined" in lifecycle
    # warnings: 2 movies, few corrections
    warnings = section.table.item(row, COL_WARNINGS).text()
    assert "based on 2 movie(s) only" in warnings
    # the hit definitions in the tooltips
    assert HIT_DEFINITIONS[STEP][0] in section.table.item(row, COL_LIST).toolTip()
    # the curve of the selected list
    section.table.selectRow(row)
    x, y = section.curve.getData()
    assert len(x) and np.all((y >= 0) & (y <= 100))
    # apply one
    button = section.table.cellWidget(row, COL_APPLY)
    assert button.isEnabled()
    button.click()
    assert session.thresholds[STEP] == pytest.approx(session_clamp(STEP, s.threshold))
    assert section.table.item(row, COL_CURRENT).text() == format_threshold(
        STEP, session.thresholds[STEP]
    )
    # apply all: one thresholds_changed for all lists whose target is met
    emitted: list = []
    session.thresholds_changed.connect(lambda: emitted.append(1))
    before = dict(session.thresholds)
    n = section.apply_all()
    assert n == sum(
        s.threshold is not None and s.target_met for s in section.suggestions.values()
    )
    assert len(emitted) == 1
    for key, s in section.suggestions.items():
        if s.threshold is not None and s.target_met:
            assert session.thresholds[key] == session_clamp(key, s.threshold)
        else:
            assert session.thresholds[key] == before[key]
    # the thresholds are saved with the user's defaults
    session.save_defaults()
    assert read_user_defaults()[0]["thresholds"][STEP] == session.thresholds[STEP]


def session_clamp(key: str, value: float) -> float:
    from napari_track_edit.proofreading.score_info import SCORE_INFO

    return SCORE_INFO[key].clamp(value)


def test_target_change_needs_no_new_tuning(make_napari_viewer, qtbot, library):
    section = _section(make_napari_viewer, qtbot, library)
    _tune(section, qtbot)
    result = section.result
    section.target_kind.setCurrentIndex(RECALL_TARGET)
    assert section.target_value.value() == 60.0
    assert section.target() == {"recall": 0.6}
    assert section.suggestions[STEP].target == "recall"
    assert section.result is result and not section.running
    section.target_value.setValue(100.0)
    assert section.suggestions[STEP].target_value == 1.0
    section.target_kind.setCurrentIndex(0)
    assert section.target() == {"items_per_movie": 10.0}


def test_target_is_saved_and_restored(make_napari_viewer, qtbot, library):
    from napari_track_edit.proofreading.user_defaults import TuningTarget

    section = _section(make_napari_viewer, qtbot, library)
    section.target_kind.setCurrentIndex(RECALL_TARGET)
    section.target_value.setValue(75.0)
    session = section.session
    assert session.tuning_target == TuningTarget("recall", 10.0, 0.75)
    session.save_defaults()
    stored = read_user_defaults()[0]["tuning_target"]
    assert stored == {"kind": "recall", "items_per_movie": 10.0, "recall": 0.75}
    # a new section (e.g. the tab opened again) shows the saved target
    again = TuningSection(session)
    qtbot.addWidget(again)
    assert again.target_kind.currentIndex() == RECALL_TARGET
    assert again.target_value.value() == 75.0
    assert again.target() == {"recall": 0.75}
    # a new session reads it from the user's defaults; reset keeps it
    session.load_defaults()
    assert session.tuning_target == TuningTarget("recall", 10.0, 0.75)
    session.reset_to_defaults()
    assert session.tuning_target == TuningTarget("recall", 10.0, 0.75)
    assert session.library_folder == str(library)


def test_apply_all_leaves_out_unmet_targets(
    make_napari_viewer, qtbot, library, monkeypatch
):
    """Suggestions that do not meet their target ("target not reached"): marked in
    orange and left out of Apply all; Apply sets them one by one."""
    import dataclasses

    section = _section(make_napari_viewer, qtbot, library)
    _tune(section, qtbot)
    result = section.result
    real = result.suggestions
    keys = [k for k, s in real().items() if s.threshold is not None]
    unmet = set(keys[:2])

    def suggestions(**target):
        out = real(**target)
        for k in unmet:
            out[k] = dataclasses.replace(
                out[k],
                target_met=False,
                warnings=(*out[k].warnings, "target not reached: test"),
            )
        return out

    monkeypatch.setattr(result, "suggestions", suggestions)
    section.update_suggestions()
    met = {
        k
        for k, s in section.suggestions.items()
        if s.target_met and s.threshold is not None
    }
    key = keys[0]
    row = _row(section, key)
    assert "target not reached" in section.table.item(row, COL_WARNINGS).text()
    assert section.table.item(row, COL_SUGGESTED).foreground().color().name() == (
        tuning_section._WARNING_BRUSH.color().name()
    )
    before = dict(section.session.thresholds)
    assert section.apply_all() == len(met)
    for k in unmet:
        assert section.session.thresholds[k] == before[k]
    assert section.table.cellWidget(row, COL_APPLY).isEnabled()
    assert section.apply(key)
    assert section.session.thresholds[key] == session_clamp(
        key, section.suggestions[key].threshold
    )
    # nothing meets its target: Apply all is off
    unmet.update(keys)
    section.update_suggestions()
    assert not section.apply_all_button.isEnabled()


def test_library_contents_changed(make_napari_viewer, qtbot, library):
    """A movie added to the library (e.g. by Add to library...): listed at once,
    the earlier result is out of date."""
    section = _section(make_napari_viewer, qtbot, library)
    _tune(section, qtbot)
    assert section.movie_table.rowCount() == 2
    add_to_library(_comparison(4), library, "Pos14")
    section.session.notify_library_changed()
    assert section.movie_table.rowCount() == 3
    assert section.result is None
    assert section.status.text() == "The library changed: tune again."


def test_settings_changed_after_tuning(make_napari_viewer, qtbot, library):
    section = _section(make_napari_viewer, qtbot, library)
    _tune(section, qtbot)
    section.session.update_review_settings(missed_radius=2.5)
    assert "tune again" in section.status.text()
    # another library: the results go
    section.session.set_library_folder("")
    assert section.result is None and section.table.rowCount() == 0


def test_cancel(make_napari_viewer, qtbot, library, monkeypatch):
    """The tuning runs in a worker thread until cancelled; the UI stays usable."""
    started = threading.Event()

    def slow_tuning(*args):
        should_stop, progress = args[5], args[6]
        progress(0.1, "Scoring movie 1 of 2")
        started.set()
        while not should_stop():
            threading.Event().wait(0.01)
        raise ScoringStopped

    monkeypatch.setattr(tuning_section, "run_tuning", slow_tuning)
    section = _section(make_napari_viewer, qtbot, library)
    assert section.start()
    assert started.wait(10)
    qtbot.waitUntil(lambda: section.progress.value() == 10, timeout=5000)
    assert "Scoring movie 1 of 2" in section.status.text()
    assert not section.start()  # one at a time
    assert not section.remove_button.isEnabled()
    section.cancel_button.click()
    qtbot.waitUntil(lambda: not section.running, timeout=10000)
    assert section.status.text() == "Tuning cancelled."
    assert section.result is None and not section.progress.isVisible()
    assert section.tune_button.isEnabled()


def test_errors_are_shown(make_napari_viewer, qtbot, library, monkeypatch):
    def failing(*args):
        raise ValueError("No usable movie in the library")

    monkeypatch.setattr(tuning_section, "run_tuning", failing)
    section = _section(make_napari_viewer, qtbot, library)
    assert section.start()
    qtbot.waitUntil(lambda: not section.running, timeout=10000)
    assert section.status.text() == "Could not tune: No usable movie in the library"


# ------------------------------------------------------------------ settings tab


def test_settings_tab_has_the_section(make_napari_viewer, qtbot, library):
    viewer = make_napari_viewer()
    widget = ProofreadingSettingsWidget(viewer)
    qtbot.addWidget(widget)
    _SESSIONS.append(widget.session)
    assert isinstance(widget.tuning, TuningSection)
    widget.session.set_library_folder(str(library))
    assert widget.tuning.movie_table.rowCount() == 2
    widget.cleanup()
    assert widget.tuning._closed
    # no longer listening
    widget.session.set_library_folder("")
    assert widget.tuning.movie_table.rowCount() == 2
