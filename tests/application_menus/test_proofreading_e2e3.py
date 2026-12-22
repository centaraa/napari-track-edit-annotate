"""End-to-end GUI journeys (QA round 3) through the learning-loop features, clicked
as a person would in the full app (StartupWidget mode="all", shown window):

- settings persistence: change thresholds and settings in both tabs, close napari,
  open it again: every value is back; "Reset to defaults" (cancel and confirm);
- the frame window ("Frames to proofread"): checkbox, typed, stepped, from > to;
  every "List by" option with Show / Skip / Previous / "Links correct" inside the
  window; saved to a geff with the Tracks List save button, loaded again with the
  Load button, exported as geff with the export button;
- "Compare with original…" -> "Add to library…" for three small synthetic movies
  (default folder remembered, overwrite prompt);
- "Tune thresholds": items per movie and share caught, switch target, cancel, Apply
  one, Apply all; the lists follow and the values persist after a restart;
- the library: remove a movie, broken entries.

Every journey runs inside ``qtbot.capture_exceptions()`` and asserts that no Qt slot
raised. Journeys that found a bug were marked xfail(strict=True, reason="QA3: ...")
until it was fixed; all of them pass now.

The user config dir is redirected per test by tests/conftest.py (user_config_dir), so
"closing napari and opening it again" within one test reads the file the first
viewer wrote.
"""

from __future__ import annotations

import contextlib
import json
import math
import threading
import traceback
from pathlib import Path

import numpy as np
import pytest
from funtracks.data_model import Tracks
from funtracks.import_export import export_to_geff
from funtracks.user_actions import UserAddEdge, UserDeleteEdge
from funtracks.utils.tracksdata_utils import create_empty_graph
from qtpy.QtCore import QEvent, Qt, QTimer
from qtpy.QtGui import QFocusEvent
from qtpy.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QMessageBox,
    QPushButton,
    QStyle,
    QStyleOptionButton,
    QTabBar,
)

from napari_track_edit.application_menus import StartupWidget, compare_dialog
from napari_track_edit.application_menus import tuning_section as tuning_module
from napari_track_edit.application_menus.compare_dialog import (
    AddToLibraryDialog,
    CompareSummaryDialog,
)
from napari_track_edit.application_menus.main_app import (
    ProofreadingSettings_LauncherWidget,
)
from napari_track_edit.application_menus.proofreading_session import (
    LIST_KEYS,
    SCORE_INFO,
    ProofreadingSession,
)
from napari_track_edit.application_menus.proofreading_settings_widget import (
    ProofreadingSettingsWidget,
)
from napari_track_edit.application_menus.proofreading_widget import (
    COLUMNS,
    ProofreadingWidget,
)
from napari_track_edit.application_menus.tuning_section import (
    COL_APPLY,
    COL_BASED_ON,
    COL_CURRENT,
    COL_ITEMS,
    COL_LIST,
    COL_RECALL,
    COL_SUGGESTED,
    COL_WARNINGS,
    RECALL_TARGET,
    TuningSection,
    format_threshold,
)
from napari_track_edit.data_views.views.table.custom_table_widget import (
    ColoredTableWidget,
)
from napari_track_edit.data_views.views_coordinator.tracks_viewer import TracksViewer
from napari_track_edit.import_export.menus import export_dialog
from napari_track_edit.proofreading import review_items
from napari_track_edit.proofreading.compare import compare
from napari_track_edit.proofreading.divisions import (
    CASCADE,
)
from napari_track_edit.proofreading.geff_meta import (
    get_frame_window,
    read_frame_window,
)
from napari_track_edit.proofreading.review import (
    LIFECYCLE,
)
from napari_track_edit.proofreading.score_info import default_thresholds
from napari_track_edit.proofreading.scores import (
    REL_STEP_Z,
    SCORE,
    SIZE_Z,
    STEP,
    STEP_Z,
    TRACK_SIZE,
)
from napari_track_edit.proofreading.tuning import (
    META_FILE,
    TUNABLE_LISTS,
    add_to_library,
)
from napari_track_edit.proofreading.user_defaults import (
    SETTINGS_FILE,
    read_user_defaults,
)

TIMEOUT = 60_000
N_FRAMES = 20
AREA = math.pi * 25.0  # a disc of 10 µm diameter
_SCORE_COL, _FEATURE_COL, _FRAMES_COL, _TRACK_COL, _STATUS_COL = range(len(COLUMNS))

#: Lists whose items are about a node (starts and ends) or a whole segment.
NODE_LISTS = {LIFECYCLE}
SEGMENT_LISTS = {TRACK_SIZE}


# ------------------------------------------------------------------ scenes


def _tracks_from(nodes, ids, edges, n_frames=N_FRAMES, size=301) -> Tracks:
    graph = create_empty_graph(node_attributes=["pos", "area"], ndim=3)
    graph.bulk_add_nodes(nodes=nodes, indices=ids)
    graph.bulk_add_edges(edges)
    graph._update_metadata(shape=(n_frames, size, size))
    tracks = Tracks(graph=graph, ndim=3, time_attr="t", scale=(1.0, 1.0, 1.0))
    if "area" not in tracks.features:
        tracks.add_feature(
            "area",
            {
                "feature_type": "node",
                "value_type": "float",
                "num_values": 1,
                "display_name": "Area",
                "default_value": float("nan"),
            },
        )
    return tracks


class _Builder:
    def __init__(self):
        self.nodes, self.ids, self.edges = [], [], []

    def chain(self, first, t0, t1, pos_of, area_of=lambda t: AREA, parent=None):
        for k, t in enumerate(range(t0, t1 + 1)):
            self.nodes.append(
                {
                    "t": t,
                    "pos": [float(v) for v in pos_of(t)],
                    "area": float(area_of(t)),
                    "solution": True,
                }
            )
            self.ids.append(first + k)
            source = parent if k == 0 else first + k - 1
            if source is not None:
                self.edges.append(
                    {"source_id": source, "target_id": first + k, "solution": True}
                )
        return first + t1 - t0

    def tracks(self) -> Tracks:
        return _tracks_from(self.nodes, self.ids, self.edges)


def scene() -> Tracks:
    """The scene of round 2 (test_proofreading_e2e2): 20 frames, a case for every
    list. 2009->2010 jumps (frame 10), fragment 3000-3007 (frames 6-13), daughters
    too close (4007 -> 4100/4200, frame 8), daughters as large as the mother (5007,
    frame 8), a cascade (6003 -> 6100 at frame 4, 6102 -> 6300 at frame 7), a
    missed division (7009 -> 7010, start 7100 at frame 10), an ambiguous link
    (8011 -> 8012, a lone node 8100 at frame 12)."""
    b = _Builder()
    for k, (y, x) in enumerate([(0, 0), (0, 300), (300, 0), (300, 300)]):
        b.chain(1 + 100 * k, 0, N_FRAMES - 1, lambda t, y=y, x=x: (y, x))
    first = 1000
    for y in (30, 100, 170, 240):
        for x in (20, 130):
            b.chain(
                first, 0, N_FRAMES - 1, lambda t, y=y, x=x: (y + (t % 2) * 0.5, x + t)
            )
            first += 100
    b.chain(2000, 0, N_FRAMES - 1, lambda t: (60, 60 + t + (12 if t == 10 else 0)))
    b.chain(3000, 6, 13, lambda t: (200, 60 + t), lambda t: 15.0)
    mother = b.chain(4000, 0, 7, lambda t: (270, 100))
    b.chain(4100, 8, N_FRAMES - 1, lambda t: (268, 100), lambda t: AREA / 2, mother)
    b.chain(4200, 8, N_FRAMES - 1, lambda t: (272, 100), lambda t: AREA / 2, mother)
    mother = b.chain(5000, 0, 7, lambda t: (270, 220))
    b.chain(5100, 8, N_FRAMES - 1, lambda t: (260, 220), parent=mother)
    b.chain(5200, 8, N_FRAMES - 1, lambda t: (280, 220), parent=mother)
    mother = b.chain(6000, 0, 3, lambda t: (60, 250))
    second = b.chain(6100, 4, 6, lambda t: (50, 250), lambda t: AREA / 2, mother)
    b.chain(6200, 4, N_FRAMES - 1, lambda t: (70, 250), lambda t: AREA / 2, mother)
    b.chain(6300, 7, N_FRAMES - 1, lambda t: (44, 250), lambda t: AREA / 4, second)
    b.chain(6400, 7, N_FRAMES - 1, lambda t: (56, 250), lambda t: AREA / 4, second)
    b.chain(
        7000, 0, N_FRAMES - 1, lambda t: (200, 200), lambda t: AREA / (1 + (t >= 10))
    )
    b.chain(7100, 10, N_FRAMES - 1, lambda t: (208, 200), lambda t: AREA / 2)
    b.chain(8000, 0, N_FRAMES - 1, lambda t: (130, 250 if t < 12 else 256))
    b.chain(8100, 12, 12, lambda t: (131, 250), lambda t: 15.0)
    return b.tracks()


#: The frames to proofread of the synthetic movies.
MOVIE_WINDOW = (3, 15)


def movie(k: int, corrected: bool = False) -> Tracks:
    """A small "tracker output" with errors a person corrects (corrected=True: the
    corrected version; see movie_corrections):

    - eight background tracks drifting 2 px per frame;
    - tracks 2000.. (y 150) and 2100.. (y 162) swapped after frame 5 + 3k (inside
      MOVIE_WINDOW): 2000+s -> 2101+s and 2100+s -> 2001+s;
    - a false fragment 3000-3002 (area 15) in frames 8 + k .. 10 + k;
    - tracks 2200.. (y 230) and 2300.. (y 242) swapped after frame 17 (outside the
      window).
    """
    b = _Builder()
    first = 1000
    for y in (20, 60, 100, 270):
        for x in (20, 150):
            b.chain(
                first, 0, N_FRAMES - 1, lambda t, y=y, x=x: (y + (t % 2), x + 2 * t)
            )
            first += 100
    for a, y in ((2000, 150), (2100, 162), (2200, 230), (2300, 242)):
        b.chain(a, 0, N_FRAMES - 1, lambda t, y=y: (y, 30 + 2 * t + 3 * k))
    if corrected:
        return b.tracks()
    b.chain(3000, 8 + k, 10 + k, lambda t: (200, 100 + t), lambda t: 15.0)
    cut, add, _ = movie_corrections(k)
    b.edges[:] = [e for e in b.edges if (e["source_id"], e["target_id"]) not in add]
    b.edges += [{"source_id": u, "target_id": v, "solution": True} for u, v in cut]
    return b.tracks()


def movie_corrections(k: int):
    """(links to cut, links to add, nodes to delete) that correct movie(k)."""
    s = 5 + 3 * k
    cut = [(2000 + s, 2101 + s), (2100 + s, 2001 + s), (2217, 2318), (2317, 2218)]
    add = [(2000 + s, 2001 + s), (2100 + s, 2101 + s), (2217, 2218), (2317, 2318)]
    return cut, add, [3000, 3001, 3002]


def write_original(folder: Path, k: int) -> Path:
    """The tracker output of movie k as a geff (export_to_geff: folder/tracks.geff)."""
    export_to_geff(movie(k), folder)
    return folder / "tracks.geff"


def build_library(folder: Path, n: int = 3, names=None) -> Path:
    """A library of n movies, without the GUI (for the tuning journeys)."""
    names = names or [f"movie{k}" for k in range(n)]
    for k, name in enumerate(names):
        comparison = compare(movie(k), movie(k, corrected=True), frames=MOVIE_WINDOW)
        add_to_library(comparison, folder, name, corrected_path="c.geff")
    return folder


# ------------------------------------------------------------------ the app


@contextlib.contextmanager
def no_qt_exceptions(qtbot):
    """Fail if any exception is raised in a Qt slot or virtual method meanwhile."""
    with qtbot.capture_exceptions() as exceptions:
        yield exceptions
    assert not exceptions, "Exceptions in Qt slots:\n" + "\n".join(
        "".join(traceback.format_exception(*e)) for e in exceptions
    )


def answer_modal(qtbot, handler, kind=QDialog, timeout_ms: int = 15_000) -> dict:
    """Answer the next modal dialog of this kind when it opens, as a person would
    (handler gets the dialog and clicks in it). Returns {"dialog": ...} once seen.
    A failing handler closes the dialog, so that the test never hangs."""
    state: dict = {"dialog": None, "tries": 0}

    def poll():
        widget = QApplication.activeModalWidget()
        if isinstance(widget, kind) and widget.isVisible():
            state["dialog"] = widget
            try:
                handler(widget)
            finally:
                if widget.isVisible() and state.get("close", True):
                    QTimer.singleShot(0, widget.reject)
            return
        state["tries"] += 1
        if state["tries"] * 20 < timeout_ms:
            QTimer.singleShot(20, poll)

    QTimer.singleShot(0, poll)
    return state


def click_message_button(qtbot, which):
    """A handler for answer_modal: click Yes / No in a QMessageBox."""

    def handler(box: QMessageBox) -> None:
        button = box.button(which)
        assert button is not None
        qtbot.mouseClick(button, Qt.LeftButton)

    return handler


class App:
    """The napari window with every tab, driven like a person would."""

    def __init__(self, viewer, qtbot):
        self.viewer = viewer
        self.qtbot = qtbot
        self.tv = TracksViewer.get_instance(viewer)
        self.session = ProofreadingSession.get_instance(viewer)
        self.centred: list[int] = []
        self.tv.center_node.connect(self.centred.append)

    @property
    def window(self):
        return self.viewer.window._qt_window

    def _find(self, cls):
        widget = self.window.findChild(cls)
        assert widget is not None, f"no {cls.__name__} in the window"
        return widget

    @property
    def pr(self) -> ProofreadingWidget:
        return self._find(ProofreadingWidget)

    @property
    def st(self) -> ProofreadingSettingsWidget:
        return self._find(ProofreadingSettingsWidget)

    @property
    def tuning(self) -> TuningSection:
        return self.st.tuning

    @property
    def table(self) -> ColoredTableWidget:
        return self._find(ColoredTableWidget)

    @property
    def tracks(self) -> Tracks:
        return self.tv.tracks

    def load(self, tracks: Tracks, name: str = "scene") -> Tracks:
        self.tv.tracks_list.add_tracks(tracks, name)
        self.qtbot.wait(5)
        assert self.tv.tracks is tracks
        return tracks

    def load_geff(self, path: Path, monkeypatch) -> Tracks:
        """Tracks List: "Tracks (geff)", Load, pick the geff store."""
        self.open_tab("Tracks List")
        tracks_list = self.tv.tracks_list
        monkeypatch.setattr(
            QFileDialog,
            "getExistingDirectory",
            staticmethod(lambda *a, **k: str(path)),
        )
        combo = tracks_list.dropdown_menu
        combo.setCurrentIndex(combo.findText("Tracks (geff)"))
        load_button = next(
            b for b in tracks_list.findChildren(QPushButton) if b.text() == "Load"
        )
        before = self.tv.tracks
        self.click(load_button)
        self.qtbot.waitUntil(lambda: self.tv.tracks is not before, timeout=TIMEOUT)
        self.qtbot.wait(20)
        return self.tv.tracks

    def row_button(self, row: int, name: str) -> QPushButton:
        listing = self.tv.tracks_list.tracks_list
        return getattr(listing.itemWidget(listing.item(row)), name)

    def save_geff(self, folder: Path, name: str, row: int = 0) -> Path:
        """Tracks List: type the save directory and filename, press the save button
        of the row."""
        self.open_tab("Tracks List")
        tracks_list = self.tv.tracks_list
        for line, text in (
            (tracks_list.save_dir_line, str(folder)),
            (tracks_list.save_name_line, name),
        ):
            line.setFocus()
            self.qtbot.keyClick(line, Qt.Key_A, Qt.ControlModifier)
            self.qtbot.keyClicks(line, text)
        self.click(self.row_button(row, "save"))
        self.qtbot.wait(20)
        return folder / f"{name}.geff"

    def open_tab(self, name: str) -> None:
        for bar in self.window.findChildren(QTabBar):
            for i in range(bar.count()):
                if bar.tabText(i) == name:
                    rect = bar.tabRect(i)
                    if bar.rect().contains(rect.center()):
                        self.qtbot.mouseClick(bar, Qt.LeftButton, pos=rect.center())
                    else:
                        bar.setCurrentIndex(i)
                    self.qtbot.wait(5)
                    return
        raise AssertionError(f"no tab {name!r}")

    def close_tab(self, name: str, cls) -> None:
        self.open_tab(name)
        widget = self._find(cls)
        dock = self.viewer.window._wrapped_dock_widgets[name]
        with self.qtbot.waitSignal(widget.destroyed, timeout=10_000):
            button = getattr(dock.title, "close_button", None)
            if button is not None and button.isVisible():
                self.qtbot.mouseClick(button, Qt.LeftButton)
            else:
                dock.destroyOnClose()
        assert self.window.findChild(cls) is None

    def click(self, button: QPushButton) -> None:
        assert button.isEnabled(), button.text()
        if not button.isVisible():
            # scrolled away in a dock: bring it into view as a person would
            parent = button.parentWidget()
            while parent is not None:
                ensure = getattr(parent, "ensureWidgetVisible", None)
                if ensure is not None:
                    ensure(button)
                    break
                parent = parent.parentWidget()
        self.qtbot.mouseClick(button, Qt.LeftButton)

    def click_check(self, check: QCheckBox) -> None:
        option = QStyleOptionButton()
        check.initStyleOption(option)
        rect = check.style().subElementRect(
            QStyle.SubElement.SE_CheckBoxIndicator, option, check
        )
        before = check.isChecked()
        self.qtbot.mouseClick(check, Qt.LeftButton, pos=rect.center())
        if check.isEnabled():
            assert check.isChecked() != before, check.text()

    def type_into(self, box, value, finish: str = "enter") -> None:
        """Select the text of a spin box, type a value and finish editing ("enter",
        "focus" or "none")."""
        value = float(value) if isinstance(box, QDoubleSpinBox) else int(value)
        text = box.textFromValue(value)
        box.setFocus()
        self.qtbot.keyClick(box, Qt.Key_A, Qt.ControlModifier)
        self.qtbot.keyClicks(box, text)
        if finish == "enter":
            self.qtbot.keyClick(box, Qt.Key_Return)
        elif finish == "focus":
            QApplication.sendEvent(
                box, QFocusEvent(QEvent.Type.FocusOut, Qt.FocusReason.TabFocusReason)
            )

    def step(self, box, up: bool = True, times: int = 1) -> None:
        """Press the arrow keys in a spin box."""
        box.setFocus()
        for _ in range(times):
            self.qtbot.keyClick(box, Qt.Key_Up if up else Qt.Key_Down)

    def pick(self, combo: QComboBox, index: int) -> None:
        """Pick a combo box entry with the arrow keys."""
        combo.setFocus()
        for _ in range(combo.count()):
            current = combo.currentIndex()
            if current == index:
                break
            self.qtbot.keyClick(combo, Qt.Key_Down if current < index else Qt.Key_Up)
        assert combo.currentIndex() == index

    def list_by(self, key: str) -> None:
        """Pick a "List by" option with the arrow keys."""
        self.open_tab("Proofreading")
        target = self.pr.review_by.findData(key)
        assert target >= 0, key
        self.pick(self.pr.review_by, target)
        assert self.pr.review_by.currentData() == key

    def click_row(self, row: int) -> None:
        table = self.pr.table
        table.scrollTo(self.pr.model.index(row, 0))
        rect = table.visualRect(self.pr.model.index(row, 0))
        self.qtbot.mouseClick(table.viewport(), Qt.LeftButton, pos=rect.center())

    def drag_line(self, key: str, value: float) -> None:
        """Drag a histogram's threshold line and let go."""
        line = self.st.histograms[key].line
        line.setValue(value)
        line.sigPositionChangeFinished.emit(line)

    def table_key(self, key) -> None:
        """Press a key in the Table tab (delete: D)."""
        self.open_tab("Table")
        self.qtbot.keyClick(self.table._table_widget, key)
        self.qtbot.wait(5)

    def select_nodes(self, nodes) -> None:
        self.tv.selected_nodes.add_list([int(n) for n in nodes], append=False)
        self.qtbot.wait(5)

    def idle(self) -> bool:
        s = self.session
        return not s.running and not s._rescore_timer.isActive()

    def wait_idle(self, timeout: int = TIMEOUT) -> None:
        self.qtbot.waitUntil(self.idle, timeout=timeout)
        self.qtbot.wait(5)

    def wait_listed(self) -> None:
        """Let the threshold box's debounce run."""
        self.qtbot.wait(400)

    def score_all(self) -> None:
        self.open_tab("Proofreading")
        self.click(self.pr.run_button)
        self.wait_idle()
        assert self.session.scores is not None

    def selected_item(self):
        row = self.pr._selected_row()
        return None if row is None else self.pr.model.items[row]

    def close(self) -> None:
        """Close napari (the window), as a person quitting."""
        self.viewer.close()
        self.qtbot.wait(50)


@pytest.fixture
def make_app(make_napari_viewer, qtbot):
    apps: list[App] = []

    def _make(tracks: Tracks | None = None, name: str = "scene") -> App:
        viewer = make_napari_viewer(show=True)
        StartupWidget(viewer, mode="all")
        qtbot.wait(20)
        app = App(viewer, qtbot)
        apps.append(app)
        if tracks is not None:
            app.load(tracks, name)
        return app

    yield _make
    for app in apps:
        app.session.close()
        qtbot.waitUntil(lambda s=app.session: not s.running, timeout=TIMEOUT)


@pytest.fixture
def messages(monkeypatch) -> list[tuple[str, str]]:
    """QMessageBox.warning / information / critical calls, as (kind, text)."""
    calls: list[tuple[str, str]] = []
    for kind in ("warning", "information", "critical"):
        monkeypatch.setattr(
            QMessageBox,
            kind,
            staticmethod(
                lambda parent, title, text, *a, _k=kind, **kw: calls.append((_k, text))
            ),
        )
    return calls


def saved_file(user_config_dir) -> dict:
    data, message = read_user_defaults(user_config_dir / SETTINGS_FILE)
    assert message is None
    return data


def expected_items(app: App, key: str, frames="session"):
    s = app.session
    return review_items(
        s.snapshot,
        s.scores,
        key,
        s.thresholds[key],
        direction=SCORE_INFO[key].direction,
        settings=s.review_settings,
        frames=s.frame_window if frames == "session" else frames,
    )


def units(items) -> set:
    return {item.units for item in items}


def window_label(frames) -> str:
    return (
        "Frames to proofread: whole movie"
        if frames is None
        else f"Frames to proofread: frames {frames[0]}–{frames[1]}"
    )


# =================================================================== journeys
# ------------------------------------------------- A. settings persistence


def test_settings_survive_closing_napari(make_app, qtbot, user_config_dir):
    """1. Change thresholds and settings in both tabs (typed, stepped, a check box,
    a histogram line, the tuning target), close napari at once (before the debounced
    save), open it again: every value is back in both tabs and in the session. Then
    the voxel size (editable without tracks) survives a second restart."""
    with no_qt_exceptions(qtbot):
        app = make_app(scene())
        app.score_all()
        pr = app.pr
        app.list_by(STEP)
        app.type_into(pr.threshold, 7.5)
        app.wait_listed()
        app.click_check(pr.live)  # live updates off
        assert app.session.live is False

        app.open_tab("Proofreading settings")
        st = app.st
        app.type_into(st.step_floor, 0.2)
        app.step(st.window, up=True)  # 3 -> 4
        app.click_check(st.combine_checks[REL_STEP_Z])  # off
        app.type_into(st.missed_radius, 2.5)
        app.type_into(st.edge_frames, 4, finish="focus")
        app.click_check(st.border_yx_only)
        app.type_into(st.threshold_spins[LIFECYCLE], 8)
        app.drag_line(SIZE_Z, 4.0)
        app.click_check(st.per_frame)  # whole-movie diameter
        tuning = app.tuning
        app.pick(tuning.target_kind, RECALL_TARGET)
        app.type_into(tuning.target_value, 70)
        app.wait_idle()

        s = app.session
        assert s.thresholds[STEP] == pytest.approx(7.5)
        assert s.thresholds[LIFECYCLE] == pytest.approx(8)
        assert s.thresholds[SIZE_Z] == pytest.approx(4.0)
        assert s.settings.step_floor == pytest.approx(0.2)
        assert s.settings.window == 4
        assert REL_STEP_Z not in s.settings.combine
        assert s.review_settings.missed_radius == pytest.approx(2.5)
        assert s.review_settings.edge_frames == 4
        assert s.review_settings.border_yx_only is True
        assert s.per_frame is False
        assert s.tuning_target.kind == "recall"
        assert s.tuning_target.recall == pytest.approx(0.7)
        expected = s.defaults_dict()
        app.close()  # at once: the pending save is written on close

        assert saved_file(user_config_dir)["thresholds"][STEP] == pytest.approx(7.5)

        app2 = make_app()
        s2 = app2.session
        assert s2 is not s
        assert s2.defaults_message is None
        assert s2.defaults_dict() == expected
        app2.open_tab("Proofreading settings")
        st2 = app2.st
        assert st2.step_floor.value() == pytest.approx(0.2)
        assert st2.window.value() == 4
        assert not st2.combine_checks[REL_STEP_Z].isChecked()
        assert st2.combine_checks[STEP_Z].isChecked()
        assert st2.missed_radius.value() == pytest.approx(2.5)
        assert st2.edge_frames.value() == 4
        assert st2.border_yx_only.isChecked()
        assert st2.threshold_spins[LIFECYCLE].value() == pytest.approx(8)
        assert st2.histograms[SIZE_Z].line.value() == pytest.approx(4.0)
        assert not st2.per_frame.isChecked()
        assert app2.tuning.target_kind.currentIndex() == RECALL_TARGET
        assert app2.tuning.target_value.value() == pytest.approx(70)
        assert not app2.pr.live.isChecked()
        app2.list_by(STEP)
        assert app2.pr.threshold.value() == pytest.approx(7.5)
        assert "damaged" not in st2.status.text()

        # without tracks the voxel size can be typed: kept for the next start too
        assert st2.voxel_spins[-1].isEnabled()
        app2.type_into(st2.voxel_spins[-1], 0.65)
        app2.type_into(st2.voxel_spins[-2], 0.65)
        assert s2.saved_voxel[-2:] == [pytest.approx(0.65), pytest.approx(0.65)]
        qtbot.wait(700)  # the debounced save, this time
        assert saved_file(user_config_dir)["voxel_size"][-1] == pytest.approx(0.65)
        app2.close()

        app3 = make_app()
        assert app3.session.saved_voxel[-2:] == [
            pytest.approx(0.65),
            pytest.approx(0.65),
        ]
        app3.open_tab("Proofreading settings")
        assert app3.st.voxel_spins[-1].value() == pytest.approx(0.65)
        assert app3.session.thresholds[STEP] == pytest.approx(7.5)


def test_reset_to_defaults_cancel_and_confirm(make_app, qtbot, user_config_dir):
    """2. Change settings, a frame window and the library folder; "Reset to
    defaults" answered No changes nothing; answered Yes puts every setting and
    threshold back in both tabs (the shown list and its threshold box too), keeps
    the frame window, the library folder and the tuning target, saves at once; a
    restart shows the defaults."""
    with no_qt_exceptions(qtbot):
        app = make_app(scene())
        app.score_all()
        pr = app.pr
        app.list_by(SCORE)
        app.type_into(pr.threshold, 6.0)
        app.wait_listed()
        n_strict = pr.model.rowCount()
        app.click_check(pr.live)
        app.open_tab("Proofreading settings")
        st = app.st
        app.type_into(st.step_floor, 0.3)
        app.click_check(st.combine_checks[REL_STEP_Z])
        app.type_into(st.gap_frames, 6)
        app.type_into(st.threshold_spins[CASCADE], 7)
        app.click_check(st.whole_movie)  # a frame window: the whole movie, 0-19
        app.type_into(st.window_from, 5)
        app.session.set_library_folder(str(Path("somewhere") / "lib"))
        app.pick(app.tuning.target_kind, RECALL_TARGET)
        app.wait_idle()
        changed = app.session.defaults_dict()

        # No: nothing changes
        seen = answer_modal(
            qtbot, click_message_button(qtbot, QMessageBox.No), QMessageBox
        )
        app.click(st.reset_button)
        assert seen["dialog"] is not None
        assert app.session.defaults_dict() == changed
        assert st.step_floor.value() == pytest.approx(0.3)

        # Yes: everything back, except the frames, the library and the target
        seen = answer_modal(
            qtbot, click_message_button(qtbot, QMessageBox.Yes), QMessageBox
        )
        app.click(st.reset_button)
        assert seen["dialog"] is not None
        app.wait_idle()
        s = app.session
        assert s.thresholds == default_thresholds()
        assert s.settings == type(s.settings)()
        assert s.review_settings == type(s.review_settings)()
        assert s.live is True and s.per_frame is True
        assert s.frame_window == (5, N_FRAMES - 1)
        assert s.library_folder == str(Path("somewhere") / "lib")
        assert s.tuning_target.kind == "recall"
        assert st.status.text() == "All settings are back to their defaults."
        assert st.step_floor.value() == pytest.approx(0.05)
        assert st.combine_checks[REL_STEP_Z].isChecked()
        assert st.gap_frames.value() == 3
        assert st.threshold_spins[CASCADE].value() == pytest.approx(5)
        assert not st.whole_movie.isChecked()
        assert (st.window_from.value(), st.window_to.value()) == (5, N_FRAMES - 1)
        # the Proofreading tab follows
        app.open_tab("Proofreading")
        assert pr.live.isChecked()
        assert pr.review_by.currentData() == SCORE
        assert pr.threshold.value() == pytest.approx(SCORE_INFO[SCORE].threshold)
        assert units(pr.model.items) == units(expected_items(app, SCORE))
        assert pr.model.rowCount() >= n_strict
        assert pr.window_label.text() == window_label((5, N_FRAMES - 1))
        # saved at once
        data = saved_file(user_config_dir)
        assert data["thresholds"][SCORE] == pytest.approx(3.0)
        assert data["score_settings"]["step_floor"] == pytest.approx(0.05)
        app.close()

        app2 = make_app()
        s2 = app2.session
        assert s2.thresholds == default_thresholds()
        assert s2.settings == type(s2.settings)()
        assert s2.library_folder == str(Path("somewhere") / "lib")
        app2.open_tab("Proofreading settings")
        assert app2.st.gap_frames.value() == 3


# ------------------------------------------------- B. frame window


def test_frame_window_controls(make_app, qtbot):
    """3. The "Frames to proofread" row: greyed out without tracks; whole movie by
    default; untick (the boxes show the movie's frames); type "from" (Enter), type
    "to" (focus out), step both with the arrow keys; "from" typed past "to" moves
    "to", "to" typed before "from" moves "from"; tick "Whole movie" again, untick it:
    the earlier window is back. The Proofreading tab's label, the list and the
    histogram labels follow each time (after the arrows: once, shortly after the
    last step)."""
    with no_qt_exceptions(qtbot):
        app = make_app()
        app.open_tab("Proofreading settings")
        st = app.st
        assert not st.whole_movie.isEnabled()
        assert not st.window_from.isEnabled() and not st.window_to.isEnabled()
        app.load(scene())
        app.score_all()
        app.list_by(STEP_Z)
        pr = app.pr
        n_all = pr.model.rowCount()
        assert pr.window_label.text() == window_label(None)
        app.open_tab("Proofreading settings")
        assert st.whole_movie.isEnabled() and st.whole_movie.isChecked()
        assert not st.window_from.isEnabled()

        s = app.session

        def check(frames) -> None:
            assert s.frame_window == frames
            assert get_frame_window(app.tracks) == frames
            assert pr.window_label.text() == window_label(frames)
            assert units(pr.model.items) == units(expected_items(app, STEP_Z))
            label = st.histograms[STEP_Z].label.text()
            if frames is None:
                assert "frames" not in label
            else:
                assert f"(frames {frames[0]}–{frames[1]})" in label
                assert (st.window_from.value(), st.window_to.value()) == frames

        app.click_check(st.whole_movie)
        assert st.window_from.isEnabled() and st.window_to.isEnabled()
        assert (st.window_from.value(), st.window_to.value()) == (0, N_FRAMES - 1)
        check((0, N_FRAMES - 1))
        assert pr.model.rowCount() == n_all

        app.type_into(st.window_from, 5)
        check((5, N_FRAMES - 1))
        app.type_into(st.window_to, 9, finish="focus")
        check((5, 9))
        app.step(st.window_from, up=True, times=2)
        # the arrows list again shortly after the last step, not on each one
        assert s.frame_window == (5, 9)
        qtbot.waitUntil(lambda: s.frame_window == (7, 9), timeout=5_000)
        check((7, 9))
        app.step(st.window_to, up=False)
        qtbot.waitUntil(lambda: s.frame_window == (7, 8), timeout=5_000)
        check((7, 8))
        # the jump at frame 10 (2009 -> 2010 -> 2011) is outside now
        assert pr.model.rowCount() < n_all
        app.type_into(st.window_from, 12)  # past "to": "to" follows
        check((12, 12))
        app.type_into(st.window_to, 10)  # before "from": "from" follows
        check((10, 10))
        app.type_into(st.window_to, 11)
        check((10, 11))
        assert pr.model.rowCount() > 0  # the jump's links end in frames 10 and 11

        app.click_check(st.whole_movie)
        assert not st.window_from.isEnabled()
        check(None)
        assert pr.model.rowCount() == n_all
        # unticked again: the window used last for these tracks is back
        app.click_check(st.whole_movie)
        check((10, 11))


def _inside(app: App, key: str, item, frames) -> bool:
    """Whether an item is inside the window, by the rule of the spec: a link item
    when one of its links' target frames is inside; a start / end or a segment of
    one node by its node's frame; a "Segment size" item when a node of the segment
    is inside."""
    tracks = app.tracks
    first, last = frames

    def inside(node) -> bool:
        return first <= tracks.get_time(node) <= last

    if item.is_node_item:
        return inside(item.node)
    if key in SEGMENT_LISTS:
        return any(inside(n) for link in item.links for n in link)
    return any(inside(target) for target in item.targets)


WINDOW = (9, 13)


def test_every_list_inside_the_window(make_app, qtbot):
    """4. With frames 9-13 to proofread, go through every "List by" option: the
    list holds exactly the items of the whole-movie list that are inside the window
    (by the rule of the spec); the full list, Show, Skip, Previous and "Links
    correct ✓ — next" stay inside; the panel's "nothing listed" names the frames."""
    with no_qt_exceptions(qtbot):
        app = make_app(scene())
        app.score_all()
        app.open_tab("Proofreading settings")
        st = app.st
        app.click_check(st.whole_movie)
        app.type_into(st.window_from, WINDOW[0])
        app.type_into(st.window_to, WINDOW[1])
        assert app.session.frame_window == WINDOW
        pr = app.pr
        app.open_tab("Proofreading")
        app.click_check(pr.show_list)
        left_out = 0
        listed_lists = 0
        for key in LIST_KEYS:
            app.list_by(key)
            full = expected_items(app, key, frames=None)
            inside = [item for item in full if _inside(app, key, item, WINDOW)]
            left_out += len(full) - len(inside)
            assert units(pr.model.items) == units(inside), key
            assert units(pr.model.items) == units(expected_items(app, key)), key
            n = pr.model.rowCount()
            if n == 0:
                assert (
                    pr.position_label.text().endswith(
                        f"Only frames {WINDOW[0]}–{WINDOW[1]} are listed "
                        "(Proofreading settings tab)."
                    )
                    or "switched off" in pr.position_label.text()
                ), key
                continue
            listed_lists += 1
            # every row is inside; open rows (a link marked in an earlier list
            # may be marked here too)
            for row in range(n):
                assert _inside(app, key, pr.model.items[row], WINDOW), key
            open_rows = [r for r in range(n) if not pr.status_at(r)]
            if not open_rows:
                continue
            # click the last open row of the full list, then Show, Skip, Previous
            row = open_rows[-1]
            app.click_row(row)
            assert pr._selected_row() == row
            item = app.selected_item()
            assert set(app.tv.selected_nodes.as_list) == set(item.nodes)
            n_centred = len(app.centred)
            app.click(pr.show_button)
            assert len(app.centred) > n_centred
            assert app.centred[-1] in item.nodes
            app.click(pr.skip_button)
            assert pr._selected_row() == open_rows[0]  # wraps around
            app.click(pr.previous_button)
            assert pr._selected_row() == row
            assert app.selected_item() == item
            # Links correct: marks the item, the next one shown is inside too
            app.click(pr.correct_button)
            tracks = app.tracks
            for node in item.review_nodes:
                assert tracks.get_node_attr(node, item.review_key) is True, key
            assert pr.status_at(pr.model.items.index(item)) == "reviewed"
            shown = app.selected_item()
            if shown is not None:
                assert _inside(app, key, shown, WINDOW)

        assert listed_lists >= 10
        assert left_out > 0  # the window did leave items out


def _export_geff(app: App, qtbot, monkeypatch, folder: Path, row: int = 0) -> None:
    """Tracks List: the row's export button, "GEFF" in the type dialog (OK), then
    the folder in the file dialog (a native one: stubbed)."""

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

    monkeypatch.setattr(export_dialog, "QFileDialog", FileDialog)

    def choose_geff(dialog) -> None:
        combo = dialog.export_type_combo
        combo.setCurrentIndex(combo.findText("GEFF"))
        ok = next(
            b
            for b in dialog.findChildren(QPushButton)
            if b.text().replace("&", "") == "OK"
        )
        qtbot.mouseClick(ok, Qt.LeftButton)

    seen = answer_modal(qtbot, choose_geff, export_dialog.ExportTypeDialog)
    app.open_tab("Tracks List")
    app.click(app.row_button(row, "export"))
    assert seen["dialog"] is not None
    qtbot.wait(20)


def test_window_saved_loaded_and_exported(
    make_app, qtbot, tmp_path, monkeypatch, messages
):
    """5. Set frames 4-12, save the tracks with the Tracks List save button, close
    napari; in a new napari load the geff with the Load button: the frames are back
    (settings tab, Proofreading tab, lists); change them and save over the same
    geff (Replace? Yes); export as geff with the export button: the exported geff
    keeps the frames, and loading the export shows them."""
    with no_qt_exceptions(qtbot):
        app = make_app(scene())
        app.score_all()
        app.open_tab("Proofreading settings")
        st = app.st
        app.click_check(st.whole_movie)
        app.type_into(st.window_from, 4)
        app.type_into(st.window_to, 12)
        path = app.save_geff(tmp_path, "corrected")
        assert (path / "nodes").exists()
        assert read_frame_window(path) == (4, 12)
        app.close()

        app2 = make_app()
        loaded = app2.load_geff(path, monkeypatch)
        assert loaded is not None
        s2 = app2.session
        assert s2.frame_window == (4, 12)
        app2.open_tab("Proofreading settings")
        st2 = app2.st
        assert not st2.whole_movie.isChecked()
        assert (st2.window_from.value(), st2.window_to.value()) == (4, 12)
        assert app2.pr.window_label.text() == window_label((4, 12))
        app2.score_all()
        app2.list_by(STEP_Z)
        assert units(app2.pr.model.items) == units(expected_items(app2, STEP_Z))
        assert all(_inside(app2, STEP_Z, item, (4, 12)) for item in app2.pr.model.items)

        # another window, saved over the same geff: asked first
        app2.open_tab("Proofreading settings")
        app2.type_into(st2.window_to, 15)
        assert s2.frame_window == (4, 15)
        seen = answer_modal(
            qtbot, click_message_button(qtbot, QMessageBox.Yes), QMessageBox
        )
        app2.save_geff(tmp_path, "corrected")
        assert seen["dialog"] is not None
        assert read_frame_window(path) == (4, 15)

        # export as geff: the frames go along
        out = tmp_path / "export_geff.zarr"
        _export_geff(app2, qtbot, monkeypatch, out)
        assert not [m for m in messages if m[0] in ("warning", "critical")]
        assert read_frame_window(out / "tracks.geff") == (4, 15)
        app3_tracks = app2.load_geff(out / "tracks.geff", monkeypatch)
        assert get_frame_window(app3_tracks) == (4, 15)
        assert s2.frame_window == (4, 15)
        app2.open_tab("Proofreading settings")
        assert (st2.window_from.value(), st2.window_to.value()) == (4, 15)


# ------------------------------------------------- C. compare -> library


def _set_window(app: App, frames) -> None:
    """Settings tab: untick "Whole movie", type from and to."""
    app.open_tab("Proofreading settings")
    st = app.st
    if st.whole_movie.isChecked():
        app.click_check(st.whole_movie)
    app.type_into(st.window_from, frames[0])
    app.type_into(st.window_to, frames[1])
    assert app.session.frame_window == tuple(frames)


def _correct_movie(app: App, k: int) -> None:
    """Correct movie k in the app: fix both swaps, delete the false fragment (Table,
    D), and confirm the first item of the step z-score list."""
    tracks = app.tracks
    cut, add, delete = movie_corrections(k)
    for edge in cut:
        UserDeleteEdge(tracks, edge)
    for edge in add:
        UserAddEdge(tracks, edge)
    for node in delete:  # from its first node on: nothing to bridge
        app.select_nodes([node])
        app.table_key(Qt.Key_D)
        assert not tracks.graph.has_node(node)
    app.wait_idle()
    app.list_by(STEP_Z)
    if app.pr.correct_button.isEnabled():
        app.click(app.pr.correct_button)


def _compare(
    app: App, qtbot, monkeypatch, original_folder: Path
) -> CompareSummaryDialog:
    """Settings tab: "Compare with original…", pick the folder of the original."""
    monkeypatch.setattr(
        QFileDialog,
        "getExistingDirectory",
        staticmethod(lambda *a, **k: str(original_folder)),
    )
    app.open_tab("Proofreading settings")
    st = app.st
    app.click(st.compare_button)
    job = st._compare_job
    qtbot.waitUntil(lambda: not job.running, timeout=TIMEOUT)
    qtbot.waitUntil(lambda: job.summary_dialog is not None, timeout=TIMEOUT)
    dialog = job.summary_dialog
    assert dialog.isVisible()
    return dialog


def _add_to_library(
    app: App,
    qtbot,
    monkeypatch,
    dialog: CompareSummaryDialog,
    *,
    expect_folder: str,
    choose: Path | None = None,
    name: str | None = None,
    expect_name: str | None = None,
    add: bool = True,
):
    """Press "Add to library...": check the folder and name offered, choose a folder
    with Choose... and type a name if given, then Add (or Cancel)."""
    if choose is not None:
        monkeypatch.setattr(
            QFileDialog,
            "getExistingDirectory",
            staticmethod(lambda *a, **k: str(choose)),
        )

    def fill(box: AddToLibraryDialog) -> None:
        assert box.folder.text() == expect_folder
        assert box.ok_button.isEnabled() == bool(expect_folder)
        if expect_name is not None:
            assert box.name.text() == expect_name
        if choose is not None:
            qtbot.mouseClick(box.browse, Qt.LeftButton)
            assert box.folder.text() == str(choose)
        if name is not None:
            box.name.setFocus()
            qtbot.keyClick(box.name, Qt.Key_A, Qt.ControlModifier)
            qtbot.keyClicks(box.name, name)
        assert box.ok_button.isEnabled()
        button = (
            box.ok_button
            if add
            else next(b for b in box.findChildren(QPushButton) if b.text() == "Cancel")
        )
        qtbot.mouseClick(button, Qt.LeftButton)

    seen = answer_modal(qtbot, fill, AddToLibraryDialog)
    app.click(dialog.library_button)
    assert seen["dialog"] is not None
    qtbot.wait(10)


def _meta(entry: Path) -> dict:
    return json.loads((entry / META_FILE).read_text(encoding="utf-8"))


def test_compare_and_add_three_movies_to_a_library(
    make_app, qtbot, tmp_path, monkeypatch, messages
):
    """6. For three small movies: load the tracker output (Load button), set frames
    3-15, correct it, "Compare with original…": the summary covers the frames to
    proofread only; "Add to library…": the first time no folder is offered (Add
    greyed out) and one is chosen with Choose...; then that folder is offered; a
    name that is taken asks first (No: nothing written, Yes: replaced); a folder
    that is a file gives a message. The library holds the three movies with their
    frames, and a new napari remembers the folder."""
    library = tmp_path / "library"
    with no_qt_exceptions(qtbot):
        app = make_app()
        for k in range(3):
            folder = tmp_path / f"movie{k}"
            original = write_original(folder, k)
            app.load_geff(original, monkeypatch)
            _set_window(app, MOVIE_WINDOW)
            app.score_all()
            _correct_movie(app, k)
            dialog = _compare(app, qtbot, monkeypatch, folder)
            assert messages == [] or messages[-1][0] == "information"
            info = dialog.info.text()
            assert (
                f"Counts within the frames to proofread, {MOVIE_WINDOW[0]}–"
                f"{MOVIE_WINDOW[1]} (set for the loaded tracks)"
            ) in info, info
            # inside the window: one swap (2 links relinked), the fragment deleted;
            # the swap after frame 17 is outside
            assert dialog.count("relinked") == 2
            assert dialog.count("nodes_deleted") == 3
            assert dialog.result.summary(in_window=False)["relinked"] == 4

            if k == 0:
                _add_to_library(
                    app,
                    qtbot,
                    monkeypatch,
                    dialog,
                    expect_folder="",
                    choose=library,
                    expect_name="movie0",
                )
            elif k == 1:
                _add_to_library(
                    app,
                    qtbot,
                    monkeypatch,
                    dialog,
                    expect_folder=str(library),
                    expect_name="movie1",
                )
            else:
                # a name that is taken: No
                before = (library / "movie1" / META_FILE).read_text(encoding="utf-8")
                answer = answer_modal(
                    qtbot, click_message_button(qtbot, QMessageBox.No), QMessageBox
                )
                _add_to_library(
                    app,
                    qtbot,
                    monkeypatch,
                    dialog,
                    expect_folder=str(library),
                    name="movie1",
                )
                qtbot.waitUntil(
                    lambda a=answer: a["dialog"] is not None, timeout=10_000
                )
                assert dialog.added is None
                after = (library / "movie1" / META_FILE).read_text(encoding="utf-8")
                assert after == before
                # Cancel in the dialog: nothing
                _add_to_library(
                    app,
                    qtbot,
                    monkeypatch,
                    dialog,
                    expect_folder=str(library),
                    add=False,
                )
                assert dialog.added is None
                # a folder that is a file: a message, nothing breaks
                blocker = tmp_path / "a_file"
                blocker.write_text("x")
                n_messages = len(messages)
                _add_to_library(
                    app,
                    qtbot,
                    monkeypatch,
                    dialog,
                    expect_folder=str(library),
                    choose=blocker,
                )
                assert len(messages) == n_messages + 1
                assert messages[-1][0] == "warning"
                assert app.session.library_folder == str(library)
                # the movie's own name, then replaced (Yes)
                _add_to_library(
                    app,
                    qtbot,
                    monkeypatch,
                    dialog,
                    expect_folder=str(library),
                    expect_name="movie2",
                )
                answer = answer_modal(
                    qtbot, click_message_button(qtbot, QMessageBox.Yes), QMessageBox
                )
                _add_to_library(
                    app,
                    qtbot,
                    monkeypatch,
                    dialog,
                    expect_folder=str(library),
                    name="movie2",
                )
                qtbot.waitUntil(
                    lambda a=answer: a["dialog"] is not None, timeout=10_000
                )
            assert dialog.added == library / f"movie{k}"
            assert messages[-1] == (
                "information",
                f"Added 'movie{k}' to the library\n{library}",
            )
            assert app.session.library_folder == str(library)
            meta = _meta(library / f"movie{k}")
            assert meta["frames"] == list(MOVIE_WINDOW)
            assert meta["name"] == f"movie{k}"
            assert Path(meta["original"]) == original
            dialog.reject()

        assert sorted(p.name for p in library.iterdir()) == [
            "movie0",
            "movie1",
            "movie2",
        ]
        assert saved_file_value(app, "tuning_library") == str(library)
        app.close()

        app2 = make_app()
        assert app2.session.library_folder == str(library)
        app2.open_tab("Proofreading settings")
        tuning = app2.tuning
        assert tuning.folder_label.text() == str(library)
        assert tuning.movie_table.rowCount() == 3
        frames = {tuning.movie_table.item(r, 1).text() for r in range(3)}
        assert frames == {f"{MOVIE_WINDOW[0]}–{MOVIE_WINDOW[1]}"}
        assert tuning.tune_button.isEnabled()


def saved_file_value(app: App, key: str):
    app.session.save_defaults()
    from napari_track_edit.proofreading.user_defaults import settings_path

    return json.loads(settings_path().read_text(encoding="utf-8"))[key]


def test_tuning_section_shows_a_movie_added_from_compare(
    make_app, qtbot, tmp_path, monkeypatch, messages
):
    """6b. With the library already chosen in "Tune from corrected movies", add a
    corrected movie with "Add to library…": the section's movie list shows it."""
    library = build_library(tmp_path / "library", n=1)
    with no_qt_exceptions(qtbot):
        app = make_app()
        app.session.set_library_folder(str(library))
        app.open_tab("Proofreading settings")
        assert app.tuning.movie_table.rowCount() == 1
        folder = tmp_path / "movie1"
        original = write_original(folder, 1)
        app.load_geff(original, monkeypatch)
        _set_window(app, MOVIE_WINDOW)
        app.score_all()
        _correct_movie(app, 1)
        dialog = _compare(app, qtbot, monkeypatch, folder)
        _add_to_library(
            app,
            qtbot,
            monkeypatch,
            dialog,
            expect_folder=str(library),
            expect_name="movie1",
        )
        assert dialog.added == library / "movie1"
        dialog.reject()
        assert app.tuning.movie_table.rowCount() == 2


def test_library_records_unsaved_corrections_as_loaded_in_napari(
    make_app, qtbot, tmp_path, monkeypatch, messages
):
    """6c. Load the tracker output, correct it, compare and add to a library without
    saving the corrected tracks: the entry must not name the original geff as the
    corrected version (spec C, Q7: the corrected geff path when known, otherwise
    "loaded in napari")."""
    library = tmp_path / "library"
    with no_qt_exceptions(qtbot):
        app = make_app()
        folder = tmp_path / "movie0"
        original = write_original(folder, 0)
        app.load_geff(original, monkeypatch)
        app.score_all()
        _correct_movie(app, 0)
        dialog = _compare(app, qtbot, monkeypatch, folder)
        _add_to_library(
            app, qtbot, monkeypatch, dialog, expect_folder="", choose=library
        )
        dialog.reject()
        meta = _meta(library / "movie0")
        assert Path(meta["original"]) == original
        assert meta["corrected"] != meta["original"]
        assert meta["corrected"] == compare_dialog.LOADED_IN_NAPARI

        # saved first, then compared: the saved geff is recorded
        saved = app.save_geff(tmp_path, "corrected0")
        dialog = _compare(app, qtbot, monkeypatch, folder)
        answer = answer_modal(
            qtbot, click_message_button(qtbot, QMessageBox.Yes), QMessageBox
        )
        # the name offered is the corrected geff's (corrected0.geff -> corrected0,
        # as tuning_cli add; funtracks' tracks.geff: its folder's): type the
        # movie's name
        _add_to_library(
            app,
            qtbot,
            monkeypatch,
            dialog,
            expect_folder=str(library),
            expect_name="corrected0",
            name="movie0",
        )
        qtbot.waitUntil(lambda a=answer: a["dialog"] is not None, timeout=10_000)
        dialog.reject()
        assert Path(_meta(library / "movie0")["corrected"]) == saved


# ------------------------------------------------- D. tuning


def _choose_library(app: App, monkeypatch, folder: Path) -> TuningSection:
    monkeypatch.setattr(
        QFileDialog,
        "getExistingDirectory",
        staticmethod(lambda *a, **k: str(folder)),
    )
    app.open_tab("Proofreading settings")
    tuning = app.tuning
    app.click(tuning.choose_button)
    assert app.session.library_folder == str(folder)
    assert tuning.folder_label.text() == str(folder)
    return tuning


def _tune(app: App, qtbot) -> None:
    tuning = app.tuning
    app.click(tuning.tune_button)
    assert tuning.running
    assert tuning.cancel_button.isEnabled() and not tuning.tune_button.isEnabled()
    qtbot.waitUntil(lambda: not tuning.running, timeout=TIMEOUT)
    qtbot.wait(10)


def _row_of(tuning: TuningSection, key: str) -> int:
    for row in range(tuning.table.rowCount()):
        if tuning.table.item(row, COL_LIST).data(Qt.UserRole) == key:
            return row
    raise KeyError(key)


def _check_table(app: App, tuning: TuningSection) -> None:
    """Every row shows its list's suggestion for the current target."""
    target = tuning.target()
    expected = tuning.result.suggestions(**target)
    assert tuning.suggestions.keys() == expected.keys()
    assert tuning.table.rowCount() == len([k for k in TUNABLE_LISTS if k in expected])
    for key, s in expected.items():
        row = _row_of(tuning, key)
        cell = lambda c, row=row: tuning.table.item(row, c).text()  # noqa: E731
        assert cell(COL_SUGGESTED) == format_threshold(key, s.threshold)
        assert cell(COL_CURRENT) == format_threshold(key, app.session.thresholds[key])
        if s.threshold is not None and math.isfinite(s.items_per_movie):
            assert cell(COL_ITEMS) == f"{s.items_per_movie:.1f}"
        assert cell(COL_BASED_ON).startswith(f"{s.n_movies} movie(s)")
        assert tuning.table.cellWidget(row, COL_APPLY).isEnabled() == (
            s.threshold is not None
        )
        if s.threshold is None:
            continue
        if not s.target_met:
            # the target cannot be met: said, and left out of Apply all
            assert "target not reached" in tuning.table.item(row, COL_WARNINGS).text()
            continue
        if "items_per_movie" in target:
            assert s.items_per_movie <= target["items_per_movie"] + 1e-9, key
        elif math.isfinite(s.recall):
            assert s.recall >= target["recall"] - 1e-9, key


def _click_apply(app: App, tuning: TuningSection, key: str) -> float:
    row = _row_of(tuning, key)
    tuning.table.scrollTo(tuning.table.model().index(row, COL_APPLY))
    button = tuning.table.cellWidget(row, COL_APPLY)
    app.click(button)
    return tuning.suggestions[key].threshold


def test_tune_switch_target_cancel_apply_and_restart(
    make_app, qtbot, tmp_path, monkeypatch, user_config_dir
):
    """7. A library of three corrected movies; the scene loaded and scored. Choose
    the library, Tune: one row per list with the items per movie and share caught
    of its suggestion (at most 10 items per movie). Switch to "Share of corrections
    caught" (50 %), back to items (2 per movie): new suggestions without tuning
    again. Tune and Cancel: the earlier result stays. Apply one list (its threshold,
    the Proofreading tab's box and list follow), then Apply all. Close napari and
    open it again: the thresholds, the target and the library are back."""
    library = build_library(tmp_path / "library", n=3)
    with no_qt_exceptions(qtbot):
        app = make_app(scene())
        app.score_all()
        tuning = _choose_library(app, monkeypatch, library)
        assert tuning.movie_table.rowCount() == 3
        assert tuning.movies_label.text() == "3 usable movie(s)"
        assert not tuning.apply_all_button.isEnabled()
        _tune(app, qtbot)
        assert tuning.status.text().startswith("Tuned on 3 movie(s)")
        result = tuning.result
        assert result is not None and len(result.movies) == 3
        assert tuning.table.rowCount() > 0
        _check_table(app, tuning)
        # the swap inside each window is a correction the step lists catch
        s = tuning.suggestions[STEP_Z]
        assert s.n_movies == 3
        assert s.n_positives >= 6  # two relinked links per movie
        assert "%" in tuning.table.item(_row_of(tuning, STEP_Z), COL_RECALL).text()
        # the curve of the selected list
        assert tuning.selected_list() is not None
        assert len(tuning.curve.xData) > 0

        # target: share of corrections caught, 50 %
        app.pick(tuning.target_kind, RECALL_TARGET)
        assert tuning.target_value.suffix() == " % caught"
        app.type_into(tuning.target_value, 50)
        assert app.session.tuning_target.kind == "recall"
        assert app.session.tuning_target.recall == pytest.approx(0.5)
        assert tuning.result is result  # not tuned again
        _check_table(app, tuning)
        # back to items per movie: 2
        app.pick(tuning.target_kind, 0)
        assert tuning.target_value.suffix() == " items per movie"
        assert tuning.target_value.value() == pytest.approx(10.0)  # kept
        app.type_into(tuning.target_value, 2)
        assert app.session.tuning_target.items_per_movie == pytest.approx(2.0)
        _check_table(app, tuning)

        # Tune, then Cancel while it runs: the earlier result stays
        gate = threading.Event()
        real = tuning_module.run_tuning

        def gated(*args, **kwargs):
            assert gate.wait(30)
            return real(*args, **kwargs)

        monkeypatch.setattr(tuning_module, "run_tuning", gated)
        app.click(tuning.tune_button)
        assert tuning.running
        app.click(tuning.cancel_button)
        assert tuning.status.text() == "Cancelling..."
        gate.set()
        qtbot.waitUntil(lambda: not tuning.running, timeout=TIMEOUT)
        qtbot.wait(10)
        assert tuning.status.text() == "Tuning cancelled."
        assert tuning.result is result
        assert tuning.tune_button.isEnabled() and not tuning.cancel_button.isEnabled()
        monkeypatch.setattr(tuning_module, "run_tuning", real)

        # Apply one list: the step z-score
        key = STEP_Z
        value = _click_apply(app, tuning, key)
        assert value is not None
        assert app.session.thresholds[key] == pytest.approx(
            SCORE_INFO[key].clamp(value)
        )
        row = _row_of(tuning, key)
        assert tuning.table.item(row, COL_CURRENT).text() == format_threshold(
            key, app.session.thresholds[key]
        )
        if key in app.st.histograms:
            assert app.st.histograms[key].line.value() == pytest.approx(
                app.session.thresholds[key]
            )
        app.list_by(key)
        pr = app.pr
        assert pr.threshold.value() == pytest.approx(app.session.thresholds[key])
        assert units(pr.model.items) == units(expected_items(app, key))

        # Apply all: every list with a suggestion that meets the target (the
        # others keep theirs); the shown list follows
        app.list_by(SCORE)
        app.open_tab("Proofreading settings")
        applied = {
            k: s.threshold
            for k, s in tuning.suggestions.items()
            if s.threshold is not None and s.target_met
        }
        kept = {
            k: app.session.thresholds[k]
            for k, s in tuning.suggestions.items()
            if k not in applied
        }
        assert applied
        app.click(tuning.apply_all_button)
        for k, v in applied.items():
            assert app.session.thresholds[k] == pytest.approx(SCORE_INFO[k].clamp(v)), k
        for k, v in kept.items():
            assert app.session.thresholds[k] == v, k
        _check_table(app, tuning)
        app.open_tab("Proofreading")
        assert pr.threshold.value() == pytest.approx(app.session.thresholds[SCORE])
        app.wait_listed()
        assert units(pr.model.items) == units(expected_items(app, SCORE))
        thresholds = dict(app.session.thresholds)
        app.close()

        assert saved_file(user_config_dir)["thresholds"] == pytest.approx(thresholds)
        app2 = make_app(scene())
        s2 = app2.session
        assert s2.thresholds == pytest.approx(thresholds)
        assert s2.tuning_target.kind == "items_per_movie"
        assert s2.tuning_target.items_per_movie == pytest.approx(2.0)
        assert s2.tuning_target.recall == pytest.approx(0.5)
        app2.open_tab("Proofreading settings")
        tuning2 = app2.tuning
        assert tuning2.folder_label.text() == str(library)
        assert tuning2.movie_table.rowCount() == 3
        assert tuning2.target_kind.currentIndex() == 0
        assert tuning2.target_value.value() == pytest.approx(2.0)
        assert tuning2.result is None and tuning2.table.rowCount() == 0
        app2.score_all()
        for key in applied:
            app2.list_by(key)
            assert app2.pr.threshold.value() == pytest.approx(thresholds[key]), key
            app2.wait_listed()
            assert units(app2.pr.model.items) == units(expected_items(app2, key)), key


def test_library_remove_and_broken_entries(
    make_app, qtbot, tmp_path, monkeypatch, user_config_dir
):
    """8. A library with two good movies, one whose comparison.json is damaged, one
    without its nodes table, one whose links table is not parquet, and a folder
    that is no entry. The movie list shows the broken ones as "cannot be used" (in
    red, with why on hover) and leaves the folder out; Tune uses the readable ones
    and names the one it could not read. Remove... asks (No: kept; Yes: deleted, the
    tuning result dropped). With no usable movie left, Tune is greyed out. A library
    folder deleted between sessions is reported, without breaking anything."""
    library = build_library(tmp_path / "library", n=2, names=["good_a", "good_b"])
    import shutil

    shutil.copytree(library / "good_a", library / "damaged_json")
    (library / "damaged_json" / META_FILE).write_text("{not json", encoding="utf-8")
    shutil.copytree(library / "good_a", library / "no_nodes")
    (library / "no_nodes" / "nodes.parquet").unlink()
    shutil.copytree(library / "good_a", library / "bad_links")
    (library / "bad_links" / "links.parquet").write_bytes(b"not parquet at all")
    (library / "not_an_entry").mkdir()
    (library / "not_an_entry" / "notes.txt").write_text("hello")

    with no_qt_exceptions(qtbot):
        app = make_app(scene())
        app.score_all()
        tuning = _choose_library(app, monkeypatch, library)
        names = [
            tuning.movie_table.item(r, 0).text()
            for r in range(tuning.movie_table.rowCount())
        ]
        assert names == ["bad_links", "damaged_json", "good_a", "good_b", "no_nodes"]
        broken = {"damaged_json", "no_nodes"}
        for row, name in enumerate(names):
            frames = tuning.movie_table.item(row, 1)
            if name in broken:
                assert frames.text() == "cannot be used"
                assert frames.toolTip()  # why
                assert "nodes.parquet" in frames.toolTip() or name != "no_nodes"
            else:
                assert frames.text() == f"{MOVIE_WINDOW[0]}–{MOVIE_WINDOW[1]}"
        assert tuning.movies_label.text() == (
            "3 usable movie(s), 2 that cannot be used (hover for why)"
        )

        _tune(app, qtbot)
        status = tuning.status.text()
        assert status.startswith("Tuned on 2 movie(s)"), status
        assert "Not read: bad_links" in status
        assert tuning.table.rowCount() > 0

        def select(name: str) -> None:
            row = [
                tuning.movie_table.item(r, 0).text()
                for r in range(tuning.movie_table.rowCount())
            ].index(name)
            rect = tuning.movie_table.visualItemRect(tuning.movie_table.item(row, 0))
            qtbot.mouseClick(
                tuning.movie_table.viewport(), Qt.LeftButton, pos=rect.center()
            )
            assert tuning.remove_button.isEnabled()

        # Remove... answered No: kept
        select("damaged_json")
        seen = answer_modal(
            qtbot, click_message_button(qtbot, QMessageBox.No), QMessageBox
        )
        app.click(tuning.remove_button)
        assert seen["dialog"] is not None
        assert (library / "damaged_json").is_dir()
        assert tuning.movie_table.rowCount() == 5
        assert tuning.result is not None
        # Yes: deleted, the result dropped
        select("damaged_json")
        seen = answer_modal(
            qtbot, click_message_button(qtbot, QMessageBox.Yes), QMessageBox
        )
        app.click(tuning.remove_button)
        assert seen["dialog"] is not None
        assert not (library / "damaged_json").exists()
        assert tuning.movie_table.rowCount() == 4
        assert tuning.result is None and tuning.table.rowCount() == 0
        assert tuning.status.text() == "The library changed: tune again."
        assert not tuning.apply_all_button.isEnabled()
        assert (library / "not_an_entry").is_dir()

        # remove every usable movie: Tune is greyed out
        for name in ("good_a", "good_b", "bad_links"):
            select(name)
            seen = answer_modal(
                qtbot, click_message_button(qtbot, QMessageBox.Yes), QMessageBox
            )
            app.click(tuning.remove_button)
            assert seen["dialog"] is not None
        assert tuning.movie_table.rowCount() == 1  # no_nodes
        assert not tuning.tune_button.isEnabled()
        assert tuning.movies_label.text().startswith("0 usable movie(s)")
        app.close()

        # the library folder deleted between sessions
        shutil.rmtree(library)
        app2 = make_app()
        app2.open_tab("Proofreading settings")
        tuning2 = app2.tuning
        assert tuning2.folder_label.text() == str(library)
        assert tuning2.movies_label.text().startswith(
            "The library folder cannot be read"
        )
        assert not tuning2.tune_button.isEnabled()
        assert tuning2.reload_button.isEnabled()
        app2.click(tuning2.reload_button)
        assert not tuning2.tune_button.isEnabled()


def test_suggestion_never_loosens_past_the_target(
    make_app, qtbot, tmp_path, monkeypatch
):
    """9. Tune (target 10 items per movie) on three movies whose sizes never change:
    the Size change z-score list shows nothing at its current threshold 3.0. Apply
    its suggestion: the threshold must not list more than 10 items per movie (or
    there is no suggestion)."""
    library = build_library(tmp_path / "library", n=3)
    with no_qt_exceptions(qtbot):
        app = make_app(scene())
        tuning = _choose_library(app, monkeypatch, library)
        _tune(app, qtbot)
        curve = tuning.result.curves[SIZE_Z].table
        at_current = curve[np.isclose(curve["threshold"], 3.0)]
        assert at_current["items_per_movie"].iloc[0] <= 10  # the current one fits
        s = tuning.suggestions[SIZE_Z]
        if s.threshold is not None:
            _click_apply(app, tuning, SIZE_Z)
            assert s.items_per_movie <= 10, s
            assert app.session.thresholds[SIZE_Z] >= 3.0


# ------------------------------------------------- E. more journeys


def test_window_belongs_to_each_movie(make_app, qtbot, tmp_path):
    """10. Two tracks in the Tracks List: frames 3-8 for the first, the whole movie
    for the second. Clicking between the rows shows each one's frames in both tabs;
    a Reset to defaults keeps them; saving the second writes no frames."""
    with no_qt_exceptions(qtbot):
        app = make_app(scene(), "first")
        first = app.tracks
        _set_window(app, (3, 8))
        second = app.load(scene(), "second")
        assert app.session.frame_window is None
        st, pr = app.st, app.pr
        assert st.whole_movie.isChecked()
        assert pr.window_label.text() == window_label(None)

        def click_row(row: int) -> None:
            app.open_tab("Tracks List")
            listing = app.tv.tracks_list.tracks_list
            rect = listing.visualItemRect(listing.item(row))
            qtbot.mouseClick(listing.viewport(), Qt.LeftButton, pos=rect.center())
            qtbot.wait(10)

        click_row(0)
        assert app.tracks is first
        assert app.session.frame_window == (3, 8)
        assert not st.whole_movie.isChecked()
        assert (st.window_from.value(), st.window_to.value()) == (3, 8)
        assert pr.window_label.text() == window_label((3, 8))
        app.score_all()
        app.list_by(STEP_Z)
        assert units(pr.model.items) == units(expected_items(app, STEP_Z))

        click_row(1)
        assert app.tracks is second
        assert app.session.frame_window is None and st.whole_movie.isChecked()
        assert pr.window_label.text() == window_label(None)
        seen = answer_modal(
            qtbot, click_message_button(qtbot, QMessageBox.Yes), QMessageBox
        )
        app.click(st.reset_button)
        assert seen["dialog"] is not None
        path = app.save_geff(tmp_path, "second", row=1)
        assert read_frame_window(path) is None
        click_row(0)
        assert app.session.frame_window == (3, 8)
        path = app.save_geff(tmp_path, "first", row=0)
        assert read_frame_window(path) == (3, 8)


def test_damaged_settings_file_on_start(make_app, qtbot, user_config_dir):
    """11. The settings file is damaged when napari starts: the settings tab says
    so, every value is the built-in default; the next change writes a good file."""
    (user_config_dir / SETTINGS_FILE).write_text("{ this is not json", encoding="utf-8")
    with no_qt_exceptions(qtbot):
        app = make_app(scene())
        s = app.session
        assert s.thresholds == default_thresholds()
        app.open_tab("Proofreading settings")
        st = app.st
        assert "damaged" in st.status.text()
        app.type_into(st.step_floor, 0.25)
        qtbot.wait(700)
        assert saved_file(user_config_dir)["score_settings"]["step_floor"] == (
            pytest.approx(0.25)
        )
        app.close()
        app2 = make_app()
        assert app2.session.settings.step_floor == pytest.approx(0.25)
        assert app2.session.defaults_message is None


def test_settings_tab_closed_while_tuning(make_app, qtbot, tmp_path, monkeypatch):
    """12. Tune, close the Proofreading settings tab while it runs, open it again:
    nothing breaks, the new tab has no result and can tune."""
    library = build_library(tmp_path / "library", n=2)
    with no_qt_exceptions(qtbot):
        app = make_app(scene())
        tuning = _choose_library(app, monkeypatch, library)
        gate = threading.Event()
        real = tuning_module.run_tuning
        finished = threading.Event()

        def gated(*args, **kwargs):
            assert gate.wait(30)
            try:
                return real(*args, **kwargs)
            finally:
                finished.set()

        monkeypatch.setattr(tuning_module, "run_tuning", gated)
        app.click(tuning.tune_button)
        assert tuning.running
        app.close_tab("Proofreading settings", ProofreadingSettingsWidget)
        gate.set()
        qtbot.waitUntil(finished.is_set, timeout=TIMEOUT)
        qtbot.wait(200)
        monkeypatch.setattr(tuning_module, "run_tuning", real)
        ProofreadingSettings_LauncherWidget(app.viewer)
        qtbot.wait(20)
        tuning2 = app.tuning
        assert tuning2 is not tuning
        assert tuning2.result is None
        assert tuning2.movie_table.rowCount() == 2
        _tune(app, qtbot)
        assert tuning2.status.text().startswith("Tuned on 2 movie(s)")


def test_compare_whole_movie_ticked_counts_the_whole_movie(
    make_app, qtbot, tmp_path, monkeypatch, messages
):
    """13. The original geff keeps frames 3–15. Load it (the frames come along),
    tick "Whole movie", correct, compare: the comparison uses the loaded tracks'
    window only (decision on QA3 observation 1: no fallback to the original's
    geff), so "Whole movie" counts the whole movie. Then untick "Whole movie" (the
    frames 3–15 come back) and compare again: only those frames are counted."""
    from napari_track_edit.proofreading.geff_meta import write_frame_window

    with no_qt_exceptions(qtbot):
        app = make_app()
        folder = tmp_path / "movie0"
        original = write_original(folder, 0)
        write_frame_window(original, MOVIE_WINDOW)
        app.load_geff(original, monkeypatch)
        assert app.session.frame_window == MOVIE_WINDOW
        app.open_tab("Proofreading settings")
        app.click_check(app.st.whole_movie)
        assert app.session.frame_window is None
        app.score_all()
        _correct_movie(app, 0)
        dialog = _compare(app, qtbot, monkeypatch, folder)
        info = dialog.info.text()
        assert "original's geff" not in info, info
        assert "frames to proofread" not in info, info
        assert dialog.result.frames is None
        assert dialog.count("relinked") == 4  # both swaps: the whole movie
        dialog.reject()

        app.open_tab("Proofreading settings")
        app.click_check(app.st.whole_movie)  # the earlier window comes back
        assert app.session.frame_window == MOVIE_WINDOW
        dialog = _compare(app, qtbot, monkeypatch, folder)
        info = dialog.info.text()
        assert (
            f"Counts within the frames to proofread, {MOVIE_WINDOW[0]}–"
            f"{MOVIE_WINDOW[1]}"
        ) in info, info
        assert dialog.count("relinked") == 2
        dialog.reject()
