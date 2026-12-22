"""End-to-end GUI journeys through the proofreading tabs, clicked as a person would.

Every test builds the full app (StartupWidget mode="all") in a shown napari window,
loads tracks through the Tracks List and then works only through the widgets: mouse
clicks on buttons, check boxes, tab bars, table rows and headers, typing into spin
boxes (finished with Enter, by focus-out, or by waiting for the debounce), arrow keys
on the "List by" box, dragging the histogram lines, the Table's undo/redo/delete
keys and funtracks user actions for edits. Each journey runs inside
``qtbot.capture_exceptions()``: an exception raised in any Qt slot fails it.

Data: the synthetic dividing spheres of tests/benchmarks/synthetic_data.py (preset
"small", 334 nodes / 319 links; "large" in one test) with their ``area`` registered as
a feature, so that size scores and per-frame nucleus diameters exist (as in
bench_proofreading), and the small graphs of tests/conftest.py.

Some journeys need to act while a scoring runs. The scoring takes a fraction of a
second on these tracks, so those tests hold it at the start with a gate (see _Gate)
that only delays the real scoring; nothing else is replaced.

Tests marked xfail(strict=True) document bugs found by these journeys; see their
reasons.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.util
import math
import re
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import pytest
from funtracks.data_model import Tracks
from funtracks.user_actions import (
    UserAddEdge,
    UserAddNode,
    UserDeleteEdge,
    UserDeleteNodes,
)
from qtpy.QtCore import QEvent, QPoint, Qt
from qtpy.QtGui import QFocusEvent
from qtpy.QtWidgets import (
    QApplication,
    QCheckBox,
    QDoubleSpinBox,
    QGroupBox,
    QPushButton,
    QStyle,
    QStyleOptionButton,
    QStyleOptionGroupBox,
    QTabBar,
)
from tracksdata.nodes._mask import Mask

from napari_track_edit.application_menus import StartupWidget, proofreading_session
from napari_track_edit.application_menus.main_app import (
    Proofreading_LauncherWidget,
    ProofreadingSettings_LauncherWidget,
    Table_LauncherWidget,
)
from napari_track_edit.application_menus.proofreading_session import (
    DEFAULT_DIAMETER,
    LIST_KEYS,
    SCORE_INFO,
    ProofreadingSession,
)
from napari_track_edit.application_menus.proofreading_settings_widget import (
    ProofreadingSettingsWidget,
)
from napari_track_edit.application_menus.proofreading_widget import (
    COLUMNS,
    PANEL_LINKS,
    ProofreadingWidget,
)
from napari_track_edit.data_views.views.table.custom_table_widget import (
    ColoredTableWidget,
)
from napari_track_edit.data_views.views_coordinator.tracks_viewer import TracksViewer
from napari_track_edit.import_export.geff_io import write_geff_over
from napari_track_edit.proofreading import (
    ScoringStopped,
    compute_link_scores,
    review_items,
)
from napari_track_edit.proofreading.divisions import (
    CASCADE,
    DIV_SEP_MIN,
    DIV_SIZE_SUM,
)
from napari_track_edit.proofreading.review import (
    LIFECYCLE,
    MISSED_DIVISION,
    SUSPICIOUS,
    exceeds,
)
from napari_track_edit.proofreading.scores import (
    REL_STEP_Z,
    SCORE,
    SIZE_RATIO,
    SIZE_Z,
    STEP,
    STEP_Z,
    SWAP,
    TRACK_SIZE,
)
from napari_track_edit.proofreading.storage import (
    FEATURES,
    INTERESTING,
    NEW_NODE,
    NO_PARENT,
    NODE_FEATURES,
    PARENT0,
    REVIEWED,
    node_key,
)

# ------------------------------------------------------------------ data


def _load_synthetic_module():
    """tests/benchmarks/synthetic_data.py (not on sys.path outside the benchmarks)."""
    name = "_proofreading_e2e_synthetic_data"
    if name not in sys.modules:
        path = Path(__file__).parents[1] / "benchmarks" / "synthetic_data.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # dataclasses look their module up while loading
        spec.loader.exec_module(module)
    return sys.modules[name]


synthetic = _load_synthetic_module()

#: The "List by" options of one item per run of links on a segment (or swap pair),
#: in order: they are the first options of the box. The lists grouped per division,
#: cascade, segment or node are tested in test_proofreading_new_lists.py and
#: tests/proofreading (test_review_lists.py, test_invariants.py).
GROUPED_LISTS = {
    TRACK_SIZE,
    LIFECYCLE,
    SUSPICIOUS,
    DIV_SEP_MIN,
    DIV_SIZE_SUM,
    CASCADE,
    MISSED_DIVISION,
}
KEYS = [key for key in LIST_KEYS if key not in GROUPED_LISTS]
assert list(LIST_KEYS)[: len(KEYS)] == KEYS
_SCORE_COL, _FEATURE_COL, _FRAMES_COL, _TRACK_COL, _STATUS_COL = range(len(COLUMNS))

N_SMALL_NODES = 334
N_SMALL_LINKS = 319
ALL_REVIEWED = "All items are reviewed or have a changed link."
NOTHING_LISTED = (
    "Nothing at or above this threshold. Lower it, or list by another score."
)
OTHER_TRACKS = "Other tracks are shown. Press 'Score all links' to score them."
NO_SIZES = (
    "The tracks have no node sizes (num_pixels or area), so the nucleus diameter "
    "cannot be measured."
)
TIMEOUT = 60_000


def synthetic_tracks(
    preset: str = "small", sizes: bool = True, ndim_space: int = 3, scale=None
) -> Tracks:
    """Synthetic dividing spheres, with their ``area`` registered as a feature
    (sizes=True) like the benchmarks do, so that size scores exist."""
    params = synthetic.PRESETS[preset]
    if ndim_space == 2:
        params = dataclasses.replace(params, frame_shape=params.frame_shape[1:])
    tracks = Tracks(
        graph=synthetic.build_graph(params),
        ndim=params.ndim,
        time_attr="t",
        scale=scale,
    )
    if sizes and "area" not in tracks.features:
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


def node_column(tracks: Tracks, key: str) -> dict[int, object]:
    """A node attribute of every node of the solution."""
    nodes = [int(n) for n in tracks.graph_solution.node_ids()]
    return dict(zip(nodes, tracks.get_nodes_attr(nodes, key), strict=True))


def qc_in_columns(tracks: Tracks) -> dict[str, dict[int, object]]:
    return {node_key(f): node_column(tracks, node_key(f)) for f in NODE_FEATURES}


def same_value(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a):
        return math.isnan(b)
    return a == b


def assert_same_columns(a: dict, b: dict) -> None:
    for key in a:
        diff = [n for n in a[key] if not same_value(a[key][n], b[key].get(n))]
        assert not diff, f"{key} changed for nodes {diff[:10]}"


def parent_of(tracks: Tracks, node: int) -> int:
    preds = tracks.predecessors(node)
    return int(preds[0]) if preds else NO_PARENT


def division_sources(edges: np.ndarray) -> set[int]:
    sources, counts = np.unique(edges[:, 0], return_counts=True)
    return {int(s) for s in sources[counts > 1]}


def listed_links(widget: ProofreadingWidget) -> set[tuple[int, int]]:
    return {link for item in widget.model.items for link in item.links}


def links_at_or_above(scores, key: str, threshold: float) -> set[tuple[int, int]]:
    """The links on the suspicious side of the threshold (|value| for "both")."""
    values = np.asarray(scores.values[key], dtype=float)
    hit = exceeds(values, threshold, SCORE_INFO[key].direction)
    return {(int(s), int(t)) for s, t in scores.edges[hit]}


_HIST_LABEL = re.compile(
    r": (\d+) of (\d+) (?:links|divisions|segments) "
    r"(?:at or above|below|with \|value\| at or above) (\S+)$"
)


def hist_counts(settings: ProofreadingSettingsWidget, key: str):
    """(links at or above, links with a value, threshold) from a histogram label."""
    text = settings.histograms[key].label.text()
    match = _HIST_LABEL.search(text)
    assert match, text
    return int(match[1]), int(match[2]), float(match[3])


# ------------------------------------------------------------------ the app


@contextlib.contextmanager
def no_qt_exceptions(qtbot):
    """Fail if any exception is raised in a Qt slot or virtual method meanwhile."""
    with qtbot.capture_exceptions() as exceptions:
        yield exceptions
    assert not exceptions, "Exceptions in Qt slots:\n" + "\n".join(
        "".join(traceback.format_exception(*e)) for e in exceptions
    )


class _Gate:
    """Holds the real scoring at its start until opened (or stopped), so that a
    journey can act while scoring runs. Open by default."""

    def __init__(self):
        self.open = threading.Event()
        self.open.set()
        self.started = threading.Event()
        self.calls = 0
        self.real = proofreading_session.compute_link_scores

    def close(self) -> None:
        self.started.clear()
        self.open.clear()

    def __call__(self, snapshot, settings, progress=None, should_stop=None):
        self.calls += 1
        self.started.set()
        deadline = time.monotonic() + 60
        while not self.open.wait(0.005):
            if should_stop is not None and should_stop():
                raise ScoringStopped
            if time.monotonic() > deadline:
                raise AssertionError("the gate was never opened")
        return self.real(snapshot, settings, progress, should_stop)


class App:
    """The napari window with every tab, driven like a person would."""

    def __init__(self, viewer, qtbot):
        self.viewer = viewer
        self.qtbot = qtbot
        self.tv = TracksViewer.get_instance(viewer)
        self.session = ProofreadingSession.get_instance(viewer)
        self.centred: list[int] = []
        self.tv.center_node.connect(self.centred.append)
        self.messages: list[str] = []
        self.session.message.connect(self.messages.append)

    # ----------------------------------------------------------- widgets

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
    def table(self) -> ColoredTableWidget:
        return self._find(ColoredTableWidget)

    @property
    def tracks(self) -> Tracks:
        return self.tv.tracks

    # ----------------------------------------------------------- loading

    def load(self, tracks: Tracks, name: str = "synthetic") -> Tracks:
        self.tv.tracks_list.add_tracks(tracks, name)
        self.qtbot.wait(5)
        assert self.tv.tracks is tracks
        return tracks

    def select_tracks_row(self, row: int) -> None:
        """Click a row of the Tracks List to show those tracks."""
        self.open_tab("Tracks List")
        listing = self.tv.tracks_list.tracks_list
        rect = listing.visualItemRect(listing.item(row))
        self.qtbot.mouseClick(listing.viewport(), Qt.LeftButton, pos=rect.center())
        self.qtbot.wait(5)

    # ----------------------------------------------------------- tabs

    def open_tab(self, name: str) -> None:
        """Click a tab of the dock area."""
        for bar in self.window.findChildren(QTabBar):
            for i in range(bar.count()):
                if bar.tabText(i) == name:
                    rect = bar.tabRect(i)
                    if bar.rect().contains(rect.center()):
                        self.qtbot.mouseClick(bar, Qt.LeftButton, pos=rect.center())
                    else:  # scrolled out of the tab bar: what its arrows lead to
                        bar.setCurrentIndex(i)
                    self.qtbot.wait(5)
                    return
        # a dock that is not tabified is shown anyway

    def dock(self, name: str):
        return self.viewer.window._wrapped_dock_widgets[name]

    def close_tab(self, name: str, cls) -> None:
        """Click the close button ('x') of a tab and wait until its widget is gone."""
        self.open_tab(name)
        widget = self._find(cls)
        dock = self.dock(name)
        with self.qtbot.waitSignal(widget.destroyed, timeout=10_000):
            button = getattr(dock.title, "close_button", None)
            if button is not None and button.isVisible():
                self.qtbot.mouseClick(button, Qt.LeftButton)
            else:
                dock.destroyOnClose()
        assert self.window.findChild(cls) is None

    def reopen_tab(self, launcher, cls):
        """Open a tab again from the plugin menu (its launcher widget)."""
        launcher(self.viewer)
        self.qtbot.wait(10)
        return self._find(cls)

    # ----------------------------------------------------------- input

    def click(self, button: QPushButton) -> None:
        self.qtbot.mouseClick(button, Qt.LeftButton)

    def click_check(self, check: QCheckBox) -> None:
        """Click a check box on its box (not on empty space next to the label)."""
        option = QStyleOptionButton()
        check.initStyleOption(option)
        rect = check.style().subElementRect(
            QStyle.SubElement.SE_CheckBoxIndicator, option, check
        )
        before = check.isChecked()
        self.qtbot.mouseClick(check, Qt.LeftButton, pos=rect.center())
        if check.isEnabled():
            assert check.isChecked() != before, check.text()

    def click_group_check(self, box: QGroupBox) -> None:
        """Click the check box in the title of a checkable section."""
        option = QStyleOptionGroupBox()
        box.initStyleOption(option)
        rect = box.style().subControlRect(
            QStyle.ComplexControl.CC_GroupBox,
            option,
            QStyle.SubControl.SC_GroupBoxCheckBox,
            box,
        )
        before = box.isChecked()
        self.qtbot.mouseClick(box, Qt.LeftButton, pos=rect.center())
        assert box.isChecked() != before, box.title()

    def type_into(self, box, value, finish: str = "enter") -> None:
        """Select the text of a spin box, type a value and finish editing.

        finish: "enter" (press Enter), "focus" (focus moves away) or "none" (just
        stop typing, e.g. to let a debounce run).
        """
        value = float(value) if isinstance(box, QDoubleSpinBox) else int(value)
        text = box.textFromValue(value)  # the box's own number format (locale)
        box.setFocus()
        self.qtbot.keyClick(box, Qt.Key_A, Qt.ControlModifier)
        self.qtbot.keyClicks(box, text)
        if finish == "enter":
            self.qtbot.keyClick(box, Qt.Key_Return)
        elif finish == "focus":
            QApplication.sendEvent(
                box, QFocusEvent(QEvent.Type.FocusOut, Qt.FocusReason.TabFocusReason)
            )

    def list_by(self, key: str) -> None:
        """Pick a "List by" option with the arrow keys."""
        combo = self.pr.review_by
        target = KEYS.index(key)
        for _ in range(len(KEYS)):
            current = combo.currentIndex()
            if current == target:
                break
            self.qtbot.keyClick(combo, Qt.Key_Down if current < target else Qt.Key_Up)
        assert combo.currentData() == key

    def click_row(self, row: int) -> None:
        table = self.pr.table
        table.scrollTo(self.pr.model.index(row, 0))
        rect = table.visualRect(self.pr.model.index(row, 0))
        self.qtbot.mouseClick(table.viewport(), Qt.LeftButton, pos=rect.center())

    def click_header(self, column: int) -> None:
        header = self.pr.table.horizontalHeader()
        x = header.sectionViewportPosition(column) + header.sectionSize(column) // 2
        self.qtbot.mouseClick(
            header.viewport(), Qt.LeftButton, pos=QPoint(x, header.height() // 2)
        )

    def drag_line(self, key: str, value: float) -> None:
        """Drag a histogram's threshold line to a value and let go."""
        line = self.st.histograms[key].line
        line.setValue(value)
        line.sigPositionChangeFinished.emit(line)

    def table_key(self, key) -> None:
        """Press a key in the Table tab (undo: Z, redo: R, delete: D)."""
        self.open_tab("Table")
        self.qtbot.keyClick(self.table._table_widget, key)
        self.qtbot.wait(5)

    def select_nodes(self, nodes) -> None:
        self.tv.selected_nodes.add_list([int(n) for n in nodes], append=False)
        self.qtbot.wait(5)

    # ----------------------------------------------------------- waiting

    def idle(self) -> bool:
        s = self.session
        return not s.running and not s._rescore_timer.isActive()

    def wait_idle(self, timeout: int = TIMEOUT) -> None:
        self.qtbot.waitUntil(self.idle, timeout=timeout)
        self.qtbot.wait(5)  # the deferred status refresh

    def wait_rescored(self, before, timeout: int = TIMEOUT) -> None:
        """Wait for scores other than ``before`` and nothing pending."""
        self.qtbot.waitUntil(
            lambda: self.session.scores is not before and self.idle(),
            timeout=timeout,
        )
        self.qtbot.wait(5)

    def score_all(self) -> None:
        self.open_tab("Proofreading")
        assert self.pr.run_button.isEnabled()
        self.click(self.pr.run_button)
        self.wait_idle()

    # ----------------------------------------------------------- reading

    def selected_item(self):
        row = self.pr._selected_row()
        return None if row is None else self.pr.model.items[row]

    def table_cell(self, node: int, column: str, role=Qt.DisplayRole):
        table = self.table
        model = table._model
        index = model.index(table._id_to_row[int(node)], model._columns.index(column))
        return model.data(index, role)

    def table_checked(self, node: int, column: str) -> bool:
        return self.table_cell(node, column, Qt.CheckStateRole) == Qt.Checked


def assert_panel_shows_selection(widget: ProofreadingWidget) -> None:
    """The "Next to fix" panel describes the selected row of the list."""
    model = widget.model
    n = model.rowCount()
    n_open = sum(1 for status in model.status if not status)
    row = widget._selected_row()
    if widget.session.scores is None:
        assert widget.position_label.text() == "Score the links to start."
        return
    if n == 0:
        assert widget.position_label.text() == NOTHING_LISTED
        return
    if row is None:
        assert widget.position_label.text() == f"{n_open} of {n} items open."
        return
    item = model.items[row]
    status = model.status[row] or "open"
    assert (
        widget.position_label.text()
        == f"Item {row + 1} of {n} ({n_open} open) — {status}"
    )
    text = widget.item_label.text()
    assert f"{item.score:.2f}" in text
    # the links' numbers under "Details", their icons one row per link
    details = widget.details_label.text()
    for source, target in item.links[:PANEL_LINKS]:
        assert f"{source}→{target}" in details
    links = [row.link for row in widget.problem_rows if row.link is not None]
    assert links == list(item.links[:PANEL_LINKS])


@pytest.fixture
def make_app(make_napari_viewer, qtbot):
    """Build the full app in a shown window, optionally with tracks loaded."""
    apps: list[App] = []

    def _make(tracks: Tracks | None = None, name: str = "synthetic") -> App:
        viewer = make_napari_viewer(show=True)
        StartupWidget(viewer, mode="all")
        qtbot.wait(20)  # the startup widget finishes the layout in a timer
        app = App(viewer, qtbot)
        apps.append(app)
        if tracks is not None:
            app.load(tracks, name)
        return app

    yield _make
    # stop background scoring before the viewers go
    for app in apps:
        app.session.close()
        qtbot.waitUntil(lambda s=app.session: not s.running, timeout=TIMEOUT)


@pytest.fixture
def gate(monkeypatch) -> _Gate:
    gate = _Gate()
    monkeypatch.setattr(proofreading_session, "compute_link_scores", gate)
    return gate


# =================================================================== journeys


def test_fresh_app_click_everything_before_loading(make_app, qtbot):
    """1. Nothing loaded: every button, setting, threshold and switch of both tabs
    can be used without a crash, the texts say what to do, and nothing is scored;
    the settings made are then used for the first scoring."""
    with no_qt_exceptions(qtbot):
        app = make_app()
        app.open_tab("Proofreading")
        pr = app.pr
        assert pr.position_label.text() == "Score the links to start."
        assert pr.item_label.text() == ""
        assert pr.run_button.isEnabled()
        assert not pr.stop_button.isEnabled()
        for button in (
            pr.previous_button,
            pr.show_button,
            pr.skip_button,
            pr.correct_button,
        ):
            assert not button.isEnabled()
            app.click(button)  # a click on a greyed-out button does nothing

        app.click(pr.run_button)
        assert pr.status.text() == "Load tracks first."
        assert not app.session.running
        app.click(pr.stop_button)
        for button in (pr.reviewed_button, pr.interesting_button):
            app.click(button)
            assert pr.status.text() == "Load tracks first."

        app.click_check(pr.live)
        assert app.session.live is False
        app.click_check(pr.live)
        assert app.session.live is True
        app.click_check(pr.show_list)
        assert pr.table.isVisible()
        app.click_check(pr.show_list)
        assert not pr.table.isVisible()

        # every "List by" option, down and up again; each keeps its threshold
        for key in KEYS:
            app.list_by(key)
            assert pr.threshold.value() == app.session.thresholds[key]
            unit = SCORE_INFO[key].unit
            assert pr.threshold.suffix() == (f" {unit}" if unit and unit != "z" else "")
            assert pr.position_label.text() == "Score the links to start."
        app.list_by(STEP)
        app.type_into(pr.threshold, 7.5)
        assert app.session.thresholds[STEP] == 7.5
        app.list_by(SCORE)
        app.type_into(pr.threshold, 4.25, finish="focus")
        assert app.session.thresholds[SCORE] == 4.25
        app.list_by(STEP)
        assert pr.threshold.value() == 7.5

        # ---------------------------------------------- settings tab
        app.open_tab("Proofreading settings")
        st = app.st
        assert st.voxel_label.text() == "Voxel size for scoring (z, y, x)"
        assert all(spin.isVisible() and spin.isEnabled() for spin in st.voxel_spins)
        for spin in st.voxel_spins:
            app.type_into(spin, 0.5)
        assert app.session.user_voxel == [0.5, 0.5, 0.5]
        assert st.positions_in_world.isVisible()
        app.click_check(st.positions_in_world)
        assert app.session.positions_in_world
        assert st.voxel_label.text() == "Voxel size for node sizes (z, y, x)"
        app.click_check(st.positions_in_world)
        assert not app.session.positions_in_world

        app.click_check(st.per_frame)
        assert app.session.per_frame is False
        assert not st.diameter_window.isEnabled()
        assert st.frame_diameter_label.text() == ""
        app.click_check(st.per_frame)
        assert st.diameter_window.isEnabled()
        app.type_into(st.diameter_window, 4)
        assert app.session.diameter_window == 4
        app.type_into(st.diameter, 12.5)
        assert app.session.diameter == 12.5
        app.click(st.diameter_button)  # Recompute: nothing to measure
        assert app.session.diameter == 12.5
        assert st.status.text() == "Load tracks first."

        app.type_into(st.window, 5)
        app.type_into(st.min_reference, 7)
        app.type_into(st.step_floor, 0.2)
        app.type_into(st.size_floor, 0.3)
        app.type_into(st.neighbour_dist, 2.5)
        app.type_into(st.swap_floor, 0.2, finish="focus")
        for box in (
            st.step_box,
            st.size_box,
            st.swap_box,
            st.rel_step_box,
            st.ambiguity_box,
        ):
            app.click_group_check(box)
            app.click_group_check(box)
        # every z-score is combined by default: clicking every check box
        # leaves none
        for check in st.combine_checks.values():
            app.click_check(check)
        assert app.session.settings.combine == ()
        for check in st.combine_checks.values():
            app.click_check(check)
        expected = dataclasses.replace(
            app.session.settings,
            window=5,
            min_reference=7,
            step_floor=0.2,
            size_floor=0.3,
            neighbour=2.5,
            swap_floor=0.2,
            step=True,
            size=True,
            swap=True,
            combine=(STEP_Z, SIZE_Z, REL_STEP_Z),
        )
        assert app.session.settings == expected

        for key, histogram in st.histograms.items():
            assert histogram.label.text().endswith("score the links to see the values.")
            app.drag_line(key, 2.0)
            assert app.session.thresholds[key] == 2.0
        assert pr.threshold.value() == 2.0  # the list is by STEP: the box followed

        assert app.session.scores is None
        assert app.idle()

        # ---------------------------------------------- then load and score
        tracks = app.load(synthetic_tracks())
        app.score_all()
        assert pr.status.text() == (
            f"{N_SMALL_LINKS} links scored. Original links recorded (qc_parent0)."
        )
        assert app.session.settings == expected
        assert app.session.snapshot.diameter_window == 4
        assert PARENT0 in tracks.features
        assert_panel_shows_selection(pr)


def test_review_journey_with_the_panel(make_app, qtbot):
    """2. Score, then Show, Skip, Skip, Previous and "Links correct" until all items
    are done: qc_reviewed is written on exactly the shown items' target nodes, and
    the Table shows it."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks())
        tracks = app.tracks
        app.score_all()
        pr = app.pr
        assert pr.status.text() == (
            f"{N_SMALL_LINKS} links scored. Original links recorded (qc_parent0)."
        )
        n = pr.model.rowCount()
        assert n > 5
        assert pr._selected_row() == 0
        assert pr.position_label.text() == f"Item 1 of {n} ({n} open) — open"
        assert app.centred == []  # the first item is shown without moving the view
        assert_panel_shows_selection(pr)

        app.click(pr.show_button)
        first = app.selected_item()
        assert set(app.tv.selected_nodes.as_list) == set(first.nodes)
        assert app.centred == [first.targets[0]]

        app.click(pr.skip_button)
        assert pr._selected_row() == 1
        app.click(pr.skip_button)
        assert pr._selected_row() == 2
        app.click(pr.previous_button)
        assert pr._selected_row() == 1
        assert set(app.tv.selected_nodes.as_list) == set(app.selected_item().nodes)
        assert_panel_shows_selection(pr)

        # mark four items: rows 1, 2, 3, 4
        reviewed_items = []
        for _ in range(4):
            reviewed_items.append(app.selected_item())
            app.click(pr.correct_button)
            assert_panel_shows_selection(pr)
        assert pr._selected_row() == 5
        assert pr.position_label.text() == f"Item 6 of {n} ({n - 4} open) — open"
        assert [pr.status_at(r) for r in range(1, 5)] == ["reviewed"] * 4
        expected = {t for item in reviewed_items for t in item.targets}
        reviewed = node_column(tracks, REVIEWED)
        assert {node for node, value in reviewed.items() if value} == expected
        app.open_tab("Table")
        for node in expected:
            assert app.table_checked(node, REVIEWED)
        unreviewed = next(t for t in first.targets if t not in expected)
        assert not app.table_checked(unreviewed, REVIEWED)

        # all the others, wrapping round to the first item
        app.open_tab("Proofreading")
        for _ in range(n + 1):
            if pr.status.text() == ALL_REVIEWED:
                break
            reviewed_items.append(app.selected_item())
            app.click(pr.correct_button)
        assert pr.status.text() == ALL_REVIEWED
        assert len(reviewed_items) == n
        assert pr.status_at(pr._selected_row()) == "reviewed"
        assert pr.position_label.text().endswith(f"of {n} (0 open) — reviewed")
        all_targets = {t for item in pr.model.items for t in item.targets}
        reviewed = node_column(tracks, REVIEWED)
        assert {node for node, value in reviewed.items() if value} == all_targets
        for node in all_targets:
            assert app.table_checked(node, REVIEWED)

        # nothing is left: the buttons keep saying so
        app.click(pr.skip_button)
        assert pr.status.text() == ALL_REVIEWED
        app.click(pr.previous_button)
        assert pr.status.text() == ALL_REVIEWED

        # scoring again keeps the marks; nothing is open
        app.score_all()
        assert pr.status.text() == f"{N_SMALL_LINKS} links scored."
        assert pr._selected_row() is None
        assert pr.position_label.text() == f"0 of {n} items open."
        assert set(pr.model.status) == {"reviewed"}


def test_full_list_sorting_keeps_the_shown_item(make_app, qtbot):
    """3. With the full list shown: click rows, sort by every column both ways by
    clicking the headers; "Links correct" then marks the item shown in the panel
    (once it marked the item at the old row number)."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks())
        tracks = app.tracks
        app.score_all()
        pr = app.pr
        app.click_check(pr.show_list)
        assert pr.table.isVisible()

        app.click_row(5)
        assert pr._selected_row() == 5
        shown = app.selected_item()
        assert set(app.tv.selected_nodes.as_list) == set(shown.nodes)
        assert app.centred[-1] == shown.targets[0]
        n_centred = len(app.centred)
        # a click on the selected row shows it again
        app.click_row(5)
        assert len(app.centred) == n_centred + 1
        panel = pr.item_label.text()

        seen = set()
        for column in range(len(COLUMNS)):
            for _ in range(2):
                app.click_header(column)
                seen.add((pr.model._sort_column, pr.model._sort_order))
                assert app.selected_item() == shown, COLUMNS[column]
                assert pr.item_label.text() == panel
                assert_panel_shows_selection(pr)
        assert seen == {
            (c, o)
            for c in range(len(COLUMNS))
            for o in (Qt.AscendingOrder, Qt.DescendingOrder)
        }

        # sort so that the shown item is not where it was
        app.click_header(_TRACK_COL)
        row = pr._selected_row()
        if row == 5:
            app.click_header(_TRACK_COL)
            row = pr._selected_row()
        assert row != 5
        assert app.selected_item() == shown
        order = list(pr.model.items)
        app.click(pr.correct_button)
        reviewed = node_column(tracks, REVIEWED)
        assert {node for node, value in reviewed.items() if value} == set(shown.targets)
        # the next open item in the order shown
        assert pr._selected_row() == (row + 1) % len(order)
        assert pr.status_at(pr.model.items.index(shown)) == "reviewed"

        # sorting by status puts the reviewed item first (descending: last)
        app.click_header(_STATUS_COL)
        statuses = [pr.status_at(r) for r in range(pr.model.rowCount())]
        assert statuses in (
            sorted(statuses),
            sorted(statuses, reverse=True),
        )
        assert_panel_shows_selection(pr)


def test_every_list_by_option_and_typed_threshold(make_app, qtbot):
    """4. For each "List by" option: the listed links match the settings tab's
    "N of M links at or above T" (items group links; division links are not listed
    by step length or size change), for the default threshold and for thresholds
    typed and applied by the debounce, by Enter and by focus-out."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks())
        app.score_all()
        pr, st, session = app.pr, app.st, app.session
        scores = session.scores
        divisions = division_sources(scores.edges)
        typed: dict[str, float] = {}

        def check_list(key: str, threshold: float) -> None:
            n_above, n_total, shown = hist_counts(st, key)
            assert shown == pytest.approx(threshold)
            values = np.asarray(scores.values[key], dtype=float)
            assert n_total == int(np.isfinite(values).sum())
            above = links_at_or_above(scores, key, threshold)
            assert n_above == len(above)
            listed = listed_links(pr)
            if key in (STEP, SIZE_RATIO):
                assert listed == {link for link in above if link[0] not in divisions}
            else:
                assert listed == above
            assert pr.model.rowCount() <= len(listed)
            assert all(item.feature == key for item in pr.model.items)
            assert all(item.score >= threshold for item in pr.model.items)
            assert_panel_shows_selection(pr)

        for i, key in enumerate(KEYS):
            app.list_by(key)
            assert pr.threshold.value() == session.thresholds[key]
            check_list(key, session.thresholds[key])
            values = np.asarray(scores.values[key], dtype=float)
            values = np.abs(values[np.isfinite(values)])
            if key == SWAP:
                values = values[values > 0]  # 0: the link was never compared
            high = round(float(np.quantile(values, 0.9)), 2)
            low = round(float(np.quantile(values, 0.5)), 2)

            # typed, and listed by the debounce (no Enter)
            app.type_into(pr.threshold, high, finish="none")
            qtbot.waitUntil(lambda k=key, v=high: session.thresholds[k] == v)
            qtbot.wait(5)
            check_list(key, high)
            assert pr.model.rowCount() > 0
            # typed and Enter (or focus-out): listed at once
            app.type_into(pr.threshold, low, finish="enter" if i % 2 else "focus")
            assert session.thresholds[key] == low
            check_list(key, low)
            assert pr.model.rowCount() > 0
            typed[key] = low

        # the thresholds typed are kept per option
        for key in reversed(KEYS):
            app.list_by(key)
            assert pr.threshold.value() == typed[key]
            check_list(key, typed[key])


@pytest.mark.parametrize("live", [True, False], ids=["live", "not_live"])
def test_fix_an_item_then_undo_and_redo(make_app, qtbot, live):
    """5. Show an item, delete one of its links: "link changed" (also after the live
    re-scoring); undo in the Table: open again; redo: changed again. The nodes'
    qc_in_* and qc_parent0 are never touched by this."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks())
        tracks = app.tracks
        app.score_all()
        pr, session = app.pr, app.session
        if not live:
            app.click_check(pr.live)
        assert session.live is live
        qc_in = qc_in_columns(tracks)
        parents0 = node_column(tracks, PARENT0)

        app.click(pr.skip_button)
        app.click(pr.show_button)
        item = app.selected_item()
        link = item.links[0]
        step = tracks.get_edge_attr(link, STEP)
        n_items = pr.model.rowCount()
        before = session.scores

        def expect(status: str) -> None:
            qtbot.waitUntil(
                lambda: pr.position_label.text().endswith(f"— {status}"),
                timeout=5000,
            )
            if live:
                app.wait_rescored(scores_before[0])
            else:
                qtbot.wait(400)  # no re-scoring: the scores stay
                assert session.scores is before
            assert set(app.selected_item().links) & set(item.links)
            assert pr.position_label.text().endswith(f"— {status}")
            assert_panel_shows_selection(pr)
            assert_same_columns(qc_in, qc_in_columns(tracks))
            assert node_column(tracks, PARENT0) == parents0

        scores_before = [session.scores]
        UserDeleteEdge(tracks, link)
        expect("link changed")
        assert not tracks.graph_solution.has_edge(*link)
        if live:
            assert link not in {tuple(e) for e in session.scores.edges.tolist()}
            assert pr.status.text() == "Scores updated."
        assert pr.model.rowCount() >= n_items - 1

        scores_before = [session.scores]
        app.table_key(Qt.Key_Z)  # undo
        expect("open")
        assert tracks.graph_solution.has_edge(*link)
        assert tracks.get_edge_attr(link, STEP) == pytest.approx(step)

        scores_before = [session.scores]
        app.table_key(Qt.Key_R)  # redo
        expect("link changed")
        assert not tracks.graph_solution.has_edge(*link)

        # the panel still steps over the changed item
        app.open_tab("Proofreading")
        app.click(pr.skip_button)
        assert pr.status_at(pr._selected_row()) == ""


def test_delete_and_undo_within_the_debounce(make_app, qtbot):
    """5b. Delete a link and undo it before the live re-scoring starts: the restored
    link keeps its scores, and its item is open."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks())
        tracks = app.tracks
        app.score_all()
        pr, session = app.pr, app.session
        # the undo (Table tab, key press, redraw) must come within the live
        # re-scoring delay (300 ms); on the slow macOS runner it once did not, and
        # the live re-scoring after the delete then rightly moved the list on
        session._rescore_timer.setInterval(3000)
        item = app.selected_item()
        link = item.links[0]
        values = {f: tracks.get_edge_attr(link, f) for f in FEATURES}
        before = session.scores
        UserDeleteEdge(tracks, link)
        app.table_key(Qt.Key_Z)
        app.wait_rescored(before)
        for f, value in values.items():
            assert same_value(tracks.get_edge_attr(link, f), value), f
        assert pr.status_at(pr._selected_row()) == ""
        assert set(app.selected_item().links) == set(item.links)


def _settings_steps(app: App):
    """(description, action) for every control of the settings tab, each a change
    that scores again."""
    st = app.st
    return [
        ("voxel z", lambda: app.type_into(st.voxel_spins[0], 2.0)),
        ("voxel y", lambda: app.type_into(st.voxel_spins[1], 0.3)),
        ("voxel x", lambda: app.type_into(st.voxel_spins[2], 0.3, finish="focus")),
        ("positions in µm on", lambda: app.click_check(st.positions_in_world)),
        ("positions in µm off", lambda: app.click_check(st.positions_in_world)),
        ("per frame off", lambda: app.click_check(st.per_frame)),
        ("whole-movie diameter", lambda: app.type_into(st.diameter, 6.0)),
        ("per frame on", lambda: app.click_check(st.per_frame)),
        ("diameter window", lambda: app.type_into(st.diameter_window, 4)),
        ("z-score window", lambda: app.type_into(st.window, 2)),
        ("min reference", lambda: app.type_into(st.min_reference, 3)),
        ("step floor", lambda: app.type_into(st.step_floor, 0.1)),
        ("size floor", lambda: app.type_into(st.size_floor, 0.2)),
        ("neighbour", lambda: app.type_into(st.neighbour_dist, 2.0)),
        ("swap floor", lambda: app.type_into(st.swap_floor, 0.2)),
        ("step off", lambda: app.click_group_check(st.step_box)),
        ("step on", lambda: app.click_group_check(st.step_box)),
        ("size off", lambda: app.click_group_check(st.size_box)),
        ("size on", lambda: app.click_group_check(st.size_box)),
        ("swap off", lambda: app.click_group_check(st.swap_box)),
        ("swap on", lambda: app.click_group_check(st.swap_box)),
        ("combine step off", lambda: app.click_check(st.combine_checks[STEP_Z])),
        ("combine size off", lambda: app.click_check(st.combine_checks[SIZE_Z])),
        ("combine step on", lambda: app.click_check(st.combine_checks[STEP_Z])),
        ("combine size on", lambda: app.click_check(st.combine_checks[SIZE_Z])),
    ]


def test_settings_tab_rescores_live(make_app, qtbot):
    """6. Change every control of the settings tab: each scores again in the
    background; the histograms and the list follow, the selected item stays (or the
    first open one is shown when it is no longer listed), and the nodes' qc_in_*
    are not touched by these live re-scorings."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks())
        tracks = app.tracks
        app.score_all()
        pr, st, session = app.pr, app.st, app.session
        qc_in = qc_in_columns(tracks)
        app.click(pr.skip_button)
        app.click(pr.skip_button)
        assert pr._selected_row() == 2
        app.open_tab("Proofreading settings")
        measured = session.diameter

        for name, action in _settings_steps(app):
            selected = app.selected_item()
            before = session.scores
            action()
            app.wait_rescored(before)
            assert session.last_was_live, name
            scores = session.scores
            # histograms
            for key in KEYS:
                n_above, n_total, threshold = hist_counts(st, key)
                values = np.asarray(scores.values[key], dtype=float)
                assert n_total == int(np.isfinite(values).sum()), (name, key)
                assert n_above == len(links_at_or_above(scores, key, threshold))
            # the list
            key = pr.review_by.currentData()
            expected = review_items(
                session.snapshot, scores, key, session.thresholds[key]
            )
            assert {i.links for i in pr.model.items} == {i.links for i in expected}
            # the selection
            now = app.selected_item()
            was = set() if selected is None else set(selected.links)
            kept = [i for i in pr.model.items if set(i.links) & was]
            if kept:
                assert now == kept[0], name
            elif pr.model.rowCount():
                assert pr._selected_row() == 0, name
            else:
                assert now is None
            assert_panel_shows_selection(pr)
            assert_same_columns(qc_in, qc_in_columns(tracks))

        assert session.user_voxel == [2.0, 0.3, 0.3]
        assert session.snapshot.diameter_window == 4
        assert session.settings.step_floor == 0.1
        assert session.diameter == 6.0
        # Recompute: back to the measured diameter (in the voxel size now in use)
        app.click(st.diameter_button)
        assert session.diameter != 6.0
        assert session.diameter != measured  # the voxel size changed
        assert st.diameter.value() == pytest.approx(session.diameter, abs=0.01)
        assert st.status.text().startswith("Whole-movie diameter: ")
        assert st.frame_diameter_label.text().startswith("Nucleus diameter in frame")


def test_score_all_after_edits_writes_qc_in_only_for_original_links(make_app, qtbot):
    """6b. After edits and a setting change, "Score all links" writes the new scores
    to qc_in_* of nodes that kept their original link; nodes whose link was changed
    (deleted, or another parent) keep the values of their original link."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks())
        tracks = app.tracks
        app.score_all()
        session = app.session
        qc_in = qc_in_columns(tracks)
        parents0 = node_column(tracks, PARENT0)
        edges = [tuple(int(v) for v in e) for e in session.scores.edges.tolist()]
        divisions = division_sources(session.scores.edges)
        linear = [e for e in edges if e[0] not in divisions]
        a, b = linear[40]
        c, d = next(
            (s, t)
            for s, t in linear
            if tracks.get_time(t) == tracks.get_time(b) and s != a and t != b
        )
        # b loses its parent; d gets a's link instead of c's
        for edit in ((UserDeleteEdge, (a, b)), (UserDeleteEdge, (c, d))):
            before = session.scores
            edit[0](tracks, edit[1])
            app.wait_rescored(before)
        before = session.scores
        UserAddEdge(tracks, (a, d))
        app.wait_rescored(before)
        app.open_tab("Proofreading settings")
        before = session.scores
        app.type_into(app.st.step_floor, 0.2)
        app.wait_rescored(before)
        assert_same_columns(qc_in, qc_in_columns(tracks))

        app.score_all()
        assert app.pr.status.text() == f"{N_SMALL_LINKS - 1} links scored."
        assert node_column(tracks, PARENT0) == parents0
        after = qc_in_columns(tracks)
        for node in (b, d):
            for key in after:
                assert same_value(after[key][node], qc_in[key][node]), (node, key)
        scores = session.scores
        rows = {tuple(e): i for i, e in enumerate(scores.edges.tolist())}
        for node, parent in parents0.items():
            if node in (b, d) or parent == NO_PARENT:
                continue
            row = rows[(parent, node)]
            for f in NODE_FEATURES:
                assert same_value(
                    after[node_key(f)][node], float(scores.values[f][row])
                ), (node, f)
        # the new link has edge scores but its target no qc_in_* of its own
        assert not math.isnan(tracks.get_edge_attr((a, d), STEP))


def test_recompute_diameter_rescores(make_app, qtbot):
    """6c. Per frame off, type a diameter, then Recompute: the scores follow."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks())
        app.score_all()
        session = app.session
        measured = session.diameter
        app.open_tab("Proofreading settings")
        st = app.st
        before = session.scores
        app.click_check(st.per_frame)
        app.wait_rescored(before)
        before = session.scores
        app.type_into(st.diameter, 20.0)
        app.wait_rescored(before)
        assert session.snapshot.default_diameter == 20.0
        typed_scores = session.scores
        app.click(st.diameter_button)
        assert session.diameter == pytest.approx(measured)
        qtbot.wait(800)  # well past the 300 ms delay of a live re-scoring
        app.wait_idle()
        assert session.scores is not typed_scores
        assert session.snapshot.default_diameter == pytest.approx(measured)


def test_typing_a_two_digit_window_keeps_min_reference(make_app, qtbot):
    """6d. Fewest links 6 (window 3), then type window 10: fewest links stays 6."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks())
        app.open_tab("Proofreading settings")
        st = app.st
        app.type_into(st.min_reference, 6)
        assert app.session.settings.min_reference == 6
        app.type_into(st.window, 10)
        assert app.session.settings.window == 10
        assert st.min_reference.maximum() == 20
        assert app.session.settings.min_reference == 6


def test_live_update_drops_the_shown_item(make_app, qtbot):
    """7. A setting change makes the item shown fall below the threshold: the panel
    shows the first open item instead, without moving the view."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks())
        app.score_all()
        pr, session = app.pr, app.session
        threshold = session.thresholds[SCORE]
        # a step floor that drops some listed items but not all (worked out here
        # from the same snapshot, the way the session will score)
        floor = shown_row = None
        current = list(pr.model.items)
        for candidate in (0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0):
            settings = dataclasses.replace(session.settings, step_floor=candidate)
            scores = compute_link_scores(session.snapshot, settings)
            kept = {
                link
                for item in review_items(session.snapshot, scores, SCORE, threshold)
                for link in item.links
            }
            dropped = [
                row
                for row, item in enumerate(current)
                if not set(item.links) & kept and row > 0
            ]
            if kept and dropped:
                floor, shown_row = candidate, dropped[0]
                break
        assert floor is not None, "no step floor drops a shown item"

        app.click_check(pr.show_list)
        app.click_row(shown_row)
        shown = app.selected_item()
        assert shown == current[shown_row]
        centred = len(app.centred)
        camera = tuple(app.viewer.camera.center)

        app.open_tab("Proofreading settings")
        before = session.scores
        app.type_into(app.st.step_floor, floor)
        app.wait_rescored(before)
        app.open_tab("Proofreading")
        assert shown.links not in {item.links for item in pr.model.items}
        assert pr._selected_row() == 0
        assert pr.status_at(0) == ""
        n = pr.model.rowCount()
        assert pr.position_label.text() == f"Item 1 of {n} ({n} open) — open"
        assert_panel_shows_selection(pr)
        assert len(app.centred) == centred
        assert tuple(app.viewer.camera.center) == camera


def test_changes_and_stop_during_scoring(make_app, qtbot, gate):
    """8. Edits and setting changes while "Score all links" runs are scored right
    after it; Stop stops (and stays stopped, earlier scores kept); the button
    can't start a second scoring meanwhile."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks())
        tracks = app.tracks
        pr, session = app.pr, app.session
        app.open_tab("Proofreading")
        gate.close()
        app.click(pr.run_button)
        assert gate.started.wait(10)
        assert session.running
        assert not pr.run_button.isEnabled()
        assert pr.stop_button.isEnabled()
        assert pr.status.text() == f"Scoring {N_SMALL_LINKS} links..."
        app.click(pr.run_button)  # greyed out: no second scoring
        assert gate.calls == 1

        # meanwhile: a setting, an edit and a mark
        app.open_tab("Proofreading settings")
        app.type_into(app.st.step_floor, 0.1)
        edges = tracks.graph_solution.edge_list()
        a, b = (int(v) for v in edges[30])
        UserDeleteEdge(tracks, (a, b))
        app.select_nodes([b])
        app.open_tab("Proofreading")
        app.click(pr.interesting_button)
        assert pr.status.text() == (
            "1 node(s) marked as biologically interesting (qc_interesting)."
        )
        gate.open.set()
        qtbot.waitUntil(lambda: session.scores is not None, timeout=TIMEOUT)
        app.wait_rescored(None)
        app.wait_idle()
        assert (
            f"{N_SMALL_LINKS} links scored. Original links recorded (qc_parent0). "
            "Settings changed while scoring; scoring again."
        ) in app.messages
        assert app.messages[-1] == "Scores updated."
        assert gate.calls == 2
        assert session.last_was_live
        assert session.snapshot is not None
        assert (a, b) not in {tuple(e) for e in session.scores.edges.tolist()}
        assert session.settings.step_floor == 0.1
        # the original is the tracks as they were when scoring started
        assert tracks.get_node_attr(b, PARENT0) == a
        assert not math.isnan(tracks.get_node_attr(b, node_key(STEP)))
        assert tracks.get_node_attr(b, INTERESTING)
        assert pr.model.rowCount() > 0
        assert_panel_shows_selection(pr)

        # Stop, with a setting changed while it ran: stays stopped
        earlier = session.scores
        items = [item.links for item in pr.model.items]
        gate.close()
        app.click(pr.run_button)
        assert gate.started.wait(10)
        app.open_tab("Proofreading settings")
        app.type_into(app.st.size_floor, 0.3)
        app.open_tab("Proofreading")
        app.click(pr.stop_button)
        qtbot.waitUntil(lambda: not session.running, timeout=TIMEOUT)
        assert pr.status.text() == "Scoring stopped."
        gate.open.set()
        calls = gate.calls
        qtbot.wait(1000)
        assert app.idle()
        assert gate.calls == calls
        assert session.scores is earlier
        assert [item.links for item in pr.model.items] == items
        assert pr.run_button.isEnabled()
        assert not pr.stop_button.isEnabled()

        # an edit afterwards scores again (live updates still work)
        c, d = (int(v) for v in tracks.graph_solution.edge_list()[50])
        UserDeleteEdge(tracks, (c, d))
        app.wait_rescored(earlier)
        assert session.settings.size_floor == 0.3
        assert app.messages[-1] == "Scores updated."


def test_stop_the_first_scoring_and_start_again(make_app, qtbot, gate):
    """8b. Score all links twice quickly, then Stop the first scoring: nothing is
    written; scoring again records the original links."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks())
        tracks = app.tracks
        pr, session = app.pr, app.session
        app.open_tab("Proofreading")
        gate.close()
        app.click(pr.run_button)
        app.click(pr.run_button)
        assert gate.started.wait(10)
        app.click(pr.stop_button)
        qtbot.waitUntil(lambda: not session.running, timeout=TIMEOUT)
        assert gate.calls == 1
        assert pr.status.text() == "Scoring stopped."
        assert session.scores is None
        assert pr.position_label.text() == "Score the links to start."
        assert PARENT0 not in tracks.features
        gate.open.set()
        app.score_all()
        assert pr.status.text() == (
            f"{N_SMALL_LINKS} links scored. Original links recorded (qc_parent0)."
        )
        assert gate.calls == 2


def test_mark_selected_nodes(make_app, qtbot):
    """9. "Incoming link reviewed" and "Biologically interesting" on a selected
    tracklet: toggled on and off, also with some already marked, with an empty
    selection and with a deleted node in the selection."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks())
        tracks = app.tracks
        app.score_all()
        pr = app.pr

        app.tv.deselect()
        app.click(pr.reviewed_button)
        assert pr.status.text() == "Select nodes first."
        app.click(pr.interesting_button)
        assert pr.status.text() == "Select nodes first."

        item = app.selected_item()
        tracklet = synthetic.tracklet_nodes(tracks, item.targets[0])
        app.select_nodes(tracklet)
        app.click(pr.reviewed_button)
        assert pr.status.text() == (
            f"{len(tracklet)} node(s) marked as reviewed (qc_reviewed)."
        )
        assert all(tracks.get_nodes_attr(tracklet, REVIEWED))
        assert pr.position_label.text().endswith("— reviewed")
        app.open_tab("Table")
        assert all(app.table_checked(n, REVIEWED) for n in tracklet)

        app.open_tab("Proofreading")
        app.click(pr.reviewed_button)
        assert pr.status.text() == (
            f"{len(tracklet)} node(s) unmarked as reviewed (qc_reviewed)."
        )
        assert not any(tracks.get_nodes_attr(tracklet, REVIEWED))
        assert pr.position_label.text().endswith("— open")

        # one of them marked by "Links correct": the button marks all
        app.click(pr.correct_button)
        assert any(tracks.get_nodes_attr(tracklet, REVIEWED))
        app.select_nodes(tracklet)
        app.click(pr.reviewed_button)
        assert all(tracks.get_nodes_attr(tracklet, REVIEWED))

        app.click(pr.interesting_button)
        assert pr.status.text() == (
            f"{len(tracklet)} node(s) marked as biologically interesting "
            "(qc_interesting)."
        )
        app.open_tab("Table")
        assert all(app.table_checked(n, INTERESTING) for n in tracklet)
        app.open_tab("Proofreading")
        app.click(pr.interesting_button)
        assert not any(tracks.get_nodes_attr(tracklet, INTERESTING))
        app.open_tab("Table")
        assert not any(app.table_checked(n, INTERESTING) for n in tracklet)

        # a node of the selection deleted meanwhile: the others are marked
        app.select_nodes(tracklet)
        before = app.session.scores
        UserDeleteNodes(tracks, [tracklet[-1]])
        app.wait_rescored(before)
        selected = app.tv.selected_nodes.as_list
        alive = [n for n in selected if tracks.graph_solution.has_node(n)]
        app.open_tab("Proofreading")
        app.click(pr.interesting_button)
        if alive:
            assert pr.status.text() == (
                f"{len(alive)} node(s) marked as biologically interesting "
                "(qc_interesting)."
            )
            assert all(tracks.get_nodes_attr(alive, INTERESTING))
        else:
            assert pr.status.text() == "Select nodes first."


def test_close_and_reopen_tabs(make_app, qtbot, gate):
    """10. Close the Proofreading tab while scoring and open it again: it shows the
    session's state. Same for the settings tab; and the hide button plus the
    launcher bring a hidden tab back."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks())
        session = app.session
        app.open_tab("Proofreading settings")
        app.type_into(app.st.step_floor, 0.08)
        gate.close()
        app.open_tab("Proofreading")
        app.click(app.pr.run_button)
        assert gate.started.wait(10)

        app.close_tab("Proofreading", ProofreadingWidget)
        app.close_tab("Proofreading settings", ProofreadingSettingsWidget)
        settings = app.reopen_tab(
            ProofreadingSettings_LauncherWidget, ProofreadingSettingsWidget
        )
        assert settings.step_floor.value() == pytest.approx(0.08)
        assert all(
            h.label.text().endswith("score the links to see the values.")
            for h in settings.histograms.values()
        )
        gate.open.set()
        app.wait_idle()
        assert session.scores is not None
        n_total = hist_counts(settings, STEP)[1]
        assert n_total == N_SMALL_LINKS

        pr = app.reopen_tab(Proofreading_LauncherWidget, ProofreadingWidget)
        assert pr.run_button.isEnabled()
        assert not pr.stop_button.isEnabled()
        assert pr.model.rowCount() > 0
        assert pr._selected_row() == 0
        assert_panel_shows_selection(pr)

        # closed while a live re-scoring is pending; edits go on
        before = session.scores
        UserDeleteEdge(app.tracks, pr.model.items[0].links[0])
        app.close_tab("Proofreading", ProofreadingWidget)
        app.wait_rescored(before)
        pr = app.reopen_tab(Proofreading_LauncherWidget, ProofreadingWidget)
        assert_panel_shows_selection(pr)
        app.table_key(Qt.Key_Z)
        app.wait_idle()

        # reopened while scoring: greyed out until it is done
        gate.close()
        app.open_tab("Proofreading")
        app.click(pr.run_button)
        assert gate.started.wait(10)
        app.close_tab("Proofreading", ProofreadingWidget)
        pr = app.reopen_tab(Proofreading_LauncherWidget, ProofreadingWidget)
        assert not pr.run_button.isEnabled()
        assert pr.stop_button.isEnabled()
        gate.open.set()
        app.wait_idle()
        assert pr.run_button.isEnabled()
        assert pr.status.text() == f"{N_SMALL_LINKS} links scored."

        # marks made while the Table tab is closed show when it is opened again
        app.close_tab("Table", ColoredTableWidget)
        app.open_tab("Proofreading")
        item = app.selected_item()
        app.click(pr.correct_button)
        app.reopen_tab(Table_LauncherWidget, ColoredTableWidget)
        app.open_tab("Table")
        assert all(app.table_checked(t, REVIEWED) for t in item.targets)

        # the hide button, then the launcher shows the same tab again
        app.open_tab("Proofreading")
        dock = app.dock("Proofreading")
        app.click(dock.title.hide_button)
        assert not pr.isVisible()
        again = app.reopen_tab(Proofreading_LauncherWidget, ProofreadingWidget)
        assert again is pr
        app.open_tab("Proofreading")
        assert pr.isVisible()
        row = pr._selected_row()
        app.click(pr.skip_button)
        assert pr._selected_row() == row + 1


def test_close_the_viewer_while_scoring(make_app, qtbot, gate):
    """10b. Close the viewer while scoring: the result is dropped, nothing is raised,
    and later edits to the tracks reach no closed widget."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks())
        tracks = app.tracks
        session = app.session
        gate.close()
        app.open_tab("Proofreading")
        app.click(app.pr.run_button)
        assert gate.started.wait(10)
        UserDeleteEdge(
            tracks, tuple(int(v) for v in tracks.graph_solution.edge_list()[3])
        )
        app.viewer.close()
        qtbot.wait(50)
        assert session._closed
        gate.open.set()
        qtbot.waitUntil(lambda: not session.running, timeout=TIMEOUT)
        qtbot.wait(500)
        assert session.scores is None
        assert PARENT0 not in tracks.features
        UserDeleteEdge(
            tracks, tuple(int(v) for v in tracks.graph_solution.edge_list()[5])
        )
        tracks.undo()
        qtbot.wait(500)
        assert not session._rescore_timer.isActive()


def test_other_tracks_after_scoring_and_back(make_app, qtbot, gate):
    """11. Load other tracks after scoring: both tabs reset and say so; score them;
    go back to the first tracks: their marks are kept and no new baseline is
    recorded. Other tracks shown while scoring: the result is dropped."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks(), name="first")
        first = app.tracks
        app.score_all()
        pr = app.pr
        marked = app.selected_item()
        app.click(pr.correct_button)
        parents0 = node_column(first, PARENT0)
        app.open_tab("Proofreading settings")
        before = app.session.scores
        app.click_check(app.st.positions_in_world)
        app.wait_rescored(before)
        assert app.session.positions_in_world

        second = app.load(synthetic_tracks(ndim_space=2), name="second")
        app.open_tab("Proofreading")
        assert pr.status.text() == OTHER_TRACKS
        assert pr.position_label.text() == "Score the links to start."
        assert pr.model.rowCount() == 0
        app.open_tab("Proofreading settings")
        st = app.st
        assert all(
            h.label.text().endswith("score the links to see the values.")
            for h in st.histograms.values()
        )
        assert st.voxel_label.text() == "Voxel size for scoring (y, x)"
        assert not st.positions_in_world.isChecked()
        assert not st.voxel_spins[0].isVisible()
        assert st.voxel_spins[1].isVisible()

        app.score_all()
        n_second = second.graph_solution.num_edges()
        assert pr.status.text() == (
            f"{n_second} links scored. Original links recorded (qc_parent0)."
        )

        app.select_tracks_row(0)
        assert app.tracks is first
        app.open_tab("Proofreading")
        assert pr.status.text() == OTHER_TRACKS
        assert pr.position_label.text() == "Score the links to start."
        # the choice made for these tracks is back
        assert app.session.positions_in_world
        assert app.st.positions_in_world.isChecked()
        assert app.st.voxel_label.text() == "Voxel size for node sizes (z, y, x)"
        app.score_all()
        assert pr.status.text() == f"{N_SMALL_LINKS} links scored."
        assert node_column(first, PARENT0) == parents0
        row = next(
            r for r, item in enumerate(pr.model.items) if item.links == marked.links
        )
        assert pr.status_at(row) == "reviewed"
        assert pr.status_at(pr._selected_row()) == ""

        # other tracks shown while scoring
        gate.close()
        app.click(pr.run_button)
        assert gate.started.wait(10)
        app.select_tracks_row(1)
        assert app.tracks is second
        gate.open.set()
        app.wait_idle()
        app.open_tab("Proofreading")
        assert pr.status.text() == (
            "Other tracks were loaded while scoring. Press 'Score all links' to "
            "score them."
        )
        assert app.session.scores is None
        assert pr.position_label.text() == "Score the links to start."


def test_save_geff_and_continue_in_a_fresh_app(make_app, qtbot, tmp_path):
    """12. Review, save to geff, load it into a fresh app and score again: the
    baseline is kept, so are the marks; a node added afterwards is new (-2)."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks())
        tracks = app.tracks
        app.score_all()
        pr = app.pr
        for _ in range(3):
            app.click(pr.correct_button)
        changed = pr.model.items[pr._selected_row()].links[0]
        before = app.session.scores
        UserDeleteEdge(tracks, changed)
        app.wait_rescored(before)
        app.select_nodes([changed[1]])
        app.click(pr.interesting_button)
        reviewed = node_column(tracks, REVIEWED)
        interesting = node_column(tracks, INTERESTING)
        parents0 = node_column(tracks, PARENT0)
        qc_in = qc_in_columns(tracks)
        assert sum(map(bool, reviewed.values())) > 0
        path = tmp_path / "saved.geff"
        write_geff_over(tracks, path)
        app.viewer.close()
        qtbot.wait(50)

        app2 = make_app()
        app2.tv.tracks_list.load_tracks_from_path(path)
        qtbot.wait(20)
        loaded = app2.tracks
        assert loaded is not None and loaded is not tracks
        app2.score_all()
        pr2 = app2.pr
        assert pr2.status.text() == f"{N_SMALL_LINKS - 1} links scored."
        assert not any("Original links recorded" in m for m in app2.messages)
        assert node_column(loaded, PARENT0) == parents0
        assert node_column(loaded, REVIEWED) == reviewed
        assert node_column(loaded, INTERESTING) == interesting
        # the changed node keeps the values of its original link
        after = qc_in_columns(loaded)
        for key in after:
            assert same_value(after[key][changed[1]], qc_in[key][changed[1]]), key
        app2.open_tab("Table")
        for node, value in reviewed.items():
            if value:
                assert app2.table_checked(node, REVIEWED)
        assert any(pr2.status_at(r) == "reviewed" for r in range(pr2.model.rowCount()))

        # a node added now is new, also after scoring again
        source = changed[0]
        t = loaded.get_time(changed[1])
        z, y, x = (int(round(v)) for v in loaded.get_positions([changed[1]])[0])
        mask = Mask(
            np.ones((3, 3, 3), dtype=bool),
            bbox=np.array([z, y + 3, x + 3, z + 3, y + 6, x + 6]),
        )
        new = max(int(n) for n in loaded.graph_full.node_ids()) + 1
        before = app2.session.scores
        UserAddNode(
            loaded,
            node=new,
            attributes={
                "t": t,
                "pos": [float(z + 1), float(y + 4), float(x + 4)],
                loaded.features.tracklet_key: loaded.get_next_track_id(),
            },
            mask=mask,
        )
        UserAddEdge(loaded, (source, new))
        app2.wait_rescored(before)
        assert loaded.get_node_attr(new, PARENT0) == NEW_NODE
        app2.score_all()
        assert loaded.get_node_attr(new, PARENT0) == NEW_NODE
        assert math.isnan(loaded.get_node_attr(new, node_key(STEP)))
        assert not math.isnan(loaded.get_edge_attr((source, new), STEP))


@pytest.mark.parametrize("ndim_space", [2, 3])
def test_2d_and_3d_tracks(make_app, qtbot, ndim_space):
    """13a. 2D and 3D tracks with sizes: the voxel boxes fit, the per-frame diameter
    is shown, and the review works."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks(ndim_space=ndim_space))
        app.open_tab("Proofreading settings")
        st = app.st
        axes = "z, y, x" if ndim_space == 3 else "y, x"
        assert st.voxel_label.text() == f"Voxel size for scoring ({axes})"
        visible = [spin.isVisible() for spin in st.voxel_spins]
        assert visible == [ndim_space == 3, True, True]
        assert st.diameter.value() == pytest.approx(app.session.diameter, abs=0.01)
        assert app.session.diameter != DEFAULT_DIAMETER
        app.score_all()
        n_links = app.tracks.graph_solution.num_edges()
        assert app.pr.status.text() == (
            f"{n_links} links scored. Original links recorded (qc_parent0)."
        )
        app.open_tab("Proofreading settings")
        assert st.frame_diameter_label.text().startswith("Nucleus diameter in frame")
        time_axis = app.tv.tracks_dims.time_axis
        for frame in (0, 7):
            app.viewer.dims.set_current_step(time_axis, frame)
            qtbot.wait(5)
            assert st.frame_diameter_label.text().startswith(
                f"Nucleus diameter in frame {frame}: "
            )
        for key in KEYS:
            n_above, n_total, _ = hist_counts(st, key)
            assert n_total > 0, key
        app.open_tab("Proofreading")
        pr = app.pr
        assert pr.model.rowCount() > 0
        app.click(pr.show_button)
        assert set(app.tv.selected_nodes.as_list) == set(app.selected_item().nodes)
        app.click(pr.correct_button)
        assert pr.status_at(0) == "reviewed"


def test_tracks_without_sizes(make_app, qtbot):
    """13b. Tracks without node sizes: no size values, the default diameter, and
    Recompute says why it can't measure."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks(sizes=False))
        app.open_tab("Proofreading settings")
        st = app.st
        assert app.session.diameter == DEFAULT_DIAMETER
        assert st.diameter.value() == DEFAULT_DIAMETER
        assert st.frame_diameter_label.text() == ""
        app.click(st.diameter_button)
        assert st.status.text() == NO_SIZES
        app.score_all()
        for key in (SIZE_Z, SIZE_RATIO):
            n_above, n_total, _ = hist_counts(app.st, key)
            assert (n_above, n_total) == (0, 0)
        assert hist_counts(app.st, STEP)[1] == N_SMALL_LINKS
        pr = app.pr
        assert "size –" in pr.details_label.text()
        app.list_by(SIZE_Z)
        assert pr.position_label.text() == NOTHING_LISTED
        app.type_into(pr.threshold, -1000)
        assert pr.position_label.text() == NOTHING_LISTED
        for button in (pr.previous_button, pr.show_button, pr.skip_button):
            assert not button.isEnabled()
        app.list_by(SCORE)
        assert pr.model.rowCount() > 0


def test_tracks_with_their_own_scale(make_app, qtbot):
    """13c. Tracks with a scale: the voxel boxes show it and are greyed out, the
    "already in µm" box is not offered; other tracks bring the typed size back."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks(scale=[1.0, 2.0, 0.5, 0.5]), name="scaled")
        app.open_tab("Proofreading settings")
        st = app.st
        assert st.voxel_label.text() == "Voxel size of the tracks (z, y, x)"
        assert [spin.value() for spin in st.voxel_spins] == [2.0, 0.5, 0.5]
        assert not any(spin.isEnabled() for spin in st.voxel_spins)
        assert not st.positions_in_world.isVisible()
        app.type_into(st.voxel_spins[0], 9.0)  # greyed out: ignored
        assert st.voxel_spins[0].value() == 2.0
        app.score_all()
        assert app.session.voxel_size() == (2.0, 0.5, 0.5)
        assert app.pr.model.rowCount() >= 0
        assert_panel_shows_selection(app.pr)

        app.load(synthetic_tracks(), name="plain")
        app.open_tab("Proofreading settings")
        assert all(spin.isEnabled() for spin in st.voxel_spins)
        assert [spin.value() for spin in st.voxel_spins] == pytest.approx(
            [1.0, 0.26, 0.26]
        )
        assert st.positions_in_world.isVisible()


@pytest.mark.parametrize("fixture", ["solution_tracks_2d", "solution_tracks_3d"])
def test_tiny_tracks_from_conftest(make_app, qtbot, request, fixture):
    """13d. The tiny graphs of conftest (a division, a skipped frame): no z-scores,
    step lengths without the division links, and the review to the end."""
    with no_qt_exceptions(qtbot):
        tracks = request.getfixturevalue(fixture)
        app = make_app(tracks, name=fixture)
        app.score_all()
        pr = app.pr
        n_links = tracks.graph_solution.num_edges()
        assert pr.status.text() == (
            f"{n_links} links scored. Original links recorded (qc_parent0)."
        )
        assert pr.position_label.text() == NOTHING_LISTED
        app.list_by(STEP)
        app.type_into(pr.threshold, 0)
        scores = app.session.scores
        divisions = division_sources(scores.edges)
        expected = {
            (int(s), int(t)) for s, t in scores.edges if int(s) not in divisions
        }
        assert listed_links(pr) == expected
        if not expected:
            assert pr.position_label.text() == NOTHING_LISTED
            return
        app.click(pr.show_button)
        for _ in range(pr.model.rowCount() + 1):
            if pr.status.text() == ALL_REVIEWED:
                break
            app.click(pr.correct_button)
        assert pr.status.text() == ALL_REVIEWED
        reviewed = node_column(tracks, REVIEWED)
        assert {n for n, v in reviewed.items() if v} == {t for _, t in expected}


def test_histogram_line_keeps_progress(make_app, qtbot):
    """14. Dragging the list threshold in the settings tab: the Proofreading tab
    follows, keeps the reviewed item and the selection; a line of another score
    is shown when listing by that score."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks())
        app.score_all()
        pr, session = app.pr, app.session
        # review the last (lowest) item: Previous wraps round to it
        app.click(pr.previous_button)
        assert pr._selected_row() == pr.model.rowCount() - 1
        reviewed = app.selected_item()
        app.click(pr.correct_button)
        assert pr._selected_row() == 0
        app.click(pr.skip_button)
        selected = app.selected_item()
        app.open_tab("Proofreading settings")
        line = math.floor(selected.score * 100) / 100
        assert line > reviewed.score
        app.drag_line(SCORE, line)
        assert session.thresholds[SCORE] == line
        assert pr.threshold.value() == line
        links = {item.links for item in pr.model.items}
        assert reviewed.links in links  # done: kept although below the line
        assert all(
            item.score >= line or item.links == reviewed.links
            for item in pr.model.items
        )
        assert app.selected_item() == selected
        assert_panel_shows_selection(pr)
        assert hist_counts(app.st, SCORE)[2] == pytest.approx(line)

        app.drag_line(STEP, 2.5)
        assert pr.threshold.value() == line  # listing by another score
        app.drag_line(SCORE, 5000)  # beyond the range: clamped
        assert session.thresholds[SCORE] == 1000
        assert app.st.histograms[SCORE].line.value() == 1000
        app.open_tab("Proofreading")
        app.list_by(STEP)
        assert pr.threshold.value() == 2.5
        n_above = hist_counts(app.st, STEP)[0]
        divisions = division_sources(session.scores.edges)
        above = links_at_or_above(session.scores, STEP, 2.5)
        assert n_above == len(above)
        assert listed_links(pr) == {link for link in above if link[0] not in divisions}


def test_swap_items(make_app, qtbot):
    """15. List by swap score: an item is a pair of tracks; Show selects both tracks
    around the swap; "Links correct" marks both links."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks())
        tracks = app.tracks
        app.score_all()
        pr = app.pr
        app.list_by(SWAP)
        assert pr.model.rowCount() > 0
        item = app.selected_item()
        assert len(item.track_ids) == 2
        assert f"Tracks {item.track_ids[0]} &amp; {item.track_ids[1]}" in (
            pr.item_label.text()
        )
        app.click(pr.show_button)
        selected = app.tv.selected_nodes.as_list
        assert set(item.context_nodes) <= set(selected)
        assert {tracks.get_track_id(n) for n in selected} == set(item.track_ids)
        app.click(pr.correct_button)
        assert all(tracks.get_nodes_attr(list(item.targets), REVIEWED))
        assert len(item.targets) >= 2


def test_delete_the_shown_nodes_with_the_keyboard(make_app, qtbot):
    """16. Show an item and press D in the Table: its nodes are deleted, the item is
    changed and Show says its nodes are gone; Z brings them back."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks())
        tracks = app.tracks
        app.score_all()
        pr, session = app.pr, app.session
        app.click(pr.show_button)
        item = app.selected_item()
        assert set(app.tv.selected_nodes.as_list) == set(item.nodes)
        before = session.scores
        app.table_key(Qt.Key_D)
        assert not any(tracks.graph_solution.has_node(n) for n in item.nodes)
        app.wait_rescored(before)
        app.open_tab("Proofreading")
        assert app.selected_item() == item
        assert pr.status_at(pr._selected_row()) == "link changed"
        app.click(pr.show_button)
        assert pr.status.text() == "The nodes of this item have been deleted."
        before = session.scores
        app.table_key(Qt.Key_Z)
        assert all(tracks.graph_solution.has_node(n) for n in item.nodes)
        app.wait_rescored(before)
        app.open_tab("Proofreading")
        assert pr.status_at(pr._selected_row()) == ""
        assert set(app.selected_item().links) == set(item.links)
        assert_panel_shows_selection(pr)


def test_large_tracks_journey(make_app, qtbot):
    """17. The same review on the "large" preset (~14k nodes): score, step through
    the list, fix an item with live updates on, undo it, sort the full list."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks("large"))
        tracks = app.tracks
        start = time.perf_counter()
        app.score_all()
        scored_in = time.perf_counter() - start
        pr, session = app.pr, app.session
        n_links = tracks.graph_solution.num_edges()
        assert pr.status.text() == (
            f"{n_links} links scored. Original links recorded (qc_parent0)."
        )
        assert scored_in < 60
        n = pr.model.rowCount()
        assert n > 0
        app.click(pr.show_button)
        app.click(pr.skip_button)
        app.click(pr.correct_button)
        assert pr.status_at(1) == "reviewed"
        assert pr._selected_row() == 2
        item = app.selected_item()
        before = session.scores
        UserDeleteEdge(tracks, item.links[0])
        app.wait_rescored(before)
        assert pr.position_label.text().endswith("— link changed")
        before = session.scores
        app.table_key(Qt.Key_Z)
        app.wait_rescored(before)
        app.open_tab("Proofreading")
        assert pr.position_label.text().endswith("— open")
        app.click_check(pr.show_list)
        app.click_header(_TRACK_COL)
        assert set(app.selected_item().links) & set(item.links)
        assert_panel_shows_selection(pr)


def _click_table_cell(app: App, node: int, column: str) -> None:
    """Click a cell of the Table tab (a check box cell toggles on a plain click)."""
    app.open_tab("Table")
    table = app.table
    view, model = table._table_widget, table._model
    index = model.index(table._id_to_row[int(node)], model._columns.index(column))
    view.scrollTo(index)
    rect = view.visualRect(index)
    app.qtbot.mouseClick(view.viewport(), Qt.LeftButton, pos=rect.center())
    app.qtbot.wait(5)


def test_mark_reviewed_in_the_table_and_undo(make_app, qtbot):
    """18. Tick qc_reviewed of an item's target nodes in the Table: the item becomes
    reviewed in the Proofreading tab (no re-scoring: not a tracking change); undo
    in the Table unticks it; unticking after "Links correct" opens the item
    again."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks())
        tracks = app.tracks
        app.score_all()
        pr, session = app.pr, app.session
        scores = session.scores
        item = app.selected_item()
        for target in item.targets:
            _click_table_cell(app, target, REVIEWED)
            assert app.table_checked(target, REVIEWED)
            assert tracks.get_node_attr(target, REVIEWED)
        qtbot.waitUntil(lambda: pr.status_at(0) == "reviewed", timeout=5000)
        assert pr.position_label.text().endswith("— reviewed")
        qtbot.wait(500)
        assert app.idle()
        assert session.scores is scores  # a mark is no reason to score again

        for _ in item.targets:
            app.table_key(Qt.Key_Z)
        qtbot.waitUntil(lambda: pr.status_at(0) == "", timeout=5000)
        assert not any(tracks.get_nodes_attr(list(item.targets), REVIEWED))
        assert not app.table_checked(item.targets[0], REVIEWED)

        app.open_tab("Proofreading")
        app.click(pr.correct_button)
        assert pr.status_at(0) == "reviewed"
        assert app.table_checked(item.targets[0], REVIEWED)
        _click_table_cell(app, item.targets[0], REVIEWED)
        assert not tracks.get_node_attr(item.targets[0], REVIEWED)
        qtbot.waitUntil(lambda: pr.status_at(0) == "", timeout=5000)
        assert_panel_shows_selection(pr)


def test_threshold_that_hides_the_shown_item(make_app, qtbot):
    """19. Type a threshold above the item shown: it leaves the list, the panel
    counts the open items, and Skip / Show pick the first open one; lowering the
    threshold again lists everything."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks())
        app.score_all()
        pr = app.pr
        n = pr.model.rowCount()
        for _ in range(3):
            app.click(pr.skip_button)
        shown = app.selected_item()
        threshold = round(pr.model.items[1].score, 2)
        assert threshold > shown.score
        app.type_into(pr.threshold, threshold)
        assert shown.links not in {item.links for item in pr.model.items}
        assert_panel_shows_selection(pr)
        m = pr.model.rowCount()
        assert 0 < m < n
        # as after a live re-scoring, the first open item is shown in its place,
        # without moving the view
        assert pr._selected_row() == 0
        assert pr.position_label.text().startswith(f"Item 1 of {m} ({m} open)")
        centred = len(app.centred)
        app.click(pr.show_button)
        assert pr._selected_row() == 0
        assert len(app.centred) == centred + 1
        app.click(pr.skip_button)
        assert_panel_shows_selection(pr)
        app.type_into(pr.threshold, 3.0, finish="focus")
        assert pr.model.rowCount() == n
        assert_panel_shows_selection(pr)


def test_burst_of_edits_and_undos(make_app, qtbot):
    """20. Delete a link of three items quickly, then undo all three quickly: one
    live re-scoring per burst, the statuses follow, the full list sorted by status
    keeps the shown item."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks())
        tracks = app.tracks
        app.score_all()
        pr, session = app.pr, app.session
        # a burst is what comes within the live re-scoring delay (300 ms). Three
        # undo key presses, each redrawing the layers, took longer than that with
        # the software OpenGL (Mesa llvmpipe) of a CI runner, which then rightly
        # re-scored twice. A longer delay keeps each burst in one.
        session._rescore_timer.setInterval(3000)
        live_updates: list[bool] = []
        session.scores_changed.connect(live_updates.append)
        app.click_check(pr.show_list)
        app.click_row(4)
        shown = app.selected_item()
        links = [pr.model.items[row].links[0] for row in (0, 1, 2)]
        before = session.scores
        for link in links:
            UserDeleteEdge(tracks, link)
        app.wait_rescored(before)
        assert live_updates == [True]
        changed = [
            row
            for row in range(pr.model.rowCount())
            if pr.status_at(row) == "link changed"
        ]
        assert len(changed) == 3
        # the same item (its links): its score may change with the live
        # re-scoring, since the relative step z-score (part of qc_score) uses the
        # motion of the neighbouring cells
        assert app.selected_item().links == shown.links
        app.click_header(_STATUS_COL)
        assert app.selected_item().links == shown.links
        assert_panel_shows_selection(pr)

        before = session.scores
        for _ in links:
            app.table_key(Qt.Key_Z)
        app.wait_rescored(before)
        assert live_updates == [True, True]
        assert all(tracks.graph_solution.has_edge(*link) for link in links)
        assert set(pr.model.status) == {""}
        assert set(app.selected_item().links) & set(shown.links)
        assert_panel_shows_selection(pr)


def test_review_while_scoring_again(make_app, qtbot, gate):
    """21. While "Score all links" runs again: switch the list, type a threshold,
    click rows, mark items. Afterwards the list is rebuilt from the new scores and
    every mark made meanwhile is kept."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks())
        tracks = app.tracks
        app.score_all()
        pr = app.pr
        app.click_check(pr.show_list)
        gate.close()
        app.click(pr.run_button)
        assert gate.started.wait(10)
        app.list_by(STEP_Z)
        app.type_into(pr.threshold, 4.0)
        app.click_row(2)
        marked = [app.selected_item()]
        app.click(pr.correct_button)
        marked.append(app.selected_item())
        app.click(pr.correct_button)
        app.click(pr.show_button)
        app.click_header(_FRAMES_COL)
        assert_panel_shows_selection(pr)
        gate.open.set()
        app.wait_idle()
        assert pr.status.text() == f"{N_SMALL_LINKS} links scored."
        targets = {t for item in marked for t in item.targets}
        assert all(tracks.get_nodes_attr(list(targets), REVIEWED))
        for item in marked:
            row = next(
                r
                for r, i in enumerate(pr.model.items)
                if set(i.links) == set(item.links)
            )
            assert pr.status_at(row) == "reviewed"
        assert pr.status_at(pr._selected_row()) == ""
        assert pr.review_by.currentData() == STEP_Z
        assert pr.threshold.value() == 4.0
        assert_panel_shows_selection(pr)


def test_remove_the_tracks_after_scoring(make_app, qtbot):
    """22. Remove the scored tracks with the Tracks List's delete button: both tabs
    are empty again and "Score all links" asks for tracks."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks())
        app.score_all()
        app.open_tab("Tracks List")
        listing = app.tv.tracks_list.tracks_list
        row = listing.itemWidget(listing.item(0))
        app.click(row.delete)
        qtbot.wait(10)
        assert app.tv.tracks is None
        app.open_tab("Proofreading")
        pr = app.pr
        assert pr.model.rowCount() == 0
        assert pr.position_label.text() == "Score the links to start."
        for button in (pr.previous_button, pr.show_button, pr.skip_button):
            assert not button.isEnabled()
        app.click(pr.run_button)
        assert pr.status.text() == "Load tracks first."
        app.click(pr.reviewed_button)
        assert all(
            h.label.text().endswith("score the links to see the values.")
            for h in app.st.histograms.values()
        )
        app.open_tab("Proofreading settings")
        app.click(app.st.diameter_button)
        app.type_into(app.st.step_floor, 0.3)
        assert app.idle()


def test_edits_during_a_live_rescoring(make_app, qtbot, gate):
    """23. An edit while a live re-scoring (after an earlier edit) runs: once it is
    done, the scores are updated again and know both edits."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks())
        tracks = app.tracks
        app.score_all()
        pr, session = app.pr, app.session
        first, second = pr.model.items[0].links[0], pr.model.items[1].links[0]
        gate.close()
        UserDeleteEdge(tracks, first)
        # the live re-scoring starts 300 ms later (a Qt timer: keep the loop going)
        qtbot.waitUntil(gate.started.is_set, timeout=10_000)
        assert session.running
        UserDeleteEdge(tracks, second)
        calls = gate.calls
        gate.open.set()
        qtbot.waitUntil(lambda: gate.calls > calls and app.idle(), timeout=TIMEOUT)
        app.wait_idle()
        scored = {tuple(e) for e in session.scores.edges.tolist()}
        assert first not in scored
        assert second not in scored
        assert pr.status_at(0) == pr.status_at(1) == "link changed"
        assert app.messages[-1] == "Scores updated."


def test_live_updates_switched_on_after_editing(make_app, qtbot):
    """24. Edits made with live updates off are scored with the next edit once they
    are on again (switching them on alone does not score), or with Score all."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks())
        tracks = app.tracks
        app.score_all()
        pr, session = app.pr, app.session
        app.click_check(pr.live)
        first = pr.model.items[0].links[0]
        UserDeleteEdge(tracks, first)
        qtbot.wait(500)
        scores = session.scores
        assert pr.status_at(0) == "link changed"
        app.click_check(pr.live)
        assert session.live
        # switching live updates on catches up with the edit made while off
        app.wait_rescored(scores)
        scored = {tuple(e) for e in session.scores.edges.tolist()}
        assert first not in scored
        scores = session.scores
        second = pr.model.items[1].links[0]
        UserDeleteEdge(tracks, second)
        app.wait_rescored(scores)
        scored = {tuple(e) for e in session.scores.edges.tolist()}
        assert first not in scored and second not in scored
