"""End-to-end GUI journeys (round 2) through the new proofreading features, clicked as
a person would: every new "List by" option (Segment size, Track starts and ends,
Suspicious divisions, Daughters too close, Daughter sizes vs mother, Short division
cascades, Possible missed divisions, Relative step, Link ambiguity) with Show, Skip,
Previous, "Links correct ✓ — next", the full list, its sorting and row clicks;
thresholds typed and stepped both ways for each direction ("above", "below", "both");
every new control of the settings tab and the histogram lines; edits while an item is
shown, with live re-scoring on and off; "Compare with original…"; closing and
reopening the tabs; other tracks loaded mid-session.

Every test builds the full app (StartupWidget mode="all") in a shown napari window and
runs inside ``qtbot.capture_exceptions()``: an exception raised in any Qt slot fails
it. Tests marked xfail(strict=True) document bugs found by these journeys.

Scene (2D + time, 20 frames, voxel size 1 µm, nuclei of 10 µm diameter (area 78.5)
unless said otherwise), built so that every new list has an item:

- four corner tracks over all frames (the border box 0..300) and eight background
  tracks drifting +1 px per frame in x;
- 2000-2019: jumps 12 px out at frame 10 and back (Relative step);
- 3000-3007: a fragment (area 15) from frame 6 to 13: Segment size, and a track start
  and end in mid-movie (Track starts and ends);
- 4000-4007 divides into 4100.. and 4200.., 0.4 diameters apart (Daughters too close,
  Suspicious divisions);
- 5000-5007 divides into 5100.. and 5200.., each as large as the mother (Daughter
  sizes vs mother, Suspicious divisions);
- 6000-6003 divides into 6100-6102 and 6200..; 6102 divides again into 6300.. and
  6400.. three frames later (Short division cascades);
- 7000-7019 halves its size at frame 10, next to the start of 7100.. (Possible missed
  divisions; Track starts and ends);
- 8000-8019 moves 6 px sideways at frame 12 where the lone small node 8100 sits (Link
  ambiguity; a one-node segment for Segment size).
"""

from __future__ import annotations

import contextlib
import html
import math
import threading
import traceback

import numpy as np
import pytest
from funtracks.data_model import Tracks
from funtracks.import_export import export_to_geff
from funtracks.user_actions import UserAddEdge, UserDeleteEdge
from funtracks.utils.tracksdata_utils import create_empty_graph
from qtpy.QtCore import QEvent, QPoint, Qt
from qtpy.QtGui import QFocusEvent
from qtpy.QtWidgets import (
    QApplication,
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QMessageBox,
    QPushButton,
    QStyle,
    QStyleOptionButton,
    QStyleOptionGroupBox,
    QTabBar,
)

from napari_track_edit.application_menus import StartupWidget, compare_dialog
from napari_track_edit.application_menus.main_app import (
    Proofreading_LauncherWidget,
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
    PANEL_LINKS,
    ProofreadingWidget,
)
from napari_track_edit.data_views.views.table.custom_table_widget import (
    ColoredTableWidget,
)
from napari_track_edit.data_views.views_coordinator.tracks_viewer import TracksViewer
from napari_track_edit.proofreading import review_items
from napari_track_edit.proofreading.divisions import (
    CASCADE,
    DIV_CHILDREN,
    DIV_CYCLE,
    DIV_SEP_MAX,
    DIV_SEP_MIN,
    DIV_SIZE_ASYM,
    DIV_SIZE_SUM,
    SKIP,
)
from napari_track_edit.proofreading.review import (
    BOTH,
    LIFECYCLE,
    MISSED_DIVISION,
    SUSPICIOUS,
    exceeds,
)
from napari_track_edit.proofreading.scores import (
    AMBIGUITY,
    REL_STEP,
    REL_STEP_Z,
    SCORE,
    SIZE_VS_SEGMENT,
    SIZE_Z,
    STEP_Z,
    TRACK_SIZE,
)
from napari_track_edit.proofreading.storage import START_REVIEWED

TIMEOUT = 60_000
N_FRAMES = 20
AREA = math.pi * 25.0  # a disc of 10 µm diameter
NOTHING_LISTED = (
    "Nothing at or above this threshold. Lower it, or list by another score."
)
OTHER_TRACKS = "Other tracks are shown. Press 'Score all links' to score them."
_SCORE_COL, _FEATURE_COL, _FRAMES_COL, _TRACK_COL, _STATUS_COL = range(len(COLUMNS))

#: The new "List by" options.
NEW_LISTS = [
    TRACK_SIZE,
    LIFECYCLE,
    SUSPICIOUS,
    DIV_SEP_MIN,
    DIV_SIZE_SUM,
    CASCADE,
    MISSED_DIVISION,
    REL_STEP,
    AMBIGUITY,
]

#: Per new list, what its item about the scene's case is about (ReviewItem.units
#: contain this link, or this ("node", node, kind)).
CASE = {
    TRACK_SIZE: (3000, 3001),
    LIFECYCLE: ("node", 7100, "start"),
    SUSPICIOUS: (4007, 4100),
    DIV_SEP_MIN: (4007, 4100),
    DIV_SIZE_SUM: (5007, 5100),
    CASCADE: (6003, 6100),
    MISSED_DIVISION: (7009, 7010),
    REL_STEP: (2009, 2010),
    AMBIGUITY: (8011, 8012),
}

#: Per new list: a threshold that lists nothing and one that lists the case (on the
#: other side of the case's value).
THRESHOLDS = {
    TRACK_SIZE: (2.5, 2.2),  # |log2| 2.39 (fragment) and 2.0 (cascade daughters)
    LIFECYCLE: (11.0, 9.0),  # segments of 10 (7100) and 8 (3000) frames
    SUSPICIOUS: (3.0, 2.5),  # scores 2.88 (4007) and 2.25 (5007)
    DIV_SEP_MIN: (0.3, 0.5),  # below: 0.4 D
    DIV_SIZE_SUM: (1.2, 0.9),  # |log2| 1.0
    CASCADE: (3.0, 4.0),  # below: a cycle of 3 frames
    MISSED_DIVISION: (-1.2, -0.8),  # below: log2 -1.0
    REL_STEP: (1.5, 1.2),  # 1.3 diameters per frame
    AMBIGUITY: (7.0, 5.0),  # 6.0
}

#: Histograms added with the new scores.
NEW_HISTOGRAMS = [
    REL_STEP_Z,
    REL_STEP,
    AMBIGUITY,
    TRACK_SIZE,
    SIZE_VS_SEGMENT,
    DIV_SEP_MIN,
    DIV_SIZE_SUM,
    DIV_SIZE_ASYM,
    DIV_SEP_MAX,
    DIV_CYCLE,
    DIV_CHILDREN,
    SKIP,
]


# ------------------------------------------------------------------ the scene


def scene(merge: bool = False) -> Tracks:
    """The tracks described in the module docstring; merge: 2005 also links to
    1006, which then has two parents (as after a human correction, loaded from a
    geff)."""
    graph = create_empty_graph(node_attributes=["pos", "area"], ndim=3)
    nodes, ids, edges = [], [], []

    def chain(first, t0, t1, pos_of, area_of=lambda t: AREA, parent=None) -> int:
        for k, t in enumerate(range(t0, t1 + 1)):
            nodes.append(
                {
                    "t": t,
                    "pos": [float(v) for v in pos_of(t)],
                    "area": float(area_of(t)),
                    "solution": True,
                }
            )
            ids.append(first + k)
            source = parent if k == 0 else first + k - 1
            if source is not None:
                edges.append(
                    {"source_id": source, "target_id": first + k, "solution": True}
                )
        return first + t1 - t0

    for k, (y, x) in enumerate([(0, 0), (0, 300), (300, 0), (300, 300)]):
        chain(1 + 100 * k, 0, N_FRAMES - 1, lambda t, y=y, x=x: (y, x))
    first = 1000
    for y in (30, 100, 170, 240):
        for x in (20, 130):
            chain(
                first, 0, N_FRAMES - 1, lambda t, y=y, x=x: (y + (t % 2) * 0.5, x + t)
            )
            first += 100
    chain(2000, 0, N_FRAMES - 1, lambda t: (60, 60 + t + (12 if t == 10 else 0)))
    chain(3000, 6, 13, lambda t: (200, 60 + t), lambda t: 15.0)
    mother = chain(4000, 0, 7, lambda t: (270, 100))
    chain(4100, 8, N_FRAMES - 1, lambda t: (268, 100), lambda t: AREA / 2, mother)
    chain(4200, 8, N_FRAMES - 1, lambda t: (272, 100), lambda t: AREA / 2, mother)
    mother = chain(5000, 0, 7, lambda t: (270, 220))
    chain(5100, 8, N_FRAMES - 1, lambda t: (260, 220), parent=mother)
    chain(5200, 8, N_FRAMES - 1, lambda t: (280, 220), parent=mother)
    mother = chain(6000, 0, 3, lambda t: (60, 250))
    second = chain(6100, 4, 6, lambda t: (50, 250), lambda t: AREA / 2, mother)
    chain(6200, 4, N_FRAMES - 1, lambda t: (70, 250), lambda t: AREA / 2, mother)
    chain(6300, 7, N_FRAMES - 1, lambda t: (44, 250), lambda t: AREA / 4, second)
    chain(6400, 7, N_FRAMES - 1, lambda t: (56, 250), lambda t: AREA / 4, second)
    chain(7000, 0, N_FRAMES - 1, lambda t: (200, 200), lambda t: AREA / (1 + (t >= 10)))
    chain(7100, 10, N_FRAMES - 1, lambda t: (208, 200), lambda t: AREA / 2)
    chain(8000, 0, N_FRAMES - 1, lambda t: (130, 250 if t < 12 else 256))
    chain(8100, 12, 12, lambda t: (131, 250), lambda t: 15.0)

    graph.bulk_add_nodes(nodes=nodes, indices=ids)
    if merge:
        edges.append({"source_id": 2005, "target_id": 1006, "solution": True})
    graph.bulk_add_edges(edges)
    graph._update_metadata(shape=(N_FRAMES, 301, 301))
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


# ------------------------------------------------------------------ the app


@contextlib.contextmanager
def no_qt_exceptions(qtbot):
    """Fail if any exception is raised in a Qt slot or virtual method meanwhile."""
    with qtbot.capture_exceptions() as exceptions:
        yield exceptions
    assert not exceptions, "Exceptions in Qt slots:\n" + "\n".join(
        "".join(traceback.format_exception(*e)) for e in exceptions
    )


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

    def select_tracks_row(self, row: int) -> None:
        self.open_tab("Tracks List")
        listing = self.tv.tracks_list.tracks_list
        rect = listing.visualItemRect(listing.item(row))
        self.qtbot.mouseClick(listing.viewport(), Qt.LeftButton, pos=rect.center())
        self.qtbot.wait(5)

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

    def reopen_tab(self, launcher, cls):
        launcher(self.viewer)
        self.qtbot.wait(10)
        return self._find(cls)

    def click(self, button: QPushButton) -> None:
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

    def click_group_check(self, box: QGroupBox) -> None:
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

    def list_by(self, key: str) -> None:
        """Pick a "List by" option with the arrow keys."""
        combo = self.pr.review_by
        target = combo.findData(key)
        assert target >= 0, key
        combo.setFocus()
        for _ in range(combo.count()):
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

    def drag_line(self, key: str, value: float, mirror: bool = False) -> None:
        """Drag a histogram's threshold line (or its mirror line) and let go."""
        histogram = self.st.histograms[key]
        line = histogram.mirror if mirror else histogram.line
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

    def idle(self) -> bool:
        s = self.session
        return not s.running and not s._rescore_timer.isActive()

    def wait_idle(self, timeout: int = TIMEOUT) -> None:
        self.qtbot.waitUntil(self.idle, timeout=timeout)
        self.qtbot.wait(5)

    def wait_rescored(self, before, timeout: int = TIMEOUT) -> None:
        self.qtbot.waitUntil(
            lambda: self.session.scores is not before and self.idle(),
            timeout=timeout,
        )
        self.qtbot.wait(5)

    def wait_listed(self) -> None:
        """Let the threshold box's debounce run."""
        self.qtbot.wait(400)

    def score_all(self) -> None:
        self.open_tab("Proofreading")
        assert self.pr.run_button.isEnabled()
        self.click(self.pr.run_button)
        self.wait_idle()
        assert self.session.scores is not None

    def selected_item(self):
        row = self.pr._selected_row()
        return None if row is None else self.pr.model.items[row]

    def row_of(self, unit) -> int:
        """Row of the item about a link or ("node", node, kind)."""
        for row, item in enumerate(self.pr.model.items):
            if unit in item.units:
                return row
        raise AssertionError(f"{unit} is not listed")

    def table_checked(self, node: int, column: str) -> bool:
        table = self.table
        model = table._model
        index = model.index(table._id_to_row[int(node)], model._columns.index(column))
        return model.data(index, Qt.CheckStateRole) == Qt.Checked


def expected_items(app: App, key: str | None = None):
    """The items the session's scores and settings give for a list."""
    s = app.session
    key = key or app.pr.review_by.currentData()
    return review_items(
        s.snapshot,
        s.scores,
        key,
        s.thresholds[key],
        direction=SCORE_INFO[key].direction,
        settings=s.review_settings,
    )


def units(items) -> set:
    return {item.units for item in items}


def assert_list_is_expected(app: App) -> None:
    assert units(app.pr.model.items) == units(expected_items(app))


def assert_list_kept_progress(app: App) -> None:
    """After a live update: every item the scores give is listed (or covered by a
    done item), and the other items listed are done ones kept to show their
    status."""
    pr = app.pr
    expected = units(expected_items(app))
    listed = {
        item.units: status
        for item, status in zip(pr.model.items, pr.model.status, strict=True)
    }
    done = {u for unit, status in listed.items() if status for u in unit}
    for unit in expected:
        assert unit in listed or set(unit) & done, unit
    for unit, status in listed.items():
        assert unit in expected or status, (unit, status)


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
        off = widget.session.switched_off(widget.review_by.currentData())
        if off:
            # a score switch the list needs is off: the panel says so
            assert widget.position_label.text().startswith("Nothing listed: ")
            assert "switched off" in widget.position_label.text()
        else:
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
    if not item.links and item.node is not None:
        assert f"{item.node}" in text


def hist_label_matches(app: App, key: str) -> None:
    """The histogram's label counts the values on the bad side of the threshold (one
    per link, per division or per segment: ScoreInfo.counts), and the red bars are
    on that side."""
    histogram = app.st.histograms[key]
    scores = app.session.scores
    counts = SCORE_INFO[key].counts
    values = np.asarray(scores.values[key], dtype=float)
    finite = values[~np.isnan(values)]
    if counts == "divisions":
        # the same value on every link of a division: once per mother
        mothers = scores.edges[~np.isnan(values), 0]
        _, first = np.unique(mothers, return_index=True)
        finite = finite[first]
    elif counts == "segments":
        per_segment = np.asarray(scores.segment_sizes.segment_track_size, dtype=float)
        finite = per_segment[~np.isnan(per_segment)]
    threshold = app.session.thresholds[key]
    direction = SCORE_INFO[key].direction
    n_bad = int(exceeds(finite, threshold, direction).sum())
    assert histogram.label.text().endswith(
        f"{n_bad} of {len(finite)} {counts} "
        + (
            {"below": "below", BOTH: "with |value| at or above"}.get(
                direction, "at or above"
            )
        )
        + f" {threshold:g}"
    ), (key, histogram.label.text())
    red = histogram.suspicious_bins()
    assert exceeds(red, threshold, direction).all(), key
    line = abs(threshold) if direction == BOTH else threshold
    assert histogram.line.value() == pytest.approx(line)
    if histogram.mirror is not None:
        assert histogram.mirror.value() == pytest.approx(-line)


_SESSIONS: list[ProofreadingSession] = []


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


# =================================================================== journeys


@pytest.mark.parametrize("key", NEW_LISTS)
def test_new_list_with_the_panel_and_the_full_list(make_app, qtbot, key):
    """1. Pick each new "List by" option with the arrow keys: the threshold box shows
    the default with the comparison and unit; the list is the scene's case (and the
    items the scores give); click its row in the full list, sort by every column both
    ways (the item stays shown), Show, Skip, Previous, then "Links correct ✓ — next"
    marks the item's review nodes, which the Table shows."""
    with no_qt_exceptions(qtbot):
        app = make_app(scene())
        tracks = app.tracks
        app.score_all()
        pr = app.pr
        info = SCORE_INFO[key]

        app.list_by(key)
        assert pr.threshold_label.text() == info.comparison
        assert pr.threshold.value() == pytest.approx(info.threshold)
        unit = info.unit
        assert pr.threshold.suffix() == (f" {unit}" if unit and unit != "z" else "")
        assert pr.model.rowCount() > 0
        assert_list_is_expected(app)
        assert all(item.feature == key for item in pr.model.items)
        assert pr._selected_row() == 0  # the first open item, without moving the view
        assert_panel_shows_selection(pr)

        # the full list: click the case's row
        app.click_check(pr.show_list)
        assert pr.table.isVisible()
        row = app.row_of(CASE[key])
        app.click_row(row)
        case = app.selected_item()
        assert CASE[key] in case.units
        nodes = set(app.tv.selected_nodes.as_list)
        assert nodes == set(case.nodes)
        focus = next(iter(case.targets), case.nodes[0])
        assert app.centred[-1] == focus
        assert_panel_shows_selection(pr)
        if case.note:
            assert html.escape(case.note.split(";")[0][:40]) in pr.item_label.text()
        index = pr.model.index(row, _FEATURE_COL)
        assert pr.model.data(index, Qt.ToolTipRole) == info.full_tooltip
        assert pr.model.data(pr.model.index(row, _SCORE_COL), Qt.ToolTipRole)
        panel = pr.item_label.text()

        # sort by every column, both ways: the same item stays shown
        for column in range(len(COLUMNS)):
            for _ in range(2):
                app.click_header(column)
                assert app.selected_item() == case, COLUMNS[column]
                assert pr.item_label.text() == panel
                assert_panel_shows_selection(pr)
        # the score column sorts worst first (descending), also for "below"
        app.click_header(_SCORE_COL)
        if pr.model._sort_order == Qt.AscendingOrder:
            app.click_header(_SCORE_COL)
        severities = [item.severity for item in pr.model.items]
        assert severities == sorted(severities, reverse=True)

        # Show, Skip, Previous
        n_centred = len(app.centred)
        app.click(pr.show_button)
        assert len(app.centred) == n_centred + 1
        row = pr._selected_row()
        n = pr.model.rowCount()
        app.click(pr.skip_button)
        assert pr._selected_row() == (row + 1) % n
        app.click(pr.previous_button)
        assert pr._selected_row() == row
        assert app.selected_item() == case
        assert set(app.tv.selected_nodes.as_list) == set(case.nodes)

        # Links correct: the item's review nodes are marked, the next open item shown
        app.click(pr.correct_button)
        # links: qc_reviewed; a start node: qc_start_reviewed (ReviewItem.review_key)
        for node in case.review_nodes:
            assert tracks.get_node_attr(node, case.review_key) is True
        assert pr.status_at(pr.model.items.index(case)) == "reviewed"
        if n > 1:
            assert app.selected_item() != case
        assert_panel_shows_selection(pr)
        app.open_tab("Table")
        assert all(
            app.table_checked(node, case.review_key) for node in case.review_nodes
        )

        # sorting by status puts it apart from the open items
        app.open_tab("Proofreading")
        app.click_header(_STATUS_COL)
        statuses = [pr.status_at(r) for r in range(pr.model.rowCount())]
        assert statuses in (sorted(statuses), sorted(statuses, reverse=True))


@pytest.mark.parametrize("key", NEW_LISTS)
def test_new_list_threshold_both_ways(make_app, qtbot, key):
    """2. For each new list, change the threshold in the Proofreading tab: typed past
    the case (Enter: nothing listed), typed back (focus-out: the case is listed),
    stepped with the arrow keys (the debounce lists), then in the settings tab (its
    spin box or histogram line): both tabs show the same threshold, and the list is
    what the scores give."""
    with no_qt_exceptions(qtbot):
        app = make_app(scene())
        app.score_all()
        pr, session = app.pr, app.session
        app.list_by(key)
        none, some = THRESHOLDS[key]

        def settings_shows(value: float) -> None:
            st = app.st
            if key in st.threshold_spins:
                box = st.threshold_spins[key]
                # shown with the box's decimals (frames: whole numbers)
                shown = box.valueFromText(box.textFromValue(value))
                assert box.value() == pytest.approx(shown)
            if key in st.histograms:
                hist_label_matches(app, key)

        app.type_into(pr.threshold, none)
        assert session.thresholds[key] == pytest.approx(none)
        assert pr.model.rowCount() == 0
        assert pr.position_label.text() == NOTHING_LISTED
        assert not pr.correct_button.isEnabled()
        app.click(pr.show_button)  # greyed out: nothing happens
        settings_shows(none)

        app.type_into(pr.threshold, some, finish="focus")
        assert session.thresholds[key] == pytest.approx(some)
        assert_list_is_expected(app)
        app.row_of(CASE[key])
        assert_panel_shows_selection(pr)
        settings_shows(some)

        # arrow keys towards "nothing" and back: listed by the debounce
        towards_none = none > some
        app.step(pr.threshold, up=towards_none)
        app.wait_listed()
        step = pr.threshold.singleStep()  # the list's own (ScoreInfo.threshold_spec)
        stepped = some + (step if towards_none else -step)
        assert session.thresholds[key] == pytest.approx(stepped)
        assert_list_is_expected(app)
        settings_shows(stepped)
        app.step(pr.threshold, up=not towards_none)
        app.wait_listed()
        assert session.thresholds[key] == pytest.approx(some)
        assert_list_is_expected(app)
        app.row_of(CASE[key])

        # the settings tab changes it too: the Proofreading tab follows
        app.open_tab("Proofreading settings")
        st = app.st
        if key in st.threshold_spins:
            app.type_into(st.threshold_spins[key], none)
        else:
            mirror = SCORE_INFO[key].direction == BOTH
            app.drag_line(key, -none if mirror else none, mirror=mirror)
        assert session.thresholds[key] == pytest.approx(none)
        assert pr.threshold.value() == pytest.approx(none)
        assert pr.model.rowCount() == 0
        if key in st.threshold_spins:
            app.type_into(st.threshold_spins[key], some, finish="focus")
        else:
            app.drag_line(key, some)
        assert session.thresholds[key] == pytest.approx(some)
        assert pr.threshold.value() == pytest.approx(some)
        assert_list_is_expected(app)
        app.row_of(CASE[key])
        assert_panel_shows_selection(pr)


def test_missed_division_threshold_stepped_above_zero(make_app, qtbot):
    """2b. Step the "Possible missed divisions" threshold up with the arrow keys in
    the Proofreading tab past 0: both tabs share one range (-10..0, a shrink) and
    step (0.1), so it stops at 0 and the settings tab's "Size change below"
    box shows what the list uses."""
    with no_qt_exceptions(qtbot):
        app = make_app(scene())
        app.score_all()
        pr, session = app.pr, app.session
        app.list_by(MISSED_DIVISION)
        box = app.st.threshold_spins[MISSED_DIVISION]
        assert (pr.threshold.minimum(), pr.threshold.maximum()) == (
            box.minimum(),
            box.maximum(),
        )
        assert pr.threshold.singleStep() == box.singleStep()
        app.step(pr.threshold, up=True, times=2)
        app.wait_listed()
        assert session.thresholds[MISSED_DIVISION] == pytest.approx(-0.3)
        assert box.value() == pytest.approx(-0.3)
        app.step(pr.threshold, up=True, times=6)
        app.wait_listed()
        assert session.thresholds[MISSED_DIVISION] == pytest.approx(0.0)
        assert_list_is_expected(app)
        assert box.value() == pytest.approx(session.thresholds[MISSED_DIVISION])


def test_every_new_settings_control(make_app, qtbot):
    """3. Every new control of the settings tab, typed, stepped or clicked: the
    scoring settings score again (live), the list settings only list again; the
    list always matches the scores and settings, and the switches empty and refill
    the lists they feed."""
    with no_qt_exceptions(qtbot):
        app = make_app(scene())
        app.score_all()
        pr, session = app.pr, app.session
        app.open_tab("Proofreading settings")
        st = app.st

        # the relative step z-score is combined by default
        assert all(check.isChecked() for check in st.combine_checks.values())
        assert st.combine_checks[REL_STEP_Z].text() == SCORE_INFO[REL_STEP_Z].label
        assert session.settings.combine == (STEP_Z, SIZE_Z, REL_STEP_Z)

        def rescored(action, list_key: str | None = None):
            """Do it; a new (live) scoring follows."""
            if list_key is not None:
                app.list_by(list_key)
            before = session.scores
            action()
            app.wait_rescored(before)
            assert session.last_was_live
            assert_list_is_expected(app)
            assert_panel_shows_selection(pr)

        def relisted(action, list_key: str):
            """Do it; the list is built again from the same scores."""
            app.list_by(list_key)
            before = session.scores
            action()
            app.qtbot.wait(5)
            assert session.scores is before
            assert app.idle()
            assert_list_is_expected(app)
            assert_panel_shows_selection(pr)

        # ---- relative step
        rescored(lambda: app.type_into(st.rel_step_floor, 0.1), REL_STEP_Z)
        assert session.settings.rel_step_floor == pytest.approx(0.1)
        rescored(lambda: app.step(st.rel_step_floor, up=False))
        assert session.settings.rel_step_floor == pytest.approx(0.09)
        rescored(lambda: app.click_group_check(st.rel_step_box), REL_STEP)
        assert not session.settings.rel_step
        assert np.isnan(session.scores.values[REL_STEP]).all()
        assert pr.model.rowCount() == 0
        assert (
            st.histograms[REL_STEP].label.text().endswith("0 of 0 links at or above 1")
        )
        rescored(lambda: app.click_group_check(st.rel_step_box))
        app.row_of(CASE[REL_STEP])

        # ---- ambiguity
        rescored(lambda: app.click_group_check(st.ambiguity_box), AMBIGUITY)
        assert np.isnan(session.scores.values[AMBIGUITY]).all()
        assert pr.model.rowCount() == 0
        rescored(lambda: app.click_group_check(st.ambiguity_box))
        app.row_of(CASE[AMBIGUITY])

        # ---- local drift
        rescored(lambda: app.type_into(st.drift_radius, 2.0))
        assert session.settings.drift_radius == pytest.approx(2.0)
        rescored(lambda: app.step(st.drift_links, up=False))
        assert session.settings.drift_links == 7
        # fewer links used than required: the required number follows
        rescored(lambda: app.type_into(st.drift_links, 2, finish="focus"))
        assert session.settings.drift_links == 2
        assert st.drift_min_links.value() == 2
        assert session.settings.drift_min_links == 2
        rescored(lambda: app.type_into(st.drift_min_links, 1))
        assert session.settings.drift_min_links == 1

        # ---- combined z-score: the relative step z-score off and on
        rescored(lambda: app.click_check(st.combine_checks[REL_STEP_Z]), SCORE)
        assert session.settings.combine == (STEP_Z, SIZE_Z)
        values = session.scores.values
        with np.errstate(all="ignore"):
            expected = np.fmax(values[STEP_Z], values[SIZE_Z])
        assert np.allclose(values[SCORE], expected, equal_nan=True)
        rescored(lambda: app.click_check(st.combine_checks[REL_STEP_Z]))
        assert session.settings.combine == (STEP_Z, SIZE_Z, REL_STEP_Z)

        # ---- segment size
        rescored(lambda: app.type_into(st.segment_size_window, 3), TRACK_SIZE)
        assert session.settings.segment_size_window == 3
        rescored(lambda: app.step(st.segment_size_window, up=True))
        assert session.settings.segment_size_window == 4
        rescored(lambda: app.click_group_check(st.segment_size_box))
        assert np.isnan(session.scores.values[TRACK_SIZE]).all()
        assert pr.model.rowCount() == 0
        app.list_by(LIFECYCLE)  # starts and ends do not need it
        assert_list_is_expected(app)
        app.row_of(CASE[LIFECYCLE])
        rescored(lambda: app.click_group_check(st.segment_size_box), TRACK_SIZE)
        app.row_of(CASE[TRACK_SIZE])

        # ---- divisions
        rescored(lambda: app.click_group_check(st.divisions_box), DIV_SEP_MIN)
        assert np.isnan(session.scores.values[DIV_SEP_MIN]).all()
        assert pr.model.rowCount() == 0
        app.list_by(SUSPICIOUS)
        assert_list_is_expected(app)
        rescored(lambda: app.click_group_check(st.divisions_box), DIV_SEP_MIN)
        app.row_of(CASE[DIV_SEP_MIN])

        # ---- suspicious divisions (list settings: no new scoring)
        relisted(lambda: app.type_into(st.suspicious_sep, 0.3), SUSPICIOUS)
        assert session.review_settings.suspicious_sep_min == pytest.approx(0.3)
        assert all((4007, 4100) not in item.links for item in pr.model.items)
        relisted(lambda: app.step(st.suspicious_sep, up=True, times=2), SUSPICIOUS)
        assert session.review_settings.suspicious_sep_min == pytest.approx(0.4)
        relisted(lambda: app.type_into(st.suspicious_sep, 0.75), SUSPICIOUS)
        app.row_of((4007, 4100))
        relisted(lambda: app.step(st.suspicious_size, up=True), SUSPICIOUS)
        assert session.review_settings.suspicious_size_sum == pytest.approx(0.9)
        app.row_of((5007, 5100))
        relisted(lambda: app.type_into(st.suspicious_size, 1.1), SUSPICIOUS)
        assert all((5007, 5100) not in item.links for item in pr.model.items)
        relisted(lambda: app.type_into(st.suspicious_ambiguity, 0.5), SUSPICIOUS)
        assert session.review_settings.suspicious_ambiguity == pytest.approx(0.5)
        relisted(lambda: app.type_into(st.threshold_spins[SUSPICIOUS], 2.5), SUSPICIOUS)
        assert session.thresholds[SUSPICIOUS] == pytest.approx(2.5)
        assert pr.threshold.value() == pytest.approx(2.5)

        # ---- cascades
        relisted(lambda: app.type_into(st.threshold_spins[CASCADE], 3), CASCADE)
        assert pr.model.rowCount() == 0
        relisted(lambda: app.step(st.threshold_spins[CASCADE], up=True), CASCADE)
        assert session.thresholds[CASCADE] == 4.0
        assert pr.threshold.value() == 4.0
        app.row_of(CASE[CASCADE])

        # ---- possible missed divisions
        missed = st.threshold_spins[MISSED_DIVISION]
        relisted(lambda: app.type_into(missed, -1.2), MISSED_DIVISION)
        assert pr.model.rowCount() == 0
        relisted(lambda: app.step(missed, up=True, times=7), MISSED_DIVISION)
        assert session.thresholds[MISSED_DIVISION] == pytest.approx(-0.5)
        app.row_of(CASE[MISSED_DIVISION])
        relisted(lambda: app.type_into(st.missed_radius, 0.5), MISSED_DIVISION)
        assert pr.model.rowCount() == 0  # the start is 0.8 diameters away
        relisted(lambda: app.step(st.missed_radius, up=True, times=4), MISSED_DIVISION)
        assert session.review_settings.missed_radius == pytest.approx(0.9)
        app.row_of(CASE[MISSED_DIVISION])

        # ---- track starts and ends
        spin = st.threshold_spins[LIFECYCLE]
        relisted(lambda: app.type_into(spin, 9), LIFECYCLE)
        assert {item.node for item in pr.model.items} == {7100}
        relisted(lambda: app.step(spin, up=False, times=4), LIFECYCLE)
        assert session.thresholds[LIFECYCLE] == 5.0
        assert {item.node for item in pr.model.items} == {7100, 3000, 3007}
        relisted(lambda: app.type_into(st.edge_frames, 8), LIFECYCLE)
        assert {item.node for item in pr.model.items} == {7100}
        relisted(lambda: app.step(st.edge_frames, up=False, times=6), LIFECYCLE)
        assert session.review_settings.edge_frames == 2
        relisted(lambda: app.type_into(st.min_border, 7.0), LIFECYCLE)
        assert 3000 not in {item.node for item in pr.model.items}
        relisted(lambda: app.type_into(st.min_border, 1.0, finish="focus"), LIFECYCLE)
        relisted(lambda: app.click_check(st.border_yx_only), LIFECYCLE)
        assert session.review_settings.border_yx_only
        relisted(lambda: app.click_check(st.border_yx_only), LIFECYCLE)
        relisted(lambda: app.type_into(st.lifecycle_radius, 0.5), LIFECYCLE)
        row = app.row_of(CASE[LIFECYCLE])
        assert "no candidate parents" in pr.model.items[row].note
        relisted(lambda: app.type_into(st.gap_frames, 1), LIFECYCLE)
        row = app.row_of(CASE[LIFECYCLE])
        assert pr.model.items[row].time_range == (9, 10)
        relisted(lambda: app.step(st.gap_frames, up=True, times=2), LIFECYCLE)
        assert session.review_settings.gap_frames == 3


def test_new_histogram_lines(make_app, qtbot):
    """4. Drag the line of every new histogram (both lines of the "|value|" ones):
    the threshold follows, rounded; the label and the red bars match; for the list
    shown, the Proofreading tab's box and list follow."""
    with no_qt_exceptions(qtbot):
        app = make_app(scene())
        app.score_all()
        pr, session = app.pr, app.session
        app.open_tab("Proofreading settings")
        st = app.st
        for key in NEW_HISTOGRAMS:
            assert key in st.histograms, key
            hist_label_matches(app, key)
            low, high = SCORE_INFO[key].hist_range
            listed = SCORE_INFO[key].listed
            if listed:
                app.list_by(key)
            for fraction in (0.8, 0.2, 0.5):
                value = low + fraction * (high - low)
                app.drag_line(key, value + 0.001)
                # rounded to the list's decimals (whole frames for qc_skip and
                # qc_div_cycle: ScoreInfo.clamp)
                expected = SCORE_INFO[key].clamp(
                    round(abs(value + 0.001), 2)
                    if (SCORE_INFO[key].direction == BOTH)
                    else round(value + 0.001, 2)
                )
                assert session.thresholds[key] == pytest.approx(expected), key
                hist_label_matches(app, key)
                if listed:
                    assert pr.threshold.value() == pytest.approx(expected)
                    assert_list_is_expected(app)
            if st.histograms[key].mirror is not None:
                app.drag_line(key, -1.234, mirror=True)
                assert session.thresholds[key] == pytest.approx(1.23)
                hist_label_matches(app, key)
                if listed:
                    assert pr.threshold.value() == pytest.approx(1.23)
                    assert_list_is_expected(app)


def _item_steps(app: App):
    """(list, unit of the case, edit, status after it) for edits of a shown item."""
    tracks = app.tracks

    def delete_nodes(nodes):
        def run():
            app.select_nodes(nodes)
            app.table_key(Qt.Key_D)

        return run

    return [
        (
            LIFECYCLE,
            CASE[LIFECYCLE],
            lambda: UserAddEdge(tracks, (7009, 7100)),
            "linked",
        ),
        (LIFECYCLE, ("node", 3007, "end"), delete_nodes([3007]), "node deleted"),
        (TRACK_SIZE, ("node", 8100, "segment"), delete_nodes([8100]), "node deleted"),
        (TRACK_SIZE, CASE[TRACK_SIZE], delete_nodes(range(3000, 3008)), "link changed"),
        (
            DIV_SEP_MIN,
            CASE[DIV_SEP_MIN],
            lambda: UserDeleteEdge(tracks, (4007, 4100)),
            "link changed",
        ),
        (
            SUSPICIOUS,
            (5007, 5100),
            lambda: UserDeleteEdge(tracks, (5007, 5200)),
            "link changed",
        ),
        (CASCADE, CASE[CASCADE], delete_nodes([6102]), "link changed"),
        (REL_STEP, CASE[REL_STEP], delete_nodes([2010]), "link changed"),
        (
            AMBIGUITY,
            CASE[AMBIGUITY],
            lambda: UserDeleteEdge(tracks, (8011, 8012)),
            "link changed",
        ),
    ]


@pytest.mark.parametrize("live", [True, False], ids=["live", "not_live"])
def test_edit_the_shown_item_then_undo_and_redo(make_app, qtbot, live):
    """5. For an item of each new list: show it, fix it in napari (delete a node with
    the Table's D key, delete or add a link): its status changes ("linked", "node
    deleted", "link changed") and it stays shown, also after the live re-scoring;
    undo (Z): open again; redo (R): changed again; undo once more."""
    with no_qt_exceptions(qtbot):
        app = make_app(scene())
        app.score_all()
        pr, session = app.pr, app.session
        if not live:
            app.click_check(pr.live)
        assert session.live is live
        app.click_check(pr.show_list)

        def settle(before) -> None:
            if live:
                app.wait_rescored(before)
            else:
                qtbot.wait(400)
                assert session.scores is before
            app.open_tab("Proofreading")

        for key, unit, edit, status in _item_steps(app):
            app.list_by(key)
            app.click_row(app.row_of(unit))
            item = app.selected_item()
            assert unit in item.units
            app.click(pr.show_button)

            before = session.scores
            edit()
            settle(before)
            assert unit in app.selected_item().units, (key, unit)
            assert pr.status_at(pr._selected_row()) == status, (key, unit)
            assert_panel_shows_selection(pr)
            if status != "linked":
                app.click(pr.show_button)  # the nodes left, or none

            before = session.scores
            app.table_key(Qt.Key_Z)
            settle(before)
            assert unit in app.selected_item().units, (key, unit)
            assert pr.status_at(pr._selected_row()) == "", (key, unit)

            before = session.scores
            app.table_key(Qt.Key_R)
            settle(before)
            assert pr.status_at(app.row_of(unit)) == status, (key, unit)

            before = session.scores
            app.table_key(Qt.Key_Z)
            settle(before)
            app.list_by(key)
            assert pr.status_at(app.row_of(unit)) == "", (key, unit)
            if not live:
                app.click(pr.run_button)  # catch up before the next list
                app.wait_idle()
        assert_list_is_expected(app)


@pytest.mark.parametrize("live", [True, False], ids=["live", "not_live"])
def test_fix_a_missed_division(make_app, qtbot, live):
    """5b. "Possible missed divisions": show the item and fix it as suggested, by
    linking the shrinking nucleus's mother to the nearby start (a division): the
    item says "division added", and stays listed (live updates on or off)."""
    with no_qt_exceptions(qtbot):
        app = make_app(scene())
        tracks = app.tracks
        app.score_all()
        pr, session = app.pr, app.session
        if not live:
            app.click_check(pr.live)
        app.list_by(MISSED_DIVISION)
        app.click(pr.show_button)
        item = app.selected_item()
        assert CASE[MISSED_DIVISION] in item.units
        before = session.scores
        UserAddEdge(tracks, (7009, 7100))
        if live:
            app.wait_rescored(before)
        else:
            qtbot.wait(400)
        assert app.selected_item() == item
        assert pr.status_at(pr._selected_row()) == "division added"


def test_live_rescoring_keeps_the_shown_new_item(make_app, qtbot):
    """6. With an item of a new list shown, edit elsewhere (delete and add links of
    another track, undo, redo): each live re-scoring keeps the item shown and open,
    and the list stays what the scores give. Switching live updates off and on
    catches up."""
    with no_qt_exceptions(qtbot):
        app = make_app(scene())
        tracks = app.tracks
        app.score_all()
        pr, session = app.pr, app.session
        for key in (DIV_SIZE_SUM, LIFECYCLE, CASCADE):
            app.list_by(key)
            if not pr.show_list.isChecked():
                app.click_check(pr.show_list)
            app.click_row(app.row_of(CASE[key]))
            item = app.selected_item()
            for edit in (
                lambda: UserDeleteEdge(tracks, (1009, 1010)),
                lambda: app.table_key(Qt.Key_Z),
                lambda: app.table_key(Qt.Key_R),
                lambda: app.table_key(Qt.Key_Z),
            ):
                before = session.scores
                edit()
                app.wait_rescored(before)
                app.open_tab("Proofreading")
                assert app.selected_item().units == item.units, key
                assert pr.status_at(pr._selected_row()) == ""
                assert_list_kept_progress(app)
                assert_panel_shows_selection(pr)
                if tracks.graph_solution.has_edge(1009, 1010):
                    # undone: the end and start the cut made are not kept as
                    # "linked" (their link is back, nobody fixed them)
                    stale = [
                        (item.node, pr.status_at(row))
                        for row, item in enumerate(pr.model.items)
                        if item.node in (1009, 1010)
                    ]
                    assert stale == [], (key, stale)
        # off, edit, on: scored again then
        app.click_check(pr.live)
        before = session.scores
        UserDeleteEdge(tracks, (1109, 1110))
        qtbot.wait(500)
        assert session.scores is before
        app.click_check(pr.live)
        app.wait_rescored(before)
        assert_list_kept_progress(app)


def _write_original(folder) -> object:
    original = scene()
    export_to_geff(original, folder)
    return folder / "tracks.geff"


def test_compare_with_original(make_app, qtbot, tmp_path, monkeypatch, messages):
    """7. Save the tracker output as a geff, load it, correct it in the app (cut a
    link, link a start as a second daughter, delete a node, mark items reviewed),
    then press "Compare with original…", pick the folder: the summary counts the
    edits; save the table as CSV; close the summary; compare again and save as
    parquet; the tracks are untouched by all this."""
    geff = _write_original(tmp_path / "original")
    with no_qt_exceptions(qtbot):
        app = make_app(scene())
        tracks = app.tracks
        app.score_all()
        pr = app.pr
        UserDeleteEdge(tracks, (2009, 2010))
        UserAddEdge(tracks, (7009, 7100))
        app.select_nodes([8100])
        app.table_key(Qt.Key_D)
        app.open_tab("Proofreading")
        app.list_by(DIV_SEP_MIN)
        reviewed = app.selected_item().review_nodes
        app.click(pr.correct_button)
        app.wait_idle()
        n_nodes = len(tracks.graph_solution.node_ids())
        n_edges = tracks.graph_solution.num_edges()

        asked: list = []

        def get_dir(*args, **kwargs):
            asked.append(args)
            return str(tmp_path / "original")  # the folder holding the geff

        monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(get_dir))
        app.open_tab("Proofreading settings")
        st = app.st
        app.click(st.compare_button)
        assert asked
        job = st._compare_job
        assert job.geff == geff
        qtbot.waitUntil(lambda: not job.running, timeout=TIMEOUT)
        assert messages == []
        dialog = job.summary_dialog
        assert dialog is not None and dialog.isVisible()
        assert not job.progress.isVisible()
        assert dialog.count("links_removed") >= 1
        assert dialog.count("relinked") + dialog.count("unlinked") >= 1
        assert dialog.count("nodes_deleted") == 1
        assert dialog.count("links_added") >= 1
        assert dialog.count("division_added") == 1
        assert dialog.count("starts_joined") >= 1
        assert dialog.count("checked_qc_reviewed") == len(reviewed)
        assert dialog.count("checked_nodes") == len(reviewed)

        saved_as = tmp_path / "out" / "table"
        saved_as.parent.mkdir()
        monkeypatch.setattr(
            QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *a, **k: (str(saved_as), "CSV (*.csv)")),
        )
        app.click(dialog.save_button)
        links, nodes = dialog.saved
        assert links.exists() and nodes.exists()
        assert links.suffix == nodes.suffix == ".csv"
        assert messages and messages[-1][0] == "information"
        dialog.reject()
        assert not dialog.isVisible()

        # again, saved as parquet (the type from the file name)
        app.click(st.compare_button)
        job2 = st._compare_job
        assert job2 is not job
        qtbot.waitUntil(lambda: not job2.running, timeout=TIMEOUT)
        monkeypatch.setattr(
            QFileDialog,
            "getSaveFileName",
            staticmethod(
                lambda *a, **k: (
                    str(tmp_path / "out" / "t.parquet"),
                    "Parquet (*.parquet)",
                )
            ),
        )
        app.click(job2.summary_dialog.save_button)
        assert job2.summary_dialog.saved[0].suffix == ".parquet"
        job2.summary_dialog.reject()

        assert len(tracks.graph_solution.node_ids()) == n_nodes
        assert tracks.graph_solution.num_edges() == n_edges
        assert app.tracks is tracks
        # the proofreading goes on
        app.open_tab("Proofreading")
        app.click(pr.skip_button)
        assert_panel_shows_selection(pr)


def test_compare_cancelled(make_app, qtbot, tmp_path, monkeypatch, messages):
    """8. "Compare with original…" without tracks, then with the folder dialog
    cancelled, a folder that is no geff, the progress dialog's Cancel while loading,
    and Save table... cancelled: nothing breaks and nothing is left running."""
    geff = _write_original(tmp_path / "original")
    with no_qt_exceptions(qtbot):
        app = make_app()
        app.open_tab("Proofreading settings")
        st = app.st
        chosen: list[str] = [""]
        monkeypatch.setattr(
            QFileDialog,
            "getExistingDirectory",
            staticmethod(lambda *a, **k: chosen[0]),
        )
        app.click(st.compare_button)
        assert messages[-1] == ("information", "Load the corrected tracks first.")

        app.load(scene())
        app.open_tab("Proofreading settings")
        n = len(messages)
        app.click(st.compare_button)  # dialog cancelled
        assert len(messages) == n
        assert getattr(st, "_compare_job", None) is None

        chosen[0] = str(tmp_path)  # holds "original", which holds the geff
        (tmp_path / "other").mkdir()
        app.click(st.compare_button)
        assert messages[-1][0] == "warning"
        assert "is not a geff" in messages[-1][1]

        # Cancel while loading: the result is dropped
        release = threading.Event()
        real = compare_dialog.load_original

        def slow(*args, **kwargs):
            assert release.wait(30)
            return real(*args, **kwargs)

        monkeypatch.setattr(compare_dialog, "load_original", slow)
        chosen[0] = str(geff)
        app.click(st.compare_button)
        job = st._compare_job
        assert job.running
        assert job.progress.isVisible()
        app.click(st.compare_button)  # a second press shows the same progress
        assert st._compare_job is job
        cancel = job.progress.findChild(QPushButton)
        n = len(messages)
        app.click(cancel)
        assert job.cancelled
        assert not job.progress.isVisible()
        release.set()
        qtbot.waitUntil(lambda: not job.running, timeout=TIMEOUT)
        qtbot.wait(50)
        assert job.summary_dialog is None
        assert len(messages) == n

        # a new comparison, its Save cancelled
        app.click(st.compare_button)
        job = st._compare_job
        qtbot.waitUntil(lambda: not job.running, timeout=TIMEOUT)
        dialog = job.summary_dialog
        assert dialog is not None
        monkeypatch.setattr(
            QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: ("", ""))
        )
        n = len(messages)
        app.click(dialog.save_button)
        assert dialog.saved is None
        assert len(messages) == n
        dialog.reject()


def test_close_and_reopen_tabs_keep_the_new_settings(make_app, qtbot):
    """9. Change new list thresholds, list settings and switches; close both tabs and
    open them again: the settings tab shows every value of the session, the
    Proofreading tab lists again, and the new lists still work."""
    with no_qt_exceptions(qtbot):
        app = make_app(scene())
        app.score_all()
        session = app.session
        app.list_by(LIFECYCLE)
        app.type_into(app.pr.threshold, 9)
        app.open_tab("Proofreading settings")
        st = app.st
        app.type_into(st.suspicious_sep, 0.5)
        app.type_into(st.missed_radius, 2.0)
        app.type_into(st.gap_frames, 2)
        app.click_check(st.border_yx_only)
        app.type_into(st.threshold_spins[CASCADE], 4)
        before = session.scores
        app.click_check(st.combine_checks[REL_STEP_Z])
        app.wait_rescored(before)
        before = session.scores
        app.type_into(st.drift_links, 5)
        app.wait_rescored(before)
        app.drag_line(TRACK_SIZE, -2.2, mirror=True)

        app.close_tab("Proofreading", ProofreadingWidget)
        app.close_tab("Proofreading settings", ProofreadingSettingsWidget)
        st = app.reopen_tab(
            ProofreadingSettings_LauncherWidget, ProofreadingSettingsWidget
        )
        rs = session.review_settings
        assert st.suspicious_sep.value() == pytest.approx(rs.suspicious_sep_min) == 0.5
        assert st.missed_radius.value() == pytest.approx(2.0)
        assert st.gap_frames.value() == 2
        assert st.border_yx_only.isChecked()
        assert st.threshold_spins[CASCADE].value() == 4
        assert st.threshold_spins[LIFECYCLE].value() == 9
        assert not st.combine_checks[REL_STEP_Z].isChecked()
        assert st.drift_links.value() == 5
        assert st.histograms[TRACK_SIZE].line.value() == pytest.approx(2.2)
        for key in NEW_HISTOGRAMS:
            hist_label_matches(app, key)

        pr = app.reopen_tab(Proofreading_LauncherWidget, ProofreadingWidget)
        assert pr.model.rowCount() > 0
        assert_list_is_expected(app)
        assert_panel_shows_selection(pr)
        for key in NEW_LISTS:
            app.list_by(key)
            assert pr.threshold.value() == pytest.approx(session.thresholds[key])
            assert_list_is_expected(app)
            assert_panel_shows_selection(pr)
        app.list_by(LIFECYCLE)
        assert {item.node for item in pr.model.items} == {7100}
        app.click(pr.correct_button)
        assert app.tracks.get_node_attr(7100, START_REVIEWED) is True

        # a settings change in the new settings tab scores again for the new tab
        before = session.scores
        app.open_tab("Proofreading settings")
        app.click_check(st.combine_checks[REL_STEP_Z])
        app.wait_rescored(before)
        assert session.settings.combine == (STEP_Z, SIZE_Z, REL_STEP_Z)
        app.open_tab("Proofreading")
        assert pr.status_at(app.row_of(CASE[LIFECYCLE])) == "reviewed"


def test_other_tracks_mid_session(make_app, qtbot):
    """10. With a new list shown and an item reviewed, load other tracks: both tabs
    reset; score them and review there; go back to the first tracks: score again,
    the review marks of each are kept."""
    with no_qt_exceptions(qtbot):
        app = make_app(scene(), name="first")
        first = app.tracks
        app.score_all()
        pr = app.pr
        app.list_by(SUSPICIOUS)
        app.click(pr.correct_button)
        marked = app.pr.model.items[0]
        assert pr.status_at(0) == "reviewed"

        second = app.load(scene(), name="second")
        app.open_tab("Proofreading")
        assert pr.status.text() == OTHER_TRACKS
        assert pr.position_label.text() == "Score the links to start."
        assert pr.model.rowCount() == 0
        for button in (pr.show_button, pr.skip_button, pr.previous_button):
            app.click(button)  # greyed out
        app.list_by(LIFECYCLE)  # other lists, nothing to show yet
        assert pr.model.rowCount() == 0
        app.open_tab("Proofreading settings")
        assert all(
            h.label.text().endswith("score the links to see the values.")
            for h in app.st.histograms.values()
        )

        app.score_all()
        assert pr.review_by.currentData() == LIFECYCLE
        assert_list_is_expected(app)
        app.click(pr.correct_button)
        assert second.get_node_attr(7100, START_REVIEWED) is True
        assert not first.get_node_attr(7100, START_REVIEWED)

        app.select_tracks_row(0)
        assert app.tracks is first
        app.open_tab("Proofreading")
        assert pr.status.text() == OTHER_TRACKS
        app.score_all()
        assert pr.status_at(app.row_of(CASE[LIFECYCLE])) == ""
        app.list_by(SUSPICIOUS)
        row = next(
            r for r, item in enumerate(pr.model.items) if item.units == marked.units
        )
        assert pr.status_at(row) == "reviewed"
        assert_panel_shows_selection(pr)


def test_every_new_list_with_a_merge(make_app, qtbot):
    """11. Tracks with a merge (a node with two parents): score them, go through
    every "List by" option (Show, Skip, Previous, "Links correct"), delete the
    merge's second link and undo it, and score all links again: no exception, the
    lists are what the scores give, the merge links are listed nowhere by a size or
    step score of the wrong segment."""
    with no_qt_exceptions(qtbot):
        app = make_app(scene(merge=True))
        tracks = app.tracks
        assert len(tracks.predecessors(1006)) == 2
        app.score_all()
        pr, session = app.pr, app.session
        for key in LIST_KEYS:
            app.list_by(key)
            assert_list_is_expected(app)
            assert_panel_shows_selection(pr)
            if pr.model.rowCount():
                app.click(pr.show_button)
                app.click(pr.skip_button)
                app.click(pr.previous_button)
                app.click(pr.correct_button)
                assert_panel_shows_selection(pr)
        before = session.scores
        UserDeleteEdge(tracks, (2005, 1006))
        app.wait_rescored(before)
        assert_list_kept_progress(app)
        before = session.scores
        app.table_key(Qt.Key_Z)
        app.wait_rescored(before)
        assert tracks.graph_solution.has_edge(2005, 1006)
        app.score_all()
        assert_list_is_expected(app)
