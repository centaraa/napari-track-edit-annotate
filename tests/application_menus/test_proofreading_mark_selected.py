"""The node-level buttons of "Mark the selected nodes" (Start / End / Node /
Division reviewed), with nodes selected as a person would: a mouse click on a point
in the napari canvas (real Qt mouse events), a click on a node in the Lineage View
(its pick handler, as the tree's own tests do: picking needs a GPU render), and
clicks on rows of the Table.

Checked: which buttons are enabled for a selection and why not (tooltips), the
status line (what was marked, what was skipped), toggling off, the Table columns,
"Next to fix" skipping the items marked so, undo/redo of edits after marking, the
geff round trip, and compare/tuning counting confirmed divisions.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from funtracks.data_model import Tracks
from funtracks.user_actions import UserDeleteEdge, UserDeleteNodes
from qtpy.QtCore import QEvent, QPointF, Qt
from qtpy.QtGui import QMouseEvent
from qtpy.QtWidgets import QApplication
from test_proofreading_e2e import (  # the e2e journeys' app driver
    TIMEOUT,
    App,
    no_qt_exceptions,
    node_column,
    synthetic_tracks,
)

from napari_track_edit.application_menus import StartupWidget
from napari_track_edit.application_menus.proofreading_widget import (
    MARK_BUTTONS,
    NO_TRACKS_TIP,
    NOTHING_SELECTED_TIP,
    ProofreadingWidget,
)
from napari_track_edit.data_views.views.tree_view.tree_widget import TreeWidget
from napari_track_edit.import_export.geff_io import write_geff_over
from napari_track_edit.proofreading import TracksSnapshot
from napari_track_edit.proofreading.compare import compare
from napari_track_edit.proofreading.divisions import CASCADE, DIV_SIZE_SUM
from napari_track_edit.proofreading.marks import DIVISION, END, KINDS, NODE, START
from napari_track_edit.proofreading.review import LIFECYCLE
from napari_track_edit.proofreading.storage import (
    DIVISION_REVIEWED,
    END_REVIEWED,
    NODE_REVIEWED,
    REVIEWED,
    START_REVIEWED,
)

# ------------------------------------------------------------------ input


class _PickEvent:
    """What the Lineage View's pick handler (TreePlot._on_click) gets from pygfx."""

    def __init__(self, row: int, modifiers=()):
        self.button = 1
        self.pick_info = {"vertex_index": row}
        self.modifiers = list(modifiers)


def click_tree(app: App, node: int, shift: bool = False) -> None:
    """Click a node in the Lineage View (shift: add it to the selection)."""
    tree = app.window.findChild(TreeWidget).tree_widget
    row = tree._id_to_row[int(node)]
    tree._on_click(_PickEvent(row, ["Shift"] if shift else []))
    app.qtbot.wait(5)


def click_table(app: App, node: int, shift: bool = False) -> None:
    """Click a node's row in the Table (on its first column; shift: add it)."""
    app.open_tab("Table")
    table = app.table
    view, model = table._table_widget, table._model
    index = model.index(table._id_to_row[int(node)], 0)
    view.scrollTo(index)
    rect = view.visualRect(index)
    modifier = Qt.ShiftModifier if shift else Qt.NoModifier
    app.qtbot.mouseClick(view.viewport(), Qt.LeftButton, modifier, rect.center())
    app.qtbot.wait(5)


def _send_mouse(widget, kind, pos: QPointF, buttons, modifiers) -> None:
    time.sleep(0.03)  # vispy drops events that come too close together
    button = Qt.NoButton if kind == QEvent.MouseMove else Qt.LeftButton
    event = QMouseEvent(
        kind,
        pos,
        QPointF(widget.mapToGlobal(pos.toPoint())),
        button,
        buttons,
        modifiers,
    )
    QApplication.sendEvent(widget, event)
    QApplication.processEvents()


def click_point(app: App, node: int, shift: bool = False) -> None:
    """Click a node's point in the napari canvas: real Qt mouse events on the
    canvas, in the node's frame, with the points layer active (pan/zoom mode)."""
    viewer, tracks = app.viewer, app.tracks
    layer = app.tv.tracking_layers.points_layer
    viewer.layers.selection.active = layer
    layer.mode = "pan_zoom"
    step = list(viewer.dims.current_step)
    step[0] = int(tracks.get_time(node))
    viewer.dims.current_step = step
    # wait until the points of that frame are shown: a click before the slice is
    # updated hits the previous frame's point at the same place (nodes 4 and 5 of
    # `tiny` are), which napari 0.7 on CI did
    index = layer.node_index_dict[node]
    app.qtbot.waitUntil(lambda: layer.get_value(layer.data[index]) == index)
    app.qtbot.wait(5)
    y, x = (float(v) for v in tracks.get_positions([node])[0][-2:])
    canvas = viewer.window._qt_viewer.canvas
    visual = canvas.layer_to_visual[layer]
    transform = visual.node.get_transform("visual", "canvas")
    cx, cy = transform.map([x, y])[:2]
    ratio = canvas.native.devicePixelRatioF()
    pos = QPointF(cx / ratio, cy / ratio)
    modifiers = Qt.ShiftModifier if shift else Qt.NoModifier
    native = canvas.native
    _send_mouse(native, QEvent.MouseMove, pos, Qt.NoButton, modifiers)
    _send_mouse(native, QEvent.MouseButtonPress, pos, Qt.LeftButton, modifiers)
    _send_mouse(native, QEvent.MouseButtonRelease, pos, Qt.NoButton, modifiers)
    app.qtbot.wait(5)


# ------------------------------------------------------------------ helpers


def buttons(pr: ProofreadingWidget) -> dict[str, object]:
    return {
        START: pr.start_reviewed_button,
        END: pr.end_reviewed_button,
        NODE: pr.node_reviewed_button,
        DIVISION: pr.division_reviewed_button,
    }


def enabled(app: App) -> set[str]:
    """The node-level mark buttons enabled now (after the deferred update)."""
    app.qtbot.wait(5)
    return {kind for kind, b in buttons(app.pr).items() if b.isEnabled()}


def state(app: App, kind: str) -> str:
    """The last paragraph of a mark button's tooltip: why it is greyed out, or what
    it applies to."""
    return buttons(app.pr)[kind].toolTip().split("\n\n")[-1]


def press(app: App, kind: str) -> str:
    app.open_tab("Proofreading")
    button = buttons(app.pr)[kind]
    assert button.isEnabled(), (kind, button.toolTip())
    app.click(button)
    return app.pr.status.text()


def flags(tracks: Tracks, key: str, nodes) -> list[bool]:
    return [bool(v) for v in tracks.get_nodes_attr(list(nodes), key)]


def selected(app: App) -> set[int]:
    return {int(n) for n in app.tv.selected_nodes.as_list}


@pytest.fixture
def make_app(make_napari_viewer, qtbot):
    """The full app in a shown window (as in test_proofreading_e2e)."""
    apps: list[App] = []

    def _make(tracks: Tracks | None = None) -> App:
        viewer = make_napari_viewer(show=True)
        StartupWidget(viewer, mode="all")
        qtbot.wait(20)
        app = App(viewer, qtbot)
        apps.append(app)
        if tracks is not None:
            app.load(tracks)
        return app

    yield _make
    for app in apps:
        app.session.close()
        qtbot.waitUntil(lambda s=app.session: not s.running, timeout=TIMEOUT)


@pytest.fixture
def tiny(solution_tracks_2d) -> Tracks:
    """graph_2d of tests/conftest.py: 1 (t0) divides into 2 and 3 (t1); 3 -> 4 (t2)
    -> 5 (t4); 6 (t4) alone."""
    return solution_tracks_2d


# =================================================================== tests


def test_buttons_before_and_after_loading(make_app, qtbot, tiny):
    with no_qt_exceptions(qtbot):
        app = make_app()
        pr = app.pr
        assert enabled(app) == set()
        for kind in KINDS:
            tooltip = buttons(pr)[kind].toolTip()
            assert tooltip.startswith(MARK_BUTTONS[kind][1])
            assert state(app, kind) == f"Disabled: {NO_TRACKS_TIP}"
            pr.mark_selection(kind)  # a greyed-out button cannot be clicked
            assert pr.status.text() == "Load tracks first."
        app.load(tiny)
        assert enabled(app) == set()
        for kind in KINDS:
            assert state(app, kind) == f"Disabled: {NOTHING_SELECTED_TIP}"
            pr.mark_selection(kind)
            assert pr.status.text() == "Select nodes first."
        # the box stays compact: three rows of two buttons
        box = pr.division_reviewed_button.parentWidget()
        assert box.title() == "Mark the selected nodes"
        assert box.layout().rowCount() == 3 and box.layout().columnCount() == 2


def test_select_in_the_napari_canvas(make_app, qtbot, tiny):
    """Clicks on points in the canvas; the buttons follow the selection."""
    with no_qt_exceptions(qtbot):
        app = make_app(tiny)
        tracks = app.tracks
        click_point(app, 1)
        assert selected(app) == {1}
        # 1 is a root that divides: a start, a node, a division
        assert enabled(app) == {START, NODE, DIVISION}
        assert state(app, END) == (
            "Disabled: none of the 1 selected node(s) is a track end (a node "
            "without children)."
        )
        assert state(app, START) == "Applies to 1 of the 1 selected node(s)."
        assert state(app, DIVISION) == (
            "Applies to 1 division (1 of the 1 selected node(s))."
        )
        click_point(app, 4)
        assert selected(app) == {4}
        # 4 is inside the segment 3 - 4 - 5: only "Node reviewed" applies
        assert enabled(app) == {NODE}
        assert state(app, NODE) == "Applies to 1 of the 1 selected node(s)."
        assert state(app, DIVISION) == (
            "Disabled: none of the 1 selected node(s) is a dividing node or a daughter."
        )
        click_point(app, 5, shift=True)
        assert selected(app) == {4, 5}
        assert enabled(app) == {END, NODE}
        text = press(app, END)
        assert text == (
            "1 track end marked reviewed (qc_end_reviewed); 1 node skipped: it has "
            "children."
        )
        assert flags(tracks, END_REVIEWED, [4, 5]) == [False, True]
        app.open_tab("Table")
        assert app.table_checked(5, END_REVIEWED)
        assert not app.table_checked(4, END_REVIEWED)
        # pressed again: unmarked
        text = press(app, END)
        assert text == (
            "1 track end unmarked (qc_end_reviewed); 1 node skipped: it has children."
        )
        assert flags(tracks, END_REVIEWED, [5]) == [False]
        app.open_tab("Table")
        assert not app.table_checked(5, END_REVIEWED)


def test_select_in_the_lineage_view(make_app, qtbot, tiny):
    """Clicks on nodes in the Lineage View: a lone node and a daughter."""
    with no_qt_exceptions(qtbot):
        app = make_app(tiny)
        tracks = app.tracks
        click_tree(app, 6)
        assert selected(app) == {6}
        assert enabled(app) == {START, END, NODE}
        click_tree(app, 2, shift=True)
        assert selected(app) == {2, 6}
        assert enabled(app) == {START, END, NODE, DIVISION}
        assert state(app, START) == "Applies to 1 of the 2 selected node(s)."

        assert press(app, START) == (
            "1 track start marked reviewed (qc_start_reviewed); 1 node skipped: it "
            "has a parent."
        )
        assert flags(tracks, START_REVIEWED, [2, 6]) == [False, True]
        assert press(app, END) == "2 track ends marked reviewed (qc_end_reviewed)."
        assert press(app, NODE) == "2 nodes marked reviewed (qc_node_reviewed)."
        assert flags(tracks, NODE_REVIEWED, [2, 6]) == [True, True]
        # the daughter stands for its mother's division
        assert press(app, DIVISION) == (
            "1 division marked reviewed (qc_division_reviewed on its mother, "
            "qc_reviewed on 2 daughters); 1 node skipped: it is neither a dividing "
            "node nor a daughter."
        )
        assert flags(tracks, DIVISION_REVIEWED, [1, 2, 6]) == [True, False, False]
        assert flags(tracks, REVIEWED, [2, 3]) == [True, True]
        app.open_tab("Table")
        assert app.table_checked(1, DIVISION_REVIEWED)
        assert app.table_checked(2, REVIEWED) and app.table_checked(3, REVIEWED)
        assert press(app, DIVISION) == (
            "1 division unmarked (qc_division_reviewed cleared on its mother, "
            "qc_reviewed cleared on 2 daughters); 1 node skipped: it is neither a "
            "dividing node nor a daughter."
        )
        assert flags(tracks, DIVISION_REVIEWED, [1]) == [False]
        assert flags(tracks, REVIEWED, [2, 3]) == [False, False]
        app.open_tab("Table")
        assert not app.table_checked(1, DIVISION_REVIEWED)
        # the others toggle off when all are marked
        assert press(app, NODE) == "2 nodes unmarked (qc_node_reviewed)."
        assert press(app, START) == (
            "1 track start unmarked (qc_start_reviewed); 1 node skipped: it has a "
            "parent."
        )
        assert not any(flags(tracks, START_REVIEWED, [6]))


def test_select_in_the_table(make_app, qtbot, tiny):
    """Clicks on rows of the Table, shift-click to add a row."""
    with no_qt_exceptions(qtbot):
        app = make_app(tiny)
        tracks = app.tracks
        click_table(app, 4)
        assert selected(app) == {4}
        assert enabled(app) == {NODE}
        click_table(app, 3, shift=True)
        assert selected(app) == {3, 4}
        assert enabled(app) == {NODE, DIVISION}
        assert state(app, DIVISION) == (
            "Applies to 1 division (1 of the 2 selected node(s))."
        )
        assert press(app, DIVISION) == (
            "1 division marked reviewed (qc_division_reviewed on its mother, "
            "qc_reviewed on 2 daughters); 1 node skipped: it is neither a dividing "
            "node nor a daughter."
        )
        assert flags(tracks, DIVISION_REVIEWED, [1]) == [True]
        # a daughter unmarked by hand in the Table: pressing again completes it
        app.open_tab("Table")
        table = app.table
        view, model = table._table_widget, table._model
        index = model.index(table._id_to_row[2], model._columns.index(REVIEWED))
        rect = view.visualRect(index)
        qtbot.mouseClick(view.viewport(), Qt.LeftButton, pos=rect.center())
        qtbot.wait(5)
        assert flags(tracks, REVIEWED, [2]) == [False]
        assert selected(app) == {3, 4}  # a click on a check box keeps it
        assert press(app, DIVISION).startswith("1 division marked reviewed")
        assert flags(tracks, REVIEWED, [2, 3]) == [True, True]


def test_deleted_node_in_the_selection(make_app, qtbot, tiny):
    with no_qt_exceptions(qtbot):
        app = make_app(tiny)
        tracks = app.tracks
        click_tree(app, 6)
        click_tree(app, 5, shift=True)
        assert enabled(app) == {START, END, NODE}
        # a node of the selection deleted: the selection drops it, the buttons
        # follow
        UserDeleteNodes(tracks, [6])
        qtbot.wait(20)
        assert selected(app) == {5}
        assert enabled(app) == {END, NODE}
        assert press(app, END) == "1 track end marked reviewed (qc_end_reviewed)."
        assert flags(tracks, END_REVIEWED, [5]) == [True]
        # nothing applicable: the status line says why
        app.pr.mark_selection(START)
        assert app.pr.status.text() == (
            "No track start selected; 1 node skipped: it has a parent."
        )


# ------------------------------------------------------------------ the lists


def _list(app: App, key: str, threshold: float) -> None:
    pr = app.pr
    app.open_tab("Proofreading")
    pr.review_by.setCurrentIndex(pr.review_by.findData(key))
    app.type_into(pr.threshold, threshold)
    app.qtbot.wait(5)
    assert pr.review_by.currentData() == key


def _row_of(pr: ProofreadingWidget, item) -> int:
    return next(r for r, other in enumerate(pr.model.items) if other is item)


def test_division_items_reviewed_by_the_marks(make_app, qtbot, tmp_path):
    """A division list: an item marked with "Division reviewed" (a daughter clicked
    in the Lineage View) is "reviewed" and "Next to fix" skips it; "Links correct"
    on another item sets qc_division_reviewed on its mother; an edit and its undo
    after marking keep the marks; geff save and reload keep them; the comparison
    counts the confirmed divisions."""
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks())
        tracks = app.tracks
        original = TracksSnapshot.from_tracks(tracks)
        app.score_all()
        pr = app.pr
        _list(app, DIV_SIZE_SUM, 0.0)  # |log2| at least 0: every division
        n = pr.model.rowCount()
        assert n >= 3
        assert all(item.divisions for item in pr.model.items)
        first = app.selected_item()
        mother = first.divisions[0]
        # a daughter that does not divide itself stands for its mother's division
        daughter = next(d for d in first.targets if len(tracks.successors(d)) < 2)
        click_tree(app, daughter)
        assert DIVISION in enabled(app)
        scores = app.session.scores
        text = press(app, DIVISION)
        assert text.startswith("1 division marked reviewed")
        assert pr.status_at(_row_of(pr, first)) == "reviewed"
        assert pr.position_label.text().endswith("— reviewed")
        # a mark is not an edit: no new scoring
        qtbot.wait(300)
        assert app.idle() and app.session.scores is scores
        # a daughter's link unmarked on its own: the division opens again, its
        # mother's flag stays; marking the division again closes it
        tracks._set_nodes_attrs([daughter], {REVIEWED: [False]})
        pr.refresh_status()
        assert pr.status_at(_row_of(pr, first)) == ""
        assert flags(tracks, DIVISION_REVIEWED, [mother]) == [True]
        assert press(app, DIVISION).startswith("1 division marked reviewed")
        assert pr.status_at(_row_of(pr, first)) == "reviewed"
        # "Next to fix" never comes back to it
        seen = set()
        for _ in range(n + 1):
            app.click(pr.skip_button)
            seen.add(app.selected_item())
        assert first not in seen
        # "Links correct" on an item of a division list: its mother is confirmed
        second = app.selected_item()
        app.click(pr.correct_button)
        assert flags(tracks, DIVISION_REVIEWED, second.divisions) == [True]
        assert flags(tracks, REVIEWED, second.targets) == [True] * len(second.targets)
        app.open_tab("Table")
        assert app.table_checked(second.divisions[0], DIVISION_REVIEWED)
        app.open_tab("Proofreading")
        assert pr.status_at(_row_of(pr, second)) == "reviewed"

        # an edit after marking: link changed; undone in the Table: reviewed again
        before = app.session.scores
        UserDeleteEdge(tracks, first.links[0])
        app.wait_rescored(before)
        app.open_tab("Proofreading")
        assert pr.status_at(_row_of(pr, first)) == "link changed"
        before = app.session.scores
        app.table_key(Qt.Key_Z)
        app.wait_rescored(before)
        assert flags(tracks, DIVISION_REVIEWED, [mother]) == [True]
        row = next(
            (r for r, item in enumerate(pr.model.items) if item.units == first.units),
            None,
        )
        assert row is not None and pr.status_at(row) == "reviewed"
        app.table_key(Qt.Key_R)  # redo: changed again, marks kept
        qtbot.waitUntil(app.idle, timeout=60_000)
        qtbot.wait(20)
        assert flags(tracks, DIVISION_REVIEWED, [mother]) == [True]
        app.table_key(Qt.Key_Z)
        qtbot.waitUntil(app.idle, timeout=60_000)
        qtbot.wait(20)

        # the comparison and its summary
        result = compare(original, tracks)
        confirmed = set(result.nodes.loc[result.nodes["checked_division"], "node_id"])
        assert confirmed == {mother, second.divisions[0]}
        assert result.summary()["checked_divisions"] == 2

        # saved and loaded again: the marks and the item status stay
        divisions = node_column(tracks, DIVISION_REVIEWED)
        path = tmp_path / "marked.geff"
        write_geff_over(tracks, path)
        app2 = make_app()
        app2.tv.tracks_list.load_tracks_from_path(path)
        qtbot.wait(20)
        loaded = app2.tracks
        assert loaded is not tracks
        assert node_column(loaded, DIVISION_REVIEWED) == divisions
        assert loaded.features[DIVISION_REVIEWED].get("manual_annotation")
        app2.score_all()
        _list(app2, DIV_SIZE_SUM, 0.0)
        reviewed = [
            item
            for r, item in enumerate(app2.pr.model.items)
            if app2.pr.status_at(r) == "reviewed"
        ]
        assert {item.divisions[0] for item in reviewed} >= {mother}
        app2.open_tab("Table")
        assert app2.table_checked(mother, DIVISION_REVIEWED)


def test_cascade_items_need_all_their_divisions(make_app, qtbot):
    with no_qt_exceptions(qtbot):
        app = make_app(synthetic_tracks())
        app.score_all()
        pr = app.pr
        _list(app, CASCADE, 1000.0)  # every pair of divisions in a lineage
        if pr.model.rowCount() == 0:
            pytest.skip("no division cascade in the synthetic tracks")
        item = app.selected_item()
        assert len(item.divisions) >= 2
        row = _row_of(pr, item)
        click_tree(app, item.divisions[0])
        press(app, DIVISION)
        assert pr.status_at(row) == ""  # one of its divisions only
        app.select_nodes(item.divisions)
        assert state(app, DIVISION).startswith(f"Applies to {len(item.divisions)} ")
        press(app, DIVISION)
        assert pr.status_at(row) == "reviewed"


def test_start_and_end_items_reviewed_by_the_marks(make_app, qtbot):
    """ "Track starts and ends": a start marked with "Start reviewed" is reviewed."""
    with no_qt_exceptions(qtbot):
        tracks = synthetic_tracks()
        app = make_app(tracks)
        # make a start in mid-movie: cut a long track in the middle
        edges = np.asarray(tracks.graph_solution.edge_list())
        times = {
            int(n): int(tracks.get_time(int(n)))
            for n in tracks.graph_solution.node_ids()
        }
        last = max(times.values())
        link = next(
            (int(s), int(t))
            for s, t in edges
            if 6 < times[int(t)] < last - 6 and len(tracks.successors(int(s))) == 1
        )
        UserDeleteEdge(tracks, link)
        qtbot.wait(5)
        # the synthetic nuclei touch the top and bottom of the volume
        app.session.update_review_settings(min_border=0.0)
        app.score_all()
        pr = app.pr
        _list(app, LIFECYCLE, 1.0)
        starts = [item for item in pr.model.items if item.node == link[1]]
        ends = [item for item in pr.model.items if item.node == link[0]]
        assert len(starts) == 1 and len(ends) == 1
        click_tree(app, link[1])
        click_tree(app, link[0], shift=True)
        assert {START, END} <= enabled(app)
        assert press(app, START) == (
            "1 track start marked reviewed (qc_start_reviewed); 1 node skipped: it "
            "has a parent."
        )
        assert pr.status_at(_row_of(pr, starts[0])) == "reviewed"
        assert pr.status_at(_row_of(pr, ends[0])) == ""
        assert press(app, END).startswith("1 track end marked reviewed")
        assert pr.status_at(_row_of(pr, ends[0])) == "reviewed"


def test_large_selection_is_checked_on_pressing(make_app, qtbot, tiny, monkeypatch):
    """Above MARK_CHECK_LIMIT the selection is not checked when it changes: the
    buttons stay enabled and pressing one says what it skipped."""
    from napari_track_edit.application_menus import proofreading_widget

    monkeypatch.setattr(proofreading_widget, "MARK_CHECK_LIMIT", 1)
    with no_qt_exceptions(qtbot):
        app = make_app(tiny)
        click_tree(app, 4)
        assert enabled(app) == {NODE}  # one node: checked
        click_tree(app, 3, shift=True)
        assert enabled(app) == set(KINDS)
        assert state(app, START) == (
            "2 nodes selected: which of them it applies to is checked when you "
            "press it."
        )
        assert press(app, START) == (
            "No track start selected; 2 nodes skipped: they have a parent."
        )
        assert press(app, DIVISION).startswith("1 division marked reviewed")
