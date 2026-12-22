"""Tests for the Proofreading tab (ProofreadingWidget): the review list of high-scoring
links, the "Next to fix" panel and the review results stored on the tracks.

Scoring and settings live in the shared ProofreadingSession (tested on its own in
test_proofreading_session.py). Whether a link was changed is read from the graph
(qc_parent0 against the current parent). The widget refreshes the item status once
after a burst of track updates (a QTimer with 0 delay), so the tests wait for it after
an edit. Scoring again after an edit ("live") is switched off unless a test is about
it.
"""

from __future__ import annotations

import dataclasses
import html
import math
import threading

import numpy as np
import pytest
from funtracks.data_model import Tracks
from funtracks.user_actions import (
    UserAddEdge,
    UserAddNode,
    UserDeleteEdge,
    UserDeleteNodes,
    UserUpdateNodesAttrs,
)
from funtracks.utils.tracksdata_utils import create_empty_graph
from qtpy.QtCore import Qt

from napari_track_edit.application_menus import proofreading_session
from napari_track_edit.application_menus.proofreading_session import (
    LIST_KEYS,
    SCORE_INFO,
    ProofreadingSession,
)
from napari_track_edit.application_menus.proofreading_widget import (
    COLUMNS,
    ProofreadingWidget,
)
from napari_track_edit.data_views.views.table.custom_table_widget import (
    ColoredTableWidget,
)
from napari_track_edit.data_views.views_coordinator.groups import CollectionWidget
from napari_track_edit.data_views.views_coordinator.tracks_viewer import TracksViewer
from napari_track_edit.proofreading import (
    ReviewItem,
    ScoringStopped,
    review_items,
)
from napari_track_edit.proofreading.scores import (
    AMBIGUITY,
    MAD_TO_SD,
    REL_STEP,
    REL_STEP_Z,
    SCORE,
    SIZE_RATIO,
    SIZE_Z,
    STEP,
    STEP_Z,
    SWAP,
)
from napari_track_edit.proofreading.storage import (
    INTERESTING,
    NODE_FEATURES,
    NOTE,
    PARENT0,
    QC_FEATURES,
    REVIEWED,
    node_key,
    set_nodes,
)

_SCORE, _FEATURE, _FRAMES, _TRACK, _STATUS = range(len(COLUMNS))
KEYS = list(LIST_KEYS)  # the "List by" options, in order

N_FRAMES = 11
# x positions per frame (1 px/frame, y fixed per track)
JUMP_BACK_XS = [10, 11, 12, 13, 14, 34, 16, 17, 18, 19, 20]  # out at frame 5, back
STEP_XS = [10, 11, 12, 13, 14, 45, 46, 47, 48, 49, 50]  # 31 px further from frame 5

# With voxel size 1 and a diameter of 10 px the step floor is 0.5 px, and the
# neighbours of the jump links all move 1 px (median 1, MAD 0):
STEP_LINK = (16, 17)
JUMP_BACK_LINKS = ((5, 6), (6, 7))
STEP_Z_STEP = 30 / (MAD_TO_SD * 0.5)
STEP_Z_OUT = 19 / (MAD_TO_SD * 0.5)
STEP_Z_BACK = 17 / (MAD_TO_SD * 0.5)
N_LINKS = 20

NOTHING_LISTED = (
    "Nothing at or above this threshold. Lower it, or list by another score."
)


def _tracks_with_jumps(scale=None) -> Tracks:
    """2D tracks (no segmentation): two tracks far apart that each have a jump.

    Track at y=20: out 20 px at frame 5 and back at frame 6 (nodes 1-11).
    Track at y=80: a 31 px step at frame 5 that never returns (nodes 12-22).
    """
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
    """Give every node a num_pixels feature with this value."""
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
    """Stop the sessions' background scoring (and pending re-scoring) after a test,
    before its viewers are closed."""
    yield
    for session in _SESSIONS:
        session.close()
        qtbot.waitUntil(lambda s=session: not s.running, timeout=10000)
    _SESSIONS.clear()


def _make_widget(make_napari_viewer, qtbot, tracks: Tracks | None, table=False):
    viewer = make_napari_viewer()
    tracks_viewer = TracksViewer.get_instance(viewer)
    if tracks is not None:
        tracks_viewer.update_tracks(tracks, name="tracks")
    if table:
        viewer.window.add_dock_widget(ColoredTableWidget(viewer), name="Table")
    widget = ProofreadingWidget(viewer)
    _SESSIONS.append(widget.session)
    # scoring again after each edit runs in the background; tests that need it turn
    # it on and wait for it
    widget.live.setChecked(False)
    qtbot.addWidget(widget)
    return widget, tracks_viewer


def _pixel_units(session: ProofreadingSession) -> None:
    """Voxel size 1 and a diameter of 10 px everywhere: distances in pixels.

    qc_score from the step and size z-scores only, as these tests were written
    for: with two tracks alone, the local drift is the mean of their motions, so
    the relative step z-score (combined by default since 2026-12-10) also flags
    the link after the jumps.
    """
    for i in range(3):
        session.set_voxel(i, 1.0)
    session.set_option("per_frame", False)
    session.set_option("diameter", 10.0)
    session.update_settings(combine=(STEP_Z, SIZE_Z))


@pytest.fixture
def widget_with_tracks(make_napari_viewer, qtbot):
    widget, tracks_viewer = _make_widget(
        make_napari_viewer, qtbot, _tracks_with_jumps()
    )
    _pixel_units(widget.session)
    return widget, tracks_viewer


@pytest.fixture
def after_run(widget_with_tracks, qtbot):
    """A widget after a finished run: two items, the step first (selected)."""
    widget, tracks_viewer = widget_with_tracks
    _run(widget, qtbot)
    assert widget.model.rowCount() == 2
    return widget, tracks_viewer, tracks_viewer.tracks


def _run(widget, qtbot) -> None:
    widget.run()
    qtbot.waitUntil(lambda: not widget.running, timeout=10000)


def _selected_row(widget) -> int | None:
    rows = widget.table.selectionModel().selectedRows()
    return rows[0].row() if rows else None


def _text(widget, row: int, column: int) -> str:
    return widget.model.data(widget.model.index(row, column))


def _all_status(widget) -> list[str]:
    return [widget.status_at(row) for row in range(widget.model.rowCount())]


def _wait_status(qtbot, widget, expected: list[str]) -> None:
    """Wait for the deferred status refresh after an edit."""
    qtbot.waitUntil(lambda: _all_status(widget) == expected, timeout=3000)


def _wait_rescored(qtbot, widget, scores) -> None:
    qtbot.waitUntil(
        lambda: widget.scores is not scores and not widget.running, timeout=10000
    )


def _table_widget(widget) -> ColoredTableWidget:
    table = widget.viewer.window._qt_window.findChild(ColoredTableWidget)
    assert table is not None
    return table


def _cell(table: ColoredTableWidget, node: int, column: str, role=Qt.DisplayRole):
    model = table._model
    col = model._columns.index(column)
    return model.data(model.index(table._id_to_row[node], col), role)


def _count_refreshes(tracks: Tracks) -> list:
    """Full refreshes of the tracks (layers, colormap and tables)."""
    refreshes: list = []
    tracks.refresh.connect(lambda *_: refreshes.append(1))
    return refreshes


def _count_updates(tracks_viewer: TracksViewer) -> list:
    """Updates the TracksViewer announces to its widgets (e.g. to show new columns)."""
    updates: list = []
    tracks_viewer.tracks_updated.connect(lambda *_: updates.append(1))
    return updates


def _centred(monkeypatch, tracks_viewer) -> list:
    centred: list = []
    monkeypatch.setattr(tracks_viewer, "center_on_node", centred.append)
    return centred


def _set_threshold(widget, value: float) -> None:
    """Type a threshold and finish editing, as the user does."""
    widget.threshold.setValue(value)
    widget.threshold.editingFinished.emit()


# ------------------------------------------------------------------ layout


def test_widget_uses_the_viewers_session(make_napari_viewer, qtbot):
    widget, tracks_viewer = _make_widget(make_napari_viewer, qtbot, None)
    assert widget.session is ProofreadingSession.get_instance(widget.viewer)
    assert widget.tracks_viewer is tracks_viewer
    # a second tab on the same viewer shares it
    other = ProofreadingWidget(widget.viewer)
    qtbot.addWidget(other)
    assert other.session is widget.session


def test_layout_before_run(widget_with_tracks):
    widget, _ = widget_with_tracks
    assert [widget.review_by.itemData(i) for i in range(widget.review_by.count())] == (
        KEYS
    )
    assert [widget.review_by.itemText(i) for i in range(widget.review_by.count())] == [
        SCORE_INFO[key].label for key in KEYS
    ]
    assert widget.review_by.currentData() == SCORE
    assert widget.threshold.value() == pytest.approx(3.0)
    assert widget.run_button.text() == "Score all links"
    assert widget.run_button.isEnabled()
    assert not widget.stop_button.isEnabled()
    assert widget.progress_bar.value() == 0
    # the panel waits for scores
    assert widget.position_label.text() == "Score the links to start."
    assert widget.item_label.text() == ""
    # regression: on a fresh tab the panel's buttons are disabled (they did nothing)
    for button in (
        widget.previous_button,
        widget.show_button,
        widget.skip_button,
        widget.correct_button,
    ):
        assert not button.isEnabled()
        button.click()
    assert widget.model.rowCount() == 0
    assert widget.position_label.text() == "Score the links to start."
    # once the (empty) list is built, they are disabled
    widget.update_review_list()
    for button in (
        widget.previous_button,
        widget.show_button,
        widget.skip_button,
        widget.correct_button,
    ):
        assert not button.isEnabled()
    # the full list is hidden until asked for
    assert not widget.show_list.isChecked()
    assert widget.table.isHidden()


def test_show_list_toggles_table(widget_with_tracks):
    widget, _ = widget_with_tracks
    widget.show_list.setChecked(True)
    assert not widget.table.isHidden()
    widget.show_list.setChecked(False)
    assert widget.table.isHidden()


def test_live_checkbox_sets_session(make_napari_viewer, qtbot):
    viewer = make_napari_viewer()
    widget = ProofreadingWidget(viewer)
    qtbot.addWidget(widget)
    _SESSIONS.append(widget.session)
    # on by default
    assert widget.live.isChecked()
    assert widget.session.live
    widget.live.setChecked(False)
    assert widget.session.live is False
    # a new tab shows the session's value
    other = ProofreadingWidget(viewer)
    qtbot.addWidget(other)
    assert not other.live.isChecked()
    widget.live.setChecked(True)
    assert widget.session.live is True


# ------------------------------------------------------------------ running


def test_run_without_tracks(make_napari_viewer, qtbot):
    widget, _ = _make_widget(make_napari_viewer, qtbot, None)
    widget.run()
    assert not widget.running
    assert widget.status.text() == "Load tracks first."
    assert widget.model.rowCount() == 0
    assert widget.position_label.text() == "Score the links to start."


def test_list_before_run(widget_with_tracks):
    widget, _ = widget_with_tracks
    assert [widget.model.headerData(i, Qt.Horizontal) for i in range(len(COLUMNS))] == [
        "Score",
        "Score type",
        "Frames",
        "Track(s)",
        "Status",
    ]
    assert widget.model.headerData(0, Qt.Vertical) is None
    assert widget.model.rowCount() == 0
    assert widget.model.columnCount() == len(COLUMNS)
    widget.update_review_list()
    assert widget.model.rowCount() == 0
    # nothing to do without items
    widget.go_to_next()
    widget.links_correct_and_next()
    widget.show_current()
    widget.refresh_status()
    assert widget.model.rowCount() == 0


def test_run_fills_list(widget_with_tracks, qtbot):
    widget, tracks_viewer = widget_with_tracks
    tracks = tracks_viewer.tracks
    _run(widget, qtbot)

    assert widget.scores is widget.session.scores
    assert len(widget.scores) == N_LINKS
    assert widget.snapshot is widget.session.snapshot is not None
    assert widget.model.rowCount() == 2
    step, jump = widget.item_at(0), widget.item_at(1)
    # the highest score first
    assert step.links == (STEP_LINK,)
    assert step.score == pytest.approx(STEP_Z_STEP)
    # the jump out and back: two links, one item
    assert jump.links == JUMP_BACK_LINKS
    assert jump.score == pytest.approx(STEP_Z_OUT)
    assert jump.nodes == (5, 6, 7)

    assert [_text(widget, 0, c) for c in range(len(COLUMNS))] == [
        f"{STEP_Z_STEP:.2f}",
        "Largest z-score",
        "4–5",
        str(tracks.get_track_id(17)),
        "",
    ]
    assert [_text(widget, 1, c) for c in range(len(COLUMNS))] == [
        f"{STEP_Z_OUT:.2f}",
        "Largest z-score",
        "4–6",
        str(tracks.get_track_id(6)),
        "",
    ]
    tooltip = widget.model.data(widget.model.index(1, _SCORE), Qt.ToolTipRole)
    assert tooltip == "2 link(s): 5→6, 6→7"
    # the score type's tooltip says what the score is, and its suspicious side
    assert (
        widget.model.data(widget.model.index(1, _FEATURE), Qt.ToolTipRole)
        == SCORE_INFO[SCORE].full_tooltip
    )
    assert SCORE_INFO[SCORE].full_tooltip.endswith(
        "High values are suspicious: listed at or above the threshold."
    )
    assert widget.model.data(widget.model.index(0, _SCORE), Qt.EditRole) is None
    assert widget.model.data(widget.model.index(-1, _SCORE)) is None
    assert widget.progress_bar.value() == 100
    assert widget.status.text() == (
        f"{N_LINKS} links scored. Original links recorded (qc_parent0)."
    )
    assert widget.run_button.isEnabled()
    assert not widget.stop_button.isEnabled()


def test_first_item_selected_without_moving_view(
    widget_with_tracks, qtbot, monkeypatch
):
    widget, tracks_viewer = widget_with_tracks
    centred = _centred(monkeypatch, tracks_viewer)
    _run(widget, qtbot)
    assert _selected_row(widget) == 0
    # quietly: no nodes selected, the view is not moved
    assert centred == []
    assert tracks_viewer.selected_nodes.as_list == []
    assert widget.correct_button.isEnabled()


def test_run_button_is_a_full_scoring(after_run, qtbot):
    widget, _, _ = after_run
    scores = widget.scores
    widget.run_button.click()
    qtbot.waitUntil(lambda: not widget.running, timeout=10000)
    assert widget.scores is not scores
    assert widget.status.text() == f"{N_LINKS} links scored."
    assert not widget.session.last_was_live


def test_run_writes_scores_and_baseline(after_run):
    _, _, tracks = after_run
    assert all(key in tracks.features for key in QC_FEATURES)
    assert tracks.get_edge_attr(STEP_LINK, STEP_Z) == pytest.approx(STEP_Z_STEP)
    assert tracks.get_edge_attr((6, 7), STEP_Z) == pytest.approx(STEP_Z_BACK)
    assert tracks.get_edge_attr((6, 7), SCORE) == pytest.approx(STEP_Z_BACK)
    assert tracks.get_node_attr(17, node_key(STEP_Z)) == pytest.approx(STEP_Z_STEP)
    assert tracks.get_node_attr(7, node_key(SCORE)) == pytest.approx(STEP_Z_BACK)
    assert tracks.get_node_attr(2, node_key(STEP_Z)) == pytest.approx(0.0)
    assert math.isnan(tracks.get_node_attr(1, node_key(STEP_Z)))
    assert tracks.get_nodes_attr([1, 2, 17], PARENT0) == [-1, 1, 16]
    # bookkeeping only: nothing to undo
    assert tracks.action_history.undo_stack == []


def test_second_run_keeps_baseline(after_run, qtbot):
    widget, _, tracks = after_run
    UserDeleteEdge(tracks, (1, 2))

    _run(widget, qtbot)

    assert widget.status.text() == f"{N_LINKS - 1} links scored."
    assert tracks.get_node_attr(2, PARENT0) == 1
    assert widget.model.rowCount() == 2


def test_progress(widget_with_tracks, qtbot, monkeypatch):
    widget, _ = widget_with_tracks
    waiting = _start_release_run(widget, monkeypatch, progress=0.4)
    qtbot.waitUntil(lambda: widget.progress_bar.value() == 40, timeout=3000)
    assert widget.status.text() == f"Scoring {N_LINKS} links..."
    waiting.release.set()
    qtbot.waitUntil(lambda: not widget.running, timeout=5000)
    assert widget.progress_bar.value() == 100


def test_widget_made_after_run_shows_scores(after_run, qtbot):
    widget, _, _ = after_run
    other = ProofreadingWidget(widget.viewer)
    qtbot.addWidget(other)
    assert other.model.rowCount() == 2
    assert other.item_at(0).links == (STEP_LINK,)
    assert other.position_label.text() == "Item 1 of 2 (2 open) — open"


# ------------------------------------------------------------------ review list


def test_review_by_and_threshold(after_run):
    widget, _, _ = after_run

    widget.review_by.setCurrentIndex(KEYS.index(SWAP))
    # its own default threshold; no close tracks
    assert widget.threshold.value() == pytest.approx(1.0)
    assert widget.model.rowCount() == 0

    widget.review_by.setCurrentIndex(KEYS.index(SIZE_Z))
    assert widget.threshold.value() == pytest.approx(3.0)
    assert widget.model.rowCount() == 0  # no sizes

    widget.review_by.setCurrentIndex(KEYS.index(SIZE_RATIO))
    assert widget.threshold.value() == pytest.approx(0.5)
    assert widget.model.rowCount() == 0

    # steps in µm (here px) per frame: 31, 20 and 18 are at least 10
    widget.review_by.setCurrentIndex(KEYS.index(STEP))
    assert widget.threshold.value() == pytest.approx(10.0)
    assert [widget.item_at(r).links for r in range(2)] == [
        (STEP_LINK,),
        JUMP_BACK_LINKS,
    ]
    assert widget.item_at(0).score == pytest.approx(31.0)
    assert _text(widget, 0, _FEATURE) == "Step length"

    widget.review_by.setCurrentIndex(KEYS.index(STEP_Z))
    assert widget.model.rowCount() == 2
    assert _text(widget, 0, _FEATURE) == "Step length z-score"
    assert widget.item_at(0).feature == STEP_Z
    # the first open item is selected for the new list
    assert _selected_row(widget) == 0

    # a higher threshold, when editing is finished; the session keeps it per score
    widget.threshold.setValue(30.0)
    assert widget.model.rowCount() == 2
    widget.threshold.editingFinished.emit()
    assert widget.model.rowCount() == 1
    assert widget.item_at(0).links == (STEP_LINK,)
    assert widget.session.thresholds[STEP_Z] == pytest.approx(30.0)
    assert widget.session.thresholds[SCORE] == pytest.approx(3.0)
    # back to another score and again: each keeps its threshold
    widget.review_by.setCurrentIndex(KEYS.index(SCORE))
    assert widget.threshold.value() == pytest.approx(3.0)
    widget.review_by.setCurrentIndex(KEYS.index(STEP_Z))
    assert widget.threshold.value() == pytest.approx(30.0)

    # between the two jump links: only the link out
    widget.threshold.setValue(STEP_Z_BACK + 0.5)
    widget.update_review_list()
    assert [widget.item_at(r).links for r in range(2)] == [
        (STEP_LINK,),
        (JUMP_BACK_LINKS[0],),
    ]
    widget.threshold.setValue(1000.0)
    widget.update_review_list()
    assert widget.model.rowCount() == 0


def test_threshold_from_session(after_run):
    """A threshold set elsewhere (the settings tab's histogram) shows here."""
    widget, _, _ = after_run
    widget.session.set_threshold(SCORE, 30.0)
    assert widget.threshold.value() == pytest.approx(30.0)
    assert widget.model.rowCount() == 1
    # a threshold of another score: this list stays
    widget.session.set_threshold(SWAP, 0.5)
    assert widget.threshold.value() == pytest.approx(30.0)
    assert widget.model.rowCount() == 1


def test_list_is_rebuilt_without_new_run(after_run, monkeypatch):
    widget, _, _ = after_run

    def no_run(*args, **kwargs):
        raise AssertionError("no new run expected")

    monkeypatch.setattr(proofreading_session, "compute_link_scores", no_run)
    _set_threshold(widget, 30.0)
    assert widget.model.rowCount() == 1
    widget.review_by.setCurrentIndex(KEYS.index(STEP))
    assert widget.model.rowCount() == 2


def test_sorting_by_column(after_run):
    widget, _, tracks = after_run
    widget.table.sortByColumn(_TRACK, Qt.AscendingOrder)
    tracks_order = [widget.item_at(r).track_id for r in range(2)]
    assert tracks_order == sorted(tracks_order)
    assert widget.item_at(0).track_id == tracks.get_track_id(6)
    widget.table.sortByColumn(_SCORE, Qt.AscendingOrder)
    assert [widget.item_at(r).links[0] for r in range(2)] == [
        JUMP_BACK_LINKS[0],
        STEP_LINK,
    ]
    # the status moves with its row
    UserDeleteEdge(tracks, STEP_LINK)
    widget.refresh_status()
    assert _all_status(widget) == ["", "link changed"]
    widget.table.sortByColumn(_STATUS, Qt.DescendingOrder)
    assert widget.item_at(0).links == (STEP_LINK,)
    assert _all_status(widget) == ["link changed", ""]
    # a new list keeps the sort order
    widget.update_review_list()
    assert widget.item_at(0).links == (STEP_LINK,)
    widget.table.sortByColumn(_FRAMES, Qt.AscendingOrder)
    widget.table.sortByColumn(_FEATURE, Qt.AscendingOrder)
    assert widget.model.rowCount() == 2


def _click_row(qtbot, widget, row: int) -> None:
    rect = widget.table.visualRect(widget.model.index(row, _SCORE))
    qtbot.mouseClick(
        widget.table.viewport(), Qt.LeftButton, Qt.NoModifier, rect.center()
    )


def test_click_selects_nodes_and_centres(after_run, qtbot, monkeypatch):
    widget, tracks_viewer, _ = after_run
    widget.show_list.setChecked(True)
    centred = _centred(monkeypatch, tracks_viewer)

    # the row selected after the run: a click shows it
    _click_row(qtbot, widget, 0)
    assert _selected_row(widget) == 0
    assert tracks_viewer.selected_nodes.as_list == [16, 17]
    _click_row(qtbot, widget, 1)
    assert tracks_viewer.selected_nodes.as_list == [5, 6, 7]
    # the view is centred on the first target node, once per click
    assert centred == [17, 6]

    # clicking the shown row again shows it again
    tracks_viewer.selected_nodes.add_list([1], append=False)
    centred.clear()
    _click_row(qtbot, widget, 1)
    assert tracks_viewer.selected_nodes.as_list == [5, 6, 7]
    assert centred == [6]


def test_selecting_row_selects_nodes(after_run, monkeypatch):
    widget, tracks_viewer, _ = after_run
    centred = _centred(monkeypatch, tracks_viewer)
    widget.table.selectRow(1)
    assert tracks_viewer.selected_nodes.as_list == [5, 6, 7]
    widget.table.selectRow(0)
    assert tracks_viewer.selected_nodes.as_list == [16, 17]
    assert centred == [6, 17]


def test_click_on_row_selected_by_next_shows_it(after_run, qtbot, monkeypatch):
    widget, tracks_viewer, _ = after_run
    widget.show_list.setChecked(True)
    centred = _centred(monkeypatch, tracks_viewer)
    widget.table.clearSelection()
    widget.go_to_next()
    assert _selected_row(widget) == 0
    # the user looks elsewhere, then clicks the item to go back to it
    tracks_viewer.selected_nodes.add_list([1], append=False)
    centred.clear()

    _click_row(qtbot, widget, 0)

    assert tracks_viewer.selected_nodes.as_list == [16, 17]
    assert centred == [17]


def test_click_on_item_with_deleted_nodes(after_run, qtbot, monkeypatch):
    widget, tracks_viewer, tracks = after_run
    centred = _centred(monkeypatch, tracks_viewer)

    UserDeleteNodes(tracks, [6])
    widget.show_item(widget.item_at(1))
    # what is left of it
    assert tracks_viewer.selected_nodes.as_list == [5, 7]
    assert centred == [7]

    UserDeleteNodes(tracks, [16, 17])
    widget.show_item(widget.item_at(0))
    assert widget.status.text() == "The nodes of this item have been deleted."
    assert centred == [7]


def test_delete_link_changes_status_and_undo(after_run, qtbot):
    widget, _, tracks = after_run
    assert _all_status(widget) == ["", ""]

    UserDeleteEdge(tracks, STEP_LINK)
    _wait_status(qtbot, widget, ["link changed", ""])
    assert widget.position_label.text() == "Item 1 of 2 (1 open) — link changed"

    assert tracks.undo()
    _wait_status(qtbot, widget, ["", ""])
    assert widget.position_label.text() == "Item 1 of 2 (2 open) — open"

    assert tracks.redo()
    _wait_status(qtbot, widget, ["link changed", ""])

    # adding the link back by hand: the original link again
    UserAddEdge(tracks, STEP_LINK)
    _wait_status(qtbot, widget, ["", ""])


def test_other_parent_and_deleted_node_change_status(after_run, qtbot):
    widget, _, tracks = after_run
    # one of the two links of the jump out and back
    UserDeleteNodes(tracks, [6])
    _wait_status(qtbot, widget, ["", "link changed"])
    assert tracks.undo()
    _wait_status(qtbot, widget, ["", ""])


def test_status_refresh_is_deferred_once_per_burst(after_run, qtbot, monkeypatch):
    widget, tracks_viewer, _ = after_run
    calls = []
    original = widget.refresh_status

    def refresh_status():
        calls.append(1)
        original()

    monkeypatch.setattr(widget, "refresh_status", refresh_status)
    for _ in range(3):
        tracks_viewer.tracks_updated.emit(False)
    assert calls == []
    qtbot.waitUntil(lambda: calls == [1], timeout=3000)
    qtbot.wait(20)
    assert calls == [1]


def test_links_correct_and_next(after_run, qtbot):
    widget, _, tracks = after_run
    assert _selected_row(widget) == 0

    widget.links_correct_and_next()

    assert tracks.get_node_attr(17, REVIEWED)
    assert not tracks.get_node_attr(16, REVIEWED)
    assert _all_status(widget) == ["reviewed", ""]
    assert _selected_row(widget) == 1

    widget.correct_button.click()

    # all targets of the item: 6 and 7, not the source 5
    assert tracks.get_nodes_attr([5, 6, 7], REVIEWED) == [False, True, True]
    assert _all_status(widget) == ["reviewed", "reviewed"]
    assert widget.status.text() == "All items are reviewed or have a changed link."
    assert widget.position_label.text() == "Item 2 of 2 (0 open) — reviewed"
    assert tracks.action_history.undo_stack == []


def test_links_correct_and_next_without_selection_goes_to_first(after_run):
    widget, _, tracks = after_run
    widget.table.clearSelection()
    assert not widget.correct_button.isEnabled()
    widget.links_correct_and_next()
    assert _selected_row(widget) == 0
    assert not tracks.get_node_attr(17, REVIEWED)


def test_reviewed_needs_all_targets(after_run):
    widget, _, tracks = after_run
    set_nodes(tracks, [6], REVIEWED, True)
    widget.refresh_status()
    assert _all_status(widget) == ["", ""]
    set_nodes(tracks, [7], REVIEWED, True)
    widget.refresh_status()
    assert _all_status(widget) == ["", "reviewed"]
    # a changed link wins over reviewed
    UserDeleteEdge(tracks, (6, 7))
    widget.refresh_status()
    assert _all_status(widget) == ["", "link changed"]


def test_go_to_next_skips_reviewed_and_changed(after_run, qtbot):
    widget, _, tracks = after_run
    # without a selection: the first row still to review, or the last one backwards
    widget.table.clearSelection()
    widget.go_to_next()
    assert _selected_row(widget) == 0
    widget.table.clearSelection()
    widget.previous_button.click()
    assert _selected_row(widget) == 1
    # wraps around
    widget.go_to_next()
    assert _selected_row(widget) == 0

    UserDeleteEdge(tracks, STEP_LINK)
    _wait_status(qtbot, widget, ["link changed", ""])
    widget.table.clearSelection()
    widget.go_to_next()
    assert _selected_row(widget) == 1
    widget.go_to_next(forward=False)
    assert _selected_row(widget) == 1  # the only one left

    set_nodes(tracks, [6, 7], REVIEWED, True)
    widget.refresh_status()
    widget.status.setText("")
    widget.go_to_next()
    assert widget.status.text() == "All items are reviewed or have a changed link."


# ------------------------------------------------------------------ panel


def _link_line(link, step, step_z, size="–", swap="0.00", scores=None) -> str:
    """The panel's line of a link; the relative step and the ambiguity as scored."""
    rel_step = rel_step_z = ambiguity = "–"
    if scores is not None:
        (k,) = np.flatnonzero(
            (scores.edges[:, 0] == link[0]) & (scores.edges[:, 1] == link[1])
        )
        rel_step = f"{scores.values[REL_STEP][k]:.2f}"
        rel_step_z = f"{scores.values[REL_STEP_Z][k]:.1f}"
        ambiguity = f"{scores.values[AMBIGUITY][k]:.2f}"
    return (
        f"{link[0]}→{link[1]}: step {step} µm/frame (z {step_z}), relative step "
        f"{rel_step} × diameter/frame (z {rel_step_z}), size {size}, swap {swap}, "
        f"ambiguity {ambiguity}"
    )


def test_panel_shows_item_and_link_values(after_run):
    widget, _, tracks = after_run
    scores = widget.session.scores
    assert widget.position_label.text() == "Item 1 of 2 (2 open) — open"
    track = tracks.get_track_id(17)
    assert widget.item_label.text() == (
        f"<b>Largest z-score: {STEP_Z_STEP:.2f}</b><br>Track {track}, frames 4–5"
    )
    # the numbers of each link as text under "Details"
    assert widget.details_label.text() == _link_line(
        STEP_LINK, "31.0", f"{STEP_Z_STEP:.1f}", scores=scores
    )
    # and as icons: one row per link, the step outlined (it put the item on the list)
    assert [row.link for row in widget.problem_rows] == [STEP_LINK]
    (step,) = [i.problem for i in widget.icon_labels if i.problem.primary]
    assert step.kind == "step"
    # the real step with its unit, then its z-score
    assert step.value_text == f"31.0 µm · z {STEP_Z_STEP:.1f}"
    assert step.param("step") == pytest.approx(31.0)
    for button in (
        widget.previous_button,
        widget.show_button,
        widget.skip_button,
        widget.correct_button,
    ):
        assert button.isEnabled()

    # an item of two links: one line each
    widget.skip_button.click()
    assert widget.position_label.text() == "Item 2 of 2 (2 open) — open"
    track = tracks.get_track_id(6)
    assert widget.item_label.text() == (
        f"<b>Largest z-score: {STEP_Z_OUT:.2f}</b><br>Track {track}, frames 4–6"
        "<br><b>Pattern:</b> Jumps out and back: node 6 is off the track for one "
        "frame (a wrong node linked, or the nucleus missing there)."
    )
    assert widget.details_label.text() == (
        _link_line(JUMP_BACK_LINKS[0], "20.0", f"{STEP_Z_OUT:.1f}", scores=scores)
        + "\n"
        + _link_line(JUMP_BACK_LINKS[1], "18.0", f"{STEP_Z_BACK:.1f}", scores=scores)
    )
    assert [row.link for row in widget.problem_rows] == list(JUMP_BACK_LINKS)


def test_panel_shows_size_change(make_napari_viewer, qtbot):
    tracks = _tracks_with_jumps()
    _add_num_pixels(tracks, 100.0)
    widget, _ = _make_widget(make_napari_viewer, qtbot, tracks)
    _pixel_units(widget.session)
    _run(widget, qtbot)
    # same size everywhere: ratio 1 (log2 0), z 0; the list's |log2 ratio| shown too
    assert "size ×1.00 (log2 +0.00, z 0.0)," in widget.details_label.text()
    # a normal size change has no icon unless Details are shown
    assert not [i for i in widget.icon_labels if i.problem.kind == "size"]
    widget.details.setChecked(True)
    (size,) = [i.problem for i in widget.icon_labels if i.problem.kind == "size"]
    assert (size.value_text, size.severity) == ("×1.0 · z 0.0", 0)


def test_panel_without_selection_counts_open_items(after_run):
    widget, _, tracks = after_run
    widget.table.clearSelection()
    assert widget.position_label.text() == "2 of 2 items open."
    assert widget.item_label.text() == ""
    assert not widget.correct_button.isEnabled()
    assert widget.skip_button.isEnabled()
    set_nodes(tracks, [17], REVIEWED, True)
    widget.refresh_status()
    assert widget.position_label.text() == "1 of 2 items open."


def test_panel_nothing_at_threshold(after_run):
    widget, _, _ = after_run
    _set_threshold(widget, 1000.0)
    assert widget.model.rowCount() == 0
    assert widget.position_label.text() == NOTHING_LISTED
    assert widget.item_label.text() == ""
    for button in (
        widget.previous_button,
        widget.show_button,
        widget.skip_button,
        widget.correct_button,
    ):
        assert not button.isEnabled()
    # another score with nothing at its threshold
    _set_threshold(widget, 3.0)
    widget.review_by.setCurrentIndex(KEYS.index(SWAP))
    assert widget.position_label.text() == NOTHING_LISTED


def test_panel_show_skip_previous(after_run, monkeypatch):
    widget, tracks_viewer, _ = after_run
    centred = _centred(monkeypatch, tracks_viewer)

    widget.show_button.click()
    assert _selected_row(widget) == 0
    assert tracks_viewer.selected_nodes.as_list == [16, 17]
    assert centred == [17]

    widget.skip_button.click()
    assert _selected_row(widget) == 1
    assert tracks_viewer.selected_nodes.as_list == [5, 6, 7]
    assert widget.position_label.text().startswith("Item 2 of 2")
    # skipping marks nothing
    assert _all_status(widget) == ["", ""]

    widget.previous_button.click()
    assert _selected_row(widget) == 0
    assert tracks_viewer.selected_nodes.as_list == [16, 17]
    # previous from the first wraps to the last
    widget.previous_button.click()
    assert _selected_row(widget) == 1
    assert centred == [17, 6, 17, 6]


def test_show_without_selection_shows_first_open(after_run, monkeypatch):
    widget, tracks_viewer, tracks = after_run
    centred = _centred(monkeypatch, tracks_viewer)
    set_nodes(tracks, [17], REVIEWED, True)
    widget.refresh_status()
    widget.table.clearSelection()

    widget.show_button.click()

    assert _selected_row(widget) == 1
    assert tracks_viewer.selected_nodes.as_list == [5, 6, 7]
    assert centred == [6]


def test_skip_with_one_open_item_shows_it_again(after_run, monkeypatch):
    widget, tracks_viewer, tracks = after_run
    centred = _centred(monkeypatch, tracks_viewer)
    set_nodes(tracks, [17], REVIEWED, True)
    widget.refresh_status()
    widget.table.selectRow(1)
    centred.clear()

    widget.skip_button.click()

    assert _selected_row(widget) == 1
    assert centred == [6]


# ------------------------------------------------------------------ selection


def test_toggle_selection(after_run):
    widget, tracks_viewer, tracks = after_run
    tracks_viewer.selected_nodes.add_list([16, 17], append=False)

    widget.toggle_selection(REVIEWED)

    assert tracks.get_nodes_attr([16, 17], REVIEWED) == [True, True]
    assert widget.status.text() == "2 node(s) marked as reviewed (qc_reviewed)."
    assert _all_status(widget) == ["reviewed", ""]

    # all marked: unmark
    widget.toggle_selection(REVIEWED)
    assert tracks.get_nodes_attr([16, 17], REVIEWED) == [False, False]
    assert widget.status.text() == "2 node(s) unmarked as reviewed (qc_reviewed)."
    assert _all_status(widget) == ["", ""]

    # some marked: mark all
    set_nodes(tracks, [16], REVIEWED, True)
    widget.reviewed_button.click()
    assert tracks.get_nodes_attr([16, 17], REVIEWED) == [True, True]

    tracks_viewer.selected_nodes.add_list([1, 2], append=False)
    widget.interesting_button.click()
    assert tracks.get_nodes_attr([1, 2, 3], INTERESTING) == [True, True, False]
    assert (
        widget.status.text()
        == "2 node(s) marked as biologically interesting (qc_interesting)."
    )
    assert tracks.action_history.undo_stack == []


def test_toggle_selection_without_selection(after_run):
    widget, tracks_viewer, tracks = after_run
    tracks_viewer.selected_nodes.reset()
    widget.toggle_selection(INTERESTING)
    assert widget.status.text() == "Select nodes first."
    assert not any(tracks.get_nodes_attr([1, 2], INTERESTING))


def test_toggle_selection_without_tracks(make_napari_viewer, qtbot):
    widget, _ = _make_widget(make_napari_viewer, qtbot, None)
    widget.toggle_selection(REVIEWED)
    assert widget.status.text() == "Load tracks first."


def test_toggle_selection_before_run_adds_columns(widget_with_tracks):
    widget, tracks_viewer = widget_with_tracks
    tracks = tracks_viewer.tracks
    refreshes = _count_refreshes(tracks)
    updates = _count_updates(tracks_viewer)
    tracks_viewer.selected_nodes.add_list([3], append=False)

    widget.toggle_selection(INTERESTING)

    assert tracks.get_node_attr(3, INTERESTING)
    # new columns: the tables are rebuilt once, the layers are left alone
    assert len(updates) == 1
    assert refreshes == []


def test_toggle_selection_before_first_run_keeps_baseline(widget_with_tracks, qtbot):
    widget, tracks_viewer = widget_with_tracks
    tracks = tracks_viewer.tracks
    tracks_viewer.selected_nodes.add_list([3], append=False)
    widget.toggle_selection(INTERESTING)
    _run(widget, qtbot)

    assert widget.status.text().endswith("Original links recorded (qc_parent0).")
    assert tracks.get_node_attr(17, PARENT0) == 16
    UserDeleteEdge(tracks, STEP_LINK)
    widget.refresh_status()

    assert widget.status_at(0) == "link changed"


# ------------------------------------------------------------------ Table


def test_first_run_refreshes_and_later_runs_patch_table(
    make_napari_viewer, qtbot, monkeypatch
):
    widget, tracks_viewer = _make_widget(
        make_napari_viewer, qtbot, _tracks_with_jumps(), table=True
    )
    session = widget.session
    _pixel_units(session)
    tracks = tracks_viewer.tracks
    table = _table_widget(widget)
    refreshes = _count_refreshes(tracks)
    updates = _count_updates(tracks_viewer)
    column = node_key(STEP_Z)
    assert column not in table._table

    _run(widget, qtbot)

    # new columns: the tables are rebuilt once (not the layers), and the Table shows
    # them
    assert len(updates) == 1
    assert refreshes == []
    assert column in table._table
    assert column in tracks_viewer.track_df.columns
    value = tracks.get_node_attr(17, column)
    assert value == pytest.approx(STEP_Z_STEP)
    assert _cell(table, 17, column) == table._model._format(value)

    patched: list[tuple[str, dict]] = []
    rebuilt = []
    update_values = ColoredTableWidget.update_values

    def spy(self, name, nodes, values):
        nodes = np.asarray(nodes).tolist()
        values = np.broadcast_to(np.asarray(values, dtype=object), (len(nodes),))
        patched.append((name, dict(zip(nodes, values.tolist(), strict=True))))
        return update_values(self, name, nodes, values)

    monkeypatch.setattr(ColoredTableWidget, "update_values", spy)
    original_update_data = table.update_data
    monkeypatch.setattr(
        table, "update_data", lambda **kw: rebuilt.append(1) or original_update_data()
    )

    # twice the floor: half the z (set directly: update_settings would score
    # again on its own, see test_proofreading_session)
    session.settings = dataclasses.replace(session.settings, step_floor=0.1)
    _run(widget, qtbot)

    assert len(updates) == 1
    assert refreshes == []
    assert rebuilt == []
    assert {name for name, _ in patched} == {node_key(f) for f in NODE_FEATURES}
    assert dict(patched)[column][17] == pytest.approx(STEP_Z_STEP / 2)
    new_value = tracks.get_node_attr(17, column)
    assert new_value == pytest.approx(STEP_Z_STEP / 2)
    assert table._table[column][table._id_to_row[17]] == pytest.approx(new_value)
    assert _cell(table, 17, column) == table._model._format(new_value)
    # the TracksViewer's table has the new values too
    df = tracks_viewer.track_df
    assert df.loc[df["node_id"] == 17, column].item() == pytest.approx(new_value)


def test_links_correct_and_next_and_toggle_patch_table(make_napari_viewer, qtbot):
    widget, tracks_viewer = _make_widget(
        make_napari_viewer, qtbot, _tracks_with_jumps(), table=True
    )
    _pixel_units(widget.session)
    tracks = tracks_viewer.tracks
    _run(widget, qtbot)
    table = _table_widget(widget)
    refreshes = _count_refreshes(tracks)
    assert _cell(table, 17, REVIEWED, Qt.CheckStateRole) == Qt.Unchecked

    widget.table.selectRow(0)
    widget.links_correct_and_next()

    assert _cell(table, 17, REVIEWED, Qt.CheckStateRole) == Qt.Checked
    assert _cell(table, 16, REVIEWED, Qt.CheckStateRole) == Qt.Unchecked

    tracks_viewer.selected_nodes.add_list([1, 2], append=False)
    widget.toggle_selection(INTERESTING)
    assert _cell(table, 2, INTERESTING, Qt.CheckStateRole) == Qt.Checked
    assert refreshes == []


def test_patch_falls_back_to_full_refresh(make_napari_viewer, qtbot, monkeypatch):
    widget, tracks_viewer = _make_widget(
        make_napari_viewer, qtbot, _tracks_with_jumps(), table=True
    )
    session = widget.session
    _pixel_units(session)
    tracks = tracks_viewer.tracks
    _run(widget, qtbot)
    table = _table_widget(widget)
    refreshes = _count_refreshes(tracks)
    updates = _count_updates(tracks_viewer)
    rebuilt = []
    original_update_data = table.update_data
    monkeypatch.setattr(
        table, "update_data", lambda **kw: rebuilt.append(1) or original_update_data()
    )

    # a column the Table doesn't show: the Table is rebuilt
    monkeypatch.setattr(table, "update_values", lambda name, nodes, values: False)
    session.patch_views([17], {REVIEWED: True})
    assert rebuilt == [1]
    assert updates == []

    # a column the TracksViewer's track table doesn't have: the tables are rebuilt
    tracks_viewer.track_df = tracks_viewer.track_df.drop(columns=[REVIEWED])
    session.patch_views([17], {REVIEWED: True})
    assert len(updates) == 1
    assert REVIEWED in tracks_viewer.track_df.columns

    # nothing written: nothing to do
    session.patch_views([], {REVIEWED: True})
    session.patch_views([17], {})
    assert len(updates) == 1
    assert refreshes == []


def test_new_nodes_after_loading_saved_tracks(after_run, tmp_path):
    from funtracks.import_export import import_from_geff

    from napari_track_edit.import_export.geff_io import write_geff_over

    _, tracks_viewer, tracks = after_run
    write_geff_over(tracks, tmp_path / "tracks.geff")
    loaded = import_from_geff(tmp_path / "tracks.geff")
    assert loaded.get_node_attr(17, PARENT0) == 16

    # shown in the viewer: the session restores the qc_* defaults
    tracks_viewer.update_tracks(loaded, name="loaded")
    attrs = {"t": 2, "pos": [50.0, 50.0], loaded.features.tracklet_key: 99}
    UserAddNode(loaded, node=100, attributes=attrs)

    assert loaded.get_node_attr(100, PARENT0) == -2
    assert math.isnan(loaded.get_node_attr(100, node_key(STEP_Z)))


def test_qc_features_are_not_groups(widget_with_tracks):
    _, tracks_viewer = widget_with_tracks
    tracks = tracks_viewer.tracks
    set_nodes(tracks, [1], INTERESTING, True)
    set_nodes(tracks, [1], REVIEWED, True)
    tracks.add_feature(
        "my_group",
        {
            "feature_type": "node",
            "value_type": "bool",
            "num_values": 1,
            "display_name": "my_group",
            "default_value": False,
        },
    )

    groups = CollectionWidget(tracks_viewer)
    groups.retrieve_existing_groups()

    names = [
        groups.collection_list.itemWidget(groups.collection_list.item(i)).name.text()
        for i in range(groups.collection_list.count())
    ]
    assert names == ["my_group"]
    assert INTERESTING in tracks.features
    assert NOTE in tracks.features


# ------------------------------------------------------------------ run control


class _Waiting:
    """Stands in for compute_link_scores: blocks until stopped (or released, then
    returns the real scores)."""

    def __init__(self, progress: float | None = None):
        self.started = threading.Event()
        self.release = threading.Event()
        self.progress = progress
        self.real = proofreading_session.compute_link_scores

    def __call__(self, snapshot, settings, progress=None, should_stop=None):
        self.started.set()
        if self.progress is not None:
            progress(self.progress)
        for _ in range(1000):
            if should_stop is not None and should_stop():
                raise ScoringStopped
            if self.release.wait(0.01):
                return self.real(snapshot, settings)
        raise AssertionError("never released")


def _start_release_run(widget, monkeypatch, progress=None) -> _Waiting:
    waiting = _Waiting(progress)
    monkeypatch.setattr(proofreading_session, "compute_link_scores", waiting)
    widget.run()
    assert waiting.started.wait(5)
    return waiting


def test_stop(widget_with_tracks, qtbot, monkeypatch):
    widget, _ = widget_with_tracks
    with qtbot.capture_exceptions() as exceptions:
        _start_release_run(widget, monkeypatch)
        assert widget.running
        assert not widget.run_button.isEnabled()
        assert widget.stop_button.isEnabled()

        # a second run while running does nothing
        worker = widget.session._worker
        widget.run()
        assert widget.session._worker is worker

        widget.stop_button.click()
        qtbot.waitUntil(lambda: not widget.running, timeout=5000)

    assert exceptions == []
    assert widget.status.text() == "Scoring stopped."
    assert widget.scores is None
    assert widget.model.rowCount() == 0
    assert widget.position_label.text() == "Score the links to start."
    assert widget.run_button.isEnabled()
    assert not widget.stop_button.isEnabled()

    # a stopped run does not stop the next one
    monkeypatch.undo()
    _run(widget, qtbot)
    assert widget.model.rowCount() == 2


def test_stop_keeps_earlier_list(after_run, qtbot, monkeypatch):
    widget, _, tracks = after_run
    scores = widget.scores
    with qtbot.capture_exceptions():
        _start_release_run(widget, monkeypatch)
        widget.stop()
        qtbot.waitUntil(lambda: not widget.running, timeout=5000)

    assert widget.status.text() == "Scoring stopped."
    # the list of the earlier run on the same tracks stays, and follows edits
    assert widget.scores is scores
    assert widget.model.rowCount() == 2
    UserDeleteEdge(tracks, STEP_LINK)
    _wait_status(qtbot, widget, ["link changed", ""])
    assert tracks.get_node_attr(17, PARENT0) == 16


def test_failing_run_after_run_keeps_list(after_run, qtbot, monkeypatch):
    widget, _, _ = after_run

    def fail(*args, **kwargs):
        raise ValueError("boom")

    monkeypatch.setattr(proofreading_session, "compute_link_scores", fail)
    with qtbot.capture_exceptions() as exceptions:
        widget.run()
        qtbot.waitUntil(lambda: not widget.running, timeout=5000)
    assert [type(e[1]) for e in exceptions] == [ValueError]
    assert widget.status.text() == "Scoring failed: boom"
    assert widget.model.rowCount() == 2


def test_failing_run(widget_with_tracks, qtbot, monkeypatch):
    widget, tracks_viewer = widget_with_tracks

    def fail(*args, **kwargs):
        raise ValueError("boom")

    monkeypatch.setattr(proofreading_session, "compute_link_scores", fail)
    with qtbot.capture_exceptions() as exceptions:
        widget.run()
        qtbot.waitUntil(lambda: not widget.running, timeout=5000)

    assert [type(e[1]) for e in exceptions] == [ValueError]
    assert widget.status.text() == "Scoring failed: boom"
    assert widget.model.rowCount() == 0
    assert widget.run_button.isEnabled()
    # nothing written
    assert PARENT0 not in tracks_viewer.tracks.features


def test_edits_during_run_score_again(widget_with_tracks, qtbot, monkeypatch):
    widget, tracks_viewer = widget_with_tracks
    widget.live.setChecked(True)
    tracks = tracks_viewer.tracks
    waiting = _start_release_run(widget, monkeypatch)

    UserDeleteEdge(tracks, (1, 2))
    waiting.release.set()
    qtbot.waitUntil(lambda: widget.scores is not None, timeout=5000)

    # scored from the snapshot taken before the edit
    assert len(widget.scores) == N_LINKS
    assert widget.status.text().endswith(
        "The tracks changed while scoring; scoring again."
    )
    # the baseline is the snapshot: the edit made during the run is a change
    assert tracks.get_node_attr(2, PARENT0) == 1

    # then scored again, live
    qtbot.waitUntil(
        lambda: len(widget.scores) == N_LINKS - 1 and not widget.running,
        timeout=10000,
    )
    assert widget.session.last_was_live
    assert widget.status.text() == "Scores updated."


def test_edits_during_run_without_live_updates(widget_with_tracks, qtbot, monkeypatch):
    widget, tracks_viewer = widget_with_tracks
    assert not widget.session.live
    waiting = _start_release_run(widget, monkeypatch)

    UserDeleteEdge(tracks_viewer.tracks, (1, 2))
    waiting.release.set()
    qtbot.waitUntil(lambda: not widget.running, timeout=5000)
    qtbot.wait(600)

    # regression: the message said "scoring again" although nothing scored again
    assert len(widget.scores) == N_LINKS  # not scored again
    assert "scoring again" not in widget.status.text()
    assert widget.status.text().endswith(
        "The tracks changed while scoring; press 'Score all links' to update."
    )


def test_attribute_edit_during_run_is_not_a_change(
    widget_with_tracks, qtbot, monkeypatch
):
    widget, tracks_viewer = widget_with_tracks
    tracks = tracks_viewer.tracks
    tracks.add_feature(
        "my_value",
        {
            "feature_type": "node",
            "value_type": "float",
            "num_values": 1,
            "display_name": "my_value",
            "default_value": 0.0,
        },
    )
    waiting = _start_release_run(widget, monkeypatch)
    UserUpdateNodesAttrs(tracks=tracks, nodes=[3], attrs={"my_value": [2.0]})
    waiting.release.set()
    qtbot.waitUntil(lambda: not widget.running, timeout=5000)
    assert "changed meanwhile" not in widget.status.text()
    assert not widget.session.changed_since_run


def test_other_tracks_loaded_during_run(
    widget_with_tracks, qtbot, monkeypatch, solution_tracks_2d
):
    widget, tracks_viewer = widget_with_tracks
    old_tracks = tracks_viewer.tracks
    waiting = _start_release_run(widget, monkeypatch)

    tracks_viewer.update_tracks(solution_tracks_2d, name="other")
    assert widget.running
    waiting.release.set()
    qtbot.waitUntil(lambda: not widget.running, timeout=5000)

    assert widget.status.text() == (
        "Other tracks were loaded while scoring. Press 'Score all links' to score them."
    )
    assert widget.model.rowCount() == 0
    assert widget.scores is None
    # nothing written to either tracks
    assert PARENT0 not in old_tracks.features
    assert PARENT0 not in solution_tracks_2d.features


def test_other_tracks_after_run(after_run, solution_tracks_2d):
    widget, tracks_viewer, _ = after_run
    tracks_viewer.update_tracks(solution_tracks_2d, name="other")
    assert widget.status.text() == (
        "Other tracks are shown. Press 'Score all links' to score them."
    )
    assert widget.model.rowCount() == 0
    assert widget.scores is None
    assert widget.position_label.text() == "Score the links to start."
    # no longer following the old tracks
    assert widget.session._followed_tracks is None
    widget.show_item(ReviewItem(SCORE, 1.0, ((1, 2),), 1, (0, 1)))
    assert tracks_viewer.selected_nodes.as_list == []


def test_cleanup_disconnects_from_session(after_run, qtbot):
    widget, tracks_viewer, tracks = after_run
    session = widget.session

    widget.cleanup()
    widget.cleanup()  # twice is fine

    widget.status.setText("unchanged")
    # the session outlives the tab and keeps working, without updating it
    _run(widget, qtbot)
    assert widget.status.text() == "unchanged"
    assert widget.progress_bar.value() == 100  # from the first run
    session.set_threshold(SCORE, 30.0)
    assert widget.threshold.value() == pytest.approx(3.0)
    tracks_viewer.tracks_updated.emit(True)
    UserDeleteEdge(tracks, STEP_LINK)
    qtbot.wait(20)
    assert _all_status(widget) == ["", ""]
    assert widget.status.text() == "unchanged"


def test_cleanup_without_run(widget_with_tracks):
    widget, tracks_viewer = widget_with_tracks
    widget.cleanup()
    widget.status.setText("unchanged")
    tracks_viewer.update_tracks(_tracks_with_jumps(), name="other")
    widget.session.message.emit("not shown")
    assert widget.status.text() == "unchanged"


def test_swap_items(make_napari_viewer, qtbot):
    """Two cells passing each other, with the track ids swapped after they meet."""
    graph = create_empty_graph(node_attributes=["pos"], ndim=3)
    nodes, indices, edges = [], [], []
    for track, start in ((1, 1), (2, 21)):
        for t in range(11):
            cell = track if t <= 6 else 3 - track
            x = 50 + (3 if cell == 1 else -3) * (t - 5)
            y = 50.0 if cell == 1 else 55.0
            nodes.append({"t": t, "pos": [y, float(x)], "solution": True})
            indices.append(start + t)
            if t:
                edges.append(
                    {
                        "source_id": start + t - 1,
                        "target_id": start + t,
                        "solution": True,
                    }
                )
    graph.bulk_add_nodes(nodes=nodes, indices=indices)
    graph.bulk_add_edges(edges)
    graph._update_metadata(shape=(11, 100, 100))
    widget, tracks_viewer = _make_widget(
        make_napari_viewer, qtbot, Tracks(graph=graph, ndim=3, time_attr="t")
    )
    _pixel_units(widget.session)
    _run(widget, qtbot)

    widget.review_by.setCurrentIndex(KEYS.index(SWAP))

    # one item for the encounter, with both tracks
    assert widget.model.rowCount() == 1
    item = widget.item_at(0)
    assert sorted(item.links) == [(7, 8), (27, 28)]
    assert item.score == pytest.approx(26.0)  # 2 x 13 px off / (0 + 0.1 x 10 px)
    assert _text(widget, 0, _FEATURE) == SCORE_INFO[SWAP].label
    track_a, track_b = (tracks_viewer.tracks.get_track_id(n) for n in (7, 27))
    assert _text(widget, 0, _TRACK) == f"{track_a} & {track_b}"
    # the panel names both tracks and gives each link's values
    assert f"Tracks {track_a} &amp; {track_b}" in widget.item_label.text()
    text = widget.details_label.text()
    assert "7→8: " in text
    assert "27→28: " in text
    assert "swap 26.00" in text
    # a swap icon per link, outlined, the two tracks crossing
    swaps = [i.problem for i in widget.icon_labels if i.problem.kind == "swap"]
    assert [p.value_text for p in swaps] == ["26.00", "26.00"]
    assert all(p.primary for p in swaps)
    assert swaps[0].param("a1") > swaps[0].param("b1")
    # selecting it selects both tracks around the encounter, not only two nodes
    widget.table.clearSelection()
    widget.table.selectRow(0)
    selected = set(tracks_viewer.selected_nodes.as_list)
    assert {7, 8, 27, 28} <= selected
    assert len(selected) > 4
    tracks = tracks_viewer.tracks
    assert tracks.get_edge_attr((7, 8), SWAP) == pytest.approx(26.0)
    assert tracks.get_node_attr(8, node_key(SWAP)) == pytest.approx(26.0)
    assert np.isclose(tracks.get_edge_attr((1, 2), SWAP), 0.0)


# ------------------------------------------------------------------ live updates


def test_scores_updated_after_edit_keep_selection_and_qc_in(after_run, qtbot):
    widget, tracks_viewer, tracks = after_run
    widget.live.setChecked(True)
    widget.table.selectRow(1)
    item = widget.item_at(1)
    source, target = item.links[0]
    stored = tracks.get_node_attr(target, node_key(SCORE))
    scores = widget.scores

    UserDeleteEdge(tracks, (source, target))
    _wait_rescored(qtbot, widget, scores)

    # the edited item stays in the list, selected, with its status
    row = _selected_row(widget)
    assert row is not None
    assert set(widget.item_at(row).links) & set(item.links)
    assert widget.status_at(row) == "link changed"
    assert widget.status.text() == "Scores updated."
    assert widget.session.last_was_live
    # the deleted link is no longer scored
    assert f"{source}→{target}: not scored" in widget.details_label.text()
    (row,) = [r for r in widget.problem_rows if r.link == (source, target)]
    assert not row.scored
    # the edge attributes follow, the nodes' qc_in_* keep the full scoring's values
    assert tracks.get_node_attr(target, node_key(SCORE)) == stored

    scores = widget.scores
    tracks.undo()
    _wait_rescored(qtbot, widget, scores)
    assert widget.status_at(_selected_row(widget)) == ""
    assert widget.position_label.text().endswith("— open")


def test_live_update_keeps_reviewed_items(after_run, qtbot):
    widget, _, tracks = after_run
    widget.live.setChecked(True)
    widget.links_correct_and_next()  # the step reviewed, the jump selected
    assert _all_status(widget) == ["reviewed", ""]
    scores = widget.scores

    # an edit elsewhere
    UserDeleteEdge(tracks, (1, 2))
    _wait_rescored(qtbot, widget, scores)

    assert widget.model.rowCount() == 2
    statuses = {widget.item_at(r).links: widget.status_at(r) for r in range(2)}
    assert statuses == {(STEP_LINK,): "reviewed", JUMP_BACK_LINKS: ""}
    assert widget.item_at(_selected_row(widget)).links == JUMP_BACK_LINKS


def test_no_update_after_edit_when_switched_off(after_run, qtbot):
    widget, _, tracks = after_run
    assert not widget.live.isChecked()
    scores = widget.scores
    source, target = widget.item_at(0).links[0]

    UserDeleteEdge(tracks, (source, target))
    qtbot.wait(600)

    assert widget.scores is scores


# ------------------------------------------------------------------ gaps


def test_threshold_finished_without_change_keeps_the_list(after_run, monkeypatch):
    """Editing finished with the threshold unchanged: the list is not rebuilt, and
    the selection stays."""
    widget, _, _ = after_run
    widget.table.selectRow(1)
    rebuilt = []
    monkeypatch.setattr(widget, "update_review_list", lambda **kw: rebuilt.append(kw))
    widget.threshold.setValue(widget.threshold.value())
    widget.threshold.editingFinished.emit()
    assert rebuilt == []
    assert _selected_row(widget) == 1


def test_links_correct_after_the_reviewed_column_was_deleted(after_run, qtbot):
    """qc_reviewed deleted since the scoring (e.g. from the Table): "Links correct"
    adds it again, shows it with a table rebuild, and marks the item."""
    widget, tracks_viewer, tracks = after_run
    tracks.delete_feature(REVIEWED)
    assert REVIEWED not in tracks.features
    updates = _count_updates(tracks_viewer)
    item = widget.item_at(_selected_row(widget))

    widget.correct_button.click()

    assert REVIEWED in tracks.features
    assert all(tracks.get_nodes_attr(list(item.targets), REVIEWED))
    assert len(updates) >= 1
    assert widget.status_at(widget.model.items.index(item)) == "reviewed"


def test_link_values_before_scoring(widget_with_tracks):
    widget, _ = widget_with_tracks
    assert widget._link_values((1, 2)) == "1→2: not scored"


def test_tracks_cleared_after_scoring_empties_the_tab(after_run, qtbot):
    widget, tracks_viewer, _ = after_run
    tracks_viewer.clear_tracks()
    qtbot.wait(10)  # the deferred status refresh

    assert widget.model.rowCount() == 0
    assert widget.position_label.text() == "Score the links to start."
    assert widget.item_label.text() == ""
    for button in (
        widget.previous_button,
        widget.skip_button,
        widget.show_button,
        widget.correct_button,
    ):
        assert not button.isEnabled()
    widget.run_button.click()
    assert widget.status.text() == "Load tracks first."


# --------------------------------------------- invariants of the list and the panel


def _many_jumps_tracks() -> Tracks:
    """Five far apart 2D tracks, each with a jump out and back at frame 2 and one at
    frame 8 (separate items), of a different size per track."""
    graph = create_empty_graph(node_attributes=["pos"], ndim=3)
    nodes, indices, edges = [], [], []
    node_id = 1
    for k in range(5):
        xs = [10.0 + t for t in range(N_FRAMES)]
        xs[2] += 5 + 3 * k
        xs[8] += 12 - 2 * k
        for t, x in enumerate(xs):
            nodes.append({"t": t, "pos": [10.0 + 20 * k, x], "solution": True})
            indices.append(node_id)
            if t > 0:
                edges.append(
                    {"source_id": node_id - 1, "target_id": node_id, "solution": True}
                )
            node_id += 1
    graph.bulk_add_nodes(nodes=nodes, indices=indices)
    graph.bulk_add_edges(edges)
    graph._update_metadata(shape=(N_FRAMES, 120, 100))
    return Tracks(graph=graph, ndim=3, time_attr="t")


def _assert_panel_shows_selection(widget) -> None:
    """The panel describes the selected row's item and where it is in the list."""
    n = widget.model.rowCount()
    row = _selected_row(widget)
    n_open = sum(1 for s in widget.model.status if not s)
    if widget.scores is None:
        assert widget.position_label.text() == "Score the links to start."
        return
    if n == 0:
        assert widget.position_label.text() == NOTHING_LISTED
        assert widget.item_label.text() == ""
        return
    if row is None:
        assert widget.position_label.text() == f"{n_open} of {n} items open."
        assert widget.item_label.text() == ""
        return
    item = widget.item_at(row)
    status = widget.status_at(row) or "open"
    assert widget.position_label.text() == (
        f"Item {row + 1} of {n} ({n_open} open) — {status}"
    )
    text = widget.item_label.text()
    label = SCORE_INFO[item.feature].label
    assert text.startswith(f"<b>{html.escape(label)}: {item.score:.2f}</b>")
    t0, t1 = item.time_range
    assert f"frames {t0}–{t1}" in text
    assert " &amp; ".join(str(t) for t in item.track_ids) in text
    details = widget.details_label.text()
    for link in item.links:
        assert widget._link_values(link) in details
    # the icon rows are about the item's links
    assert [r.link for r in widget.problem_rows if r.link is not None] == list(
        item.links[:8]
    )
    assert widget.correct_button.isEnabled()


def _has_changed_item(widget) -> bool:
    return "link changed" in widget.model.status


def test_panel_matches_the_selection_after_every_change(
    make_napari_viewer, qtbot, monkeypatch
):
    widget, tracks_viewer = _make_widget(
        make_napari_viewer, qtbot, _many_jumps_tracks()
    )
    _pixel_units(widget.session)
    _centred(monkeypatch, tracks_viewer)
    _assert_panel_shows_selection(widget)
    _run(widget, qtbot)
    widget.show_list.setChecked(True)
    assert widget.model.rowCount() >= 8
    _assert_panel_shows_selection(widget)

    for column in range(len(COLUMNS)):
        for order in (Qt.AscendingOrder, Qt.DescendingOrder):
            widget.table.sortByColumn(column, order)
            _assert_panel_shows_selection(widget)
    widget.go_to_next(forward=True)
    _assert_panel_shows_selection(widget)
    widget.links_correct_and_next()
    _assert_panel_shows_selection(widget)
    widget.go_to_next(forward=False)
    _assert_panel_shows_selection(widget)
    widget.table.sortByColumn(_STATUS, Qt.DescendingOrder)
    _assert_panel_shows_selection(widget)
    for value in (5.0, 50.0, 1000.0, 0.0, 3.0):
        _set_threshold(widget, value)
        _assert_panel_shows_selection(widget)
    for index in range(len(KEYS)):
        widget.review_by.setCurrentIndex(index)
        _assert_panel_shows_selection(widget)
    widget.review_by.setCurrentIndex(KEYS.index(STEP_Z))
    widget.update_review_list()
    _assert_panel_shows_selection(widget)
    # a live update after a setting change; the selected (top) item stays listed
    scores = widget.scores
    widget.table.sortByColumn(_SCORE, Qt.DescendingOrder)
    widget.table.selectRow(0)
    selected = widget.item_at(0).links
    widget.session.update_settings(step_floor=0.2)
    _wait_rescored(qtbot, widget, scores)
    _assert_panel_shows_selection(widget)
    row = _selected_row(widget)
    assert row is not None
    assert set(widget.item_at(row).links) & set(selected)
    # an edit: a link of the selected item changes
    item = widget.item_at(row)
    UserDeleteEdge(tracks_viewer.tracks, item.links[0])
    qtbot.waitUntil(lambda: _has_changed_item(widget), timeout=3000)
    _assert_panel_shows_selection(widget)


def test_thresholds_kept_per_score_when_switching_list_by(after_run):
    """Each score keeps its own threshold: switching "List by" back and forth
    shows it again and lists by it."""
    widget, _, _ = after_run
    session = widget.session
    # within each list's range and decimals (ScoreInfo.clamp: whole frames, a
    # shrink for the missed divisions)
    chosen = {
        key: SCORE_INFO[key].clamp(SCORE_INFO[key].threshold + 0.25 * (i + 1))
        for i, key in enumerate(KEYS)
    }
    for key, value in chosen.items():
        widget.review_by.setCurrentIndex(KEYS.index(key))
        _set_threshold(widget, value)
    # a histogram line of a score not shown: the box keeps the shown one
    session.set_threshold(SIZE_Z, 7.5)
    chosen[SIZE_Z] = 7.5
    shown = widget.review_by.currentData()
    assert widget.threshold.value() == pytest.approx(chosen[shown])

    for key in [*reversed(KEYS), *KEYS]:
        widget.review_by.setCurrentIndex(KEYS.index(key))
        assert widget.threshold.value() == pytest.approx(chosen[key])
        assert {k: session.thresholds[k] for k in chosen} == pytest.approx(chosen)
        expected = review_items(widget.snapshot, widget.scores, key, chosen[key])
        assert sorted(i.links for i in widget.model.items) == sorted(
            i.links for i in expected
        )


def test_list_by_relative_step_and_ambiguity(after_run):
    """The new scores are list options with their own thresholds and units; the
    lists hold exactly the links at or above the threshold."""
    widget, _, _ = after_run
    scores = widget.session.scores

    widget.review_by.setCurrentIndex(KEYS.index(REL_STEP))
    assert widget.threshold.value() == pytest.approx(1.0)
    assert widget.threshold.suffix() == " × diameter/frame"
    assert widget.review_by.currentText() == "Relative step"

    widget.review_by.setCurrentIndex(KEYS.index(AMBIGUITY))
    assert widget.threshold.value() == pytest.approx(2.0)
    assert widget.threshold.suffix() == ""
    for threshold in (0.0, 0.05, 2.0):
        widget.threshold.setValue(threshold)
        widget.threshold.editingFinished.emit()
        listed = {
            link
            for r in range(widget.model.rowCount())
            for link in widget.item_at(r).links
        }
        values = scores.values[AMBIGUITY]
        expected = {
            tuple(e)
            for e, v in zip(scores.edges.tolist(), values, strict=True)
            if v >= threshold
        }
        assert listed == expected
