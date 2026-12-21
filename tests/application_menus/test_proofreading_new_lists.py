"""GUI tests of the Proofreading tab's lists built per division, cascade, segment or
node (Daughters too close, Suspicious divisions, Track starts and ends, ...): the
"List by" options, the comparison shown with the threshold, the item panel's note,
"Links correct" on node-level items, and the status after edits and undo.

Scene (2D, 11 frames, voxel size 1, a nucleus diameter of 10 px everywhere):

- four corner tracks over all frames, so that the border box is 0..100 in y and x;
- track S: starts in frame 5 in the middle (nodes 200-205), a track start in
  mid-movie of a 6-frame segment;
- track M: frames 0-4 at (50, 20) (nodes 300-304), divides into daughters 400-405
  and 500-505 at (52, 20) and (48, 20): 4 px = 0.4 diameters apart.
"""

from __future__ import annotations

import pytest
from funtracks.data_model import Tracks
from funtracks.user_actions import UserAddEdge, UserDeleteNodes
from funtracks.utils.tracksdata_utils import create_empty_graph

from napari_track_edit.application_menus.proofreading_session import (
    LIST_KEYS,
    SCORE_INFO,
    ProofreadingSession,
)
from napari_track_edit.application_menus.proofreading_widget import (
    DELETED_STATUS,
    LINKED_STATUS,
    REVIEWED_STATUS,
    ProofreadingWidget,
)
from napari_track_edit.data_views.views_coordinator.tracks_viewer import TracksViewer
from napari_track_edit.proofreading.divisions import DIV_SEP_MIN, SKIP
from napari_track_edit.proofreading.review import LIFECYCLE, SUSPICIOUS
from napari_track_edit.proofreading.scores import SIZE_VS_SEGMENT
from napari_track_edit.proofreading.storage import REVIEWED, START_REVIEWED

N_FRAMES = 11
START = 200  # first node of track S
MOTHER = 304  # the dividing node of track M
DAUGHTERS = (400, 500)


def _tracks() -> Tracks:
    graph = create_empty_graph(node_attributes=["pos"], ndim=3)
    nodes, indices, edges = [], [], []

    def chain(first: int, t0: int, t1: int, pos, parent=None) -> None:
        for k, t in enumerate(range(t0, t1 + 1)):
            nodes.append({"t": t, "pos": [float(p) for p in pos], "solution": True})
            indices.append(first + k)
            source = parent if k == 0 else first + k - 1
            if source is not None:
                edges.append(
                    {"source_id": source, "target_id": first + k, "solution": True}
                )

    for k, pos in enumerate([(0, 0), (0, 100), (100, 0), (100, 100)]):
        chain(1 + 20 * k, 0, N_FRAMES - 1, pos)
    chain(START, 5, N_FRAMES - 1, (50, 50))
    chain(300, 0, 4, (50, 20))
    chain(DAUGHTERS[0], 5, N_FRAMES - 1, (52, 20), parent=MOTHER)
    chain(DAUGHTERS[1], 5, N_FRAMES - 1, (48, 20), parent=MOTHER)
    graph.bulk_add_nodes(nodes=nodes, indices=indices)
    graph.bulk_add_edges(edges)
    graph._update_metadata(shape=(N_FRAMES, 100, 100))
    return Tracks(graph=graph, ndim=3, time_attr="t")


_SESSIONS: list[ProofreadingSession] = []


@pytest.fixture(autouse=True)
def _close_sessions(make_napari_viewer, qtbot):
    yield
    for session in _SESSIONS:
        session.close()
        qtbot.waitUntil(lambda s=session: not s.running, timeout=10000)
    _SESSIONS.clear()


@pytest.fixture
def scored(make_napari_viewer, qtbot):
    viewer = make_napari_viewer()
    tracks_viewer = TracksViewer.get_instance(viewer)
    tracks_viewer.update_tracks(_tracks(), name="tracks")
    widget = ProofreadingWidget(viewer)
    _SESSIONS.append(widget.session)
    widget.live.setChecked(False)
    qtbot.addWidget(widget)
    session = widget.session
    for i in range(3):
        session.set_voxel(i, 1.0)
    session.set_option("per_frame", False)
    session.set_option("diameter", 10.0)
    widget.run()
    qtbot.waitUntil(lambda: not widget.running, timeout=10000)
    return widget, tracks_viewer.tracks


def _list_by(widget, key: str) -> None:
    widget.review_by.setCurrentIndex(widget.review_by.findData(key))


def _status(widget) -> list[str]:
    return [widget.status_at(row) for row in range(widget.model.rowCount())]


def _wait_status(qtbot, widget, expected: list[str]) -> None:
    qtbot.waitUntil(lambda: _status(widget) == expected, timeout=3000)


def test_list_by_offers_the_listed_options_only(scored):
    widget, _ = scored
    keys = [widget.review_by.itemData(i) for i in range(widget.review_by.count())]
    assert keys == list(LIST_KEYS)
    for key in (LIFECYCLE, SUSPICIOUS, DIV_SEP_MIN):
        assert key in keys
    for key in (SIZE_VS_SEGMENT, SKIP):
        assert key not in keys
        assert not SCORE_INFO[key].listed


@pytest.mark.parametrize(
    ("key", "text"),
    [(DIV_SEP_MIN, "below"), (LIFECYCLE, "at least"), (SKIP, None)],
)
def test_threshold_label_says_the_direction(scored, key, text):
    widget, _ = scored
    if text is None:
        assert widget.review_by.findData(key) == -1
        return
    _list_by(widget, key)
    assert widget.threshold_label.text() == text
    assert widget.threshold.value() == pytest.approx(SCORE_INFO[key].threshold)


def test_track_start_item(scored, qtbot):
    widget, tracks = scored
    _list_by(widget, LIFECYCLE)
    assert widget.model.rowCount() == 1
    item = widget.item_at(0)
    assert (item.node, item.kind, item.links) == (START, "start", ())
    assert item.score == 6.0
    # the panel names the item and shows its note
    assert widget.position_label.text() == "Item 1 of 1 (1 open) — open"
    panel = widget.item_label.text()
    assert "Track starts and ends: 6.00" in panel
    assert "start of a 6-frame segment; no candidate parents nearby" in panel
    assert f"Start node {START}" in panel
    # its icon: the track starting at the node, no candidate parent
    (start,) = widget.icon_labels
    assert (start.problem.kind, start.problem.value_text) == ("start", "none")
    assert start.toolTip().startswith(
        "Start: track start in mid-movie: Start of a 6-frame"
    )
    # Node correct: the start is marked reviewed (qc_start_reviewed), not the
    # node's incoming link (qc_reviewed)
    assert widget.correct_button.text() == "Node correct ✓ — next"
    widget.links_correct_and_next()
    assert tracks.get_node_attr(START, START_REVIEWED) is True
    assert not tracks.get_node_attr(START, REVIEWED)
    assert _status(widget) == [REVIEWED_STATUS]


def test_track_start_status_after_edits_and_undo(scored, qtbot):
    widget, tracks = scored
    _list_by(widget, LIFECYCLE)
    assert _status(widget) == [""]
    # the start gets a parent (the corner track's node in frame 4 now divides)
    UserAddEdge(tracks, (5, START))
    _wait_status(qtbot, widget, [LINKED_STATUS])
    assert tracks.undo()
    _wait_status(qtbot, widget, [""])
    UserDeleteNodes(tracks, [START])
    _wait_status(qtbot, widget, [DELETED_STATUS])
    assert tracks.undo()
    _wait_status(qtbot, widget, [""])
    # Skip / Previous / Show keep working on a node-level item
    widget.go_to_next(forward=True)
    widget.go_to_next(forward=False)
    widget.show_current()
    assert widget.item_at(0).node == START


def test_daughters_too_close_item(scored, qtbot):
    widget, tracks = scored
    _list_by(widget, DIV_SEP_MIN)
    assert widget.model.rowCount() == 1
    item = widget.item_at(0)
    assert item.links == ((MOTHER, DAUGHTERS[0]), (MOTHER, DAUGHTERS[1]))
    assert item.score == pytest.approx(0.4)
    assert "Daughters too close: 0.40" in widget.item_label.text()
    assert "division: daughters 0.40–0.40 × diameter apart" in (
        widget.details_label.text()
    )
    # the division's own icon: the daughters that far apart, outlined
    (sep,) = [i.problem for i in widget.icon_labels if i.problem.kind == "div_sep"]
    assert (sep.value_text, sep.primary, sep.severity) == ("0.40 d", True, 2)
    assert widget.problem_rows[0].label == f"Division of {MOTHER}"
    widget.links_correct_and_next()
    assert tracks.get_node_attr(DAUGHTERS[0], REVIEWED) is True
    assert tracks.get_node_attr(DAUGHTERS[1], REVIEWED) is True
    assert _status(widget) == [REVIEWED_STATUS]


def test_suspicious_division_note_names_the_rule(scored):
    widget, _ = scored
    _list_by(widget, SUSPICIOUS)
    assert widget.model.rowCount() == 1
    item = widget.item_at(0)
    assert item.note.startswith("daughters 0.40 × diameter apart (below 0.75)")
    assert "daughters 0.40 × diameter apart" in widget.item_label.text()
    # a review setting lists again, without scoring again
    scores = widget.session.scores
    widget.session.update_review_settings(suspicious_sep_min=0.3)
    assert widget.session.scores is scores
    assert widget.model.rowCount() == 0


def test_node_and_link_items_keep_their_progress(scored, qtbot):
    """A reviewed node-level item stays listed when the list is built again."""
    widget, _ = scored
    _list_by(widget, LIFECYCLE)
    widget.links_correct_and_next()
    widget.update_review_list(keep_progress=True)
    assert widget.model.rowCount() == 1
    assert _status(widget) == [REVIEWED_STATUS]
