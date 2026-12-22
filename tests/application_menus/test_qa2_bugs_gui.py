"""QA round 2 (bug hunter): reproduced bugs of the Proofreading tab, as regression tests.

Each test reproduced a bug found in QA round 2; all of them are fixed, so these are
now regression tests.

Scene (2D, 11 frames, voxel size 1, whole-movie diameter 10 px, per-frame diameters
off), nodes with an ``area`` feature (100 px, 400 px for the blob):

- four corner tracks over all frames (ids 1-11, 21-31, 41-51, 61-71), so that the
  border box is 0..100 in y and x;
- ROOT (node 100): a track start in frame 3 in the middle, four times the size of
  the other nuclei, that divides right away into two daughter chains
  (200-206 and 300-306, frames 4-10): ROOT is a segment of its own, without links
  (its division links belong to the daughters' segments);
- track E (nodes 500-505, frames 0-5 at (50, 80)): ends in mid-movie (frame 5);
- LONE (node 700): a single node in frame 5 at (50, 20), both a track start and a
  track end (listed with a shortest segment of 1 frame).
"""

from __future__ import annotations

import pytest
from funtracks.data_model import Tracks
from funtracks.utils.tracksdata_utils import create_empty_graph

from napari_track_edit.application_menus.proofreading_session import (
    ProofreadingSession,
)
from napari_track_edit.application_menus.proofreading_widget import (
    REVIEWED_STATUS,
    ProofreadingWidget,
)
from napari_track_edit.data_views.views_coordinator.tracks_viewer import TracksViewer
from napari_track_edit.proofreading.compare import compare
from napari_track_edit.proofreading.review import LIFECYCLE
from napari_track_edit.proofreading.scores import TRACK_SIZE

N_FRAMES = 11
ROOT = 100
DAUGHTERS = (200, 300)
END_FIRST = 500
END_NODE = 505  # last node of track E (frame 5)
LONE = 700


def _tracks() -> Tracks:
    graph = create_empty_graph(node_attributes=["pos", "area"], ndim=3)
    nodes, indices, edges = [], [], []

    def chain(first, t0, t1, pos, area=100.0, parent=None):
        for k, t in enumerate(range(t0, t1 + 1)):
            nodes.append(
                {
                    "t": t,
                    "pos": [float(p) for p in pos],
                    "area": float(area),
                    "solution": True,
                }
            )
            indices.append(first + k)
            source = parent if k == 0 else first + k - 1
            if source is not None:
                edges.append(
                    {"source_id": source, "target_id": first + k, "solution": True}
                )

    for k, pos in enumerate([(0, 0), (0, 100), (100, 0), (100, 100)]):
        chain(1 + 20 * k, 0, N_FRAMES - 1, pos)
    chain(ROOT, 3, 3, (50, 50), area=400.0)
    chain(DAUGHTERS[0], 4, N_FRAMES - 1, (50, 45), parent=ROOT)
    chain(DAUGHTERS[1], 4, N_FRAMES - 1, (50, 55), parent=ROOT)
    chain(END_FIRST, 0, 5, (50, 80))
    chain(LONE, 5, 5, (50, 20))
    graph.bulk_add_nodes(nodes=nodes, indices=indices)
    graph.bulk_add_edges(edges)
    graph._update_metadata(shape=(N_FRAMES, 100, 100))
    tracks = Tracks(graph=graph, ndim=3, time_attr="t")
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


def _list_by(widget, key: str, threshold: float | None = None) -> None:
    widget.review_by.setCurrentIndex(widget.review_by.findData(key))
    if threshold is not None:
        widget.threshold.setValue(threshold)
        widget._on_threshold_edited()


def _status(widget) -> list[str]:
    return [widget.status_at(row) for row in range(widget.model.rowCount())]


def test_segment_item_of_a_dividing_root_starts_open(scored):
    """ "Segment size": the blob ROOT (a segment of one node, 4x the size of its
    frame's nuclei) is listed as a node-level item. Nothing was edited, so the item
    must be open; it shows "linked" because the status of a one-node segment item
    is "open while the node has no link at all", and ROOT has its two division
    links (proofreading_widget._node_item_state: ``start and end``). "Next to fix"
    therefore skips it, and it can never be marked reviewed."""
    widget, _ = scored
    _list_by(widget, TRACK_SIZE)
    items = [widget.item_at(row) for row in range(widget.model.rowCount())]
    assert [(item.node, item.kind) for item in items] == [(ROOT, "segment")]
    assert _status(widget) == [""]


def test_reviewing_a_track_end_does_not_review_its_incoming_link(scored):
    """ "Track starts and ends": "Links correct" on the end of track E writes
    qc_reviewed on the end node, which is also where the review of the node's
    incoming link is stored (storage: "qc_reviewed: a person looked at the node's
    incoming link"). The link 504 -> 505 was never looked at, but compare.py then
    counts it as "checked" (ground truth for training), and a list item holding
    only that link shows it as reviewed."""
    widget, tracks = scored
    _list_by(widget, LIFECYCLE)
    rows = [
        row
        for row in range(widget.model.rowCount())
        if widget.item_at(row).node == END_NODE
    ]
    assert len(rows) == 1
    assert widget.item_at(rows[0]).kind == "end"
    widget.table.selectRow(rows[0])
    widget.links_correct_and_next()
    links = compare(widget.session.snapshot, tracks, features=False).links
    row = links[(links["source"] == END_NODE - 1) & (links["target"] == END_NODE)]
    assert len(row) == 1
    assert not row["checked"].iloc[0]


def test_reviewing_a_track_start_does_not_review_the_same_nodes_end(scored):
    """ "Track starts and ends" with a shortest segment of 1 frame: LONE is listed
    twice, as a start and as an end (two items, told apart by ReviewItem.units).
    "Links correct" on the start item marks the end item reviewed as well, as both
    store "reviewed" in qc_reviewed of the same node (ReviewItem.review_nodes);
    the end was never looked at, and "Next to fix" skips it."""
    widget, _ = scored
    _list_by(widget, LIFECYCLE, 1.0)
    rows = {
        widget.item_at(row).kind: row
        for row in range(widget.model.rowCount())
        if widget.item_at(row).node == LONE
    }
    assert set(rows) == {"start", "end"}
    widget.table.selectRow(rows["start"])
    widget.links_correct_and_next()
    rows = {
        widget.item_at(row).kind: row
        for row in range(widget.model.rowCount())
        if widget.item_at(row).node == LONE
    }
    assert widget.status_at(rows["start"]) == REVIEWED_STATUS
    assert widget.status_at(rows["end"]) == ""
