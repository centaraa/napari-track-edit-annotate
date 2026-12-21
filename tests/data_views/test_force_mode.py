"""Force mode ("Yes, always") has one owner, the TracksViewer: it is switched with
set_force, announced with force_changed, and every forced edit is reported.

The drags that force a paint or a point are in test_paint_force_drag.py.
"""

import re
from pathlib import Path

import pytest
from funtracks.user_actions import UserAddNode

import napari_track_edit
from napari_track_edit.data_views.views_coordinator import tracks_viewer as tv_module
from napari_track_edit.data_views.views_coordinator.force_report import (
    describe_forced_edit,
)
from napari_track_edit.data_views.views_coordinator.tracks_viewer import (
    FORCE_ASKS_FOR_DIVISIONS_TEXT,
    FORCE_OFF_TEXT,
    FORCE_ON_TEXT,
    TracksViewer,
)
from napari_track_edit.data_views.views_coordinator.user_dialogs import (
    FORCE_ALWAYS_TEXT,
    confirm_force_operation,
)

UNASKED = " Forced without asking: 'Stop forcing' in the Editing widget."


@pytest.fixture(autouse=True)
def clear_viewer_layers(viewer):
    yield
    viewer.layers.clear()


@pytest.fixture
def notifications(monkeypatch):
    shown = {"info": [], "warning": []}
    monkeypatch.setattr(tv_module, "show_info", shown["info"].append)
    monkeypatch.setattr(tv_module, "show_warning", shown["warning"].append)
    return shown


class _Confirm:
    """Stands in for confirm_force_operation in tracks_viewer."""

    def __init__(self, monkeypatch, answer):
        self.answer = answer
        self.messages = []
        monkeypatch.setattr(tv_module, "confirm_force_operation", self)

    def __call__(self, message):
        self.messages.append(message)
        return self.answer


def _select(tracks_viewer, click_node, nodes):
    tracks_viewer.selected_nodes.reset()
    for i, node in enumerate(nodes):
        click_node(tracks_viewer, node, append=i > 0)


def test_force_state_has_one_owner(viewer, notifications):
    """set_force switches it, force_changed tells, the property setter goes through
    set_force, and switching off also drops division links."""

    tracks_viewer = TracksViewer.get_instance(viewer)
    assert tracks_viewer.force is False  # every session starts asking
    assert tracks_viewer.force_division_links is False
    emitted = []
    tracks_viewer.force_changed.connect(emitted.append)

    tracks_viewer.set_force(True)
    assert (tracks_viewer.force, tracks_viewer.force_division_links) == (True, False)
    tracks_viewer.set_force(True)  # no change, no signal
    tracks_viewer.set_force(True, division_links=True)
    assert tracks_viewer.force_division_links
    tracks_viewer.force = False  # the old attribute still works, through set_force
    assert (tracks_viewer.force, tracks_viewer.force_division_links) == (False, False)
    tracks_viewer.set_force(False, division_links=True)  # never without force
    assert tracks_viewer.force_division_links is False

    assert emitted == [True, True, False]
    assert notifications["info"] == [FORCE_ON_TEXT, FORCE_OFF_TEXT]


def test_no_call_site_reads_or_sets_force_directly():
    """Every forced edit goes through TracksViewer.force_edit: no call site passes
    force=...force (which would force silently) or assigns the force attribute."""

    package = Path(napari_track_edit.__file__).parent
    passes_force = re.compile(r"force\s*=\s*self(\.tracks_viewer)?\.force\b")
    assigns_force = re.compile(r"\.force\s*=(?!=)")
    offenders = []
    for path in package.rglob("*.py"):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            if passes_force.search(line) or assigns_force.search(line):
                offenders.append(f"{path.name}:{number + 1}: {line.strip()}")
    assert offenders == []


def test_dialog_says_how_long_always_lasts(qtbot, monkeypatch):
    from qtpy.QtWidgets import QMessageBox

    seen = {}

    def fake_exec(self):
        seen["informative"] = self.informativeText()
        seen["tooltip"] = self.buttons()[1].toolTip()
        self._clicked = self.buttons()[1]
        return 0

    monkeypatch.setattr(QMessageBox, "exec_", fake_exec)
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda self: self._clicked)
    confirm_force_operation("conflict")
    assert "until you click 'Stop forcing' in the Editing widget" in FORCE_ALWAYS_TEXT
    assert "restart napari" in FORCE_ALWAYS_TEXT
    assert seen["informative"] == FORCE_ALWAYS_TEXT


def test_relink_is_forced_without_asking_and_reported(
    viewer, solution_tracks_2d, monkeypatch, notifications, click_node
):
    """Connecting 2 -> 4 conflicts with the link 3 -> 4 (cell 3 does not divide). In
    force mode that is forced without a question, and reported as an info."""

    tracks_viewer = TracksViewer.get_instance(viewer)
    tracks_viewer.update_tracks(tracks=solution_tracks_2d, name="test")
    tracks_viewer.set_force(True)
    confirm = _Confirm(monkeypatch, (False, False))
    reported = []
    tracks_viewer.forced_edit_reported.connect(reported.append)
    notifications["info"].clear()

    _select(tracks_viewer, click_node, [2, 4])
    tracks_viewer.connect_nodes()

    tracks = tracks_viewer.tracks
    assert confirm.messages == []
    assert tracks.graph_solution.has_edge(2, 4)
    assert not tracks.graph_solution.has_edge(3, 4)
    text = (
        "Forced: deleted the link 3 → 4 (cell 4 now follows cell 2). Press Z (Undo) "
        "to undo it."
    )
    assert [r.text for r in reported] == [text]
    assert reported[0].deleted_division_links == ()
    assert notifications["info"] == [text + UNASKED]
    assert notifications["warning"] == []


def test_connect_asks_again_before_deleting_division_links(
    viewer, solution_tracks_2d, monkeypatch, notifications, click_node
):
    """Connecting 1 -> 4 deletes the link 3 -> 4 and both division links of cell 1.
    Force mode switched on deliberately does not cover division links: it asks."""

    tracks_viewer = TracksViewer.get_instance(viewer)
    tracks_viewer.update_tracks(tracks=solution_tracks_2d, name="test")
    tracks_viewer.set_force(True)
    confirm = _Confirm(monkeypatch, (True, False))
    notifications["info"].clear()

    _select(tracks_viewer, click_node, [1, 4])
    tracks_viewer.connect_nodes()

    tracks = tracks_viewer.tracks
    assert len(confirm.messages) == 1
    assert confirm.messages[0].endswith(FORCE_ASKS_FOR_DIVISIONS_TEXT)
    assert tracks.graph_solution.has_edge(1, 4)
    track_2, track_3 = tracks.get_track_id(2), tracks.get_track_id(3)
    report = tracks_viewer.last_forced_edit
    assert report.text == (
        "Forced: deleted the link 3 → 4 (cell 4 now follows cell 1); the division "
        f"links 1 → 2 and 1 → 3 (cell 1 no longer divides; track {track_2} now starts "
        f"at cell 2 in frame 1; track {track_3} now starts at cell 3 in frame 1). "
        "Press Z (Undo) to undo it."
    )
    assert report.deleted_division_links == ((1, 2), (1, 3))
    assert notifications["info"] == [report.text]  # asked: an info
    assert tracks_viewer.force and not tracks_viewer.force_division_links


def test_yes_always_on_a_relink_does_not_cover_division_links(
    viewer, solution_tracks_2d, monkeypatch, notifications, click_node
):
    tracks_viewer = TracksViewer.get_instance(viewer)
    tracks_viewer.update_tracks(tracks=solution_tracks_2d, name="test")
    _Confirm(monkeypatch, (True, True))

    _select(tracks_viewer, click_node, [2, 4])
    tracks_viewer.connect_nodes()

    assert tracks_viewer.force
    assert not tracks_viewer.force_division_links
    assert notifications["info"][0] == FORCE_ON_TEXT
    assert notifications["info"][1].startswith("Forced: deleted the link 3 → 4")


def test_upstream_division_report(solution_tracks_2d_without_segmentation):
    """A new cell of track 1 in frame 2 (track 1 divides in frame 0): forcing deletes
    both division links of cell 1."""

    tracks = solution_tracks_2d_without_segmentation
    features = tracks.features
    node = tracks.get_next_node_id()
    action = UserAddNode(
        tracks,
        node=node,
        attributes={
            features.time_key: 2,
            features.tracklet_key: 1,
            features.position_key: [10.0, 10.0],
        },
        force=True,
    )
    report = describe_forced_edit(tracks, action)
    track_2, track_3 = tracks.get_track_id(2), tracks.get_track_id(3)
    assert report.text == (
        "Forced: deleted the division links 1 → 2 and 1 → 3 (cell 1 no longer "
        f"divides; track {track_2} now starts at cell 2 in frame 1; track {track_3} "
        "now starts at cell 3 in frame 1). Press Z (Undo) to undo it."
    )
    assert tracks.successors(1) == [node]
    assert report.deleted_division_links == ((1, 2), (1, 3))
