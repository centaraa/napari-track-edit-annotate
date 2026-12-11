"""Tests for the Compare with original... dialog: the original is a small geff
written to tmp_path, the corrected version the tracks loaded in the viewer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
from funtracks.data_model import Tracks
from funtracks.import_export import export_to_geff
from funtracks.user_actions import UserAddEdge, UserDeleteEdge
from funtracks.utils.tracksdata_utils import create_empty_graph
from qtpy.QtWidgets import QFileDialog, QMessageBox, QPushButton, QWidget

from napari_track_edit.application_menus import compare_dialog
from napari_track_edit.application_menus.compare_dialog import (
    SUMMARY_ROWS,
    open_compare_dialog,
)
from napari_track_edit.application_menus.proofreading_session import (
    ProofreadingSession,
)
from napari_track_edit.data_views.views_coordinator.tracks_viewer import TracksViewer
from napari_track_edit.proofreading import TracksSnapshot
from napari_track_edit.proofreading.compare import (
    CORRECTED_KEY,
    REVIEWED_KEY,
    compare,
)
from napari_track_edit.proofreading.storage import (
    END_REVIEWED,
    NODE_REVIEWED,
    START_REVIEWED,
)

N_FRAMES = 6
#: Three straight tracks (2D + time), 5 px per frame: ids 1-6, 11-16, 21-26.
TRACKS = {1: 20.0, 11: 50.0, 21: 80.0}


def _tracks(first_ids=TRACKS, n_space: int = 2) -> Tracks:
    graph = create_empty_graph(node_attributes=["pos"], ndim=n_space + 1)
    nodes, indices, edges = [], [], []
    for first, y in first_ids.items():
        for t in range(N_FRAMES):
            pos = [y, 10.0 + 5.0 * t]
            if n_space == 3:
                pos = [5.0, *pos]
            nodes.append({"t": t, "pos": pos, "solution": True})
            indices.append(first + t)
            if t:
                edges.append(
                    {
                        "source_id": first + t - 1,
                        "target_id": first + t,
                        "solution": True,
                    }
                )
    graph.bulk_add_nodes(nodes=nodes, indices=indices)
    graph.bulk_add_edges(edges)
    graph._update_metadata(shape=(N_FRAMES, *([100] * n_space)))
    return Tracks(graph=graph, ndim=n_space + 1, time_attr="t")


def _write_geff(tracks: Tracks, folder: Path) -> Path:
    export_to_geff(tracks, folder)
    return folder / "tracks.geff"


def _set_flag(tracks: Tracks, key: str, nodes: list[int]) -> None:
    graph = tracks.graph_solution
    graph.add_node_attr_key(key, pl.Boolean, False)
    graph.update_node_attrs(attrs={key: [True] * len(nodes)}, node_ids=nodes)


def _corrected() -> Tracks:
    """The original with 3 -> 4 cut, 13 -> 14 replaced by 3 -> 14, two nodes
    reviewed and three with the legacy corrected flag (one both); the start 4 and
    the end 13 confirmed, and node 26 as a one-node segment."""
    tracks = _tracks()
    for edge in [(3, 4), (13, 14)]:
        UserDeleteEdge(tracks, edge)
    UserAddEdge(tracks, (3, 14))
    _set_flag(tracks, REVIEWED_KEY, [14, 22])
    _set_flag(tracks, CORRECTED_KEY, [22, 23, 24])
    _set_flag(tracks, START_REVIEWED, [4])
    _set_flag(tracks, END_REVIEWED, [13])
    _set_flag(tracks, NODE_REVIEWED, [26])
    return tracks


def _state(tracks: Tracks):
    graph = tracks.graph_solution
    return (
        graph.node_attrs().sort("node_id"),
        sorted(map(tuple, np.asarray(graph.edge_list()).tolist())),
        list(tracks.features),
    )


_SESSIONS: list[ProofreadingSession] = []


@pytest.fixture(autouse=True)
def _close(make_napari_viewer, qtbot):
    yield
    for session in _SESSIONS:
        session.close()
        qtbot.waitUntil(lambda s=session: not s.running, timeout=10000)
    _SESSIONS.clear()


@pytest.fixture
def messages(monkeypatch) -> list[tuple[str, str]]:
    """QMessageBox.warning / information calls, as (kind, text)."""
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


def _pick(monkeypatch, folder) -> list:
    """Make the folder dialog return folder (and record that it was asked)."""
    asked: list = []

    def get_dir(*args, **kwargs):
        asked.append(args)
        return str(folder)

    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(get_dir))
    return asked


def _setup(make_napari_viewer, qtbot, tracks: Tracks | None):
    viewer = make_napari_viewer()
    tracks_viewer = TracksViewer.get_instance(viewer)
    if tracks is not None:
        tracks_viewer.update_tracks(tracks, name="tracks")
    session = ProofreadingSession.get_instance(viewer)
    _SESSIONS.append(session)
    session.user_voxel = [1.0, 1.0, 1.0]
    session.per_frame = False
    session.diameter = 10.0
    parent = QWidget()
    qtbot.addWidget(parent)
    return viewer, session, parent


def _wait(qtbot, parent):
    job = parent._compare_job
    qtbot.waitUntil(lambda: not job.running, timeout=30000)
    return job


# ------------------------------------------------------------------ summary


def test_summary_and_tracks_untouched(
    make_napari_viewer, qtbot, tmp_path, monkeypatch, messages
):
    geff = _write_geff(_tracks(), tmp_path / "original")
    corrected = _corrected()
    viewer, session, parent = _setup(make_napari_viewer, qtbot, corrected)
    before = _state(corrected)
    _pick(monkeypatch, geff)
    open_compare_dialog(parent, viewer, session)
    job = parent._compare_job
    assert job.progress.isVisible() or not job.running
    job = _wait(qtbot, parent)
    assert messages == []
    dialog = job.summary_dialog
    assert dialog is not None and dialog.isVisible()
    qtbot.addWidget(dialog)
    assert not job.progress.isVisible()
    expected = {
        "links_kept": 13,
        "links_removed": 2,
        "links_added": 1,
        "relinked": 1,  # 13 -> 14: 14 got parent 3
        "unlinked": 1,  # 3 -> 4: 4 got no parent
        "removed_endpoint_deleted": 0,
        "nodes_kept": 18,
        "nodes_deleted": 0,
        "nodes_added": 0,
        "division_added": 0,  # 3 lost 4 and got 14: still one child
        "starts_joined": 0,
        "checked_nodes": 4,
        "checked_qc_reviewed": 2,
        "checked_corrected": 3,
        "checked_starts": 1,
        "checked_ends": 1,
        "checked_one_node_segments": 1,
    }
    for key, value in expected.items():
        assert dialog.count(key) == value, key
    # every summary row is shown with a user-facing name
    shown = {e[0] for e in SUMMARY_ROWS if not isinstance(e, str)}
    assert shown == set(dialog.rows)
    for key, row in dialog.rows.items():
        label = dialog.table.item(row, 0).text()
        assert label.strip() and "_" not in label.replace("qc_reviewed", ""), key
    assert "µm" in dialog.info.text() and str(geff) in dialog.info.text()
    assert "Warning" not in dialog.info.text()
    # starts / ends are all of them, not the list's subset: the section says so
    titles = [e for e in SUMMARY_ROWS if isinstance(e, str)]
    assert "All track starts and ends" in titles
    assert (
        "list shows only some" in dialog.table.item(dialog.rows["starts"], 0).toolTip()
    )
    # the loaded tracks are only read
    after = _state(corrected)
    assert after[0].equals(before[0]) and after[1:] == before[1:]
    assert session.tracks is corrected


def test_parent_folder_of_the_geff(
    make_napari_viewer, qtbot, tmp_path, monkeypatch, messages
):
    """Picking the folder that holds the .geff works too."""
    _write_geff(_tracks(), tmp_path / "original")
    viewer, session, parent = _setup(make_napari_viewer, qtbot, _corrected())
    _pick(monkeypatch, tmp_path / "original")
    open_compare_dialog(parent, viewer, session)
    job = _wait(qtbot, parent)
    assert messages == []
    assert job.summary_dialog.count("relinked") == 1
    qtbot.addWidget(job.summary_dialog)


@pytest.mark.parametrize(
    ("chosen", "suffix"), [("CSV (*.csv)", ".csv"), ("", ".parquet")]
)
def test_save_table(
    make_napari_viewer, qtbot, tmp_path, monkeypatch, messages, chosen, suffix
):
    geff = _write_geff(_tracks(), tmp_path / "original")
    viewer, session, parent = _setup(make_napari_viewer, qtbot, _corrected())
    _pick(monkeypatch, geff)
    open_compare_dialog(parent, viewer, session)
    dialog = _wait(qtbot, parent).summary_dialog
    qtbot.addWidget(dialog)
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *a, **k: (str(tmp_path / "out" / "labels"), chosen)),
    )
    (tmp_path / "out").mkdir()
    dialog.save_button.click()
    links_path = tmp_path / "out" / f"labels_links{suffix}"
    nodes_path = tmp_path / "out" / f"labels_nodes{suffix}"
    assert dialog.saved == (links_path, nodes_path)
    read = pd.read_csv if suffix == ".csv" else pd.read_parquet
    links, nodes = read(links_path), read(nodes_path)
    assert links.loc[links["unlinked"], ["source", "target"]].values.tolist() == [
        [3, 4]
    ]
    assert links.loc[links["relinked"], ["source", "target"]].values.tolist() == [
        [13, 14]
    ]
    assert set(nodes.loc[nodes["checked"], "node_id"]) == {14, 22, 23, 24}
    assert set(nodes.loc[nodes["checked_start"], "node_id"]) == {4}
    assert set(nodes.loc[nodes["checked_end"], "node_id"]) == {13}
    assert set(nodes.loc[nodes["checked_node"], "node_id"]) == {26}
    assert messages and messages[-1][0] == "information"


def test_save_cancelled(make_napari_viewer, qtbot, tmp_path, monkeypatch, messages):
    geff = _write_geff(_tracks(), tmp_path / "original")
    viewer, session, parent = _setup(make_napari_viewer, qtbot, _corrected())
    _pick(monkeypatch, geff)
    open_compare_dialog(parent, viewer, session)
    dialog = _wait(qtbot, parent).summary_dialog
    qtbot.addWidget(dialog)
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: ("", ""))
    )
    assert dialog.save_table() is None and dialog.saved is None
    assert messages == []


# ------------------------------------------------------------------ errors


def test_no_tracks_loaded(make_napari_viewer, qtbot, monkeypatch, messages):
    viewer, session, parent = _setup(make_napari_viewer, qtbot, None)
    asked = _pick(monkeypatch, "unused")
    open_compare_dialog(parent, viewer, session)
    assert asked == []
    assert messages == [("information", "Load the corrected tracks first.")]


def test_folder_dialog_cancelled(make_napari_viewer, qtbot, monkeypatch, messages):
    viewer, session, parent = _setup(make_napari_viewer, qtbot, _corrected())
    _pick(monkeypatch, "")
    open_compare_dialog(parent, viewer, session)
    assert getattr(parent, "_compare_job", None) is None
    assert messages == []


def test_not_a_geff(make_napari_viewer, qtbot, tmp_path, monkeypatch, messages):
    (tmp_path / "empty").mkdir()
    viewer, session, parent = _setup(make_napari_viewer, qtbot, _corrected())
    _pick(monkeypatch, tmp_path / "empty")
    open_compare_dialog(parent, viewer, session)
    assert getattr(parent, "_compare_job", None) is None
    assert len(messages) == 1 and messages[0][0] == "warning"
    assert "is not a geff" in messages[0][1]


@pytest.mark.parametrize(
    ("original", "error"),
    [
        (lambda: _tracks(n_space=3), "3D + time and the loaded tracks are 2D"),
        (lambda: _tracks({101: 20.0, 111: 50.0}), "no node id in common"),
    ],
    ids=["dimensions", "no_shared_ids"],
)
def test_cannot_compare(
    make_napari_viewer, qtbot, tmp_path, monkeypatch, messages, original, error
):
    geff = _write_geff(original(), tmp_path / "original")
    corrected = _corrected()
    viewer, session, parent = _setup(make_napari_viewer, qtbot, corrected)
    before = _state(corrected)
    _pick(monkeypatch, geff)
    open_compare_dialog(parent, viewer, session)
    job = _wait(qtbot, parent)
    assert job.summary_dialog is None
    assert len(messages) == 1 and messages[0][0] == "warning"
    assert error in messages[0][1]
    assert not job.progress.isVisible()
    after = _state(corrected)
    assert after[0].equals(before[0]) and after[1:] == before[1:]


def test_cancel(make_napari_viewer, qtbot, tmp_path, monkeypatch, messages):
    """Cancel while loading: no summary and no message; a new comparison can start."""
    geff = _write_geff(_tracks(), tmp_path / "original")
    viewer, session, parent = _setup(make_napari_viewer, qtbot, _corrected())
    _pick(monkeypatch, geff)
    open_compare_dialog(parent, viewer, session)
    job = parent._compare_job
    job.progress.findChild(QPushButton).click()  # Cancel
    assert job.cancelled and not job.progress.isVisible()
    job = _wait(qtbot, parent)
    assert job.summary_dialog is None and messages == []
    open_compare_dialog(parent, viewer, session)
    again = _wait(qtbot, parent)
    assert again is not job and again.summary_dialog is not None
    qtbot.addWidget(again.summary_dialog)


def test_second_open_while_running_shows_progress(
    make_napari_viewer, qtbot, tmp_path, monkeypatch, messages
):
    geff = _write_geff(_tracks(), tmp_path / "original")
    viewer, session, parent = _setup(make_napari_viewer, qtbot, _corrected())
    asked = _pick(monkeypatch, geff)
    open_compare_dialog(parent, viewer, session)
    job = parent._compare_job
    if job.running:
        open_compare_dialog(parent, viewer, session)
        assert parent._compare_job is job and len(asked) == 1
    job = _wait(qtbot, parent)
    qtbot.addWidget(job.summary_dialog)


def test_unexpected_error_is_shown(
    make_napari_viewer, qtbot, tmp_path, monkeypatch, messages
):
    geff = _write_geff(_tracks(), tmp_path / "original")
    viewer, session, parent = _setup(make_napari_viewer, qtbot, _corrected())
    _pick(monkeypatch, geff)

    def broken(*args, **kwargs):
        raise OSError("network drive gone")

    monkeypatch.setattr(compare_dialog, "load_original", broken)
    open_compare_dialog(parent, viewer, session)
    _wait(qtbot, parent)
    assert len(messages) == 1 and messages[0][0] == "warning"
    assert "OSError: network drive gone" in messages[0][1]


def test_summary_shows_the_warnings(qtbot, tmp_path):
    """Node ids in other frames: the warning is shown above the counts."""
    original = TracksSnapshot.from_tracks(_tracks())
    shifted = TracksSnapshot.from_tracks(_tracks({1: 20.0, 11: 50.0, 20: 80.0}))
    with pytest.warns(UserWarning, match="different frames"):
        result = compare(original, shifted, features=False)
    assert len(result.warnings) == 1
    dialog = compare_dialog.CompareSummaryDialog(
        result, tmp_path / "x.geff", (1.0, 1.0)
    )
    qtbot.addWidget(dialog)
    text = dialog.info.text()
    assert "Warning: 5 node ids are in different frames" in text
