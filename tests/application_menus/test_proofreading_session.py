"""Tests for ProofreadingSession: the proofreading settings, scoring and latest scores
of one viewer, shared by the Proofreading and Proofreading settings tabs.

The tabs are tested in test_proofreading_widget.py and
test_proofreading_settings_widget.py; here the session is used on its own.
"""

from __future__ import annotations

import math
import threading

import numpy as np
import pytest
from funtracks.data_model import Tracks
from funtracks.user_actions import UserDeleteEdge
from funtracks.utils.tracksdata_utils import create_empty_graph

from napari_track_edit.application_menus import proofreading_session
from napari_track_edit.application_menus.proofreading_session import (
    DEFAULT_VOXEL_SIZE,
    LIST_KEYS,
    SCORE_INFO,
    ProofreadingSession,
)
from napari_track_edit.data_views.views_coordinator.tracks_viewer import TracksViewer
from napari_track_edit.proofreading import ScoreSettings, ScoringStopped, TracksSnapshot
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
    LIFECYCLE,
    MISSED_DIVISION,
    SUSPICIOUS,
    direction_of,
)
from napari_track_edit.proofreading.scores import (
    AMBIGUITY,
    FEATURES,
    MAD_TO_SD,
    REL_STEP,
    REL_STEP_Z,
    SCORE,
    SIZE_RATIO,
    SIZE_VS_SEGMENT,
    SIZE_Z,
    STEP,
    STEP_Z,
    SWAP,
    TRACK_SIZE,
)
from napari_track_edit.proofreading.storage import NODE_FEATURES, PARENT0, node_key

N_FRAMES = 11
JUMP_BACK_XS = [10, 11, 12, 13, 14, 34, 16, 17, 18, 19, 20]
STEP_XS = [10, 11, 12, 13, 14, 45, 46, 47, 48, 49, 50]
STEP_LINK = (16, 17)
STEP_Z_STEP = 30 / (MAD_TO_SD * 0.5)
N_LINKS = 20


def _tracks_with_jumps(scale=None) -> Tracks:
    """2D tracks: a jump out and back (nodes 1-11) and a 31 px step (nodes 12-22)."""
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


def _add_num_pixels(tracks: Tracks, values) -> None:
    """Give every node a num_pixels feature: one value for all, or per frame."""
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
    if callable(values):
        column = [values(tracks.get_time(n)) for n in nodes]
    else:
        column = [values] * len(nodes)
    tracks._set_nodes_attrs(nodes, {"num_pixels": column})


_SESSIONS: list[ProofreadingSession] = []


@pytest.fixture(autouse=True)
def _close_sessions(make_napari_viewer, qtbot):
    """Stop the sessions' background scoring after a test, before its viewers go."""
    yield
    for session in _SESSIONS:
        session.close()
        qtbot.waitUntil(lambda s=session: not s.running, timeout=10000)
    _SESSIONS.clear()


def _session(make_napari_viewer, tracks: Tracks | None = None, live=False):
    viewer = make_napari_viewer()
    tracks_viewer = TracksViewer.get_instance(viewer)
    if tracks is not None:
        tracks_viewer.update_tracks(tracks, name="tracks")
    session = ProofreadingSession.get_instance(viewer)
    _SESSIONS.append(session)
    session.live = live
    return session


def _pixel_units(session: ProofreadingSession) -> None:
    """Voxel size 1 and a diameter of 10 px everywhere: distances in pixels."""
    session.user_voxel = [1.0, 1.0, 1.0]
    session.per_frame = False
    session.diameter = 10.0


@pytest.fixture
def session(make_napari_viewer):
    session = _session(make_napari_viewer, _tracks_with_jumps())
    _pixel_units(session)
    return session


def _run(session, qtbot, live=False) -> None:
    session.run(live=live)
    qtbot.waitUntil(lambda: not session.running, timeout=10000)


@pytest.fixture
def scored(session, qtbot):
    _run(session, qtbot)
    assert session.scores is not None
    return session


def _record(signal) -> list:
    calls: list = []
    signal.connect(lambda *args: calls.append(args))
    return calls


def _wait_rescored(qtbot, session, scores) -> None:
    qtbot.waitUntil(
        lambda: session.scores is not scores and not session.running, timeout=10000
    )


# ------------------------------------------------------------------ instance


def test_score_info():
    # the "List by" options, in order
    assert list(LIST_KEYS) == [
        SCORE,
        STEP_Z,
        STEP,
        SIZE_Z,
        SIZE_RATIO,
        SWAP,
        REL_STEP_Z,
        REL_STEP,
        AMBIGUITY,
        TRACK_SIZE,
        LIFECYCLE,
        SUSPICIOUS,
        DIV_SEP_MIN,
        DIV_SIZE_SUM,
        CASCADE,
        MISSED_DIVISION,
    ]
    # every link feature has an entry (a histogram); the lists that are not one
    # score per link have none
    lists_only = {LIFECYCLE, SUSPICIOUS, CASCADE, MISSED_DIVISION}
    assert set(SCORE_INFO) == set(FEATURES) | lists_only
    assert {k for k, info in SCORE_INFO.items() if not info.listed} == {
        SIZE_VS_SEGMENT,
        DIV_SIZE_ASYM,
        DIV_SEP_MAX,
        DIV_CYCLE,
        DIV_CHILDREN,
        SKIP,
    }
    for key, info in SCORE_INFO.items():
        # the direction is the review module's (direction_of)
        assert info.direction == direction_of(key), key
        assert info.direction_text in info.full_tooltip
        if key in lists_only:
            assert info.hist_range is None
            continue
        low, high = info.hist_range
        assert low < high
        assert low <= info.threshold <= high
    # decided defaults (2026-12-10)
    assert SCORE_INFO[DIV_SEP_MIN].threshold == 0.75
    assert SCORE_INFO[DIV_SIZE_SUM].threshold == 0.8
    assert SCORE_INFO[CASCADE].threshold == 5.0
    assert SCORE_INFO[MISSED_DIVISION].threshold == -0.5
    assert SCORE_INFO[TRACK_SIZE].threshold == 1.5
    assert SCORE_INFO[LIFECYCLE].threshold == 5.0
    assert SCORE_INFO[SIZE_RATIO].comparison == "|value| at least"
    assert SCORE_INFO[DIV_SEP_MIN].comparison == "below"
    assert SCORE_INFO[STEP].comparison == "at least"
    assert DEFAULT_VOXEL_SIZE == (1.0, 0.26, 0.26)


def test_get_instance_per_viewer(make_napari_viewer):
    viewer = make_napari_viewer()
    session = ProofreadingSession.get_instance(viewer)
    _SESSIONS.append(session)
    assert ProofreadingSession.get_instance(viewer) is session
    tracks_viewer = TracksViewer.get_instance(viewer)
    assert session.tracks_viewer is tracks_viewer
    assert tracks_viewer._proofreading_session is session
    assert session.viewer is viewer

    other_viewer = make_napari_viewer()
    other = ProofreadingSession.get_instance(other_viewer)
    _SESSIONS.append(other)
    assert other is not session
    assert other.viewer is other_viewer
    assert other.tracks_viewer is TracksViewer.get_instance(other_viewer)


def test_defaults(make_napari_viewer):
    session = _session(make_napari_viewer)
    assert session.settings == ScoreSettings()
    assert session.user_voxel == list(DEFAULT_VOXEL_SIZE)
    assert session.per_frame is True
    assert session.diameter == pytest.approx(10.0)
    assert session.diameter_window == 2
    assert session.thresholds == {k: info.threshold for k, info in SCORE_INFO.items()}
    assert session.scores is None
    assert session.snapshot is None
    assert session.run_tracks is None
    assert not session.running
    assert session.tracks is None


def test_live_is_on_by_default(make_napari_viewer):
    viewer = make_napari_viewer()
    session = ProofreadingSession.get_instance(viewer)
    _SESSIONS.append(session)
    assert session.live is True


# ------------------------------------------------------------------ voxel size


def test_voxel_size_without_tracks(make_napari_viewer):
    session = _session(make_napari_viewer)
    assert session.n_space() == 3
    assert not session.has_own_scale()
    assert session.voxel_size() == pytest.approx(DEFAULT_VOXEL_SIZE)


def test_voxel_size_2d_without_scale(make_napari_viewer):
    session = _session(make_napari_viewer, _tracks_with_jumps())
    assert session.n_space() == 2
    assert not session.has_own_scale()
    assert session.voxel_size() == pytest.approx((0.26, 0.26))
    changed = _record(session.settings_changed)

    session.set_voxel(1, 0.5)
    session.set_voxel(2, 0.25)
    assert session.voxel_size() == pytest.approx((0.5, 0.25))
    assert session.user_voxel == pytest.approx([1.0, 0.5, 0.25])
    assert len(changed) == 2
    # the same value again: nothing changes
    session.set_voxel(2, 0.25)
    assert len(changed) == 2


def test_voxel_size_3d(make_napari_viewer, solution_tracks_3d_without_segmentation):
    session = _session(make_napari_viewer, solution_tracks_3d_without_segmentation)
    assert session.n_space() == 3
    assert session.voxel_size() == pytest.approx(DEFAULT_VOXEL_SIZE)
    session.set_voxel(0, 2.0)
    assert session.voxel_size() == pytest.approx((2.0, 0.26, 0.26))


def test_voxel_size_from_scale(make_napari_viewer):
    session = _session(make_napari_viewer, _tracks_with_jumps(scale=[1.0, 2.0, 3.0]))
    assert session.has_own_scale()
    assert session.voxel_size() == pytest.approx((2.0, 3.0))
    # the entered size is kept for tracks without a scale
    session.set_voxel(1, 0.5)
    assert session.voxel_size() == pytest.approx((2.0, 3.0))
    session.tracks_viewer.update_tracks(_tracks_with_jumps(), name="plain")
    assert not session.has_own_scale()
    assert session.voxel_size() == pytest.approx((0.5, 0.26))


def test_default_voxel_size_scales_distances(make_napari_viewer, qtbot):
    session = _session(make_napari_viewer, _tracks_with_jumps())
    session.per_frame = False
    session.diameter = 10.0
    _run(session, qtbot)
    # 31 px at 0.26 µm/px; the floor is 0.05 × 10 µm
    tracks = session.tracks
    assert tracks.get_edge_attr(STEP_LINK, STEP) == pytest.approx(31 * 0.26)
    assert tracks.get_edge_attr(STEP_LINK, STEP_Z) == pytest.approx(
        30 * 0.26 / (MAD_TO_SD * 0.5)
    )


# ------------------------------------------------------------------ settings


def test_update_settings_without_scores(session, qtbot):
    changed = _record(session.settings_changed)
    session.update_settings(window=5, step_floor=0.2)
    assert session.settings.window == 5
    assert session.settings.step_floor == pytest.approx(0.2)
    assert len(changed) == 1
    # unchanged values: no signal
    session.update_settings(window=5)
    assert len(changed) == 1
    with pytest.raises(TypeError):
        session.update_settings(no_such_setting=1)
    # nothing to score again
    qtbot.wait(400)
    assert not session.running
    assert session.scores is None


def test_update_settings_scores_again_live(scored, qtbot):
    session = scored
    tracks = session.tracks
    scores = session.scores
    stored = tracks.get_node_attr(17, node_key(STEP_Z))
    changed = _record(session.scores_changed)
    messages = _record(session.message)

    # twice the floor: half the z
    session.update_settings(step_floor=0.1)
    assert not session.running  # after a short delay
    _wait_rescored(qtbot, session, scores)

    assert changed == [(True,)]
    assert session.last_was_live
    assert messages[-1] == ("Scores updated.",)
    assert tracks.get_edge_attr(STEP_LINK, STEP_Z) == pytest.approx(STEP_Z_STEP / 2)
    # the nodes' qc_in_* keep the values of the last full scoring
    assert tracks.get_node_attr(17, node_key(STEP_Z)) == pytest.approx(stored)


def test_settings_changes_score_again_even_without_live_edits(scored, qtbot):
    # live is about edits; a setting change always shows its effect
    session = scored
    assert not session.live
    scores = session.scores
    session.update_settings(swap=False)
    _wait_rescored(qtbot, session, scores)
    assert np.all(session.scores.values[SWAP] == 0)


def test_settings_changes_in_a_burst_score_once(scored, qtbot):
    session = scored
    scores = session.scores
    runs = _record(session.running_changed)
    session.update_settings(window=2)
    session.update_settings(window=4)
    session.set_option("diameter", 12.0)
    _wait_rescored(qtbot, session, scores)
    qtbot.wait(400)
    assert runs == [(True,), (False,)]
    assert session.settings.window == 4


@pytest.mark.parametrize(
    ("name", "value"),
    [("per_frame", False), ("diameter", 12.0), ("diameter_window", 4)],
)
def test_set_option(make_napari_viewer, qtbot, name, value):
    session = _session(make_napari_viewer, _tracks_with_jumps())
    changed = _record(session.settings_changed)
    tracks_changed = _record(session.tracks_changed)
    session.set_option(name, value)
    assert getattr(session, name) == value
    assert len(changed) == 1
    # the diameters are measured again for another window
    assert len(tracks_changed) == (1 if name == "diameter_window" else 0)
    session.set_option(name, value)
    assert len(changed) == 1


def test_set_option_scores_again_live(scored, qtbot):
    session = scored
    scores = session.scores
    session.set_option("diameter", 20.0)
    _wait_rescored(qtbot, session, scores)
    # twice the diameter: twice the floor, half the z
    assert session.tracks.get_edge_attr(STEP_LINK, STEP_Z) == pytest.approx(
        STEP_Z_STEP / 2
    )


@pytest.mark.parametrize("per_frame", [True, False])
def test_options_passed_to_snapshot(session, qtbot, monkeypatch, per_frame):
    calls = []
    original = TracksSnapshot.from_tracks

    def from_tracks(tracks, **kwargs):
        calls.append(kwargs)
        return original(tracks, **kwargs)

    monkeypatch.setattr(TracksSnapshot, "from_tracks", staticmethod(from_tracks))
    session.set_option("per_frame", per_frame)
    session.set_option("diameter", 12.0)
    session.set_option("diameter_window", 3)
    session.set_voxel(2, 0.5)

    _run(session, qtbot)

    assert calls == [
        {
            "voxel_size": pytest.approx((1.0, 0.5)),
            "default_diameter": pytest.approx(12.0),
            "diameter_per_frame": per_frame,
            "diameter_window": 3,
            "positions_in_world": False,
        }
    ]


def test_settings_passed_to_scoring(session, qtbot, monkeypatch):
    used = []
    real = proofreading_session.compute_link_scores

    def compute(snapshot, settings, progress=None, should_stop=None):
        used.append(settings)
        return real(snapshot, settings, progress, should_stop)

    monkeypatch.setattr(proofreading_session, "compute_link_scores", compute)
    session.update_settings(step_floor=0.1, combine=(STEP_Z,))
    _run(session, qtbot)
    assert used == [session.settings]
    np.testing.assert_array_equal(
        session.scores.values[SCORE], session.scores.values[STEP_Z]
    )


def test_set_threshold(session):
    emitted = _record(session.thresholds_changed)
    session.set_threshold(STEP_Z, 5.0)
    assert session.thresholds[STEP_Z] == 5.0
    assert emitted == [()]
    session.set_threshold(STEP_Z, 5.0)
    assert emitted == [()]
    # thresholds do not score again
    assert session.scores is None


# ------------------------------------------------------------------ diameters


def test_measure_diameters(make_napari_viewer):
    # 100 px of 0.26² µm² in frames 0-4, 400 px later: circles of that area
    tracks = _tracks_with_jumps()
    _add_num_pixels(tracks, lambda t: 100.0 if t < 5 else 400.0)
    session = _session(make_napari_viewer, tracks)
    small = math.sqrt(4 * 100 * 0.26**2 / math.pi)
    large = 2 * small
    # measured quietly when the tracks are shown
    assert session.diameter == pytest.approx(large)  # 12 of 22 nodes
    assert set(session.frame_diameters) == set(range(N_FRAMES))
    assert session.frame_diameters[0] == pytest.approx(small)
    assert session.frame_diameters[10] == pytest.approx(large)

    messages = _record(session.diameter_message)
    tracks_changed = _record(session.tracks_changed)
    session.measure_diameters(quiet=False)
    values = list(session.frame_diameters.values())
    expected = (
        f"Whole-movie diameter: {large:.1f} µm; per frame: "
        f"{min(values):.1f}–{max(values):.1f} µm."
    )
    assert messages == [(expected,)]
    assert len(tracks_changed) == 1


def test_measure_diameters_follows_voxel_and_window(make_napari_viewer):
    tracks = _tracks_with_jumps()
    _add_num_pixels(tracks, lambda t: 100.0 if t < 5 else 400.0)
    session = _session(make_napari_viewer, tracks)
    small = session.frame_diameters[0]

    # a voxel size twice as large: diameters twice as large
    session.set_voxel(1, 0.52)
    session.set_voxel(2, 0.52)
    assert session.frame_diameters[0] == pytest.approx(2 * small)

    # a wide window: every frame gets the median over the movie
    session.set_option("diameter_window", 10)
    assert len(set(np.round(list(session.frame_diameters.values()), 6))) == 1


def test_measure_diameters_without_sizes(session):
    session.diameter = 12.0
    messages = _record(session.diameter_message)
    tracks_changed = _record(session.tracks_changed)
    session.measure_diameters()
    assert messages == []
    session.measure_diameters(quiet=False)
    assert messages == [
        (
            (
                "The tracks have no node sizes (num_pixels or area), so the nucleus "
                "diameter cannot be measured."
            ),
        )
    ]
    assert session.diameter == pytest.approx(12.0)
    assert session.frame_diameters == {}
    assert len(tracks_changed) == 2


def test_measure_diameters_without_tracks(make_napari_viewer):
    session = _session(make_napari_viewer)
    messages = _record(session.diameter_message)
    tracks_changed = _record(session.tracks_changed)
    session.measure_diameters(quiet=False)
    assert messages == []
    assert session.frame_diameters == {}
    assert session.diameter == pytest.approx(10.0)
    assert len(tracks_changed) == 1


@pytest.mark.parametrize(("per_frame", "n_listed"), [(True, 1), (False, 3)])
def test_per_frame_diameter_changes_scores(
    make_napari_viewer, qtbot, per_frame, n_listed
):
    # nuclei of 100 px diameter: the floor is 5 px, so the jump out and back
    # (z 19 / 7.4 and 17 / 7.4) is under 3, the step (30 / 7.4) is not
    tracks = _tracks_with_jumps()
    _add_num_pixels(tracks, math.pi * 50**2)
    session = _session(make_napari_viewer, tracks)
    for i in range(3):
        session.set_voxel(i, 1.0)
    session.set_option("diameter", 10.0)  # used only when per frame is off
    session.set_option("per_frame", per_frame)

    _run(session, qtbot)

    expected = 100.0 if per_frame else 10.0
    assert session.snapshot.diameter_at(5) == pytest.approx(expected)
    assert int((session.scores.values[STEP_Z] >= 3).sum()) == n_listed


# ------------------------------------------------------------------ running


def test_run_without_tracks(make_napari_viewer):
    session = _session(make_napari_viewer)
    messages = _record(session.message)
    session.run()
    assert not session.running
    assert messages == [("Load tracks first.",)]


def test_run(session, qtbot):
    tracks = session.tracks
    running = _record(session.running_changed)
    progress = _record(session.progress)
    changed = _record(session.scores_changed)
    messages = _record(session.message)

    session.run()
    assert session.running
    assert session.run_tracks is tracks
    qtbot.waitUntil(lambda: not session.running, timeout=10000)

    assert running == [(True,), (False,)]
    assert progress[0] == (0.0,)
    assert progress[-1] == (1.0,)
    assert changed == [(False,)]
    assert messages == [
        (f"Scoring {N_LINKS} links...",),
        (f"{N_LINKS} links scored. Original links recorded (qc_parent0).",),
    ]
    assert len(session.scores) == N_LINKS
    assert session.snapshot is not None
    assert not session.last_was_live
    assert tracks.get_node_attr(17, PARENT0) == 16
    assert tracks.get_node_attr(17, node_key(STEP_Z)) == pytest.approx(STEP_Z_STEP)


def test_live_run_writes_edges_only(scored, qtbot):
    session = scored
    tracks = session.tracks
    session.update_settings(step_floor=0.1)
    session._rescore_timer.stop()  # run by hand
    messages = _record(session.message)
    changed = _record(session.scores_changed)

    _run(session, qtbot, live=True)

    assert messages == [("Updating the scores...",), ("Scores updated.",)]
    assert changed == [(True,)]
    assert tracks.get_edge_attr(STEP_LINK, STEP_Z) == pytest.approx(STEP_Z_STEP / 2)
    assert tracks.get_node_attr(17, node_key(STEP_Z)) == pytest.approx(STEP_Z_STEP)


def test_live_run_without_scores_is_a_full_scoring(session, qtbot):
    _run(session, qtbot, live=True)
    assert not session.last_was_live
    tracks = session.tracks
    assert tracks.get_node_attr(17, node_key(STEP_Z)) == pytest.approx(STEP_Z_STEP)
    assert tracks.get_node_attr(17, PARENT0) == 16


class _Waiting:
    """Stands in for compute_link_scores: blocks until stopped or released."""

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.real = proofreading_session.compute_link_scores

    def __call__(self, snapshot, settings, progress=None, should_stop=None):
        self.started.set()
        for _ in range(1000):
            if should_stop is not None and should_stop():
                raise ScoringStopped
            if self.release.wait(0.01):
                return self.real(snapshot, settings)
        raise AssertionError("never released")


def _start_waiting_run(session, monkeypatch) -> _Waiting:
    waiting = _Waiting()
    monkeypatch.setattr(proofreading_session, "compute_link_scores", waiting)
    session.run()
    assert waiting.started.wait(5)
    return waiting


def test_stop(session, qtbot, monkeypatch):
    messages = _record(session.message)
    with qtbot.capture_exceptions() as exceptions:
        _start_waiting_run(session, monkeypatch)
        worker = session._worker
        session.run()  # running already: nothing happens
        assert session._worker is worker
        session.stop()
        qtbot.waitUntil(lambda: not session.running, timeout=5000)
    assert exceptions == []
    assert messages[-1] == ("Scoring stopped.",)
    assert session.scores is None
    assert session.run_tracks is None
    assert PARENT0 not in session.tracks.features

    # the next run is not stopped
    monkeypatch.undo()
    _run(session, qtbot)
    assert session.scores is not None


def test_stop_keeps_earlier_scores(scored, qtbot, monkeypatch):
    session = scored
    scores = session.scores
    with qtbot.capture_exceptions():
        _start_waiting_run(session, monkeypatch)
        session.stop()
        qtbot.waitUntil(lambda: not session.running, timeout=5000)
    assert session.scores is scores
    assert session.run_tracks is session.tracks


def test_error(session, qtbot, monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("boom")

    monkeypatch.setattr(proofreading_session, "compute_link_scores", fail)
    messages = _record(session.message)
    running = _record(session.running_changed)
    with qtbot.capture_exceptions() as exceptions:
        session.run()
        qtbot.waitUntil(lambda: not session.running, timeout=5000)
    # raised once
    assert [type(e[1]) for e in exceptions] == [ValueError]
    assert messages[-1] == ("Scoring failed: boom",)
    assert running == [(True,), (False,)]
    assert session.scores is None
    assert PARENT0 not in session.tracks.features


def test_error_keeps_earlier_scores(scored, qtbot, monkeypatch):
    session = scored
    scores = session.scores

    def fail(*args, **kwargs):
        raise ValueError("boom")

    monkeypatch.setattr(proofreading_session, "compute_link_scores", fail)
    with qtbot.capture_exceptions() as exceptions:
        session.run()
        qtbot.waitUntil(lambda: not session.running, timeout=5000)
    assert len(exceptions) == 1
    assert session.scores is scores


# ------------------------------------------------------------------ edits


def test_edit_scores_again_when_live(scored, qtbot):
    session = scored
    session.live = True
    scores = session.scores
    changed = _record(session.scores_changed)

    UserDeleteEdge(session.tracks, (1, 2))
    assert session.changed_since_run
    _wait_rescored(qtbot, session, scores)

    assert len(session.scores) == N_LINKS - 1
    assert changed == [(True,)]
    assert not session.changed_since_run


def test_edit_without_live_keeps_scores(scored, qtbot):
    session = scored
    scores = session.scores
    UserDeleteEdge(session.tracks, (1, 2))
    assert session.changed_since_run
    qtbot.wait(600)
    assert session.scores is scores
    assert not session.running


def test_edit_during_run_scores_again_after(session, qtbot, monkeypatch):
    session.live = True
    waiting = _start_waiting_run(session, monkeypatch)
    UserDeleteEdge(session.tracks, (1, 2))
    messages = _record(session.message)
    waiting.release.set()

    qtbot.waitUntil(
        lambda: (
            session.scores is not None
            and len(session.scores) == N_LINKS - 1
            and not session.running
        ),
        timeout=10000,
    )
    expected = (
        f"{N_LINKS} links scored. Original links recorded (qc_parent0). "
        "The tracks changed while scoring; scoring again."
    )
    assert messages[0] == (expected,)
    assert messages[-1] == ("Scores updated.",)
    # the baseline is the tracks before the edit
    assert session.tracks.get_node_attr(2, PARENT0) == 1


def test_rescore_while_running_waits_for_the_run(scored, qtbot, monkeypatch):
    session = scored
    waiting = _start_waiting_run(session, monkeypatch)
    session._rescore()  # e.g. a setting changed during the run
    assert session._settings_dirty
    session.live = True
    waiting.release.set()
    qtbot.waitUntil(
        lambda: not session.running and session.last_was_live, timeout=10000
    )


# ------------------------------------------------------------------ other tracks


def test_drop_on_other_tracks(scored, solution_tracks_2d):
    session = scored
    old = session.tracks
    changed = _record(session.scores_changed)
    messages = _record(session.message)

    session.tracks_viewer.update_tracks(solution_tracks_2d, name="other")

    assert session.scores is None
    assert session.snapshot is None
    assert session.run_tracks is None
    assert session._followed_tracks is None
    assert changed == [(False,)]
    assert messages == [
        ("Other tracks are shown. Press 'Score all links' to score them.",)
    ]
    # edits of the old tracks no longer count
    UserDeleteEdge(old, (1, 2))
    assert not session.changed_since_run


def test_other_tracks_loaded_during_run(
    session, qtbot, monkeypatch, solution_tracks_2d
):
    old = session.tracks
    waiting = _start_waiting_run(session, monkeypatch)
    session.tracks_viewer.update_tracks(solution_tracks_2d, name="other")
    assert session.running
    messages = _record(session.message)
    waiting.release.set()
    qtbot.waitUntil(lambda: not session.running, timeout=5000)

    assert messages == [
        (
            (
                "Other tracks were loaded while scoring. Press 'Score all links' to "
                "score them."
            ),
        )
    ]
    assert session.scores is None
    assert PARENT0 not in old.features
    assert PARENT0 not in solution_tracks_2d.features


def test_drop(scored):
    session = scored
    changed = _record(session.scores_changed)
    session.drop()
    assert session.scores is None
    assert session.run_tracks is None
    assert changed == [(False,)]


def test_new_tracks_measure_diameters(session):
    tracks = _tracks_with_jumps()
    _add_num_pixels(tracks, 100.0)
    tracks_changed = _record(session.tracks_changed)
    session.tracks_viewer.update_tracks(tracks, name="sized")
    assert session.frame_diameters
    assert len(tracks_changed) >= 1


# ------------------------------------------------------------------ close


def test_close_stops_and_disconnects(scored, qtbot, monkeypatch, solution_tracks_2d):
    session = scored
    session.live = True
    _start_waiting_run(session, monkeypatch)
    worker = session._worker

    session.close()

    assert session._stop_event.is_set()
    assert session._followed_tracks is None
    qtbot.waitUntil(lambda: not session.running, timeout=5000)
    assert not worker.is_running
    # no longer following the TracksViewer: other tracks do not drop the scores
    scores = session.scores
    session.tracks_viewer.update_tracks(solution_tracks_2d, name="other")
    assert session.scores is scores
    session.close()  # twice is fine


def test_close_cancels_pending_rescore(scored, qtbot):
    session = scored
    scores = session.scores
    session.update_settings(window=4)
    assert session._rescore_timer.isActive()
    session.close()
    assert not session._rescore_timer.isActive()
    qtbot.wait(400)
    assert session.scores is scores


# ------------------------------------------------------------------ gaps


def test_tracks_cleared_after_scoring(scored, qtbot):
    """The last tracks leave the list: the scores and the per-tracks choices go,
    and scoring asks for tracks."""
    session = scored
    session.set_positions_in_world(True)
    session.set_option("diameter", 25.0)
    session._rescore_timer.stop()
    messages = _record(session.message)
    changed = _record(session.scores_changed)

    session.tracks_viewer.clear_tracks()

    assert session.tracks is None
    assert session.scores is None and session.snapshot is None
    assert session.run_tracks is None
    assert changed == [(False,)]
    assert messages == [
        ("Other tracks are shown. Press 'Score all links' to score them.",)
    ]
    assert not session.positions_in_world
    assert session.diameter == pytest.approx(proofreading_session.DEFAULT_DIAMETER)
    assert session.frame_diameters == {}
    session.run()
    assert not session.running
    assert messages[-1] == ("Load tracks first.",)


def test_setting_change_then_other_tracks_does_not_score(
    scored, qtbot, solution_tracks_2d
):
    """A setting changed after scoring, and other tracks shown before the delayed
    re-scoring: nothing is scored (the scores of the old tracks are gone)."""
    session = scored
    session.update_settings(step_floor=0.2)
    assert session._rescore_timer.isActive()
    session.tracks_viewer.update_tracks(solution_tracks_2d, name="other")
    assert session.scores is None
    started = _record(session.running_changed)

    session._rescore()  # what the timer does when it fires
    qtbot.wait(400)

    assert started == []
    assert not session.running
    assert session.scores is None


def test_stop_when_not_running(scored):
    """Stop without a running scoring: only a pending re-scoring is cancelled."""
    session = scored
    session.update_settings(step_floor=0.2)
    assert session._rescore_timer.isActive()
    messages = _record(session.message)

    session.stop()

    assert not session._rescore_timer.isActive()
    assert not session._stopped
    assert messages == []
    assert session.scores is not None


def test_set_positions_in_world_without_tracks(make_napari_viewer):
    session = _session(make_napari_viewer)
    emitted = _record(session.settings_changed)
    session.set_positions_in_world(True)
    assert session.positions_in_world
    assert emitted == [()]
    session.set_positions_in_world(True)  # unchanged: no signal
    assert emitted == [()]


def test_set_positions_in_world_kept_per_tracks(session, solution_tracks_2d):
    """The choice belongs to the tracks it was made for."""
    tracks = session.tracks
    session.set_positions_in_world(True)
    tv = session.tracks_viewer
    tv.update_tracks(solution_tracks_2d, name="other")
    assert not session.positions_in_world
    tv.update_tracks(tracks, name="tracks")
    assert session.positions_in_world


def test_session_of_a_viewer_without_window(make_napari_viewer, qtbot):
    """A viewer without a Qt window (headless use): scoring and patching the
    TracksViewer's table work, there is no Table widget to patch."""
    from types import SimpleNamespace

    from napari_track_edit.proofreading.storage import REVIEWED, set_nodes

    tracks_viewer = TracksViewer.get_instance(make_napari_viewer())
    tracks_viewer.update_tracks(_tracks_with_jumps(), name="tracks")
    session = ProofreadingSession(SimpleNamespace(window=None), tracks_viewer)
    _SESSIONS.append(session)
    session.live = False
    _pixel_units(session)
    _run(session, qtbot)
    assert session.scores is not None
    # the dataframe a Tree or Table widget asks for when it opens
    tracks_viewer.update_track_df(initialization=True, refresh_view=True)
    assert REVIEWED in tracks_viewer.track_df.columns

    set_nodes(session.tracks, [2, 3], REVIEWED, True)
    session.patch_views([2, 3], {REVIEWED: True})

    df = tracks_viewer.track_df.set_index("node_id")
    assert df.loc[[2, 3], REVIEWED].tolist() == [True, True]
    assert not df.loc[4, REVIEWED]


def test_patch_views_text_and_object_columns(scored):
    """A text column (qc_note), and a column pandas holds as objects (e.g. all
    None after a reload), are patched too; nodes not in the table are skipped."""
    from napari_track_edit.proofreading.storage import NOTE, REVIEWED

    session = scored
    tv = session.tracks_viewer
    tv.update_track_df(initialization=True, refresh_view=True)
    assert NOTE in tv.track_df.columns
    tv.track_df[REVIEWED] = np.array([None] * len(tv.track_df), dtype=object)

    session.patch_views([2, 3, 999], {NOTE: "check", REVIEWED: True})

    df = tv.track_df.set_index("node_id")
    assert df.loc[[2, 3], NOTE].tolist() == ["check", "check"]
    assert df.loc[4, NOTE] == ""
    assert df.loc[[2, 3], REVIEWED].tolist() == [True, True]
    assert df.loc[4, REVIEWED] is None
    assert 999 not in df.index


def test_patch_views_nothing_to_patch(scored):
    session = scored
    session.tracks_viewer.update_track_df(initialization=True, refresh_view=True)
    df = session.tracks_viewer.track_df.copy()
    session.patch_views([], {"qc_reviewed": True})
    session.patch_views([1], {})
    assert session.tracks_viewer.track_df.equals(df)


def test_refresh_tables_without_tracks(make_napari_viewer):
    session = _session(make_napari_viewer)
    updates = _record(session.tracks_viewer.tracks_updated)
    session.refresh_tables()
    assert updates == []


def test_callbacks_after_close_do_nothing(scored, qtbot):
    """Queued signals and timers can still reach a closed session: they neither
    score nor report anything, and errors are not raised again."""
    session = scored
    scores, snapshot = session.scores, session.snapshot
    session.close()
    messages = _record(session.message)
    running = _record(session.running_changed)

    session._rescore()
    session._on_tracks_updated()
    session._on_returned(snapshot, scores, live=False)
    session._on_errored(RuntimeError("late"))
    session.schedule_rescore()
    session.run()
    session.close()  # twice: fine

    assert messages == []
    assert running == []
    assert not session.running
    assert not session._rescore_timer.isActive()


@pytest.mark.parametrize(("value", "stored"), [(1e9, 1000.0), (-1e9, -1000.0)])
def test_set_threshold_clamped(session, value, stored):
    session.set_threshold(STEP, value)
    assert session.thresholds[STEP] == stored
    # the other scores keep theirs
    assert session.thresholds[STEP_Z] == pytest.approx(SCORE_INFO[STEP_Z].threshold)


def _qc_in_columns(tracks) -> dict[str, list]:
    nodes = sorted(int(n) for n in tracks.graph_solution.node_ids())
    return {
        key: [
            "nan" if isinstance(v, float) and math.isnan(v) else v
            for v in tracks.get_nodes_attr(nodes, node_key(key))
        ]
        for key in NODE_FEATURES
    }


def test_live_updates_never_touch_qc_in(scored, qtbot):
    """Neither a live update after a setting change nor one after an edit changes
    any node's qc_in_*; a full scoring afterwards writes the original links only."""
    session = scored
    tracks = session.tracks
    before = _qc_in_columns(tracks)

    scores = session.scores
    session.update_settings(step_floor=0.2, swap=False, size_floor=0.5)
    _wait_rescored(qtbot, session, scores)
    assert session.last_was_live
    assert _qc_in_columns(tracks) == before

    session.live = True
    scores = session.scores
    UserDeleteEdge(tracks, STEP_LINK)
    _wait_rescored(qtbot, session, scores)
    assert session.last_was_live
    assert _qc_in_columns(tracks) == before

    # a full scoring: node 17 lost its original link and keeps its values
    _run(session, qtbot)
    after = _qc_in_columns(tracks)
    assert {key: values[16] for key, values in after.items()} == {
        key: values[16] for key, values in before.items()
    }
    assert tracks.get_node_attr(17, PARENT0) == 16
    # the original links that still exist got the values of the new settings
    assert after[STEP_Z] != before[STEP_Z]
    for k, (source, target) in enumerate(session.scores.edges.tolist()):
        if tracks.get_node_attr(target, PARENT0) == source:
            value = tracks.get_node_attr(target, node_key(STEP_Z))
            expected = session.scores.values[STEP_Z][k]
            assert value == pytest.approx(expected, nan_ok=True)


def _empty_tracks() -> Tracks:
    graph = create_empty_graph(node_attributes=["pos"], ndim=3)
    graph._update_metadata(shape=(N_FRAMES, 100, 100))
    return Tracks(graph=graph, ndim=3, time_attr="t")


def test_scoring_tracks_without_nodes(make_napari_viewer, qtbot):
    """Empty tracks: a scoring of nothing, which still records the baseline and
    leaves the default diameter."""
    session = _session(make_napari_viewer, _empty_tracks())
    messages = _record(session.message)
    _run(session, qtbot)
    assert session.scores is not None
    assert len(session.scores) == 0
    assert messages[-1][0].startswith("0 links scored.")
    assert PARENT0 in session.tracks.features
    assert session.diameter == pytest.approx(proofreading_session.DEFAULT_DIAMETER)
