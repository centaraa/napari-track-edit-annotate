"""Tests for the proofreaders in napari_track_edit.proofreading.

The snapshots are built by hand with TracksSnapshot.from_arrays, so every distance and
score below can be worked out on paper. Distances are in pixels (has_scale=False)
unless a test says otherwise.

Distance settings of the proofreaders are multiples of the nucleus diameter. The
snapshots here have a diameter of 10 px in every frame unless a test says otherwise,
so the defaults are: Jump min_step 0.5 -> 5 px; Close tracks close 1.0 -> 10 px,
far 1.5 -> 15 px and duplicate 0.5 -> 5 px.
"""

from __future__ import annotations

import numpy as np
import pytest

from napari_track_edit.proofreading import (
    CloseTracksProofreader,
    Flag,
    JumpProofreader,
    Proofreader,
    ProofreadingStopped,
    TracksSnapshot,
    run_proofreaders,
)

DIAMETER = 10.0


def make_snapshot(
    tracks: dict[int, list[tuple]],
    parents: dict[int, int] | None = None,
    has_scale: bool = False,
    default_diameter: float = DIAMETER,
    frame_diameter=None,
) -> TracksSnapshot:
    """Build a snapshot from {track_id: [(t, *position), ...]}.

    Node ids are 1, 2, 3, ... in the order given. Consecutive nodes of a track are
    linked. ``parents`` maps a daughter track id to its mother track id: the last node
    of the mother is linked to the first node of the daughter.

    ``frame_diameter``, if given, maps a frame to the diameter of every node in it
    (NaN: unknown), so that the snapshot has a diameter per frame.
    """
    node_ids, times, positions, track_ids, edges = [], [], [], [], []
    first_node: dict[int, int] = {}
    last_node: dict[int, int] = {}
    next_id = 1
    for track_id, points in tracks.items():
        previous = None
        for t, *position in points:
            node_ids.append(next_id)
            times.append(t)
            positions.append(position)
            track_ids.append(track_id)
            if previous is not None:
                edges.append((previous, next_id))
            else:
                first_node[track_id] = next_id
            previous = next_id
            next_id += 1
        last_node[track_id] = previous
    for daughter, mother in (parents or {}).items():
        edges.append((last_node[mother], first_node[daughter]))
    diameters = None
    if frame_diameter is not None:
        diameters = [frame_diameter(t) for t in times]
    return TracksSnapshot.from_arrays(
        node_ids=node_ids,
        times=times,
        positions=np.asarray(positions, dtype=float).reshape(len(node_ids), -1),
        track_ids=track_ids,
        edges=edges,
        has_scale=has_scale,
        diameters=diameters,
        default_diameter=default_diameter,
    )


def straight(xs, y: float = 0.0, t0: int = 0) -> list[tuple]:
    """Points (t, y, x) along a horizontal line, one per frame from t0."""
    return [(t0 + k, y, float(x)) for k, x in enumerate(xs)]


def node_at(snapshot: TracksSnapshot, track_id: int, t: int) -> int:
    """Node id of a track at a time."""
    rows = np.flatnonzero((snapshot.track_ids == track_id) & (snapshot.times == t))
    assert len(rows) == 1
    return int(snapshot.node_ids[rows[0]])


# ---------------------------------------------------------------------- Jump


def test_jump_and_back_is_one_flag():
    # 1 px/frame, then 20 px out at frame 5 and back to the line at frame 6
    xs = [0, 1, 2, 3, 4, 24, 6, 7, 8, 9, 10]
    snapshot = make_snapshot({1: straight(xs)})

    flags = JumpProofreader().run(snapshot)

    assert len(flags) == 1
    flag = flags[0]
    assert flag.detector == JumpProofreader.name
    # step 20, median 1, threshold max(2.5 * 1, 5) = 5
    assert flag.score == pytest.approx(20 / 5)
    assert flag.score > 1
    n4, n5, n6 = (node_at(snapshot, 1, t) for t in (4, 5, 6))
    assert flag.nodes == (n4, n5, n6)
    assert flag.edges == ((n4, n5), (n5, n6))
    assert flag.focus_node == n5
    # the decision about the flag is stored on the node the track jumps to
    assert flag.anchor_nodes == (n5,)
    assert flag.time_range == (4, 6)
    assert flag.track_ids == (1,)
    assert "jumps back" in flag.reason
    assert "px/frame" in flag.reason


def test_step_change_is_flagged_once():
    # the track goes on 26 px further and never comes back
    xs = [0, 1, 2, 3, 4, 30, 31, 32, 33, 34]
    snapshot = make_snapshot({1: straight(xs)})

    flags = JumpProofreader().run(snapshot)

    assert len(flags) == 1
    flag = flags[0]
    assert flag.score == pytest.approx(26 / 5)
    n4, n5 = node_at(snapshot, 1, 4), node_at(snapshot, 1, 5)
    assert flag.nodes == (n4, n5)
    assert flag.edges == ((n4, n5),)
    assert flag.anchor_nodes == (n5,)
    assert flag.time_range == (4, 5)
    assert "doesn't come back" in flag.reason


def test_slow_track_small_relative_jump_not_flagged():
    # 0.5 px/frame and one 3 px step: 6x the median, but under min_step 0.5 × 10 px
    xs = [0, 0.5, 1, 1.5, 2, 5, 5.5, 6, 6.5, 7]
    snapshot = make_snapshot({1: straight(xs)})

    assert JumpProofreader().run(snapshot) == []
    # control: with a lower floor the same step is flagged
    flags = JumpProofreader(min_step=0.1).run(snapshot)
    assert len(flags) == 1
    assert flags[0].score == pytest.approx(3 / (2.5 * 0.5))


@pytest.mark.parametrize("n_nodes", [1, 2, 3])
def test_jump_too_short_tracklet_not_flagged(n_nodes):
    # with min_reference = 2 a tracklet needs at least 3 edges (4 nodes)
    xs = [0, 1, 50][:n_nodes]
    snapshot = make_snapshot({1: straight(xs)})
    assert JumpProofreader().run(snapshot) == []


def test_jump_min_reference():
    # 3 edges: the last one has the 2 edges before it as reference
    xs = [0, 1, 2, 50]
    snapshot = make_snapshot({1: straight(xs)})

    flags = JumpProofreader().run(snapshot)
    assert len(flags) == 1
    assert flags[0].time_range == (2, 3)

    # asking for 3 reference edges: not enough edges in the tracklet
    assert JumpProofreader(min_reference=3).run(snapshot) == []


def test_jump_window_limits_reference():
    # jump on the last edge: with window=1 there is only 1 reference edge (< 2)
    xs = [0, 1, 2, 3, 50]
    snapshot = make_snapshot({1: straight(xs)})

    assert JumpProofreader(window=1).run(snapshot) == []
    flags = JumpProofreader(window=3).run(snapshot)
    assert len(flags) == 1
    assert flags[0].time_range == (3, 4)


def test_jump_frame_gap_normalised_per_frame():
    # 1 px/frame with frame 4 missing: the 3 -> 5 edge is 2 px over 2 frames
    points = [(t, 0.0, float(t)) for t in (0, 1, 2, 3, 5, 6, 7, 8)]
    assert JumpProofreader().run(make_snapshot({1: points})) == []

    # 12 px over the 2-frame gap is 6 px/frame: above min_step 0.5 × 10 px
    points = [
        (t, 0.0, x)
        for t, x in zip(
            (0, 1, 2, 3, 5, 6, 7, 8), (0, 1, 2, 3, 15, 16, 17, 18), strict=True
        )
    ]
    flags = JumpProofreader().run(make_snapshot({1: points}))
    assert len(flags) == 1
    assert flags[0].score == pytest.approx(6 / 5)
    assert flags[0].time_range == (3, 5)
    assert "Moves 6.0 px/frame between frames 3 and 5" in flags[0].reason


def test_jump_skips_division_edges():
    # the daughters start 30 px from the mother, which would be a jump in one tracklet
    mother = straight([0, 1, 2, 3, 4])
    d1 = straight([35, 36, 37, 38], y=30, t0=5)
    d2 = straight([35, 36, 37, 38], y=-30, t0=5)
    snapshot = make_snapshot({1: mother, 2: d1, 3: d2}, parents={2: 1, 3: 1})
    assert JumpProofreader().run(snapshot) == []


def test_jump_id_swap_between_two_tracks():
    # two tracks 30 px apart in y swap their cells at frame 5
    upper = straight(range(10), y=0)
    lower = straight(range(10), y=30)
    a = upper[:5] + lower[5:]
    b = lower[:5] + upper[5:]
    snapshot = make_snapshot({1: a, 2: b})

    flags = JumpProofreader().run(snapshot)

    assert len(flags) == 2
    assert {flag.track_ids for flag in flags} == {(1,), (2,)}
    for flag in flags:
        assert "possible ID swap" in flag.reason


def test_jump_3d():
    points = [(t, float(t), 2.0 * t, 0.0) for t in range(10)]
    points[5] = (5, 5.0, 10.0, 40.0)  # 40 px out in x at frame 5, back at frame 6
    snapshot = make_snapshot({1: points})
    assert snapshot.ndim_space == 3

    flags = JumpProofreader().run(snapshot)
    assert len(flags) == 1
    assert len(flags[0].nodes) == 3
    step = np.linalg.norm([1.0, 2.0, 40.0])
    # the usual step is sqrt(5) px/frame, so the threshold is 2.5 * sqrt(5) > 5
    assert flags[0].score == pytest.approx(step / (2.5 * np.sqrt(5.0)))


def test_jump_unit_um_with_scale():
    xs = [0, 1, 2, 3, 4, 30, 31, 32, 33, 34]
    snapshot = make_snapshot({1: straight(xs)}, has_scale=True)
    flags = JumpProofreader().run(snapshot)
    assert "µm/frame" in flags[0].reason


# ---------------------------------------------------------------------- Close


def crossing(y_offset: float, n_frames: int = 11) -> tuple[list[tuple], list[tuple]]:
    """Two cells moving towards each other along x, y_offset apart, 3 px/frame each.

    They are within 10 px of each other in frames 4-6 when y_offset is at most 6,
    and more than 15 px apart in frames 1-3 and 7-9.
    """
    p = [(t, 0.0, 3.0 * t) for t in range(n_frames)]
    q = [(t, y_offset, 30.0 - 3.0 * t) for t in range(n_frames)]
    return p, q


def test_close_tracks_id_swap():
    p, q = crossing(6.0)
    # track 1 follows p up to frame 4 and q after it, track 2 the other way round
    snapshot = make_snapshot({1: p[:5] + q[5:], 2: q[:5] + p[5:]})

    flags = CloseTracksProofreader().run(snapshot)

    assert len(flags) == 1
    flag = flags[0]
    assert flag.detector == CloseTracksProofreader.name
    assert flag.score > 1
    assert "possible ID swap" in flag.reason
    assert "detected twice" not in flag.reason  # closest 6 > duplicate 0.5 × 10
    assert flag.track_ids == (1, 2)
    assert flag.time_range == (4, 6)
    assert flag.focus_node == node_at(snapshot, 1, 6)
    # both tracks' nodes in the last close frame, where they part
    assert flag.anchor_nodes == (node_at(snapshot, 1, 6), node_at(snapshot, 2, 6))
    # nodes of both tracks from the first frame before to the last frame after
    expected = {node_at(snapshot, track, t) for track in (1, 2) for t in range(1, 10)}
    assert set(flag.nodes) == expected
    assert len(flag.nodes) == len(expected)


def test_close_tracks_crossing_without_swap():
    p, q = crossing(6.0)
    snapshot = make_snapshot({1: p, 2: q})

    flags = CloseTracksProofreader().run(snapshot)

    assert len(flags) == 1
    assert flags[0].score < 1
    assert "possible ID swap" not in flags[0].reason
    assert "the current links are off by 0.0 px" in flags[0].reason


def test_close_tracks_always_close_not_flagged():
    snapshot = make_snapshot(
        {1: straight(np.arange(10) * 3.0, y=0), 2: straight(np.arange(10) * 3.0, y=6)}
    )
    assert CloseTracksProofreader().run(snapshot) == []


def test_close_tracks_sisters_not_flagged():
    # the daughters stay 6 px apart for 3 frames and then move apart, but they
    # don't exist before the division
    mother = straight([0, 1, 2, 3, 4])
    ys = [3.0, 3.0, 3.0, 9.0, 15.0, 21.0, 27.0, 33.0]
    d1 = [(5 + k, y, 5.0) for k, y in enumerate(ys)]
    d2 = [(5 + k, -y, 5.0) for k, y in enumerate(ys)]
    snapshot = make_snapshot({1: mother, 2: d1, 3: d2}, parents={2: 1, 3: 1})
    assert CloseTracksProofreader().run(snapshot) == []


def test_close_tracks_too_few_close_frames_not_flagged():
    p, q = crossing(6.0)
    snapshot = make_snapshot({1: p, 2: q})
    # close in frames 4-6 only: 3 frames
    assert CloseTracksProofreader(min_close_frames=4).run(snapshot) == []


def test_close_tracks_duplicate():
    p, q = crossing(2.0)  # closest 2 px at frame 5
    snapshot = make_snapshot({1: p, 2: q})

    flags = CloseTracksProofreader().run(snapshot)
    assert len(flags) == 1
    assert "one nucleus detected twice" in flags[0].reason
    assert "closest 2.0 px" in flags[0].reason
    # no swap (ratio 0), so the score is close_dist / (closest + close_dist / 10)
    assert flags[0].score == pytest.approx(10.0 / (2.0 + 1.0))

    flags = CloseTracksProofreader(duplicate=None).run(snapshot)
    assert "detected twice" not in flags[0].reason
    assert flags[0].score < 1


def test_close_tracks_3d():
    p, q = crossing(6.0)
    p3 = [(t, 7.0, y, x) for t, y, x in p]
    q3 = [(t, 7.0, y, x) for t, y, x in q]
    snapshot = make_snapshot({1: p3[:5] + q3[5:], 2: q3[:5] + p3[5:]})
    assert snapshot.ndim_space == 3

    flags = CloseTracksProofreader().run(snapshot)
    assert len(flags) == 1
    assert flags[0].score > 1
    assert "possible ID swap" in flags[0].reason


# ---------------------------------------------------------------------- general


def test_empty_snapshot():
    snapshot = TracksSnapshot.from_arrays([], [], np.zeros((0, 2)), [], [])
    assert snapshot.tracklets() == {}
    assert snapshot.frames() == {}
    assert JumpProofreader().run(snapshot) == []
    assert CloseTracksProofreader().run(snapshot) == []
    assert (
        run_proofreaders([JumpProofreader(), CloseTracksProofreader()], snapshot) == []
    )


def _mixed_snapshot() -> TracksSnapshot:
    """A crossing with an ID swap, plus a far-away track with a jump and back."""
    p, q = crossing(6.0)
    jumper = straight([0, 1, 2, 3, 4, 24, 6, 7, 8, 9, 10], y=500)
    stepper = straight([0, 1, 2, 3, 4, 40, 41, 42, 43, 44], y=1000)
    return make_snapshot({1: p[:5] + q[5:], 2: q[:5] + p[5:], 3: jumper, 4: stepper})


def test_run_proofreaders_sorted_and_progress():
    snapshot = _mixed_snapshot()
    progress: list[float] = []

    flags = run_proofreaders(
        [JumpProofreader(), CloseTracksProofreader()], snapshot, progress.append
    )

    assert {flag.detector for flag in flags} == {"Jump", "Close tracks"}
    scores = [flag.score for flag in flags]
    assert scores == sorted(scores, reverse=True)
    assert all(isinstance(flag, Flag) for flag in flags)

    assert progress
    assert progress[-1] == pytest.approx(1.0)
    assert all(0.0 <= value <= 1.0 for value in progress)
    assert progress == sorted(progress)


def test_anchor_nodes_are_flag_nodes():
    flags = run_proofreaders(
        [JumpProofreader(), CloseTracksProofreader()], _mixed_snapshot()
    )
    assert {flag.detector for flag in flags} == {"Jump", "Close tracks"}
    for flag in flags:
        assert flag.anchor_nodes
        assert set(flag.anchor_nodes) <= set(flag.nodes)
        assert flag.focus_node in flag.anchor_nodes
        expected = 2 if flag.detector == "Close tracks" else 1
        assert len(set(flag.anchor_nodes)) == expected


def test_close_tracks_anchor_nodes_across_missing_detection():
    # track 2 has no node in frame 5; the anchors are still in the last close frame
    p, q = crossing(6.0)
    track_1 = p[:5] + q[5:]
    track_2 = [node for node in q[:5] + p[5:] if node[0] != 5]
    snapshot = make_snapshot({1: track_1, 2: track_2})
    (flag,) = CloseTracksProofreader().run(snapshot)
    t2 = flag.time_range[1]
    assert flag.anchor_nodes == (node_at(snapshot, 1, t2), node_at(snapshot, 2, t2))


def test_run_proofreaders_without_proofreaders():
    progress: list[float] = []
    assert run_proofreaders([], _mixed_snapshot(), progress.append) == []


@pytest.mark.parametrize("proofreader", [JumpProofreader(), CloseTracksProofreader()])
def test_should_stop_raises(proofreader):
    snapshot = _mixed_snapshot()
    with pytest.raises(ProofreadingStopped):
        proofreader.run(snapshot, should_stop=lambda: True)
    with pytest.raises(ProofreadingStopped):
        run_proofreaders([proofreader], snapshot, should_stop=lambda: True)


def test_should_stop_false_runs_to_end():
    flags = run_proofreaders(
        [JumpProofreader(), CloseTracksProofreader()],
        _mixed_snapshot(),
        should_stop=lambda: False,
    )
    assert flags


class _CountingProofreader(Proofreader):
    """Reports a few progress values and returns a flag with a given score."""

    name = "Counting"

    def __init__(self, score: float):
        self.score = score

    def run(self, snapshot, progress=None, should_stop=None):
        for fraction in (0.0, 0.5, 2.0):  # 2.0: out of range on purpose
            if progress is not None:
                progress(fraction)
        return [
            Flag(
                detector=self.name,
                score=self.score,
                reason="",
                nodes=(),
                focus_node=0,
                time_range=(0, 0),
                track_ids=(),
            )
        ]


def test_run_proofreaders_scales_progress():
    progress: list[float] = []
    flags = run_proofreaders(
        [_CountingProofreader(0.5), _CountingProofreader(3.0)],
        _mixed_snapshot(),
        progress.append,
    )
    assert [flag.score for flag in flags] == [3.0, 0.5]
    # first proofreader covers 0-0.5, the second 0.5-1, and fractions are clamped
    assert progress == pytest.approx([0.0, 0.25, 0.5, 0.5, 0.5, 0.75, 1.0, 1.0])


def test_close_tracks_duplicate_score_is_capped():
    p, q = crossing(0.0)  # the two centres coincide at frame 5
    flags = CloseTracksProofreader().run(make_snapshot({1: p, 2: q}))
    assert len(flags) == 1
    assert flags[0].score == pytest.approx(10.0)


def test_close_tracks_swap_score_is_bounded():
    p, q = crossing(6.0)
    flags = CloseTracksProofreader().run(
        make_snapshot({1: p[:5] + q[5:], 2: q[:5] + p[5:]})
    )
    assert 1 < flags[0].score < 100


def test_close_tracks_swap_found_across_missing_detection():
    # track 2 has no node in frame 5 (e.g. both nuclei segmented as one)
    p, q = crossing(6.0)
    track_1 = p[:5] + q[5:]
    track_2 = [node for node in q[:5] + p[5:] if node[0] != 5]
    flags = CloseTracksProofreader().run(make_snapshot({1: track_1, 2: track_2}))
    assert len(flags) == 1
    assert "possible ID swap" in flags[0].reason


def test_jump_and_return_flagged_with_window_one():
    xs = [0, 1, 2, 3, 4, 30, 6, 7, 8, 9]
    flags = JumpProofreader(window=1, min_step=0.1).run(
        make_snapshot({1: straight(xs)})
    )
    assert len(flags) == 1
    assert len(flags[0].nodes) == 3


def test_jump_zero_min_step_and_still_track_no_error():
    xs = [0, 0, 0, 0, 10, 10, 10, 10]
    flags = JumpProofreader(min_step=0).run(make_snapshot({1: straight(xs)}))
    assert len(flags) == 1
    assert np.isfinite(flags[0].score)


def test_jump_swap_needs_both_links_shorter():
    # a1 -> b1 gets longer when swapped, so this is not reported as a swap
    snapshot = make_snapshot(
        {
            1: [(t, 0.0, 0.0) for t in range(5)]
            + [(5, 30.0, 0.0)]
            + [(t, 30.0, 0.0) for t in range(6, 10)],
            2: [(t, 0.0, 50.0) for t in range(5)]
            + [(5, 0.0, 10.0)]
            + [(t, 0.0, 10.0) for t in range(6, 10)],
        }
    )
    flags = JumpProofreader(min_step=0.1).run(snapshot)
    assert len(flags) == 2
    assert all("possible ID swap" not in flag.reason for flag in flags)


# ---------------------------------------------------------------------- diameter


def _two_steps() -> list[tuple]:
    """1 px/frame for 30 frames, with a 7 px step at 5 -> 6 and at 25 -> 26."""
    xs = [t + (6 if t >= 6 else 0) + (6 if t >= 26 else 0) for t in range(30)]
    return straight(xs)


def test_jump_min_step_follows_diameter_per_frame():
    # nuclei shrink from 20 px to 8 px in frame 15; the default is never used
    snapshot = make_snapshot(
        {1: _two_steps()},
        default_diameter=1000.0,
        frame_diameter=lambda t: 20.0 if t < 15 else 8.0,
    )
    assert snapshot.diameter_at(5) == pytest.approx(20.0)
    assert snapshot.diameter_at(25) == pytest.approx(8.0)

    flags = JumpProofreader().run(snapshot)

    # the same 7 px step: under 0.5 × 20 px in frame 5, over 0.5 × 8 px in frame 25
    assert len(flags) == 1
    assert flags[0].time_range == (25, 26)
    assert flags[0].score == pytest.approx(7 / 4)


def test_jump_min_step_with_one_diameter():
    # control: with 10 px everywhere both steps are over 5 px
    flags = JumpProofreader().run(make_snapshot({1: _two_steps()}))
    assert sorted(flag.time_range for flag in flags) == [(5, 6), (25, 26)]
    assert all(flag.score == pytest.approx(7 / 5) for flag in flags)


@pytest.mark.parametrize(("default", "n_flags"), [(20.0, 0), (8.0, 2)])
def test_jump_unknown_diameters_use_default(default, n_flags):
    snapshot = make_snapshot(
        {1: _two_steps()}, default_diameter=default, frame_diameter=lambda t: np.nan
    )
    assert snapshot.frame_diameters == {}
    assert len(JumpProofreader().run(snapshot)) == n_flags


def test_jump_min_step_scales_with_diameter():
    # one 7 px step: over 0.5 × 10 px but not over 1.0 × 10 px
    snapshot = make_snapshot({1: _two_steps()[:20]})
    assert len(JumpProofreader(min_step=0.5).run(snapshot)) == 1
    assert JumpProofreader(min_step=1.0).run(snapshot) == []


def _swapped_crossing(frame_diameter=None, default_diameter=DIAMETER):
    p, q = crossing(6.0)
    return make_snapshot(
        {1: p[:5] + q[5:], 2: q[:5] + p[5:]},
        default_diameter=default_diameter,
        frame_diameter=frame_diameter,
    )


def test_close_tracks_use_diameter_per_frame():
    # 10 px per frame from the data, a default of 1 px that is never used
    snapshot = _swapped_crossing(frame_diameter=lambda t: 10.0, default_diameter=1.0)
    (flag,) = CloseTracksProofreader().run(snapshot)
    assert "within 10.0 px (1× the nucleus diameter of 10.0 px)" in flag.reason
    assert flag.time_range == (4, 6)

    # with 5 px nuclei the closest distance, 6 px, is not close
    snapshot = _swapped_crossing(frame_diameter=lambda t: 5.0, default_diameter=10.0)
    assert CloseTracksProofreader().run(snapshot) == []


def test_close_tracks_distances_in_diameters():
    snapshot = _swapped_crossing()
    # close 0.5 × 10 px = 5 px: the closest distance, 6 px, is not close
    assert CloseTracksProofreader(close=0.5).run(snapshot) == []
    # apart 3 × 10 px = 30 px: the tracks are never that far apart before the run
    assert CloseTracksProofreader(far=3.0).run(snapshot) == []
    # duplicate 0.7 × 10 px = 7 px: closest 6 px is a possible duplicate
    (flag,) = CloseTracksProofreader(duplicate=0.7).run(snapshot)
    assert "detected twice" in flag.reason


def test_close_tracks_reason_in_um():
    p, q = crossing(6.0)
    snapshot = make_snapshot({1: p[:5] + q[5:], 2: q[:5] + p[5:]}, has_scale=True)
    (flag,) = CloseTracksProofreader().run(snapshot)
    assert "nucleus diameter of 10.0 µm" in flag.reason
