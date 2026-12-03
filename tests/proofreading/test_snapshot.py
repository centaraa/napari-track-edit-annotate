"""Tests for TracksSnapshot: copying a Tracks object into plain arrays."""

from __future__ import annotations

import math

import numpy as np
import pytest
from funtracks.data_model import Tracks
from funtracks.utils.tracksdata_utils import create_empty_graph

from napari_track_edit.proofreading import TracksSnapshot
from napari_track_edit.proofreading.snapshot import node_diameters


def _check_against_tracks(snapshot: TracksSnapshot, tracks: Tracks) -> None:
    node_ids = [int(n) for n in tracks.graph_solution.node_ids()]
    assert sorted(snapshot.node_ids.tolist()) == sorted(node_ids)
    np.testing.assert_array_equal(
        snapshot.positions, tracks.get_positions(snapshot.node_ids.tolist())
    )
    for row, node in enumerate(snapshot.node_ids):
        node = int(node)
        assert snapshot.row_of[node] == row
        assert snapshot.times[row] == tracks.get_time(node)
        assert snapshot.track_ids[row] == tracks.get_track_id(node)
    assert snapshot.has_scale == (tracks.scale is not None)


def _check_tracklets(snapshot: TracksSnapshot) -> None:
    tracklets = snapshot.tracklets()
    all_rows = np.concatenate(list(tracklets.values()))
    assert sorted(all_rows.tolist()) == list(range(len(snapshot.node_ids)))
    for track_id, rows in tracklets.items():
        assert np.all(snapshot.track_ids[rows] == track_id)
        assert np.all(np.diff(snapshot.times[rows]) > 0)


def test_from_tracks_2d(solution_tracks_2d):
    tracks = solution_tracks_2d
    snapshot = TracksSnapshot.from_tracks(tracks)

    assert len(snapshot.node_ids) == 6
    assert snapshot.ndim_space == 2
    assert snapshot.positions.shape == (6, 2)
    assert sorted(map(tuple, snapshot.edges.tolist())) == [
        (1, 2),
        (1, 3),
        (3, 4),
        (4, 5),
    ]
    _check_against_tracks(snapshot, tracks)
    _check_tracklets(snapshot)

    row = snapshot.row_of
    # node 1 divides into 2 and 3; 3 -> 4 -> 5 is one tracklet; 6 is on its own
    assert snapshot.n_children[row[1]] == 2
    assert snapshot.parent_row[row[2]] == row[1]
    assert snapshot.parent_row[row[3]] == row[1]
    assert snapshot.parent_row[row[1]] == -1
    assert snapshot.parent_row[row[6]] == -1
    assert snapshot.n_children[row[5]] == 0

    tracklets = snapshot.tracklets()
    assert len(tracklets) == 4
    track_3 = snapshot.track_ids[row[3]]
    np.testing.assert_array_equal(snapshot.node_ids[tracklets[int(track_3)]], [3, 4, 5])

    frames = snapshot.frames()
    assert sorted(frames) == [0, 1, 2, 4]
    assert sorted(snapshot.node_ids[frames[1]].tolist()) == [2, 3]
    assert sorted(snapshot.node_ids[frames[4]].tolist()) == [5, 6]


def test_from_tracks_3d_with_division(solution_tracks_3d_with_division):
    tracks = solution_tracks_3d_with_division
    snapshot = TracksSnapshot.from_tracks(tracks)

    assert len(snapshot.node_ids) == 4
    assert snapshot.ndim_space == 3
    assert snapshot.positions.shape == (4, 3)
    _check_against_tracks(snapshot, tracks)
    _check_tracklets(snapshot)

    row = snapshot.row_of
    # 1 -> 2, and 2 divides into 3 and 4
    assert snapshot.parent_row[row[1]] == -1
    assert snapshot.parent_row[row[2]] == row[1]
    assert snapshot.parent_row[row[3]] == row[2]
    assert snapshot.parent_row[row[4]] == row[2]
    assert snapshot.n_children.tolist() == [
        {1: 1, 2: 2, 3: 0, 4: 0}[int(n)] for n in snapshot.node_ids
    ]

    # mother and daughters are three tracklets; 1 and 2 share one
    tracklets = snapshot.tracklets()
    assert len(tracklets) == 3
    track_1 = int(snapshot.track_ids[row[1]])
    np.testing.assert_array_equal(snapshot.node_ids[tracklets[track_1]], [1, 2])
    assert snapshot.track_ids[row[3]] != snapshot.track_ids[row[4]]


def test_from_tracks_with_scale(graph_2d_without_segmentation):
    tracks = Tracks(
        graph=graph_2d_without_segmentation, ndim=3, time_attr="t", scale=[1, 2, 2]
    )
    snapshot = TracksSnapshot.from_tracks(tracks)
    assert snapshot.has_scale
    _check_against_tracks(snapshot, tracks)


def test_tracklets_sorted_by_time_when_rows_unsorted():
    # rows given out of time order and with tracks interleaved
    snapshot = TracksSnapshot.from_arrays(
        node_ids=[10, 11, 12, 13, 14],
        times=[2, 0, 1, 1, 0],
        positions=[[0, 2], [0, 0], [0, 1], [5, 1], [5, 0]],
        track_ids=[1, 1, 1, 2, 2],
        edges=[(11, 12), (12, 10), (14, 13)],
    )
    tracklets = snapshot.tracklets()
    np.testing.assert_array_equal(snapshot.node_ids[tracklets[1]], [11, 12, 10])
    np.testing.assert_array_equal(snapshot.node_ids[tracklets[2]], [14, 13])
    frames = snapshot.frames()
    assert sorted(snapshot.node_ids[frames[0]].tolist()) == [11, 14]
    assert sorted(snapshot.node_ids[frames[1]].tolist()) == [12, 13]


def test_from_arrays_1d_positions_and_no_edges():
    snapshot = TracksSnapshot.from_arrays([1, 2], [0, 1], [3.0, 4.0], [1, 1])
    assert snapshot.positions.shape == (2, 1)
    assert snapshot.edges.shape == (0, 2)
    assert snapshot.parent_row.tolist() == [-1, -1]
    assert snapshot.n_children.tolist() == [0, 0]


def test_snapshot_is_frozen():
    snapshot = TracksSnapshot.from_arrays([1], [0], [[0.0, 0.0]], [1])
    with pytest.raises(AttributeError):
        snapshot.has_scale = True


def test_voxel_size_scales_pixel_positions(solution_tracks_2d):
    tracks = solution_tracks_2d
    assert tracks.scale is None
    snapshot = TracksSnapshot.from_tracks(tracks, voxel_size=(0.5, 2.0))

    pixels = np.asarray(tracks.get_positions(snapshot.node_ids.tolist()))
    np.testing.assert_allclose(snapshot.positions, pixels * [0.5, 2.0])
    # positions are physical now
    assert snapshot.has_scale
    # the rest is the same as without a voxel size
    plain = TracksSnapshot.from_tracks(tracks)
    assert not plain.has_scale
    np.testing.assert_array_equal(snapshot.node_ids, plain.node_ids)
    np.testing.assert_array_equal(snapshot.times, plain.times)
    np.testing.assert_array_equal(snapshot.track_ids, plain.track_ids)
    np.testing.assert_array_equal(snapshot.edges, plain.edges)


def test_voxel_size_3d(solution_tracks_3d_with_division):
    tracks = solution_tracks_3d_with_division
    snapshot = TracksSnapshot.from_tracks(tracks, voxel_size=[2.0, 0.5, 0.25])
    pixels = np.asarray(tracks.get_positions(snapshot.node_ids.tolist()))
    np.testing.assert_allclose(snapshot.positions, pixels * [2.0, 0.5, 0.25])
    assert snapshot.has_scale


def test_voxel_size_ignored_with_scale(graph_2d_without_segmentation):
    tracks = Tracks(
        graph=graph_2d_without_segmentation, ndim=3, time_attr="t", scale=[1, 2, 2]
    )
    snapshot = TracksSnapshot.from_tracks(tracks, voxel_size=(0.5, 0.5))
    # the tracks' positions are world units already
    assert snapshot.has_scale
    _check_against_tracks(snapshot, tracks)
    # a wrong voxel size is not even looked at
    TracksSnapshot.from_tracks(tracks, voxel_size=(1.0, 1.0, 1.0))


@pytest.mark.parametrize("voxel_size", [(1.0,), (1.0, 1.0, 1.0)])
def test_voxel_size_wrong_length(solution_tracks_2d, voxel_size):
    with pytest.raises(ValueError, match="voxel_size needs 2 values"):
        TracksSnapshot.from_tracks(solution_tracks_2d, voxel_size=voxel_size)


def test_empty_tracks_with_voxel_size():
    graph = create_empty_graph(node_attributes=["pos"], ndim=3)
    graph._update_metadata(shape=(2, 10, 10))
    tracks = Tracks(graph=graph, ndim=3, time_attr="t")
    snapshot = TracksSnapshot.from_tracks(tracks, voxel_size=(0.5, 0.5))
    assert len(snapshot.node_ids) == 0
    assert snapshot.positions.shape == (0, 2)


def test_voxel_size_without_scale_keeps_pixels(solution_tracks_2d):
    # no voxel size and no scale: distances stay in pixels
    snapshot = TracksSnapshot.from_tracks(solution_tracks_2d)
    assert not snapshot.has_scale
    _check_against_tracks(snapshot, solution_tracks_2d)


# ---------------------------------------------------------------------- diameters


def _set_size(tracks: Tracks, key: str, values: dict[int, float | None]) -> None:
    """Give the tracks a node feature (num_pixels or area) with these values."""
    tracks.add_feature(
        key,
        {
            "feature_type": "node",
            "value_type": "float",
            "num_values": 1,
            "display_name": key,
            "default_value": 0.0,
        },
    )
    nodes = list(values)
    tracks._set_nodes_attrs(nodes, {key: [values[n] for n in nodes]})


def _circle(area: float) -> float:
    return math.sqrt(4 * area / math.pi)


def _sphere(volume: float) -> float:
    return (6 * volume / math.pi) ** (1 / 3)


def test_node_diameters_without_size_feature(solution_tracks_2d_without_segmentation):
    tracks = solution_tracks_2d_without_segmentation
    # the graph holds "area" values, but they are not a feature of the tracks
    assert "area" not in tracks.features
    assert node_diameters(tracks, [1, 2], (1.0, 1.0)) is None
    snapshot = TracksSnapshot.from_tracks(tracks, default_diameter=7.0)
    assert snapshot.diameters is None
    assert snapshot.frame_diameters == {}
    assert snapshot.diameter_at(0) == pytest.approx(7.0)


def test_node_diameters_2d_circle_from_num_pixels(solution_tracks_2d):
    tracks = solution_tracks_2d
    _set_size(tracks, "num_pixels", {1: 100.0, 2: 0.0, 3: None, 4: -5.0, 5: 400.0})

    diameters = node_diameters(tracks, [1, 2, 3, 4, 5], (0.5, 0.5))

    # 100 px of 0.25 µm² are 25 µm², a circle of that area; 0, None and negative
    # sizes are unknown
    assert diameters[0] == pytest.approx(_circle(25.0))
    assert np.all(np.isnan(diameters[1:4]))
    assert diameters[4] == pytest.approx(_circle(100.0))


def test_node_diameters_3d_sphere_from_num_pixels(solution_tracks_3d):
    tracks = solution_tracks_3d
    _set_size(tracks, "num_pixels", {1: 50.0, 2: 50.0, 3: 400.0})

    diameters = node_diameters(tracks, [1, 2, 3], (2.0, 1.0, 1.0))

    # 50 voxels of 2 µm³ are 100 µm³, a sphere of that volume
    assert diameters == pytest.approx([_sphere(100.0), _sphere(100.0), _sphere(800.0)])


@pytest.mark.parametrize("scale", [None, [1.0, 2.0, 2.0]])
def test_node_diameters_from_area(graph_2d, scale):
    tracks = Tracks(graph=graph_2d, ndim=3, time_attr="t", scale=scale)
    _set_size(tracks, "area", {1: 40.0, 2: 40.0})

    diameters = node_diameters(tracks, [1, 2], (0.5, 0.5))

    # the area of tracks with a scale is physical already: no voxel size again;
    # without a scale it is a pixel count
    area = 40.0 if scale is not None else 40.0 * 0.25
    assert diameters == pytest.approx([_circle(area)] * 2)


def test_node_diameters_prefer_num_pixels(solution_tracks_2d):
    tracks = solution_tracks_2d
    _set_size(tracks, "area", {1: 400.0})
    _set_size(tracks, "num_pixels", {1: 100.0})
    assert node_diameters(tracks, [1], (1.0, 1.0)) == pytest.approx([_circle(100.0)])


def test_from_tracks_diameters_use_voxel_size(solution_tracks_2d):
    tracks = solution_tracks_2d
    nodes = [int(n) for n in tracks.graph_solution.node_ids()]
    _set_size(tracks, "num_pixels", dict.fromkeys(nodes, 100.0))

    snapshot = TracksSnapshot.from_tracks(tracks, voxel_size=(0.5, 0.5))
    assert snapshot.diameters == pytest.approx([_circle(25.0)] * len(nodes))
    assert snapshot.diameter_at(0) == pytest.approx(_circle(25.0))

    # without a voxel size the diameter is in pixels, like the positions
    snapshot = TracksSnapshot.from_tracks(tracks)
    assert snapshot.diameter_at(0) == pytest.approx(_circle(100.0))


def test_from_tracks_diameters_use_scale(graph_2d):
    tracks = Tracks(graph=graph_2d, ndim=3, time_attr="t", scale=[1.0, 2.0, 2.0])
    nodes = [int(n) for n in tracks.graph_solution.node_ids()]
    _set_size(tracks, "num_pixels", dict.fromkeys(nodes, 100.0))

    # the scale is used, the voxel size ignored: 100 px of 4 µm²
    snapshot = TracksSnapshot.from_tracks(tracks, voxel_size=(0.5, 0.5))
    assert snapshot.diameter_at(1) == pytest.approx(_circle(400.0))


def test_from_tracks_diameter_per_frame_off(solution_tracks_2d):
    tracks = solution_tracks_2d
    nodes = [int(n) for n in tracks.graph_solution.node_ids()]
    _set_size(tracks, "num_pixels", dict.fromkeys(nodes, 100.0))

    snapshot = TracksSnapshot.from_tracks(
        tracks, default_diameter=12.0, diameter_per_frame=False
    )

    assert snapshot.diameters is None
    assert snapshot.frame_diameters == {}
    assert snapshot.default_diameter == pytest.approx(12.0)
    assert all(snapshot.diameter_at(t) == pytest.approx(12.0) for t in range(5))


def _diameter_snapshot(diameters, window: int = 2, default: float = 99.0):
    """One node per frame 0, 1, 2, ... with these diameters."""
    n = len(diameters)
    return TracksSnapshot.from_arrays(
        node_ids=range(1, n + 1),
        times=range(n),
        positions=np.zeros((n, 2)),
        track_ids=[1] * n,
        diameters=diameters,
        default_diameter=default,
        diameter_window=window,
    )


def test_frame_diameters_median_over_window():
    # one merged nucleus (40) in frame 2 among nuclei of 10
    diameters = [10.0, 10.0, 40.0, 10.0, 10.0, 10.0]

    snapshot = _diameter_snapshot(diameters, window=2)
    # median over frames 0-4: the outlier has no effect
    assert snapshot.diameter_at(2) == pytest.approx(10.0)
    assert set(snapshot.frame_diameters) == set(range(6))

    # window 0: each frame on its own
    snapshot = _diameter_snapshot(diameters, window=0)
    assert snapshot.diameter_at(2) == pytest.approx(40.0)
    assert snapshot.diameter_at(3) == pytest.approx(10.0)


def test_frame_diameters_follow_shrinking_nuclei():
    diameters = [20.0, 20.0, 20.0, 20.0, 10.0, 10.0, 10.0, 10.0]
    snapshot = _diameter_snapshot(diameters, window=1)
    # frames 3 and 4 are medians of 20, 20, 10 and of 20, 10, 10
    assert [snapshot.diameter_at(t) for t in range(8)] == pytest.approx(
        [20.0, 20.0, 20.0, 20.0, 10.0, 10.0, 10.0, 10.0]
    )


def test_diameter_at_falls_back_to_default():
    nan = float("nan")
    snapshot = _diameter_snapshot([10.0, 12.0, nan, nan, nan, nan], window=1)
    # frame 2 has no known diameter of its own, but frame 1 is within the window
    assert snapshot.diameter_at(2) == pytest.approx(12.0)
    # frames 3-5: nothing known within one frame
    assert 4 not in snapshot.frame_diameters
    assert snapshot.diameter_at(4) == pytest.approx(99.0)
    # frames without nodes
    assert snapshot.diameter_at(100) == pytest.approx(99.0)
    assert snapshot.diameter_at(-1) == pytest.approx(99.0)


def test_diameter_at_without_diameters():
    snapshot = TracksSnapshot.from_arrays([1, 2], [0, 1], [[0.0, 0.0]] * 2, [1, 1])
    assert snapshot.diameters is None
    assert snapshot.default_diameter == 1.0
    assert snapshot.frame_diameters == {}
    assert snapshot.diameter_at(0) == 1.0

    snapshot = TracksSnapshot.from_arrays(
        [1, 2], [0, 1], [[0.0, 0.0]] * 2, [1, 1], default_diameter=8
    )
    assert snapshot.diameter_at(np.int64(1)) == pytest.approx(8.0)


def test_empty_tracks_default_diameter():
    graph = create_empty_graph(node_attributes=["pos"], ndim=3)
    graph._update_metadata(shape=(2, 10, 10))
    tracks = Tracks(graph=graph, ndim=3, time_attr="t")
    snapshot = TracksSnapshot.from_tracks(tracks, default_diameter=6.0)
    assert snapshot.diameter_at(0) == pytest.approx(6.0)
