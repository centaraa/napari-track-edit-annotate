"""Tests for TracksSnapshot: copying a Tracks object into plain arrays."""

from __future__ import annotations

import math

import numpy as np
import pytest
from funtracks.data_model import Tracks
from funtracks.utils.tracksdata_utils import create_empty_graph

from napari_track_edit.proofreading import TracksSnapshot
from napari_track_edit.proofreading.snapshot import (
    CONTINUATION,
    DIVISION,
    MERGE,
    diameters_from_sizes,
    node_diameters,
    node_sizes,
)


def _rows(snapshot: TracksSnapshot) -> dict[int, int]:
    """Row of each node id."""
    return {int(node): row for row, node in enumerate(snapshot.node_ids)}


def _tracklets(snapshot: TracksSnapshot) -> dict[int, np.ndarray]:
    """Rows of each tracklet, sorted by time."""
    order = np.lexsort((snapshot.times, snapshot.track_ids))
    splits = np.flatnonzero(np.diff(snapshot.track_ids[order])) + 1
    return {
        int(snapshot.track_ids[rows[0]]): rows
        for rows in np.split(order, splits)
        if len(rows) > 0
    }


def _check_against_tracks(snapshot: TracksSnapshot, tracks: Tracks) -> None:
    node_ids = [int(n) for n in tracks.graph_solution.node_ids()]
    assert sorted(snapshot.node_ids.tolist()) == sorted(node_ids)
    np.testing.assert_array_equal(
        snapshot.positions, tracks.get_positions(snapshot.node_ids.tolist())
    )
    for row, node in enumerate(snapshot.node_ids):
        node = int(node)
        assert _rows(snapshot)[node] == row
        assert snapshot.times[row] == tracks.get_time(node)
        assert snapshot.track_ids[row] == tracks.get_track_id(node)
    assert snapshot.has_scale == (tracks.scale is not None)


def _check_tracklets(snapshot: TracksSnapshot) -> None:
    tracklets = _tracklets(snapshot)
    all_rows = np.concatenate(list(tracklets.values()))
    assert sorted(all_rows.tolist()) == list(range(len(snapshot.node_ids)))
    for track_id, rows in tracklets.items():
        assert np.all(snapshot.track_ids[rows] == track_id)
        assert np.all(np.diff(snapshot.times[rows]) > 0)


def test_from_tracks_2d(solution_tracks_2d):
    tracks = solution_tracks_2d
    snapshot = TracksSnapshot.from_tracks(tracks)

    assert len(snapshot.node_ids) == 6
    assert snapshot.positions.shape[1] == 2
    assert snapshot.positions.shape == (6, 2)
    assert sorted(map(tuple, snapshot.edges.tolist())) == [
        (1, 2),
        (1, 3),
        (3, 4),
        (4, 5),
    ]
    _check_against_tracks(snapshot, tracks)
    _check_tracklets(snapshot)

    row = _rows(snapshot)
    # node 1 divides into 2 and 3; 3 -> 4 -> 5 is one tracklet; 6 is on its own
    assert snapshot.n_children[row[1]] == 2
    assert snapshot.parent_row[row[2]] == row[1]
    assert snapshot.parent_row[row[3]] == row[1]
    assert snapshot.parent_row[row[1]] == -1
    assert snapshot.parent_row[row[6]] == -1
    assert snapshot.n_children[row[5]] == 0

    tracklets = _tracklets(snapshot)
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
    assert snapshot.positions.shape[1] == 3
    assert snapshot.positions.shape == (4, 3)
    _check_against_tracks(snapshot, tracks)
    _check_tracklets(snapshot)

    row = _rows(snapshot)
    # 1 -> 2, and 2 divides into 3 and 4
    assert snapshot.parent_row[row[1]] == -1
    assert snapshot.parent_row[row[2]] == row[1]
    assert snapshot.parent_row[row[3]] == row[2]
    assert snapshot.parent_row[row[4]] == row[2]
    assert snapshot.n_children.tolist() == [
        {1: 1, 2: 2, 3: 0, 4: 0}[int(n)] for n in snapshot.node_ids
    ]

    # mother and daughters are three tracklets; 1 and 2 share one
    tracklets = _tracklets(snapshot)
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
    tracklets = _tracklets(snapshot)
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


# ---------------------------------------------------------------------- sizes


def test_node_sizes_from_num_pixels(solution_tracks_2d):
    tracks = solution_tracks_2d
    _set_size(tracks, "num_pixels", {1: 100.0, 2: 0.0, 3: None, 4: -5.0, 5: 400.0})

    sizes = node_sizes(tracks, [1, 2, 3, 4, 5], (0.5, 2.0))

    # a voxel count times the voxel area; 0, None and negative sizes are unknown
    assert sizes[0] == pytest.approx(100.0)
    assert np.all(np.isnan(sizes[1:4]))
    assert sizes[4] == pytest.approx(400.0)


def test_node_sizes_3d_volume(solution_tracks_3d):
    tracks = solution_tracks_3d
    _set_size(tracks, "num_pixels", {1: 50.0, 2: 10.0})
    assert node_sizes(tracks, [1, 2], (2.0, 1.0, 0.5)) == pytest.approx([50.0, 10.0])
    assert node_sizes(tracks, [2], (2.0, 3.0, 0.5)) == pytest.approx([30.0])


@pytest.mark.parametrize("scale", [None, [1.0, 2.0, 2.0]])
def test_node_sizes_from_area(graph_2d, scale):
    tracks = Tracks(graph=graph_2d, ndim=3, time_attr="t", scale=scale)
    _set_size(tracks, "area", {1: 40.0})
    # physical already with a scale, a pixel count without
    expected = 40.0 if scale is not None else 40.0 * 0.25
    assert node_sizes(tracks, [1], (0.5, 0.5)) == pytest.approx([expected])


def test_node_sizes_without_size_feature(solution_tracks_2d_without_segmentation):
    assert node_sizes(solution_tracks_2d_without_segmentation, [1], (1.0, 1.0)) is None


def test_diameters_from_sizes():
    sizes = np.array([math.pi, 100.0, np.nan])
    # a circle of area pi has diameter 2, a sphere of volume pi / 6 diameter 1
    assert diameters_from_sizes(sizes, 2)[:2] == pytest.approx([2.0, _circle(100.0)])
    assert np.isnan(diameters_from_sizes(sizes, 2)[2])
    assert diameters_from_sizes(np.array([math.pi / 6, 100.0]), 3) == pytest.approx(
        [1.0, _sphere(100.0)]
    )


def test_from_arrays_sizes():
    snapshot = TracksSnapshot.from_arrays(
        [1, 2], [0, 1], [[0.0, 0.0]] * 2, [1, 1], [(1, 2)], sizes=[10, 20]
    )
    assert snapshot.sizes.dtype == np.float64
    assert snapshot.sizes.tolist() == [10.0, 20.0]
    # sizes alone don't give diameters
    assert snapshot.diameters is None
    assert TracksSnapshot.from_arrays([1], [0], [[0.0, 0.0]], [1]).sizes is None


@pytest.mark.parametrize("per_frame", [True, False])
def test_from_tracks_sizes(solution_tracks_2d, per_frame):
    tracks = solution_tracks_2d
    nodes = [int(n) for n in tracks.graph_solution.node_ids()]
    _set_size(tracks, "num_pixels", {n: 10.0 * n for n in nodes})

    snapshot = TracksSnapshot.from_tracks(
        tracks, voxel_size=(0.5, 0.5), diameter_per_frame=per_frame
    )

    # the sizes are there with or without diameters per frame, in the same rows
    expected = [10.0 * int(n) * 0.25 for n in snapshot.node_ids]
    assert snapshot.sizes == pytest.approx(expected)
    if per_frame:
        assert snapshot.diameters == pytest.approx(
            diameters_from_sizes(snapshot.sizes, 2)
        )
    else:
        assert snapshot.diameters is None


def test_from_tracks_without_sizes(solution_tracks_2d_without_segmentation):
    snapshot = TracksSnapshot.from_tracks(solution_tracks_2d_without_segmentation)
    assert snapshot.sizes is None
    assert snapshot.diameters is None


def test_frame_diameters_with_unsorted_times():
    # nodes given out of time order, several per frame, some unknown
    nan = float("nan")
    snapshot = TracksSnapshot.from_arrays(
        node_ids=[1, 2, 3, 4, 5, 6, 7],
        times=[4, 0, 2, 0, 4, 2, 7],
        positions=np.zeros((7, 2)),
        track_ids=[1, 2, 3, 4, 5, 6, 7],
        diameters=[40.0, 10.0, 20.0, 12.0, nan, 30.0, 5.0],
        diameter_window=1,
    )
    # frame 0: 10, 12; frame 2: 20, 30; frame 4: 40; frame 7: 5
    assert snapshot.frame_diameters == pytest.approx(
        {0: 11.0, 2: 25.0, 4: 40.0, 7: 5.0}
    )
    snapshot = TracksSnapshot.from_arrays(
        node_ids=[1, 2, 3, 4, 5, 6, 7],
        times=[4, 0, 2, 0, 4, 2, 7],
        positions=np.zeros((7, 2)),
        track_ids=[1, 2, 3, 4, 5, 6, 7],
        diameters=[40.0, 10.0, 20.0, 12.0, nan, 30.0, 5.0],
        diameter_window=2,
    )
    # frame 2 sees frames 0-4: 10, 12, 20, 30, 40; frame 7 sees frame 7 only
    assert snapshot.diameter_at(2) == pytest.approx(20.0)
    assert snapshot.diameter_at(0) == pytest.approx(16.0)
    assert snapshot.diameter_at(7) == pytest.approx(5.0)


def test_diameters_at_matches_diameter_at():
    snapshot = TracksSnapshot.from_arrays(
        [1, 2, 3],
        [0, 2, 5],
        np.zeros((3, 2)),
        [1, 1, 1],
        diameters=[4.0, 6.0, 8.0],
        default_diameter=3.0,
        diameter_window=0,
    )
    times = np.array([5, 0, 1, 2, 7])
    np.testing.assert_allclose(
        snapshot.diameters_at(times), [snapshot.diameter_at(t) for t in times]
    )
    plain = TracksSnapshot.from_arrays([1], [0], [[0.0, 0.0]], [1], default_diameter=2)
    np.testing.assert_allclose(plain.diameters_at(np.array([0, 3])), [2.0, 2.0])


# -------------------------------------------------------- positions already in µm


def test_positions_in_world_not_scaled_again(solution_tracks_2d):
    """Regression (double scaling): positions already in world units are not
    multiplied by the voxel size, which still converts the node sizes."""
    tracks = solution_tracks_2d
    _set_size(tracks, "num_pixels", dict.fromkeys(tracks.graph_solution.node_ids(), 4))
    snapshot = TracksSnapshot.from_tracks(
        tracks, voxel_size=(0.5, 2.0), positions_in_world=True
    )
    pixels = np.asarray(tracks.get_positions(snapshot.node_ids.tolist()))
    np.testing.assert_allclose(snapshot.positions, pixels)
    assert snapshot.has_scale
    np.testing.assert_allclose(snapshot.sizes, 4 * 0.5 * 2.0)
    # without a voxel size, they are taken as they are, too
    plain = TracksSnapshot.from_tracks(tracks, positions_in_world=True)
    np.testing.assert_allclose(plain.positions, pixels)
    assert plain.has_scale


def _geff_with_axes_scale(tracks: Tracks, path, scale, legacy=False):
    """Export tracks to a geff and give its space axes a scale."""
    import json

    from funtracks.import_export import export_to_geff

    export_to_geff(tracks, path, overwrite=True, save_segmentation=False)
    store = path / "tracks.geff" if (path / "tracks.geff").exists() else path
    attrs_file = store / ".zattrs"
    if not attrs_file.exists():
        attrs_file = store / "zarr.json"
    attrs = json.loads(attrs_file.read_text())
    geff = attrs["geff"] if "geff" in attrs else attrs["attributes"]["geff"]
    space = [ax for ax in geff["axes"] if ax["type"] == "space"]
    for ax, value in zip(space, scale or [None] * len(space), strict=True):
        if value is not None:
            ax["scale"] = value
    if legacy:
        geff.setdefault("extra", {}).setdefault("funtracks", {}).pop("version", None)
    attrs_file.write_text(json.dumps(attrs))
    return store


def test_geff_axes_scale_recorded(solution_tracks_2d, tmp_path):
    """A geff whose axes declare a scale: funtracks scales the positions on import
    but the tracks get no scale; the scale is recorded with the tracks."""
    from funtracks.import_export import import_from_geff

    from napari_track_edit.proofreading.snapshot import (
        geff_axes_scale,
        positions_axes_scale,
        record_geff_axes_scale,
    )

    plain_store = _geff_with_axes_scale(solution_tracks_2d, tmp_path / "a", [])
    assert geff_axes_scale(plain_store) is None
    store = _geff_with_axes_scale(solution_tracks_2d, tmp_path / "b", [2.0, 0.5])
    assert geff_axes_scale(store) == (2.0, 0.5)

    plain = import_from_geff(plain_store)
    loaded = import_from_geff(store)
    assert loaded.scale is None  # funtracks keeps no record of the axes scale
    node = int(loaded.graph_solution.node_ids()[0])
    np.testing.assert_allclose(
        loaded.get_positions([node]), np.asarray(plain.get_positions([node])) * [2, 0.5]
    )
    assert positions_axes_scale(loaded) is None
    record_geff_axes_scale(loaded, store)
    assert positions_axes_scale(loaded) == (2.0, 0.5)
    record_geff_axes_scale(plain, plain_store)
    assert positions_axes_scale(plain) is None
    # not a geff: nothing
    assert geff_axes_scale(tmp_path / "nothing") is None
    record_geff_axes_scale(plain, None)
    assert positions_axes_scale(plain) is None


def test_legacy_funtracks_geff_axes_scale_not_recorded(solution_tracks_2d, tmp_path):
    """Old funtracks wrote the segmentation scale on the axes and did not scale the
    positions on import (the scale becomes Tracks.scale)."""
    from napari_track_edit.proofreading.snapshot import geff_axes_scale

    store = _geff_with_axes_scale(
        solution_tracks_2d, tmp_path / "c", [2.0, 0.5], legacy=True
    )
    assert geff_axes_scale(store) is None


# ------------------------------------------------------------ gaps and boundaries


def test_positions_axes_scale_of_objects_without_weak_references():
    """Objects that cannot be weakly referenced have no recorded scale."""
    from napari_track_edit.proofreading.snapshot import positions_axes_scale

    assert positions_axes_scale(5) is None
    assert positions_axes_scale("tracks") is None


def test_geff_axes_scale_not_recorded_for_tracks_with_scale(graph_2d, tmp_path):
    """Tracks with a scale have positions in world units anyway: nothing recorded."""
    from funtracks.import_export import import_from_geff

    from napari_track_edit.proofreading.snapshot import (
        positions_axes_scale,
        record_geff_axes_scale,
    )

    plain = Tracks(graph=graph_2d, ndim=3, time_attr="t")
    store = _geff_with_axes_scale(plain, tmp_path / "s", [2.0, 0.5])
    loaded = import_from_geff(store)
    scaled = Tracks(graph=graph_2d, ndim=3, time_attr="t", scale=[1.0, 2.0, 0.5])
    record_geff_axes_scale(scaled, store)
    assert positions_axes_scale(scaled) is None
    # the same store recorded for tracks without a scale
    record_geff_axes_scale(loaded, store)
    assert positions_axes_scale(loaded) == (2.0, 0.5)


def test_geff_axes_scale_with_one_axis_declared(solution_tracks_2d, tmp_path):
    """Axes without a scale count as 1.0 when another axis declares one."""
    from napari_track_edit.proofreading.snapshot import geff_axes_scale

    store = _geff_with_axes_scale(solution_tracks_2d, tmp_path / "o", [None, 0.5])
    assert geff_axes_scale(store) == (1.0, 0.5)


def test_geff_axes_scale_3d(solution_tracks_3d, tmp_path):
    from funtracks.import_export import import_from_geff

    from napari_track_edit.proofreading.snapshot import (
        geff_axes_scale,
        positions_axes_scale,
        record_geff_axes_scale,
    )

    store = _geff_with_axes_scale(solution_tracks_3d, tmp_path / "d", [3.0, 2.0, 0.5])
    assert geff_axes_scale(store) == (3.0, 2.0, 0.5)
    loaded = import_from_geff(store)
    assert loaded.scale is None
    record_geff_axes_scale(loaded, store)
    assert positions_axes_scale(loaded) == (3.0, 2.0, 0.5)


def test_geff_axes_scale_of_other_dimension_not_recorded(
    solution_tracks_2d, solution_tracks_3d, tmp_path
):
    """A 3D geff's axes scale does not fit 2D tracks: not recorded."""
    from napari_track_edit.proofreading.snapshot import (
        positions_axes_scale,
        record_geff_axes_scale,
    )

    store = _geff_with_axes_scale(solution_tracks_3d, tmp_path / "d", [3.0, 2.0, 0.5])
    tracks = solution_tracks_2d
    assert tracks.scale is None
    record_geff_axes_scale(tracks, store)
    assert positions_axes_scale(tracks) is None


def test_diameter_window_zero_uses_only_the_frame():
    snapshot = _diameter_snapshot([10.0, 40.0, 10.0, 10.0], window=0)
    assert snapshot.frame_diameters == {0: 10.0, 1: 40.0, 2: 10.0, 3: 10.0}


def test_diameter_window_larger_than_the_movie_uses_all_frames():
    snapshot = _diameter_snapshot([10.0, 40.0, 10.0, 20.0, 30.0], window=50)
    assert set(snapshot.frame_diameters.values()) == {20.0}


def test_diameters_at_unknown_and_empty_times():
    snapshot = _diameter_snapshot([10.0, np.nan, 30.0], window=0, default=7.0)
    np.testing.assert_allclose(
        snapshot.diameters_at([0, 1, 2, 99, -1]), [10, 7, 30, 7, 7]
    )
    assert snapshot.diameters_at(np.zeros(0)).shape == (0,)


# ------------------------------------------------------------------ link kinds


# Two tracks joined by a merge (as a person can make it), then a division:
#
#   1 -> 2 \
#            5 -> 6 -> 7 -> 8 -> 9
#   3 -> 4 /             \-> 10 -> 11
#
# Track ids as funtracks 2.2.1 gives them when such a graph is loaded: both branches
# and the merged node in one tracklet, so (track, frame) -> node is not unique.
MERGE_NODES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
MERGE_TIMES = [0, 1, 0, 1, 2, 3, 4, 5, 6, 5, 6]
MERGE_TRACKS = [1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 3]
MERGE_EDGES = [
    (1, 2),
    (2, 5),
    (3, 4),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (8, 9),
    (7, 10),
    (10, 11),
]
MERGE_KINDS = {
    (1, 2): CONTINUATION,
    (2, 5): MERGE,
    (3, 4): CONTINUATION,
    (4, 5): MERGE,
    (5, 6): CONTINUATION,
    (6, 7): CONTINUATION,
    (7, 8): DIVISION,
    (8, 9): CONTINUATION,
    (7, 10): DIVISION,
    (10, 11): CONTINUATION,
}
MERGE_SEGMENTS = {1: 1, 2: 1, 3: 3, 4: 3, 5: 5, 6: 5, 7: 5, 8: 8, 9: 8, 10: 10, 11: 10}


def _merge_snapshot(rng=None) -> TracksSnapshot:
    """The merge graph above; rows and edges shuffled with rng."""
    n, e = len(MERGE_NODES), len(MERGE_EDGES)
    rows = np.arange(n) if rng is None else rng.permutation(n)
    links = np.arange(e) if rng is None else rng.permutation(e)
    return TracksSnapshot.from_arrays(
        node_ids=np.array(MERGE_NODES)[rows],
        times=np.array(MERGE_TIMES)[rows],
        positions=np.array(MERGE_NODES, dtype=float)[rows],
        track_ids=np.array(MERGE_TRACKS)[rows],
        edges=np.array(MERGE_EDGES)[links],
    )


def _by_node(snapshot: TracksSnapshot, values) -> dict[int, int]:
    return dict(
        zip(snapshot.node_ids.tolist(), np.asarray(values).tolist(), strict=True)
    )


def _by_link(snapshot: TracksSnapshot, values) -> dict[tuple[int, int], int]:
    return dict(
        zip(
            map(tuple, snapshot.edges.tolist()),
            np.asarray(values).tolist(),
            strict=True,
        )
    )


@pytest.mark.parametrize("seed", [None, 0, 1, 2, 3])
def test_degrees_and_link_kinds_at_a_merge_and_a_division(seed):
    rng = None if seed is None else np.random.default_rng(seed)
    snapshot = _merge_snapshot(rng)
    parents = _by_node(snapshot, snapshot.n_parents)
    children = _by_node(snapshot, snapshot.n_children)
    assert parents == {
        1: 0,
        2: 1,
        3: 0,
        4: 1,
        5: 2,
        6: 1,
        7: 1,
        8: 1,
        9: 1,
        10: 1,
        11: 1,
    }
    assert children == {
        1: 1,
        2: 1,
        3: 1,
        4: 1,
        5: 1,
        6: 1,
        7: 2,
        8: 1,
        9: 0,
        10: 1,
        11: 0,
    }
    assert _by_link(snapshot, snapshot.link_kinds) == MERGE_KINDS
    np.testing.assert_array_equal(
        snapshot.node_ids[snapshot.source_rows], snapshot.edges[:, 0]
    )
    np.testing.assert_array_equal(
        snapshot.node_ids[snapshot.target_rows], snapshot.edges[:, 1]
    )


@pytest.mark.parametrize("seed", [None, 0, 1, 2, 3])
def test_parent_row_is_the_only_parent_and_independent_of_edge_order(seed):
    """A merge node has no parent_row (-1, like a root), whatever the order of its
    links: never "the last link wins"."""
    rng = None if seed is None else np.random.default_rng(seed)
    snapshot = _merge_snapshot(rng)
    parent = {
        node: (-1 if row < 0 else int(snapshot.node_ids[row]))
        for node, row in _by_node(snapshot, snapshot.parent_row).items()
    }
    assert parent == {
        1: -1,
        2: 1,
        3: -1,
        4: 3,
        5: -1,
        6: 5,
        7: 6,
        8: 7,
        9: 8,
        10: 7,
        11: 10,
    }


@pytest.mark.parametrize("seed", [None, 0, 1, 2, 3])
def test_segments_split_at_merges_and_divisions(seed):
    """Segments are chains of continuation links named by their first node; the
    two branches before the merge are two segments although they share a track
    id; a link into a merge belongs to its source's segment, a division link to the
    daughter's."""
    rng = None if seed is None else np.random.default_rng(seed)
    snapshot = _merge_snapshot(rng)
    assert _by_node(snapshot, snapshot.segment_ids) == MERGE_SEGMENTS
    assert _by_link(snapshot, snapshot.link_segments) == {
        (1, 2): 1,
        (2, 5): 1,
        (3, 4): 3,
        (4, 5): 3,
        (5, 6): 5,
        (6, 7): 5,
        (7, 8): 8,
        (8, 9): 8,
        (7, 10): 10,
        (10, 11): 10,
    }
    # (segment, frame) -> node is unique, unlike (track, frame)
    keys = list(
        zip(snapshot.segment_ids.tolist(), snapshot.times.tolist(), strict=True)
    )
    assert len(set(keys)) == len(keys)
    tracks = list(
        zip(snapshot.track_ids.tolist(), snapshot.times.tolist(), strict=True)
    )
    assert len(set(tracks)) < len(tracks)


def test_segments_of_a_division_cascade():
    """Two divisions two frames apart (a 3-way division made of two): five
    segments, the middle one two nodes long."""
    #   1 -> 2 -> 3 -> 5 -> 6
    #          \       \-> 7
    #           -> 4 -> 8 -> 9
    snapshot = TracksSnapshot.from_arrays(
        node_ids=[1, 2, 3, 4, 5, 6, 7, 8, 9],
        times=[0, 1, 2, 2, 3, 4, 4, 3, 4],
        positions=np.zeros(9),
        track_ids=[1, 1, 2, 3, 2, 4, 5, 3, 3],
        edges=[(1, 2), (2, 3), (2, 4), (3, 5), (5, 6), (5, 7), (4, 8), (8, 9)],
    )
    assert _by_node(snapshot, snapshot.segment_ids) == {
        1: 1,
        2: 1,
        3: 3,
        5: 3,
        4: 4,
        8: 4,
        9: 4,
        6: 6,
        7: 7,
    }
    assert set(_by_link(snapshot, snapshot.link_kinds).values()) == {
        CONTINUATION,
        DIVISION,
    }
    assert (snapshot.n_parents <= 1).all()


def test_segment_named_by_its_earliest_node_not_its_smallest_id():
    snapshot = TracksSnapshot.from_arrays(
        node_ids=[30, 20, 10],
        times=[0, 1, 2],
        positions=np.zeros(3),
        track_ids=[1, 1, 1],
        edges=[(30, 20), (20, 10)],
    )
    assert snapshot.segment_ids.tolist() == [30, 30, 30]


def test_derived_arrays_of_a_snapshot_without_nodes_or_links():
    empty = TracksSnapshot.from_arrays([], [], np.zeros((0, 2)), [])
    assert empty.segment_ids.shape == (0,)
    assert empty.link_kinds.shape == (0,)
    assert empty.link_segments.shape == (0,)
    lonely = TracksSnapshot.from_arrays([5, 6], [0, 0], np.zeros(2), [1, 2])
    assert lonely.segment_ids.tolist() == [5, 6]
    assert lonely.n_parents.tolist() == [0, 0]
    assert lonely.parent_row.tolist() == [-1, -1]


def test_from_tracks_with_a_merge_loaded_from_a_graph():
    """A node with two parents, built directly with tracksdata (funtracks refuses
    to add a second parent, but a loaded graph can have one)."""
    graph = create_empty_graph(node_attributes=["pos"], ndim=3)
    positions = dict(zip(MERGE_NODES, MERGE_NODES, strict=True))
    graph.bulk_add_nodes(
        nodes=[
            {"t": t, "pos": [0.0, float(positions[n])], "solution": True}
            for n, t in zip(MERGE_NODES, MERGE_TIMES, strict=True)
        ],
        indices=MERGE_NODES,
    )
    graph.bulk_add_edges(
        [{"source_id": s, "target_id": t, "solution": True} for s, t in MERGE_EDGES]
    )
    graph._update_metadata(shape=(7, 20, 20))
    tracks = Tracks(graph=graph, ndim=3, time_attr="t")
    snapshot = TracksSnapshot.from_tracks(tracks)
    assert _by_node(snapshot, snapshot.segment_ids) == MERGE_SEGMENTS
    assert _by_link(snapshot, snapshot.link_kinds) == MERGE_KINDS
