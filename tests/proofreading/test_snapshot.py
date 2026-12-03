"""Tests for TracksSnapshot: copying a Tracks object into plain arrays."""

from __future__ import annotations

import numpy as np
import pytest
from funtracks.data_model import Tracks

from napari_track_edit.proofreading import TracksSnapshot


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
