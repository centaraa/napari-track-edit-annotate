"""A read-only copy of a tracking solution that proofreaders work on.

The copy is taken on the main thread, so the proofreaders can run in a background
thread while the user keeps editing the tracks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import tracksdata as td
from funtracks.data_model import Tracks


@dataclass(frozen=True)
class TracksSnapshot:
    """Nodes and edges of a tracking solution, as plain arrays.

    Row ``i`` of every per-node array describes the same node.

    Attributes:
        node_ids: (N,) node ids.
        times: (N,) time frame of each node.
        positions: (N, D) position of each node in world coordinates, which are the
            voxel size (``Tracks.scale``) times pixel coordinates. These are µm when
            the voxel size is given in µm, and pixels when no voxel size is set.
        track_ids: (N,) track (tracklet) id of each node. A tracklet is the part of a
            lineage between two divisions.
        edges: (E, 2) node ids of each edge, as (source, target).
        has_scale: Whether the tracks had a voxel size, so whether positions are
            physical units rather than pixels.
    """

    node_ids: np.ndarray
    times: np.ndarray
    positions: np.ndarray
    track_ids: np.ndarray
    edges: np.ndarray
    has_scale: bool = False
    # derived lookups, filled in __post_init__
    row_of: dict[int, int] = field(init=False, repr=False)
    parent_row: np.ndarray = field(init=False, repr=False)
    n_children: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        n = len(self.node_ids)
        row_of = {int(node): i for i, node in enumerate(self.node_ids)}
        parent_row = np.full(n, -1, dtype=np.int64)
        n_children = np.zeros(n, dtype=np.int64)
        if len(self.edges) > 0:
            # map edge node ids to rows without a Python loop
            order = np.argsort(self.node_ids, kind="stable")
            sorted_ids = self.node_ids[order]
            source_rows = order[np.searchsorted(sorted_ids, self.edges[:, 0])]
            target_rows = order[np.searchsorted(sorted_ids, self.edges[:, 1])]
            parent_row[target_rows] = source_rows
            n_children = np.bincount(source_rows, minlength=n).astype(np.int64)
        # frozen dataclass: set the derived fields through object.__setattr__
        object.__setattr__(self, "row_of", row_of)
        object.__setattr__(self, "parent_row", parent_row)
        object.__setattr__(self, "n_children", n_children)

    @property
    def ndim_space(self) -> int:
        """Number of spatial dimensions (2 or 3)."""
        return int(self.positions.shape[1]) if self.positions.ndim == 2 else 0

    def tracklets(self) -> dict[int, np.ndarray]:
        """Rows of each tracklet, sorted by time."""
        order = np.lexsort((self.times, self.track_ids))
        sorted_ids = self.track_ids[order]
        splits = np.flatnonzero(np.diff(sorted_ids)) + 1
        return {
            int(self.track_ids[rows[0]]): rows
            for rows in np.split(order, splits)
            if len(rows) > 0
        }

    def frames(self) -> dict[int, np.ndarray]:
        """Rows of each time frame, keyed by time."""
        order = np.argsort(self.times, kind="stable")
        sorted_times = self.times[order]
        splits = np.flatnonzero(np.diff(sorted_times)) + 1
        return {
            int(self.times[rows[0]]): rows
            for rows in np.split(order, splits)
            if len(rows) > 0
        }

    @classmethod
    def from_arrays(
        cls,
        node_ids,
        times,
        positions,
        track_ids,
        edges=(),
        has_scale: bool = False,
    ) -> TracksSnapshot:
        """Build a snapshot from array-likes, mostly for tests and scripts."""
        positions = np.asarray(positions, dtype=np.float64)
        if positions.ndim == 1:
            positions = positions[:, np.newaxis]
        edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
        return cls(
            node_ids=np.asarray(node_ids, dtype=np.int64),
            times=np.asarray(times, dtype=np.int64),
            positions=positions,
            track_ids=np.asarray(track_ids, dtype=np.int64),
            edges=edges,
            has_scale=has_scale,
        )

    @classmethod
    def from_tracks(cls, tracks: Tracks) -> TracksSnapshot:
        """Copy the solution graph of a Tracks object.

        Reads all nodes and edges in bulk, so this is fast enough to call on the main
        thread before a run.
        """
        graph = tracks.graph_solution
        time_key = tracks.features.time_key
        track_key = tracks.features.tracklet_key
        has_scale = tracks.scale is not None

        node_id_key = td.DEFAULT_ATTR_KEYS.NODE_ID
        if len(graph.node_ids()) == 0:
            return cls.from_arrays([], [], np.zeros((0, tracks.ndim - 1)), [], [])

        node_df = graph.node_attrs(attr_keys=[node_id_key, time_key, track_key])
        node_ids = node_df[node_id_key].to_numpy()
        positions = np.asarray(tracks.get_positions(node_ids), dtype=np.float64)

        edge_df = graph.edge_attrs(
            attr_keys=[
                td.DEFAULT_ATTR_KEYS.EDGE_SOURCE,
                td.DEFAULT_ATTR_KEYS.EDGE_TARGET,
            ]
        )
        edges = np.stack(
            [
                edge_df[td.DEFAULT_ATTR_KEYS.EDGE_SOURCE].to_numpy(),
                edge_df[td.DEFAULT_ATTR_KEYS.EDGE_TARGET].to_numpy(),
            ],
            axis=1,
        )

        return cls.from_arrays(
            node_ids=node_ids,
            times=node_df[time_key].to_numpy(),
            positions=positions,
            track_ids=node_df[track_key].to_numpy(),
            edges=edges,
            has_scale=has_scale,
        )
