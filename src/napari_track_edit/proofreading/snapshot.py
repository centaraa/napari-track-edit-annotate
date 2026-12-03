"""A read-only copy of a tracking solution that proofreaders work on.

The copy is taken on the main thread, so the proofreaders can run in a background
thread while the user keeps editing the tracks.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import tracksdata as td
from funtracks.data_model import Tracks


def node_diameters(
    tracks: Tracks, node_ids: Sequence[int], voxel_size: Sequence[float]
) -> np.ndarray | None:
    """Diameter of each node: a sphere (circle in 2D) of the node's size.

    The size is ``num_pixels`` times the voxel volume if the tracks have that feature,
    else ``area``: a voxel count times the voxel volume for tracks without a scale,
    and physical already for tracks with one.

    Returns:
        (N,) diameters in the units of the voxel size (NaN where unknown), or None if
        the tracks have no size feature.
    """
    features = tracks.features
    if "num_pixels" in features:
        key, physical = "num_pixels", False
    elif "area" in features:
        key, physical = "area", tracks.scale is not None
    else:
        return None
    values = np.array(
        [np.nan if v is None else v for v in tracks.get_nodes_attr(node_ids, key)],
        dtype=np.float64,
    )
    values[~np.isfinite(values) | (values <= 0)] = np.nan
    if not physical:
        values = values * float(np.prod(voxel_size))
    if len(voxel_size) == 3:
        return (6.0 * values / np.pi) ** (1.0 / 3.0)
    return np.sqrt(4.0 * values / np.pi)


@dataclass(frozen=True)
class TracksSnapshot:
    """Nodes and edges of a tracking solution, as plain arrays.

    Row ``i`` of every per-node array describes the same node.

    Attributes:
        node_ids: (N,) node ids.
        times: (N,) time frame of each node.
        positions: (N, D) position of each node in world coordinates, which are the
            voxel size times pixel coordinates. These are µm when the voxel size is
            given in µm, and pixels when no voxel size is known.
        track_ids: (N,) track (tracklet) id of each node. A tracklet is the part of a
            lineage between two divisions.
        edges: (E, 2) node ids of each edge, as (source, target).
        has_scale: Whether positions are physical units rather than pixels.
        diameters: (N,) nucleus diameter of each node in the units of the positions
            (NaN where unknown), or None. Used for the diameter per frame.
        default_diameter: Diameter used for frames without known diameters.
        diameter_window: Frames before and after a frame whose nodes count for its
            diameter.
    """

    node_ids: np.ndarray
    times: np.ndarray
    positions: np.ndarray
    track_ids: np.ndarray
    edges: np.ndarray
    has_scale: bool = False
    diameters: np.ndarray | None = None
    default_diameter: float = 1.0
    diameter_window: int = 2
    # derived lookups, filled in __post_init__
    row_of: dict[int, int] = field(init=False, repr=False)
    parent_row: np.ndarray = field(init=False, repr=False)
    n_children: np.ndarray = field(init=False, repr=False)
    frame_diameters: dict[int, float] = field(init=False, repr=False)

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
        object.__setattr__(self, "frame_diameters", self._frame_diameters())

    def _frame_diameters(self) -> dict[int, float]:
        """Median diameter of the nodes within diameter_window frames of each frame.

        A median over a few frames is little affected by a single merged or broken
        nucleus, but follows nuclei getting smaller over the movie.
        """
        if self.diameters is None or len(self.times) == 0:
            return {}
        known = np.isfinite(self.diameters)
        times, values = self.times[known], self.diameters[known]
        result = {}
        for t in np.unique(self.times):
            near = np.abs(times - t) <= self.diameter_window
            if np.any(near):
                result[int(t)] = float(np.median(values[near]))
        return result

    def diameter_at(self, t: int) -> float:
        """Nucleus diameter in frame t (default_diameter if unknown)."""
        return self.frame_diameters.get(int(t), self.default_diameter)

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
        diameters=None,
        default_diameter: float = 1.0,
        diameter_window: int = 2,
    ) -> TracksSnapshot:
        """Build a snapshot from array-likes, mostly for tests and scripts."""
        positions = np.asarray(positions, dtype=np.float64)
        if positions.ndim == 1:
            positions = positions[:, np.newaxis]
        edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
        if diameters is not None:
            diameters = np.asarray(diameters, dtype=np.float64)
        return cls(
            node_ids=np.asarray(node_ids, dtype=np.int64),
            times=np.asarray(times, dtype=np.int64),
            positions=positions,
            track_ids=np.asarray(track_ids, dtype=np.int64),
            edges=edges,
            has_scale=has_scale,
            diameters=diameters,
            default_diameter=float(default_diameter),
            diameter_window=int(diameter_window),
        )

    @classmethod
    def from_tracks(
        cls,
        tracks: Tracks,
        voxel_size: Sequence[float] | None = None,
        default_diameter: float = 1.0,
        diameter_per_frame: bool = True,
        diameter_window: int = 2,
    ) -> TracksSnapshot:
        """Copy the solution graph of a Tracks object.

        Reads all nodes and edges in bulk, so this is fast enough to call on the main
        thread before a run.

        Args:
            tracks: The tracks to copy.
            voxel_size: Spatial voxel size (z, y, x or y, x), used only when the
                tracks have no scale: their positions are then pixels, and are
                multiplied by it so that distances are physical. Tracks that have a
                scale already store positions in world units, so it is ignored.
            default_diameter: Nucleus diameter where it is not known from the data,
                and everywhere when diameter_per_frame is False.
            diameter_per_frame: Measure the diameter per frame from the nodes' sizes
                (num_pixels or area), if the tracks have them.
            diameter_window: See TracksSnapshot.diameter_window.
        """
        graph = tracks.graph_solution
        time_key = tracks.features.time_key
        track_key = tracks.features.tracklet_key
        has_scale = tracks.scale is not None
        n_space = tracks.ndim - 1
        factor = None
        if has_scale:
            spacing = [float(v) for v in tracks.scale[1:]]
        elif voxel_size is not None:
            factor = np.asarray(voxel_size, dtype=np.float64)
            if factor.shape != (n_space,):
                raise ValueError(
                    f"voxel_size needs {n_space} values, got {len(factor)}"
                )
            spacing = [float(v) for v in factor]
            has_scale = True
        else:
            spacing = [1.0] * n_space

        node_id_key = td.DEFAULT_ATTR_KEYS.NODE_ID
        if len(graph.node_ids()) == 0:
            return cls.from_arrays(
                [],
                [],
                np.zeros((0, n_space)),
                [],
                [],
                default_diameter=default_diameter,
            )

        node_df = graph.node_attrs(attr_keys=[node_id_key, time_key, track_key])
        node_ids = node_df[node_id_key].to_numpy()
        positions = np.asarray(tracks.get_positions(node_ids), dtype=np.float64)
        if factor is not None:
            positions = positions * factor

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

        diameters = (
            node_diameters(tracks, node_ids, spacing) if diameter_per_frame else None
        )
        return cls.from_arrays(
            node_ids=node_ids,
            times=node_df[time_key].to_numpy(),
            positions=positions,
            track_ids=node_df[track_key].to_numpy(),
            edges=edges,
            has_scale=has_scale,
            diameters=diameters,
            default_diameter=default_diameter,
            diameter_window=diameter_window,
        )
