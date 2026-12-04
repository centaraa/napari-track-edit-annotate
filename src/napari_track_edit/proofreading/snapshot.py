"""A read-only copy of a tracking solution to score links on.

The copy is taken on the main thread, so that the scoring can run in a background
thread while the user keeps editing the tracks.

Units of the positions
----------------------
funtracks keeps node positions in world units: a segmentation's scale
(``Tracks.scale``) is applied to them, and so is a scale declared on a geff's axes,
which funtracks applies on import without recording it anywhere on the Tracks.
Tracks without a scale therefore hold either pixel positions or, if their geff's axes
declared a scale, positions already in world units, and the Tracks object cannot tell
which. record_geff_axes_scale reads the geff's axes when tracks are loaded from a
geff and remembers the scale with the tracks (see positions_in_world); for other
cases the Proofreading settings tab lets the user say that the positions are in µm
already.
"""

from __future__ import annotations

import weakref
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tracksdata as td
from funtracks.data_model import Tracks

#: Spatial scale of the geff axes of loaded tracks whose positions funtracks put in
#: world units on import although the tracks have no scale (see the module docstring).
_GEFF_AXES_SCALE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def geff_axes_scale(path: Path | str) -> tuple[float, ...] | None:
    """The spatial scale that funtracks applies to a geff's positions on import.

    funtracks' import_from_geff multiplies the positions by the scale of the geff's
    space axes (when any declares one), except for geffs written by old funtracks
    versions (a funtracks extra without a version string), whose axes scale is the
    segmentation scale and whose positions are already in world units.

    Args:
        path: The geff store.

    Returns:
        The scale of the space axes in file order (1.0 for axes without one), or None
        if the positions are not scaled on import, or the store cannot be read.
    """
    from geff_spec import GeffMetadata

    try:
        metadata = GeffMetadata.read(Path(path))
    except Exception:  # noqa: BLE001 - not a geff store: nothing to record
        return None
    funtracks_extra = (metadata.extra or {}).get("funtracks")
    if funtracks_extra is not None and "version" not in funtracks_extra:
        return None  # legacy funtracks geff: positions are not scaled on import
    space = [ax for ax in (metadata.axes or []) if ax.type == "space"]
    if not space or all(ax.scale is None for ax in space):
        return None
    return tuple(1.0 if ax.scale is None else float(ax.scale) for ax in space)


def record_geff_axes_scale(tracks: Tracks, path: Path | str | None) -> None:
    """Remember that the positions of tracks loaded from this geff are already in
    world units, if funtracks scaled them on import (see geff_axes_scale).

    Only for tracks without a scale: with one, the positions are in world units
    anyway. Kept for as long as the Tracks object exists (not saved).
    """
    if path is None or tracks.scale is not None:
        return
    scale = geff_axes_scale(path)
    if scale is not None and len(scale) == tracks.ndim - 1:
        _GEFF_AXES_SCALE[tracks] = scale


def positions_axes_scale(tracks: Tracks) -> tuple[float, ...] | None:
    """The geff axes scale recorded for tracks whose positions are already in world
    units although they have no scale, or None (see record_geff_axes_scale)."""
    try:
        return _GEFF_AXES_SCALE.get(tracks)
    except TypeError:  # not weak-referenceable
        return None


def node_sizes(
    tracks: Tracks, node_ids: Sequence[int], voxel_size: Sequence[float]
) -> np.ndarray | None:
    """Physical size of each node: volume in 3D, area in 2D.

    ``num_pixels`` times the voxel volume if the tracks have that feature, else
    ``area``: a voxel count times the voxel volume for tracks without a scale, and
    physical already for tracks with one.

    Returns:
        (N,) sizes in the units of the voxel size (NaN where unknown), or None if the
        tracks have no size feature.
    """
    raw = raw_node_sizes(tracks, node_ids)
    if raw is None:
        return None
    return scale_sizes(*raw, voxel_size)


def raw_node_sizes(
    tracks: Tracks, node_ids: Sequence[int]
) -> tuple[np.ndarray, bool] | None:
    """The size feature of each node as stored (see node_sizes), NaN where unknown,
    and whether it is physical already; None if the tracks have no size feature."""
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
    return values, physical


def scale_sizes(
    values: np.ndarray, physical: bool, voxel_size: Sequence[float]
) -> np.ndarray:
    """Sizes from raw_node_sizes in the units of the voxel size."""
    return values if physical else values * float(np.prod(voxel_size))


def diameters_from_sizes(sizes: np.ndarray, ndim_space: int) -> np.ndarray:
    """Diameter of a sphere (3D) or circle (2D) of each size."""
    if ndim_space == 3:
        return (6.0 * sizes / np.pi) ** (1.0 / 3.0)
    return np.sqrt(4.0 * sizes / np.pi)


def node_diameters(
    tracks: Tracks, node_ids: Sequence[int], voxel_size: Sequence[float]
) -> np.ndarray | None:
    """Diameter of each node: a sphere (circle in 2D) of the node's size (see
    node_sizes), or None if the tracks have no size feature."""
    sizes = node_sizes(tracks, node_ids, voxel_size)
    if sizes is None:
        return None
    return diameters_from_sizes(sizes, len(voxel_size))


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
        sizes: (N,) physical size of each node (volume in 3D, area in 2D; NaN where
            unknown), or None. Used for size changes across links.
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
    sizes: np.ndarray | None = None
    default_diameter: float = 1.0
    diameter_window: int = 2
    # derived lookups, filled in __post_init__
    parent_row: np.ndarray = field(init=False, repr=False)
    n_children: np.ndarray = field(init=False, repr=False)
    frame_diameters: dict[int, float] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        n = len(self.node_ids)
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
        order = np.argsort(self.times[known], kind="stable")
        times = self.times[known][order]
        values = self.diameters[known][order]
        result = {}
        w = self.diameter_window
        for t in np.unique(self.times):
            lo = np.searchsorted(times, t - w, side="left")
            hi = np.searchsorted(times, t + w, side="right")
            if hi > lo:
                result[int(t)] = float(np.median(values[lo:hi]))
        return result

    def diameter_at(self, t: int) -> float:
        """Nucleus diameter in frame t (default_diameter if unknown)."""
        return self.frame_diameters.get(int(t), self.default_diameter)

    def diameters_at(self, times: np.ndarray) -> np.ndarray:
        """Nucleus diameter in each of these frames (see diameter_at), as an array."""
        times = np.asarray(times, dtype=np.int64)
        result = np.full(times.shape, float(self.default_diameter))
        if not self.frame_diameters or times.size == 0:
            return result
        keys = np.fromiter(self.frame_diameters, dtype=np.int64)
        values = np.fromiter(self.frame_diameters.values(), dtype=np.float64)
        order = np.argsort(keys)
        keys, values = keys[order], values[order]
        pos = np.clip(np.searchsorted(keys, times), 0, len(keys) - 1)
        known = keys[pos] == times
        result[known] = values[pos[known]]
        return result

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
        sizes=None,
    ) -> TracksSnapshot:
        """Build a snapshot from array-likes, mostly for tests and scripts."""
        positions = np.asarray(positions, dtype=np.float64)
        if positions.ndim == 1:
            positions = positions[:, np.newaxis]
        edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
        if diameters is not None:
            diameters = np.asarray(diameters, dtype=np.float64)
        if sizes is not None:
            sizes = np.asarray(sizes, dtype=np.float64)
        return cls(
            node_ids=np.asarray(node_ids, dtype=np.int64),
            times=np.asarray(times, dtype=np.int64),
            positions=positions,
            track_ids=np.asarray(track_ids, dtype=np.int64),
            edges=edges,
            has_scale=has_scale,
            diameters=diameters,
            sizes=sizes,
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
        positions_in_world: bool = False,
    ) -> TracksSnapshot:
        """Copy the solution graph of a Tracks object.

        Reads all nodes and edges in bulk, so this is fast enough to call on the main
        thread before a run.

        Args:
            tracks: The tracks to copy.
            voxel_size: Spatial voxel size (z, y, x or y, x), used only when the
                tracks have no scale. Their positions are then pixels and are
                multiplied by it so that distances are physical (unless
                positions_in_world), and node sizes in pixels (num_pixels, area) are
                multiplied by the voxel volume. Tracks that have a scale already
                store positions and areas in world units, so it is ignored.
            default_diameter: Nucleus diameter where it is not known from the data,
                and everywhere when diameter_per_frame is False.
            diameter_per_frame: Measure the diameter per frame from the nodes' sizes
                (num_pixels or area), if the tracks have them.
            diameter_window: See TracksSnapshot.diameter_window.
            positions_in_world: The positions of tracks without a scale are already
                in world units (e.g. from a geff whose axes declare a scale, see the
                module docstring): they are not multiplied by voxel_size, which is
                then only used for the node sizes.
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
            if positions_in_world:
                factor = None
        else:
            spacing = [1.0] * n_space
            has_scale = positions_in_world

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

        sizes = node_sizes(tracks, node_ids, spacing)
        diameters = (
            diameters_from_sizes(sizes, n_space)
            if diameter_per_frame and sizes is not None
            else None
        )
        return cls.from_arrays(
            node_ids=node_ids,
            times=node_df[time_key].to_numpy(),
            positions=positions,
            track_ids=node_df[track_key].to_numpy(),
            edges=edges,
            has_scale=has_scale,
            diameters=diameters,
            sizes=sizes,
            default_diameter=default_diameter,
            diameter_window=diameter_window,
        )
