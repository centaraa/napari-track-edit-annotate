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

import itertools
import weakref
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import tracksdata as td
from funtracks.data_model import Tracks
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

#: Kinds of links (TracksSnapshot.link_kinds). A link is a continuation when its source
#: has no other child and its target no other parent; a division link when its source
#: has several children; a merge link when its target has several parents (and its
#: source only this child). Merges only appear after a person joined two tracks.
CONTINUATION = 0
DIVISION = 1
MERGE = 2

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

    Row ``i`` of every per-node array describes the same node, and row ``k`` of every
    per-link array the link ``edges[k]``.

    Nothing here assumes that a node has at most one parent, or that a track has one
    node per frame: degrees are counted, every link has a kind (continuation,
    division, merge), and per-track computations use segments (chains of
    continuation links, see segment_ids) rather than the tracks' track ids, which a
    merge can give to two nodes of the same frame.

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
    # derived lookup, filled in __post_init__
    frame_diameters: dict[int, float] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # frozen dataclass: set the derived field through object.__setattr__. The
        # other derived arrays (degrees, link kinds, segments) are cached properties,
        # computed on first use: in the scoring thread, not on the main thread where
        # the snapshot is taken.
        object.__setattr__(self, "frame_diameters", self._frame_diameters())

    # ---------------------------------------------------------------- links

    @cached_property
    def _id_order(self) -> tuple[np.ndarray, np.ndarray]:
        """The rows sorted by node id, and the sorted ids (computed once)."""
        order = np.argsort(self.node_ids, kind="stable")
        return order, self.node_ids[order]

    def rows_of(self, node_ids) -> np.ndarray:
        """Row of each of these node ids (-1 for ids not in the snapshot)."""
        node_ids = np.asarray(node_ids, dtype=np.int64).ravel()
        result = np.full(len(node_ids), -1, dtype=np.int64)
        if len(self.node_ids) == 0 or len(node_ids) == 0:
            return result
        order, sorted_ids = self._id_order
        pos = np.clip(np.searchsorted(sorted_ids, node_ids), 0, len(order) - 1)
        found = sorted_ids[pos] == node_ids
        result[found] = order[pos[found]]
        return result

    @cached_property
    def _edge_rows(self) -> tuple[np.ndarray, np.ndarray]:
        if len(self.edges) == 0:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty
        # map edge node ids to rows without a Python loop
        order, sorted_ids = self._id_order
        return (
            order[np.searchsorted(sorted_ids, self.edges[:, 0])],
            order[np.searchsorted(sorted_ids, self.edges[:, 1])],
        )

    @property
    def source_rows(self) -> np.ndarray:
        """(E,) row of each link's source node."""
        return self._edge_rows[0]

    @property
    def target_rows(self) -> np.ndarray:
        """(E,) row of each link's target node."""
        return self._edge_rows[1]

    @cached_property
    def n_children(self) -> np.ndarray:
        """(N,) number of links leaving each node (out-degree)."""
        return np.bincount(self.source_rows, minlength=len(self.node_ids)).astype(
            np.int64
        )

    @cached_property
    def n_parents(self) -> np.ndarray:
        """(N,) number of links arriving at each node (in-degree): 2 or more at a
        merge."""
        return np.bincount(self.target_rows, minlength=len(self.node_ids)).astype(
            np.int64
        )

    @cached_property
    def parent_row(self) -> np.ndarray:
        """(N,) row of each node's parent if it has exactly one, else -1 (no parent,
        or several at a merge: use n_parents to tell them apart).

        Independent of the order of the edges, unlike "the last link wins".
        """
        parent_row = np.full(len(self.node_ids), -1, dtype=np.int64)
        single = self.n_parents[self.target_rows] == 1
        parent_row[self.target_rows[single]] = self.source_rows[single]
        return parent_row

    @cached_property
    def link_kinds(self) -> np.ndarray:
        """(E,) kind of each link: CONTINUATION, DIVISION or MERGE (int8).

        A link that is both (from a dividing node into a merge) is a DIVISION; test
        ``n_parents[target_rows] >= 2`` to find every link into a merge.
        """
        kinds = np.full(len(self.edges), CONTINUATION, dtype=np.int8)
        kinds[self.n_parents[self.target_rows] >= 2] = MERGE
        kinds[self.n_children[self.source_rows] >= 2] = DIVISION
        return kinds

    @cached_property
    def segment_ids(self) -> np.ndarray:
        """(N,) segment of each node, named by the node id of its first node.

        A segment is a chain of nodes joined by continuation links: it starts at a
        root, a daughter of a division or a merge node, and ends at a leaf, a
        dividing node or a node linked into a merge. Without merges, segments are
        the tracks' tracklets; with merges, the two branches before a merge are two
        segments even where funtracks gives them one track id. Within a segment,
        every frame has at most one node, so (segment, frame) -> node is unique.

        The first node is the earliest one (the smallest id among equal frames), so
        the ids do not depend on the order of the rows or the edges.
        """
        n = len(self.node_ids)
        if n == 0:
            return np.zeros(0, dtype=np.int64)
        continuation = self.link_kinds == CONTINUATION
        sources = self.source_rows[continuation]
        targets = self.target_rows[continuation]
        graph = coo_matrix(
            (np.ones(len(sources), dtype=np.int8), (sources, targets)), shape=(n, n)
        ).tocsr()
        _, labels = connected_components(graph, directed=False)
        order = np.lexsort((self.node_ids, self.times, labels))
        # labels are 0..K-1: the first row of each label in that order is its start
        starts = np.flatnonzero(np.r_[True, np.diff(labels[order]) != 0])
        return self.node_ids[order[starts]][labels]

    @cached_property
    def continuation_links(self) -> tuple[np.ndarray, np.ndarray]:
        """(N,) index (into edges) of the continuation link arriving at each node and
        of the one leaving it, -1 where there is none: the neighbouring links of a
        link along its segment, found without a search (the problem icons of the
        Proofreading tab walk a few links back and forth with these)."""
        n = len(self.node_ids)
        link_in = np.full(n, -1, dtype=np.int64)
        link_out = np.full(n, -1, dtype=np.int64)
        cont = np.flatnonzero(self.link_kinds == CONTINUATION)
        link_in[self.target_rows[cont]] = cont
        link_out[self.source_rows[cont]] = cont
        return link_in, link_out

    @cached_property
    def _edge_keys(self) -> tuple[np.ndarray, np.ndarray]:
        """The links as sorted keys (source row * N + target row) and the edge index
        of each sorted key (computed once; see edge_index)."""
        n = len(self.node_ids)
        keys = self.source_rows.astype(np.int64) * n + self.target_rows
        order = np.argsort(keys, kind="stable")
        return keys[order], order

    def edge_index(self, links) -> np.ndarray:
        """Index into edges of each (source, target) link, -1 for links that are not
        in the snapshot. A binary search per link, no scan over all links."""
        links = np.asarray(links, dtype=np.int64).reshape(-1, 2)
        result = np.full(len(links), -1, dtype=np.int64)
        if len(links) == 0 or len(self.edges) == 0:
            return result
        rows = self.rows_of(links.ravel()).reshape(-1, 2)
        known = (rows >= 0).all(axis=1)
        keys, order = self._edge_keys
        wanted = rows[:, 0] * len(self.node_ids) + rows[:, 1]
        pos = np.clip(np.searchsorted(keys, wanted), 0, len(keys) - 1)
        found = known & (keys[pos] == wanted)
        result[found] = order[pos[found]]
        return result

    @property
    def link_segments(self) -> np.ndarray:
        """(E,) segment each link belongs to, for per-segment computations: the
        segment of its target, except for a link into a merge, which ends the
        segment of its source (the merge node starts a segment of its own)."""
        segments = self.segment_ids
        merge = self.n_parents[self.target_rows] >= 2
        return np.where(merge, segments[self.source_rows], segments[self.target_rows])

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

    @cached_property
    def _space_time_tree(self) -> tuple[cKDTree, float]:
        """A kd-tree of all nodes over their positions and time, the time scaled so
        far apart (``scale`` per frame) that a query of a few diameters stays within
        its frame (built once per snapshot; see rows_near)."""
        extent = np.ptp(self.positions, axis=0) if len(self.positions) else 0.0
        scale = 4.0 * (float(np.linalg.norm(extent)) + 1.0)
        points = np.c_[self.positions, self.times.astype(np.float64) * scale]
        return cKDTree(points), scale

    def rows_near(self, points, frames, radii) -> tuple[np.ndarray, np.ndarray]:
        """Every node in frame ``frames[i]`` within ``radii[i]`` of ``points[i]``
        (distance <= radius, in the units of the positions).

        One kd-tree query for all points, so it stays fast with many points and
        frames.

        Returns:
            (query index, row) of each hit, by query index.
        """
        frames = np.asarray(frames, dtype=np.int64).ravel()
        empty = np.zeros(0, dtype=np.int64)
        if len(frames) == 0 or len(self.node_ids) == 0:
            return empty, empty
        points = np.asarray(points, dtype=np.float64).reshape(len(frames), -1)
        radii = np.broadcast_to(np.asarray(radii, dtype=np.float64), frames.shape)
        tree, scale = self._space_time_tree
        hits = tree.query_ball_point(
            np.c_[points, frames * scale], r=radii, return_sorted=False
        )
        counts = np.fromiter(map(len, hits), dtype=np.int64, count=len(hits))
        total = int(counts.sum())
        if total == 0:
            return empty, empty
        query = np.repeat(np.arange(len(frames)), counts)
        rows = np.fromiter(
            itertools.chain.from_iterable(hits), dtype=np.int64, count=total
        )
        # exactly: the frame (a huge radius can reach other frames) and the radius
        # (the tree's is inclusive up to rounding)
        distance = np.linalg.norm(self.positions[rows] - points[query], axis=1)
        keep = (self.times[rows] == frames[query]) & (distance <= radii[query])
        return query[keep], rows[keep]

    def frames(self) -> dict[int, np.ndarray]:
        """Rows of each time frame, keyed by time (computed once; do not change)."""
        return self._frames

    @cached_property
    def _frames(self) -> dict[int, np.ndarray]:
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
