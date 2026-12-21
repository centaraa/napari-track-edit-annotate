"""Per-link scores: one float per link (edge) for each feature, for every link.

No threshold is applied here: every link gets its values, so they can be stored as
edge attributes, compared with what a person corrected, and used to train a
classifier later. The review list (proofreading.review) picks the high ones.

Robust z-score
--------------
A link's value is compared with the values of the links around it on the same
segment (a chain of continuation links, see TracksSnapshot.segment_ids; without
merges, a track's tracklet): ``window`` links before and ``window`` after (3 on each
side, 6 in all, by default), the link itself left out; near a segment end, more links
on the other side, so that it is still 6. With the median and the MAD (median
absolute deviation, median(|x - median|)) of those values::

    z = (x - median) / (1.4826 * max(MAD, floor))

1.4826 * MAD estimates the standard deviation for normally distributed values, but a
single outlier in the window barely changes it. The floor keeps a link from scoring
high for a tiny wobble when its neighbours hardly vary. Links with fewer than
``min_reference`` neighbours, and links at divisions, get NaN.

Links into a merge (a node with several parents, only ever made by a person) end the
segment of their source: their step is compared with the links before them on that
segment. They have no size ratio (the merged node holds several nuclei, so its size
is not the change of one), and they are left out of qc_swap and of the local drift.

Features (all arrays are aligned with TracksSnapshot.edges):

- ``qc_step``: distance per frame between the two nodes (µm or px per frame).
- ``qc_step_z``: robust z of qc_step; floor 0.05 nucleus diameters (of the frame).
- ``qc_size_ratio``: log2(size of target / size of source), if the tracks have sizes.
- ``qc_size_z``: robust z of |qc_size_ratio|; floor 0.1 (about 7 % size change).
- ``qc_swap``: for links of two neighbouring tracks, how much better the swapped
  links fit their motion (see swap_scores); 0 for links never compared.
- ``qc_rel_step``: the link's motion minus the local drift (the motion of the
  neighbouring nuclei, see local_drift), in nucleus diameters per frame;
  continuation links only.
- ``qc_rel_step_z``: robust z of qc_rel_step; floor 0.05 diameters per frame.
- ``qc_ambiguity``: how much farther the linked node is than the nearest other node,
  forward and backward, after the drift (see ambiguity_scores); above 1, the link
  does not go to the nearest candidate. Every link, divisions included. Not a
  z-score, so not part of qc_score.
- ``qc_track_size``: how large the nuclei of the link's segment are against those
  of their frames, log2, the segment's median (see proofreading.lifecycle).
- ``qc_size_vs_segment``: log2(size of the link's target / median size of its
  segment) (see proofreading.lifecycle).
- ``qc_div_children``, ``qc_div_size_sum``, ``qc_div_size_asym``, ``qc_div_sep_min``,
  ``qc_div_sep_max``, ``qc_div_cycle``: features of the division a division link
  belongs to, NaN on other links (see proofreading.divisions).
- ``qc_skip``: frames skipped by the link, dt - 1.
- ``qc_score``: the largest of the chosen z-scores (ScoreSettings.combine; by
  default qc_step_z, qc_size_z and qc_rel_step_z), NaN only if all are.

Only the z-scores can be combined into qc_score; the others are on scales of their
own (ratios, log2, diameters, frames).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from scipy.spatial import cKDTree

from napari_track_edit.proofreading.divisions import (
    DIVISION_FEATURES,
    SKIP,
    division_link_values,
)
from napari_track_edit.proofreading.lifecycle import SegmentSizes, segment_sizes
from napari_track_edit.proofreading.snapshot import (
    CONTINUATION,
    DIVISION,
    TracksSnapshot,
)

ProgressCallback = Callable[[float], None]
StopCallback = Callable[[], bool]

#: 1.4826 * MAD estimates the standard deviation of normally distributed values.
MAD_TO_SD = 1.4826

STEP = "qc_step"
STEP_Z = "qc_step_z"
SIZE_RATIO = "qc_size_ratio"
SIZE_Z = "qc_size_z"
SWAP = "qc_swap"
REL_STEP = "qc_rel_step"
REL_STEP_Z = "qc_rel_step_z"
AMBIGUITY = "qc_ambiguity"
TRACK_SIZE = "qc_track_size"
SIZE_VS_SEGMENT = "qc_size_vs_segment"
SCORE = "qc_score"
FEATURES = (
    STEP,
    STEP_Z,
    SIZE_RATIO,
    SIZE_Z,
    SWAP,
    REL_STEP,
    REL_STEP_Z,
    AMBIGUITY,
    TRACK_SIZE,
    SIZE_VS_SEGMENT,
    *DIVISION_FEATURES,
    SKIP,
    SCORE,
)


class ScoringStopped(Exception):
    """Raised when the user stops a run."""


def _check(should_stop: StopCallback | None) -> None:
    if should_stop is not None and should_stop():
        raise ScoringStopped


@dataclass(frozen=True)
class ScoreSettings:
    """Settings for link scores. Distances are in nucleus diameters.

    Attributes:
        window: Links before and after a link that its value is compared with.
        min_reference: Fewest neighbouring links needed for a z-score.
        step_floor: Smallest spread for steps, in nucleus diameters per frame.
        size_floor: Smallest spread for |log2 size ratio|.
        step: Compute qc_step and qc_step_z (NaN when off).
        size: Compute qc_size_ratio and qc_size_z (NaN when off).
        swap: Compute qc_swap (0 when off).
        combine: The z-scores whose largest value is qc_score.
        neighbour: Two tracks are neighbours in a frame when their centres are less
            than this many nucleus diameters apart.
        swap_floor: Added to the swapped links' prediction error, in diameters, so
            that a tiny difference between two good fits does not score high.
        rel_step: Compute qc_rel_step and qc_rel_step_z (NaN when off).
        ambiguity: Compute qc_ambiguity (NaN when off).
        rel_step_floor: Smallest spread for qc_rel_step, in nucleus diameters per
            frame.
        drift_radius: The local drift at a link is the median motion of the links
            leaving nodes within this many nucleus diameters of its source.
        drift_links: At most this many of the nearest links count for the drift.
        drift_min_links: With fewer links than this within drift_radius, the drift
            is the median motion of all links of the frame instead.
        segment_size: Compute qc_track_size and qc_size_vs_segment (NaN when off).
        segment_size_window: Frames before and after a node's frame whose nodes'
            median size it is compared with (qc_track_size).
        divisions: Compute the division features (qc_div_*; NaN when off).
    """

    window: int = 3
    min_reference: int = 2
    step_floor: float = 0.05
    size_floor: float = 0.1
    step: bool = True
    size: bool = True
    swap: bool = True
    combine: tuple[str, ...] = (STEP_Z, SIZE_Z, REL_STEP_Z)
    neighbour: float = 1.5
    swap_floor: float = 0.1
    rel_step: bool = True
    ambiguity: bool = True
    rel_step_floor: float = 0.05
    drift_radius: float = 3.0
    drift_links: int = 8
    drift_min_links: int = 3
    segment_size: bool = True
    segment_size_window: int = 2
    divisions: bool = True


#: Frames before and after a swap that are shown with it.
SWAP_CONTEXT_FRAMES = 2


@dataclass(frozen=True)
class SwapEvent:
    """Two neighbouring tracks whose links to the next frame were compared with the
    swapped links (see swap_scores_and_pairs).

    Attributes:
        track_ids: The two tracks, the smaller id first.
        frame: The frame in which the tracks are neighbours (the links' sources).
        value: Their qc_swap.
        links: The two compared links, as (source, target).
        nodes: Both segments' nodes from a few frames before to a few frames after.
        end_frame: The later frame of the two links' targets (more than frame + 1
            for links that skip frames); None: frame + 1.
        segments: The segments of the two links' sources (see
            TracksSnapshot.segment_ids), in the order of track_ids; () if unknown.
    """

    track_ids: tuple[int, int]
    frame: int
    value: float
    links: tuple[tuple[int, int], ...]
    nodes: tuple[int, ...]
    end_frame: int | None = None
    segments: tuple[int, ...] = ()


@dataclass(frozen=True)
class SwapPairs:
    """Each pair of neighbouring tracks compared for qc_swap, as arrays with one row
    per pair, so that scoring stays fast however many pairs there are. SwapEvents
    are made only for the pairs that are listed (see events).

    Attributes:
        track_ids: (P, 2) the two tracks, the smaller id first.
        frames: (P,) the frame in which they are neighbours.
        end_frames: (P,) the later frame of the two links' targets.
        values: (P,) qc_swap of the pair.
        links: (P, 2, 2) the two compared links, as (source, target) node ids, the
            link of the first track first.
        segments: (P, 2) the segments of the two links' sources, in the same order.
            Two segments can have the same track id where a merge joined them.
    """

    track_ids: np.ndarray
    frames: np.ndarray
    end_frames: np.ndarray
    values: np.ndarray
    links: np.ndarray
    segments: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 2), dtype=np.int64)
    )

    @classmethod
    def empty(cls) -> SwapPairs:
        """No pairs."""
        return cls(
            track_ids=np.zeros((0, 2), dtype=np.int64),
            frames=np.zeros(0, dtype=np.int64),
            end_frames=np.zeros(0, dtype=np.int64),
            values=np.zeros(0),
            links=np.zeros((0, 2, 2), dtype=np.int64),
        )

    def __len__(self) -> int:
        return len(self.values)

    def events(
        self, snapshot: TracksSnapshot, min_value: float = -np.inf
    ) -> list[SwapEvent]:
        """The pairs whose value is at least min_value, as SwapEvents.

        Args:
            snapshot: The snapshot the pairs were scored on (for the nodes shown
                around each pair).
            min_value: Smallest value to include.
        """
        picked = np.flatnonzero(self.values >= min_value)
        if len(picked) == 0:
            return []
        segments = self.segments
        if len(segments) != len(self.values):
            # pairs made without segments: those of the links' sources
            order = np.argsort(snapshot.node_ids, kind="stable")
            rows = order[np.searchsorted(snapshot.node_ids[order], self.links[:, :, 0])]
            segments = snapshot.segment_ids[rows]
        # (segment, frame) -> node is unique, unlike (track, frame) at a merge; only
        # for the segments of the picked pairs
        involved = np.unique(segments[picked])
        rows = np.flatnonzero(np.isin(snapshot.segment_ids, involved))
        node_at = {
            (segment, t): node
            for segment, t, node in zip(
                snapshot.segment_ids[rows].tolist(),
                snapshot.times[rows].tolist(),
                snapshot.node_ids[rows].tolist(),
                strict=True,
            )
        }
        events = []
        for k in picked.tolist():
            first, second = self.track_ids[k].tolist()
            pair_segments = tuple(segments[k].tolist())
            t = int(self.frames[k])
            frames = range(t - SWAP_CONTEXT_FRAMES, t + 1 + SWAP_CONTEXT_FRAMES)
            link_a, link_b = (tuple(link) for link in self.links[k].tolist())
            events.append(
                SwapEvent(
                    track_ids=(first, second),
                    frame=t,
                    value=float(self.values[k]),
                    links=(link_a, link_b),
                    nodes=tuple(
                        node_at[segment, f]
                        for segment in pair_segments
                        for f in frames
                        if (segment, f) in node_at
                    ),
                    end_frame=int(self.end_frames[k]),
                    segments=pair_segments,
                )
            )
        return events


@dataclass
class LinkScores:
    """Score arrays per link, aligned with ``edges`` (source, target node ids).

    ``swap_pairs`` holds each pair of neighbouring tracks compared for qc_swap, so
    that both tracks can be shown together. ``segment_sizes`` holds qc_track_size per
    segment and node (also for segments without links, for the "Segment size" list);
    None when that score is off.
    """

    edges: np.ndarray
    values: dict[str, np.ndarray] = field(default_factory=dict)
    swap_pairs: SwapPairs = field(default_factory=SwapPairs.empty)
    segment_sizes: SegmentSizes | None = None
    #: (E, D) the local drift of each link (see local_drift), for the relative step
    #: icon of the Proofreading tab; None when neither the relative step nor the
    #: ambiguity was computed.
    drift: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.edges)


def linear_links(snapshot: TracksSnapshot) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Source rows, target rows and whether each link is a continuation link (no
    division and no merge, see TracksSnapshot.link_kinds).

    Arrays are aligned with snapshot.edges.
    """
    return (
        snapshot.source_rows,
        snapshot.target_rows,
        snapshot.link_kinds == CONTINUATION,
    )


def _nanmedian_rows(values: np.ndarray) -> np.ndarray:
    """np.nanmedian(values, axis=1), several times faster: one sort, NaNs last.

    Rows without any number give NaN (without a warning).
    """
    ordered = np.sort(values, axis=1)
    count = np.sum(~np.isnan(values), axis=1, keepdims=True)
    low = np.take_along_axis(ordered, np.maximum((count - 1) // 2, 0), axis=1)
    high = np.take_along_axis(ordered, np.maximum(count // 2, 0), axis=1)
    with np.errstate(invalid="ignore"):
        median = (low + high) / 2.0
    median[count == 0] = np.nan
    return np.squeeze(median, axis=1)


def robust_z(
    values: np.ndarray,
    groups: np.ndarray,
    order_key: np.ndarray,
    floor: np.ndarray | float,
    window: int = 3,
    min_reference: int = 2,
    valid: np.ndarray | None = None,
    tie_key: np.ndarray | None = None,
) -> np.ndarray:
    """Robust z-score of each value against its neighbours in the same group.

    The neighbours are the ``2 * window`` nearest links of the same group, the link
    itself left out: ``window`` on each side, or more on one side near the start or
    end of a group, so that links at segment ends are compared with as many links.

    Args:
        values: (E,) one value per link.
        groups: (E,) group of each link (e.g. the segment); only links of the same
            group are neighbours.
        order_key: (E,) order of the links within a group (e.g. the time).
        floor: Smallest spread (per link or one number), in the units of values.
        window: Neighbours before and after a link that it is compared with.
        min_reference: Fewest neighbours needed; fewer gives NaN.
        valid: (E,) links that take part; others get NaN and are not neighbours.
            Links with a NaN value never take part.
        tie_key: (E,) order of links with the same group and order_key (e.g. the
            target node id), so that the result never depends on the order of the
            input; None: input order.

    Returns:
        (E,) z-scores, NaN where there is no reference.
    """
    n = len(values)
    z = np.full(n, np.nan)
    if n == 0:
        return z
    usable = np.isfinite(values)
    if valid is not None:
        usable &= valid
    idx = np.flatnonzero(usable)
    if len(idx) == 0:
        return z
    keys = (order_key[idx], groups[idx])
    if tie_key is not None:
        keys = (tie_key[idx], *keys)
    order = idx[np.lexsort(keys)]
    sorted_values = values[order]
    sorted_groups = groups[order]
    size = 2 * window
    # candidates by distance: -1, +1, -2, +2, ... up to 2 * window on each side
    steps = np.arange(1, size + 1)
    offsets = np.stack([-steps, steps], axis=1).ravel()
    positions = np.arange(len(order))[:, None] + offsets[None, :]
    inside = (positions >= 0) & (positions < len(order))
    positions = np.clip(positions, 0, len(order) - 1)
    same = inside & (sorted_groups[positions] == sorted_groups[:, None])
    # keep the nearest `size` candidates of the same group
    chosen = same & (np.cumsum(same, axis=1) <= size)
    count = chosen.sum(axis=1)
    enough = count >= min_reference
    # rows without enough neighbours get zeros (their result is NaN anyway), so that
    # no row is all-NaN
    neighbours = np.where(
        chosen, sorted_values[positions], np.where(enough[:, None], np.nan, 0.0)
    )
    median = _nanmedian_rows(neighbours)
    mad = _nanmedian_rows(np.abs(neighbours - median[:, None]))
    floor = np.broadcast_to(np.asarray(floor, dtype=np.float64), (n,))[order]
    spread = MAD_TO_SD * np.maximum(np.nan_to_num(mad), floor)
    result = (sorted_values - median) / spread
    result[~enough] = np.nan
    z[order] = result
    return z


def step_scores(
    snapshot: TracksSnapshot, settings: ScoreSettings
) -> dict[str, np.ndarray]:
    """qc_step and qc_step_z for every link.

    The z-score compares a link with the links of its segment (see
    TracksSnapshot.link_segments): a link into a merge with the links before it on
    its source's segment. Division links get no z-score.
    """
    src, tgt = snapshot.source_rows, snapshot.target_rows
    dt = snapshot.times[tgt] - snapshot.times[src]
    with np.errstate(divide="ignore", invalid="ignore"):
        step = np.linalg.norm(
            snapshot.positions[tgt] - snapshot.positions[src], axis=1
        ) / np.where(dt > 0, dt, np.nan)
    diameters = snapshot.diameters_at(snapshot.times[src])
    z = robust_z(
        step,
        snapshot.link_segments,
        snapshot.times[src],
        floor=settings.step_floor * diameters,
        window=settings.window,
        min_reference=settings.min_reference,
        valid=(snapshot.link_kinds != DIVISION) & (dt > 0),
        tie_key=snapshot.edges[:, 1],
    )
    return {STEP: step, STEP_Z: z}


def size_scores(
    snapshot: TracksSnapshot, settings: ScoreSettings
) -> dict[str, np.ndarray]:
    """qc_size_ratio and qc_size_z for every link (NaN without sizes).

    Links into a merge get NaN: the merged node holds several parents' nuclei, so
    its size is not the change of one nucleus.
    """
    src, tgt, continuation = linear_links(snapshot)
    n = len(src)
    if snapshot.sizes is None:
        return {SIZE_RATIO: np.full(n, np.nan), SIZE_Z: np.full(n, np.nan)}
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.log2(snapshot.sizes[tgt] / snapshot.sizes[src])
    ratio[snapshot.n_parents[tgt] >= 2] = np.nan
    z = robust_z(
        np.abs(ratio),
        snapshot.link_segments,
        snapshot.times[src],
        floor=settings.size_floor,
        window=settings.window,
        min_reference=settings.min_reference,
        valid=continuation & np.isfinite(ratio),
        tie_key=snapshot.edges[:, 1],
    )
    return {SIZE_RATIO: ratio, SIZE_Z: z}


class _FrameSearch:
    """Nearest neighbours within a frame, for all frames at once.

    One k-d tree over the nodes' positions with the frame as one more coordinate,
    frames ``spacing`` apart. The spacing is far larger than any distance searched
    for within a frame, so a node of another frame is never closer than one of the
    same frame, and nodes found in other frames are dropped. Much faster than one
    tree per frame for movies with many frames, where a Python loop over the frames
    would dominate.
    """

    def __init__(
        self, positions: np.ndarray, times: np.ndarray, rows: np.ndarray, reach: float
    ):
        """Search among positions[rows]; reach: the largest distance searched for."""
        self.rows = rows
        self.times = times[rows]
        extent = (
            float(np.linalg.norm(np.ptp(positions, axis=0))) if len(positions) else 0.0
        )
        # query points (positions moved by the drift) can lie a little outside the
        # nodes' bounding box: ten times its diagonal is far enough
        self.spacing = 10.0 * (extent + reach) + 1.0
        self.tree = cKDTree(self._coords(positions[rows], self.times))

    def _coords(self, points: np.ndarray, frames: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [np.asarray(frames, dtype=np.float64) * self.spacing, points]
        )

    def query(
        self,
        points: np.ndarray,
        frames: np.ndarray,
        k: int,
        upper: float = np.inf,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The k nearest nodes in the given frame of each point.

        Returns:
            (Q, k) distances (inf where fewer were found) and rows of the nodes
            found (-1 there), nearest first.
        """
        q = len(points)
        if q == 0 or len(self.rows) == 0:
            return np.full((q, k), np.inf), np.full((q, k), -1, dtype=np.int64)
        distances, index = self.tree.query(
            self._coords(points, frames), k=k, distance_upper_bound=upper
        )
        distances = np.asarray(distances, dtype=np.float64).reshape(q, k)
        index = np.asarray(index, dtype=np.int64).reshape(q, k)
        found = index < len(self.rows)
        safe = np.where(found, index, 0)
        same = found & (self.times[safe] == np.asarray(frames)[:, None])
        return np.where(same, distances, np.inf), np.where(same, self.rows[safe], -1)

    def pairs(self, radius: float) -> np.ndarray:
        """(P, 2) rows of every two nodes of the same frame at most radius apart."""
        if len(self.rows) < 2:
            return np.zeros((0, 2), dtype=np.int64)
        pairs = self.tree.query_pairs(radius, output_type="ndarray")
        return self.rows[pairs.reshape(-1, 2)]


class _Geometry:
    """What several link scores share, computed once per scoring: the links' rows
    and velocities, the continuation link leaving and arriving at each node, the
    neighbour searches and the local drift."""

    def __init__(self, snapshot: TracksSnapshot, settings: ScoreSettings):
        self.snapshot = snapshot
        self.settings = settings
        self.src, self.tgt = snapshot.source_rows, snapshot.target_rows
        self.continuation = snapshot.link_kinds == CONTINUATION
        self.dt = snapshot.times[self.tgt] - snapshot.times[self.src]
        n = len(snapshot.node_ids)
        cont = np.flatnonzero(self.continuation)
        # per node row: the continuation link leaving it and the one arriving
        self.link_out = np.full(n, -1, dtype=np.int64)
        self.link_out[self.src[cont]] = cont
        self.link_in = np.full(n, -1, dtype=np.int64)
        self.link_in[self.tgt[cont]] = cont
        self.largest_diameter = max(
            [float(snapshot.default_diameter), *snapshot.frame_diameters.values()]
        )

    @cached_property
    def velocities(self) -> np.ndarray:
        """(E, D) motion per frame of each link."""
        positions = self.snapshot.positions
        step = positions[self.tgt] - positions[self.src]
        return step / np.maximum(self.dt, 1)[:, None]

    @cached_property
    def continuing(self) -> _FrameSearch:
        """Search among the sources of continuation links (swaps and drift)."""
        s = self.settings
        reach = max(s.neighbour, s.drift_radius) * self.largest_diameter
        rows = self.src[self.continuation]
        return _FrameSearch(self.snapshot.positions, self.snapshot.times, rows, reach)

    @cached_property
    def everyone(self) -> _FrameSearch:
        """Search among all nodes (ambiguity)."""
        snapshot = self.snapshot
        rows = np.arange(len(snapshot.node_ids))
        return _FrameSearch(
            snapshot.positions, snapshot.times, rows, 10.0 * self.largest_diameter
        )

    @cached_property
    def drift(self) -> np.ndarray:
        """(E, D) local drift of each link (see local_drift)."""
        return local_drift(self.snapshot, self.settings, self)


def swap_scores(
    snapshot: TracksSnapshot,
    settings: ScoreSettings,
    should_stop: StopCallback | None = None,
) -> np.ndarray:
    """qc_swap for every link (see swap_scores_and_pairs)."""
    return swap_scores_and_pairs(snapshot, settings, should_stop)[0]


def swap_scores_and_pairs(
    snapshot: TracksSnapshot,
    settings: ScoreSettings,
    should_stop: StopCallback | None = None,
    geometry: _Geometry | None = None,
) -> tuple[np.ndarray, SwapPairs]:
    """qc_swap for every link: how much better swapped links would fit.

    For every pair of tracks that are neighbours in a frame (centres less than
    ``neighbour`` nucleus diameters apart) and both have a link to their next node,
    each track's position in that next frame is predicted from its motion in the
    link before. Then::

        qc_swap = (error of the current links) / (error of the swapped links + floor)

    with floor = ``swap_floor`` nucleus diameters. Above 1, the swapped links fit
    the motion better. Each of the two links gets the largest value of its pairs;
    links never compared get 0. Only continuation links take part: a mother's motion
    does not predict a daughter's, and a merge node is not where one parent went.

    Returns:
        qc_swap per link, and every pair of neighbouring tracks compared.
    """
    g = geometry or _Geometry(snapshot, settings)
    src, tgt = g.src, g.tgt
    swap = np.zeros(len(src))
    if len(src) == 0:
        return swap, SwapPairs.empty()
    positions = snapshot.positions
    times = snapshot.times
    link_out, link_in = g.link_out, g.link_in
    _check(should_stop)

    # all pairs within the largest radius of any frame at once, then each pair
    # within the radius of its own frame
    pairs = g.continuing.pairs(settings.neighbour * g.largest_diameter)
    a, b = pairs[:, 0], pairs[:, 1]
    pair_t = times[a]
    radius = settings.neighbour * snapshot.diameters_at(pair_t)
    close = np.linalg.norm(positions[a] - positions[b], axis=1) <= radius
    a, b, pair_t = a[close], b[close], pair_t[close]
    if len(a) == 0:
        return swap, SwapPairs.empty()
    _check(should_stop)

    def predicted(rows: np.ndarray) -> np.ndarray:
        """Position in the next frame, continuing the motion of the link before."""
        nxt = tgt[link_out[rows]]
        result = positions[rows].copy()
        before = link_in[rows]
        has = before >= 0
        prev = src[before[has]]
        dt_before = (times[rows[has]] - times[prev]).clip(min=1)
        velocity = (positions[rows[has]] - positions[prev]) / dt_before[:, None]
        result[has] += velocity * (times[nxt[has]] - times[rows[has]])[:, None]
        return result

    a_next, b_next = tgt[link_out[a]], tgt[link_out[b]]
    pred_a, pred_b = predicted(a), predicted(b)
    keep = np.linalg.norm(pred_a - positions[a_next], axis=1) + np.linalg.norm(
        pred_b - positions[b_next], axis=1
    )
    swapped = np.linalg.norm(pred_a - positions[b_next], axis=1) + np.linalg.norm(
        pred_b - positions[a_next], axis=1
    )
    diameters = snapshot.diameters_at(pair_t)
    value = keep / (swapped + settings.swap_floor * diameters)

    np.maximum.at(swap, link_out[a], value)
    np.maximum.at(swap, link_out[b], value)

    # the pairs as arrays, the smaller track id first (then the smaller segment)
    node_ids = snapshot.node_ids
    track_ids = snapshot.track_ids
    segments = snapshot.segment_ids
    flip = (track_ids[a] > track_ids[b]) | (
        (track_ids[a] == track_ids[b]) & (segments[a] > segments[b])
    )
    first, second = np.where(flip, b, a), np.where(flip, a, b)
    first_next = np.where(flip, b_next, a_next)
    second_next = np.where(flip, a_next, b_next)
    pairs = SwapPairs(
        track_ids=np.stack([track_ids[first], track_ids[second]], axis=1),
        frames=pair_t.astype(np.int64),
        end_frames=np.maximum(times[a_next], times[b_next]).astype(np.int64),
        values=value,
        links=np.stack(
            [
                np.stack([node_ids[first], node_ids[first_next]], axis=1),
                np.stack([node_ids[second], node_ids[second_next]], axis=1),
            ],
            axis=1,
        ).astype(np.int64),
        segments=np.stack([segments[first], segments[second]], axis=1),
    )
    return swap, pairs


def _frame_medians(values: np.ndarray, frames: np.ndarray) -> dict[int, np.ndarray]:
    """Component-wise median of the (n, D) values of each frame."""
    if len(frames) == 0:
        return {}
    order = np.argsort(frames, kind="stable")
    sorted_frames = frames[order]
    cuts = np.flatnonzero(np.diff(sorted_frames)) + 1
    return {
        int(sorted_frames[part[0]]): np.median(values[order[part]], axis=0)
        for part in np.split(np.arange(len(order)), cuts)
    }


def local_drift(
    snapshot: TracksSnapshot,
    settings: ScoreSettings,
    geometry: _Geometry | None = None,
) -> np.ndarray:
    """The motion of the nuclei around each link's source: (E, D), per frame.

    The component-wise median velocity of the ``drift_links`` nearest continuation
    links leaving nodes of the source's frame within ``drift_radius`` nucleus
    diameters of the source, the link itself left out. With fewer than
    ``drift_min_links`` of them: the median velocity of all continuation links of
    the frame (the link itself included); 0 in a frame without any. Division and
    merge links get the drift at their source too, but never count for another
    link's drift: a daughter's or a merge's motion is not the tissue's.
    """
    g = geometry or _Geometry(snapshot, settings)
    n_links = len(g.src)
    n_space = snapshot.positions.shape[1]
    drift = np.zeros((n_links, n_space))
    if n_links == 0 or not g.continuation.any():
        return drift
    velocities = g.velocities
    frames = snapshot.times[g.src]
    radius = settings.drift_radius * snapshot.diameters_at(frames)
    # one more than drift_links: a continuation link finds its own source too
    distances, rows = g.continuing.query(
        snapshot.positions[g.src],
        frames,
        k=settings.drift_links + 1,
        upper=float(radius.max()) * (1 + 1e-9) + 1e-12,
    )
    near = (rows >= 0) & (distances <= radius[:, None]) & (rows != g.src[:, None])
    near &= np.cumsum(near, axis=1) <= settings.drift_links  # the nearest ones
    enough = near.sum(axis=1) >= max(settings.drift_min_links, 1)
    if enough.any():
        found = g.link_out[np.maximum(rows[enough], 0)]
        stacked = np.where(near[enough][:, :, None], velocities[found], np.nan)
        drift[enough] = _nanmedian_rows(stacked)
    few = np.flatnonzero(~enough)
    if len(few):
        # only the frames that need it: a median per frame is a Python loop
        cont = g.continuation & np.isin(frames, frames[few])
        medians = _frame_medians(velocities[cont], frames[cont])
        zero = np.zeros(n_space)
        drift[few] = np.array(
            [medians.get(t, zero) for t in frames[few].tolist()]
        ).reshape(len(few), n_space)
    return drift


def rel_step_scores(
    snapshot: TracksSnapshot,
    settings: ScoreSettings,
    geometry: _Geometry | None = None,
) -> dict[str, np.ndarray]:
    """qc_rel_step and qc_rel_step_z for every link.

    qc_rel_step = |link velocity - local drift| / nucleus diameter (of the source's
    frame), in diameters per frame: how fast the nucleus moves relative to its
    neighbours. A tissue that flows as a whole does not raise it, a link to the
    wrong nucleus does. Only continuation links get a value: a daughter moves away
    from its mother, and a merge node is not where one parent went.
    qc_rel_step_z is its robust z against the links of the segment.
    """
    g = geometry or _Geometry(snapshot, settings)
    n = len(g.src)
    rel = np.full(n, np.nan)
    if n == 0:
        return {REL_STEP: rel, REL_STEP_Z: rel.copy()}
    frames = snapshot.times[g.src]
    use = g.continuation & (g.dt > 0)
    motion = np.linalg.norm(g.velocities[use] - g.drift[use], axis=1)
    rel[use] = motion / snapshot.diameters_at(frames[use])
    z = robust_z(
        rel,
        snapshot.link_segments,
        frames,
        floor=settings.rel_step_floor,
        window=settings.window,
        min_reference=settings.min_reference,
        valid=use,
        tie_key=snapshot.edges[:, 1],
    )
    return {REL_STEP: rel, REL_STEP_Z: z}


def ambiguity_scores(
    snapshot: TracksSnapshot,
    settings: ScoreSettings,
    geometry: _Geometry | None = None,
) -> np.ndarray:
    """qc_ambiguity for every link: is the linked node the nearest candidate?

    Forward, the source's position moved on by the local drift (see local_drift)
    over the link's frames is compared with the nodes of the target's frame;
    backward, the target's position moved back by the drift with the nodes of the
    source's frame. Each direction gives::

        (distance to the linked node) / (distance to the nearest other node)

    and the link gets the larger of the two. Above 1: another node is nearer than
    the linked one, in at least one direction. 0 when the frame has no other node,
    inf when another node sits exactly where the prediction is. Division links get
    a value too (each daughter's link on its own). At a merge, the target's other
    parents do not count as "other node" backward: they are linked to it as well.
    """
    g = geometry or _Geometry(snapshot, settings)
    n_links = len(g.src)
    if n_links == 0:
        return np.zeros(0)
    positions, times = snapshot.positions, snapshot.times
    shift = g.drift * g.dt[:, None]
    n_nodes = len(snapshot.node_ids)

    def ratio(points, frames, linked, k=2, linked_too=None) -> np.ndarray:
        """Distance to the linked node over that to the nearest other one found
        among the k nearest; linked_too(rows) marks found nodes that are linked as
        well (merge parents), which are not "other" either."""
        distances, rows = g.everyone.query(points, frames, k=k)
        other = (rows >= 0) & (rows != linked[:, None])
        if linked_too is not None:
            other &= ~linked_too(rows)
        nearest = np.where(other, distances, np.inf).min(axis=1)
        to_linked = np.linalg.norm(points - positions[linked], axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            value = to_linked / nearest
        value[to_linked == 0] = 0.0  # also when nearest is 0 or inf
        return value

    # forward, into the target's frame: only the target is not "other"
    forward = ratio(positions[g.src] + shift, times[g.tgt], g.tgt)
    # backward, into the source's frame: no parent of the target is "other"
    backward = np.zeros(n_links)
    n_parents = snapshot.n_parents[g.tgt]
    single = np.flatnonzero(n_parents <= 1)
    backward[single] = ratio(
        positions[g.tgt[single]] - shift[single], times[g.src[single]], g.src[single]
    )
    merge = np.flatnonzero(n_parents > 1)
    if len(merge):
        targets = g.tgt[merge]
        edge_keys = np.sort(g.src * n_nodes + g.tgt)

        def other_parents(rows: np.ndarray) -> np.ndarray:
            keys = np.maximum(rows, 0) * n_nodes + targets[:, None]
            at = np.clip(np.searchsorted(edge_keys, keys), 0, len(edge_keys) - 1)
            return (rows >= 0) & (edge_keys[at] == keys)

        backward[merge] = ratio(
            positions[targets] - shift[merge],
            times[g.src[merge]],
            g.src[merge],
            k=int(n_parents[merge].max()) + 1,
            linked_too=other_parents,
        )
    return np.fmax(forward, backward)


#: Scores qc_score can combine: z-scores, on the same scale.
COMBINABLE = (STEP_Z, SIZE_Z, REL_STEP_Z)


def compute_link_scores(
    snapshot: TracksSnapshot,
    settings: ScoreSettings | None = None,
    progress: ProgressCallback | None = None,
    should_stop: StopCallback | None = None,
) -> LinkScores:
    """All link features for every link of the snapshot (switched-off ones NaN/0)."""
    settings = settings or ScoreSettings()
    n = len(snapshot.edges)

    def report(fraction: float) -> None:
        _check(should_stop)
        if progress is not None:
            progress(fraction)

    def nan() -> np.ndarray:
        return np.full(n, np.nan)

    report(0.0)
    geometry = _Geometry(snapshot, settings)
    values = (
        step_scores(snapshot, settings)
        if settings.step
        else {STEP: nan(), STEP_Z: nan()}
    )
    report(0.2)
    values.update(
        size_scores(snapshot, settings)
        if settings.size
        else {SIZE_RATIO: nan(), SIZE_Z: nan()}
    )
    report(0.3)
    if settings.swap:
        values[SWAP], pairs = swap_scores_and_pairs(
            snapshot, settings, should_stop, geometry
        )
    else:
        values[SWAP], pairs = np.zeros(n), SwapPairs.empty()
    report(0.5)
    values.update(
        rel_step_scores(snapshot, settings, geometry)
        if settings.rel_step
        else {REL_STEP: nan(), REL_STEP_Z: nan()}
    )
    report(0.7)
    values[AMBIGUITY] = (
        ambiguity_scores(snapshot, settings, geometry) if settings.ambiguity else nan()
    )
    report(0.8)
    sizes = None
    if settings.segment_size:
        sizes = segment_sizes(snapshot, window=settings.segment_size_window)
        values[TRACK_SIZE] = sizes.link_track_size
        values[SIZE_VS_SEGMENT] = sizes.link_size_vs_segment
    else:
        values[TRACK_SIZE], values[SIZE_VS_SEGMENT] = nan(), nan()
    report(0.9)
    division = division_link_values(snapshot)  # qc_skip too, always (cheap)
    if not settings.divisions:
        division.update({key: nan() for key in DIVISION_FEATURES})
    values.update(division)
    # fmax ignores a NaN when the other value is a number, and gives NaN only when
    # all are NaN, without nanmax's "All-NaN slice" warning
    combined = nan()
    for key in settings.combine:
        if key in COMBINABLE:
            combined = np.fmax(combined, values[key])
    values[SCORE] = combined
    # the kd-tree the lists' neighbour searches use, built here (in the scoring
    # thread) rather than on the main thread when a list is first shown
    _ = snapshot._space_time_tree
    # and the lookups the problem icons use for the item shown (neighbouring links,
    # a link's index), so that showing an item never builds them
    _ = snapshot.continuation_links, snapshot._edge_keys
    report(1.0)
    return LinkScores(
        edges=snapshot.edges.copy(),
        values=values,
        swap_pairs=pairs,
        segment_sizes=sizes,
        drift=geometry.drift if settings.rel_step or settings.ambiguity else None,
    )
