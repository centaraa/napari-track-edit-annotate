"""Segments of a tracking solution, the starts and ends of tracks in mid-movie, and
how large a segment's nuclei are compared with the rest of their frames.

Pure numpy (no Qt), computed from a TracksSnapshot alone; every array is aligned with
the snapshot's rows (``node_ids``) or edges (``edges``). Nothing here assumes that a
node has at most one parent, or that (track id, time) identifies a node: the funtracks
track ids are not used at all.

Definitions
-----------
Degrees
    in-degree = number of links into a node (parents), out-degree = number of links
    out of it (children): TracksSnapshot.n_parents and n_children (np.bincount over
    the snapshot's edges, whose nodes must all be nodes of the snapshot).

Continuation link
    A link whose source has out-degree 1 and whose target has in-degree 1. Division
    links (source out-degree >= 2) and merge links (target in-degree >= 2) are not.

Segment
    A connected component of the nodes over continuation links only: a chain of nodes
    without divisions or merges in between (every node is in exactly one segment; a
    node without continuation links is a segment of its own). Its id is the node id of
    its first node (the smallest time, then the smallest node id), so ids do not
    depend on the order of nodes or edges. Its length is last frame - first frame + 1
    (frames skipped by a link count).

Start / end (of a track in mid-movie)
    start: a node with in-degree 0 in a frame later than the movie's first frame +
    ``edge_frames``; end: a node with out-degree 0 in a frame earlier than the last
    frame - ``edge_frames`` (first and last frame: of all nodes). Listed only if its
    segment is at least ``min_length`` frames long and the node is more than
    ``min_border`` diameters from the border. A node can be both (a segment of one
    node, only with min_length <= 1).

Border distance
    Distance of a node to the nearest face of the bounding box of all node positions
    (all frames pooled), in nucleus diameters of the node's frame
    (TracksSnapshot.diameters_at). The box stands in for the imaged volume, which the
    snapshot does not know; nuclei centres stay about a radius inside the image, so the
    box is slightly smaller than it. A box rather than a convex hull per frame: it is
    cheap, never degenerate (frames with few or coplanar nodes), and a nucleus close to
    the tissue's edge but far from the image's edge cannot enter the field of view, so
    it should not be excused. Axes along which the box is thinner than
    ``MIN_BORDER_AXIS_EXTENT`` median diameters are left out (every node would be near
    both faces); ``axes`` restricts the axes further (e.g. y, x only).

Candidate partners
    For a start: the nodes in frames t-1 .. t-``gap_frames`` within ``radius``
    diameters (of the start's frame, plain Euclidean distance, no drift correction) of
    it: possible parents. For an end: the nodes in frames t+1 .. t+``gap_frames``:
    possible children. Each with its in- and out-degree, so that a candidate that
    already has a parent (ends) or children (starts) can be told apart from a free
    one: a start whose nearest candidate is a track end suggests a gap, one whose
    nearest candidate has one child suggests a missed division.

Segment size (qc_track_size)
    For every node with a size: log2(size / median size of the nodes in frames
    t - ``window`` .. t + ``window``) (all nodes of those frames with a size,
    including the node itself); per segment: the median of that over its nodes. A
    whole segment that is much smaller (fragment, debris) or larger (two nuclei as one)
    than the nuclei around it in time. Per link: the value of the link's segment
    (TracksSnapshot.link_segments: for a continuation link the segment of both its
    nodes, for a division link the daughter's, for a link into a merge its source's,
    which the link ends; the merge node starts a segment of its own).

Size against the segment (qc_size_vs_segment)
    For every node: log2(size / median size of its segment's nodes); per link: the
    value of its target node. A single node much smaller or larger than the rest of its
    segment.

Where the values come from
--------------------------
Degrees, link kinds, segment ids and each link's segment are the snapshot's own
(TracksSnapshot.n_parents, n_children, link_kinds, segment_ids, link_segments),
computed once per snapshot and shared with the scores. qc_track_size and
qc_size_vs_segment are computed with the other link features in
scores.compute_link_scores; the "Track starts and ends" and "Segment size" lists are
built in proofreading.review.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from napari_track_edit.proofreading.snapshot import CONTINUATION, TracksSnapshot

#: Kind codes of LifecycleCandidates.kinds.
START = 0
END = 1
KIND_NAMES = ("start", "end")

#: Axes along which the bounding box of all positions is thinner than this many
#: (median) nucleus diameters do not count for the border distance.
MIN_BORDER_AXIS_EXTENT = 2.0


# ---------------------------------------------------------------- segments


@dataclass(frozen=True)
class Segments:
    """Degrees, link kinds and segments of a snapshot (see the module docstring),
    taken from the snapshot's own arrays, plus per-segment summaries.

    Per node (N,): ``in_degree``, ``out_degree``, ``node_segment`` (segment id,
    TracksSnapshot.segment_ids), ``segment_index`` (row into the per-segment arrays).
    Per edge (E,, aligned with snapshot.edges): ``source_rows``, ``target_rows``,
    ``continuation``, ``link_segments`` (TracksSnapshot.link_segments).
    Per segment (S,, sorted by id): ``ids``, ``first_row``, ``last_row``,
    ``first_time``, ``last_time``, ``n_nodes``.
    """

    in_degree: np.ndarray
    out_degree: np.ndarray
    source_rows: np.ndarray
    target_rows: np.ndarray
    continuation: np.ndarray
    node_segment: np.ndarray
    segment_index: np.ndarray
    ids: np.ndarray
    first_row: np.ndarray
    last_row: np.ndarray
    first_time: np.ndarray
    last_time: np.ndarray
    n_nodes: np.ndarray
    link_segments: np.ndarray

    @property
    def length(self) -> np.ndarray:
        """(S,) frames from the first to the last node of each segment, both
        included."""
        return self.last_time - self.first_time + 1


def compute_segments(snapshot: TracksSnapshot) -> Segments:
    """Degrees, continuation links and segments (see the module docstring): the
    snapshot's own, cached on it, plus the first and last node of each segment."""
    n = len(snapshot.node_ids)
    continuation = snapshot.link_kinds == CONTINUATION
    if n == 0:
        empty = np.zeros(0, dtype=np.int64)
        return Segments(
            empty, empty, empty, empty, continuation, empty, empty, empty, empty,
            empty, empty, empty, empty, np.zeros(len(snapshot.edges), dtype=np.int64),
        )  # fmt: skip
    node_segment = snapshot.segment_ids
    ids, segment_index = np.unique(node_segment, return_inverse=True)
    segment_index = segment_index.astype(np.int64).ravel()
    # within each segment: by time, then node id -> first and last node
    order = np.lexsort((snapshot.node_ids, snapshot.times, segment_index))
    sorted_index = segment_index[order]
    starts = np.flatnonzero(np.r_[True, sorted_index[1:] != sorted_index[:-1]])
    ends = np.r_[starts[1:], n] - 1
    first_row = order[starts].astype(np.int64)
    last_row = order[ends].astype(np.int64)
    return Segments(
        in_degree=snapshot.n_parents,
        out_degree=snapshot.n_children,
        source_rows=snapshot.source_rows,
        target_rows=snapshot.target_rows,
        continuation=continuation,
        node_segment=node_segment,
        segment_index=segment_index,
        ids=ids.astype(np.int64),
        first_row=first_row,
        last_row=last_row,
        first_time=snapshot.times[first_row].astype(np.int64),
        last_time=snapshot.times[last_row].astype(np.int64),
        n_nodes=np.bincount(segment_index, minlength=len(ids)).astype(np.int64),
        link_segments=snapshot.link_segments,
    )


# ---------------------------------------------------------------- border


def border_distances(
    snapshot: TracksSnapshot, axes: Sequence[int] | None = None
) -> np.ndarray:
    """(N,) distance of each node to the bounding box of all positions, in nucleus
    diameters of its frame (see the module docstring); inf if no axis counts.

    Args:
        axes: Spatial axes (columns of positions) to use; None: all.
    """
    n = len(snapshot.node_ids)
    if n == 0:
        return np.zeros(0)
    pos = snapshot.positions
    cols = np.arange(pos.shape[1]) if axes is None else np.asarray(axes, dtype=int)
    diam = snapshot.diameters_at(snapshot.times)
    lo, hi = pos[:, cols].min(axis=0), pos[:, cols].max(axis=0)
    median_diameter = float(np.median(diam))
    cols = cols[(hi - lo) >= MIN_BORDER_AXIS_EXTENT * median_diameter]
    if len(cols) == 0:
        return np.full(n, np.inf)
    p = pos[:, cols]
    dist = np.minimum(p - p.min(axis=0), p.max(axis=0) - p).min(axis=1)
    return dist / diam


# ---------------------------------------------------------------- starts / ends


@dataclass(frozen=True)
class Candidate:
    """A node that could continue a start (backwards) or an end (forwards).

    Attributes:
        node: Its id.
        time: Its frame.
        distance: Distance to the start/end node, in nucleus diameters.
        n_parents: Its in-degree.
        n_children: Its out-degree.
    """

    node: int
    time: int
    distance: float
    n_parents: int
    n_children: int


@dataclass(frozen=True)
class LifecycleItem:
    """A track start or end in mid-movie with its candidate partners.

    Attributes:
        node: The start/end node.
        kind: "start" or "end".
        time: Its frame.
        segment_id: Its segment (see Segments).
        length: Its segment's length in frames: the item's score.
        border_distance: In nucleus diameters (see border_distances).
        candidates: Nearest first.
    """

    node: int
    kind: str
    time: int
    segment_id: int
    length: int
    border_distance: float
    candidates: tuple[Candidate, ...]

    def describe(self) -> str:
        """One line for the user, e.g. "start of a 40-frame segment; candidate
        parents: 12 (t-1, 0.6 × diameter, track end), ..."."""
        return describe(
            self.kind,
            self.length,
            self.time,
            [
                (c.node, c.time, c.distance, c.n_parents, c.n_children)
                for c in self.candidates
            ],
        )


def describe(kind: str, length: int, time: int, candidates) -> str:
    """LifecycleItem.describe from plain values: candidates as (node, time,
    distance, n_parents, n_children)."""
    role = "parents" if kind == "start" else "children"
    text = f"{kind} of a {length}-frame segment"
    if not candidates:
        return f"{text}; no candidate {role} nearby"
    parts = []
    for node, t, distance, n_parents, n_children in candidates:
        if kind == "start":
            state = (
                "track end"
                if n_children == 0
                else "has 1 child"
                if n_children == 1
                else f"has {n_children} children"
            )
        else:
            state = (
                "track start"
                if n_parents == 0
                else "has a parent"
                if n_parents == 1
                else f"has {n_parents} parents"
            )
        parts.append(f"{node} (t{t - time:+d}, {distance:.1f} × diameter, {state})")
    return f"{text}; candidate {role}: " + ", ".join(parts)


@dataclass(frozen=True)
class LifecycleCandidates:
    """Starts and ends of tracks in mid-movie, as arrays (K items).

    Per item (K,): ``rows`` (snapshot rows), ``node_ids``, ``kinds`` (START/END),
    ``times``, ``segment_ids``, ``lengths`` (segment length in frames, the score),
    ``border`` (diameters). Sorted by length (longest first), then node id, then kind.

    Candidates in CSR form: those of item i are ``offsets[i]:offsets[i + 1]`` of
    ``cand_rows``, ``cand_node_ids``, ``cand_times``, ``cand_distances`` (diameters),
    ``cand_in_degree``, ``cand_out_degree``; nearest first, then by node id.
    """

    rows: np.ndarray
    node_ids: np.ndarray
    kinds: np.ndarray
    times: np.ndarray
    segment_ids: np.ndarray
    lengths: np.ndarray
    border: np.ndarray
    offsets: np.ndarray
    cand_rows: np.ndarray
    cand_node_ids: np.ndarray
    cand_times: np.ndarray
    cand_distances: np.ndarray
    cand_in_degree: np.ndarray
    cand_out_degree: np.ndarray

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def n_candidates(self) -> np.ndarray:
        """(K,) number of candidates of each item."""
        return np.diff(self.offsets)

    def item(self, i: int) -> LifecycleItem:
        """Item i as a LifecycleItem."""
        sl = slice(int(self.offsets[i]), int(self.offsets[i + 1]))
        # plain Python values first: iterating numpy scalars is several times slower
        candidates = tuple(
            Candidate(n, t, d, p, c)
            for n, t, d, p, c in zip(
                self.cand_node_ids[sl].tolist(),
                self.cand_times[sl].tolist(),
                self.cand_distances[sl].tolist(),
                self.cand_in_degree[sl].tolist(),
                self.cand_out_degree[sl].tolist(),
                strict=True,
            )
        )
        return LifecycleItem(
            node=int(self.node_ids[i]),
            kind=KIND_NAMES[int(self.kinds[i])],
            time=int(self.times[i]),
            segment_id=int(self.segment_ids[i]),
            length=int(self.lengths[i]),
            border_distance=float(self.border[i]),
            candidates=candidates,
        )

    def items(self) -> list[LifecycleItem]:
        """All items, in order."""
        return [self.item(i) for i in range(len(self))]

    def descriptions(self) -> list[str]:
        """LifecycleItem.describe of every item, without making the items."""
        candidates = list(
            zip(
                self.cand_node_ids.tolist(),
                self.cand_times.tolist(),
                self.cand_distances.tolist(),
                self.cand_in_degree.tolist(),
                self.cand_out_degree.tolist(),
                strict=True,
            )
        )
        offsets = self.offsets.tolist()
        return [
            describe(KIND_NAMES[kind], length, time, candidates[a:b])
            for kind, length, time, a, b in zip(
                self.kinds.tolist(),
                self.lengths.tolist(),
                self.times.tolist(),
                offsets[:-1],
                offsets[1:],
                strict=True,
            )
        ]


def starts_and_ends(
    snapshot: TracksSnapshot,
    segments: Segments | None = None,
    *,
    edge_frames: int = 2,
    min_length: int = 5,
    min_border: float = 1.0,
    radius: float = 1.5,
    gap_frames: int = 3,
    axes: Sequence[int] | None = None,
) -> LifecycleCandidates:
    """Track starts and ends in mid-movie with candidate partners (see the module
    docstring for every definition).

    Args:
        segments: compute_segments(snapshot), if already computed.
        edge_frames: Starts must be later than the first frame + this, ends earlier
            than the last frame - this.
        min_length: Shortest segment listed, in frames.
        min_border: Smallest border distance listed (exclusive), in diameters.
        radius: Candidate partners within this many diameters.
        gap_frames: Candidate partners in up to this many frames before a start /
            after an end.
        axes: Spatial axes for the border distance (None: all).
    """
    seg = compute_segments(snapshot) if segments is None else segments
    n = len(snapshot.node_ids)
    if n == 0:
        return _empty_candidates()
    times = snapshot.times
    t_first, t_last = int(times.min()), int(times.max())
    border = border_distances(snapshot, axes)
    length = seg.length[seg.segment_index]
    ok = (length >= min_length) & (border > min_border)
    is_start = ok & (seg.in_degree == 0) & (times > t_first + edge_frames)
    is_end = ok & (seg.out_degree == 0) & (times < t_last - edge_frames)

    rows = np.concatenate([np.flatnonzero(is_start), np.flatnonzero(is_end)])
    kinds = np.concatenate(
        [np.full(is_start.sum(), START), np.full(is_end.sum(), END)]
    ).astype(np.int8)
    order = np.lexsort((kinds, snapshot.node_ids[rows], -length[rows]))
    rows, kinds = rows[order], kinds[order]
    k = len(rows)

    # candidate partners: per gap, all items at once (TracksSnapshot.rows_near)
    diam = snapshot.diameters_at(times[rows])
    direction = np.where(kinds == START, -1, 1)
    pair_item, pair_row = [], []
    for gap in range(1, gap_frames + 1):
        found_item, found_row = snapshot.rows_near(
            snapshot.positions[rows], times[rows] + direction * gap, radius * diam
        )
        pair_item.append(found_item)
        pair_row.append(found_row)
    if pair_item:
        p_item = np.concatenate(pair_item)
        p_row = np.concatenate(pair_row)
    else:
        p_item = p_row = np.zeros(0, dtype=np.int64)
    p_dist = (
        np.linalg.norm(
            snapshot.positions[p_row] - snapshot.positions[rows[p_item]], axis=1
        )
        / diam[p_item]
    )
    o = np.lexsort((snapshot.node_ids[p_row], p_dist, p_item))
    p_item, p_row, p_dist = p_item[o], p_row[o], p_dist[o]
    offsets = np.r_[0, np.cumsum(np.bincount(p_item, minlength=k))].astype(np.int64)

    return LifecycleCandidates(
        rows=rows.astype(np.int64),
        node_ids=snapshot.node_ids[rows].astype(np.int64),
        kinds=kinds,
        times=times[rows].astype(np.int64),
        segment_ids=seg.node_segment[rows],
        lengths=length[rows].astype(np.int64),
        border=border[rows],
        offsets=offsets,
        cand_rows=p_row.astype(np.int64),
        cand_node_ids=snapshot.node_ids[p_row].astype(np.int64),
        cand_times=times[p_row].astype(np.int64),
        cand_distances=p_dist,
        cand_in_degree=seg.in_degree[p_row],
        cand_out_degree=seg.out_degree[p_row],
    )


def _empty_candidates() -> LifecycleCandidates:
    i = np.zeros(0, dtype=np.int64)
    f = np.zeros(0)
    return LifecycleCandidates(
        i, i, np.zeros(0, dtype=np.int8), i, i, i, f, np.zeros(1, dtype=np.int64),
        i, i, i, f, i, i,
    )  # fmt: skip


def still_open(
    snapshot: TracksSnapshot,
    node_ids: Sequence[int] | np.ndarray,
    kinds: Sequence[int | str] | np.ndarray,
    segments: Segments | None = None,
) -> np.ndarray:
    """Whether each start still has no parent and each end still no child in this
    (newer) snapshot; False for nodes that are gone. For the "changed" status.

    Args:
        kinds: START/END codes or "start"/"end".
    """
    node_ids = np.asarray(node_ids, dtype=np.int64)
    kinds = np.asarray(
        [KIND_NAMES.index(k) if isinstance(k, str) else int(k) for k in kinds],
        dtype=np.int8,
    )
    n = len(snapshot.node_ids)
    result = np.zeros(len(node_ids), dtype=bool)
    if n == 0 or len(node_ids) == 0:
        return result
    in_degree = snapshot.n_parents if segments is None else segments.in_degree
    out_degree = snapshot.n_children if segments is None else segments.out_degree
    order = np.argsort(snapshot.node_ids, kind="stable")
    sorted_ids = snapshot.node_ids[order]
    pos = np.clip(np.searchsorted(sorted_ids, node_ids), 0, n - 1)
    found = sorted_ids[pos] == node_ids
    rows = order[pos]
    degree = np.where(kinds == START, in_degree[rows], out_degree[rows])
    result[found] = degree[found] == 0
    return result


# ---------------------------------------------------------------- segment size


@dataclass(frozen=True)
class SegmentSizes:
    """Sizes of segments and nodes against their frames and segments (see the module
    docstring); all NaN when the snapshot has no sizes.

    Attributes:
        segments: The segments the values refer to.
        node_vs_frame: (N,) log2(size / median size in frames t±window).
        node_track_size: (N,) its segment's median of node_vs_frame.
        segment_track_size: (S,) per segment (aligned with segments.ids).
        link_track_size: (E,) the value of the link's segment (qc_track_size).
        node_size_vs_segment: (N,) log2(size / median size of its segment).
        link_size_vs_segment: (E,) the target's value (qc_size_vs_segment).
        window: The frames on each side the values were computed with.
    """

    segments: Segments
    node_vs_frame: np.ndarray
    node_track_size: np.ndarray
    segment_track_size: np.ndarray
    link_track_size: np.ndarray
    node_size_vs_segment: np.ndarray
    link_size_vs_segment: np.ndarray
    window: int = 2


def group_median(groups: np.ndarray, values: np.ndarray, n_groups: int) -> np.ndarray:
    """(n_groups,) median of the finite values of each group (NaN for none), without
    a Python loop."""
    finite = np.isfinite(values)
    g, v = groups[finite], values[finite]
    order = np.lexsort((v, g))
    v = v[order]
    counts = np.bincount(g, minlength=n_groups)
    first = np.cumsum(counts) - counts
    result = np.full(n_groups, np.nan)
    has = counts > 0
    lo = first[has] + (counts[has] - 1) // 2
    hi = first[has] + counts[has] // 2
    result[has] = 0.5 * (v[lo] + v[hi])
    return result


def frame_window_median(
    times: np.ndarray, values: np.ndarray, window: int
) -> np.ndarray:
    """(N,) median of the finite values of all nodes in frames t-window .. t+window of
    each node's frame t (NaN if there are none)."""
    result = np.full(len(times), np.nan)
    finite = np.isfinite(values)
    if not finite.any():
        return result
    order = np.argsort(times[finite], kind="stable")
    t_sorted = times[finite][order]
    v_sorted = values[finite][order]
    frame_times, inverse = np.unique(times, return_inverse=True)
    lo = np.searchsorted(t_sorted, frame_times - window, side="left")
    hi = np.searchsorted(t_sorted, frame_times + window, side="right")
    per_frame = np.array(
        [
            np.median(v_sorted[a:b]) if b > a else np.nan
            for a, b in zip(lo, hi, strict=True)
        ]
    )
    return per_frame[inverse]


def segment_sizes(
    snapshot: TracksSnapshot, segments: Segments | None = None, window: int = 2
) -> SegmentSizes:
    """qc_track_size and qc_size_vs_segment (see the module docstring).

    Args:
        segments: compute_segments(snapshot), if already computed.
        window: Frames before and after a node's frame for its frame's median size.
    """
    seg = compute_segments(snapshot) if segments is None else segments
    n, n_seg, n_edges = len(snapshot.node_ids), len(seg.ids), len(snapshot.edges)
    targets = seg.target_rows

    def per_link(node_values: np.ndarray) -> np.ndarray:
        return node_values[targets] if n_edges else np.full(0, np.nan)

    if snapshot.sizes is None or n == 0:
        nan_n = np.full(n, np.nan)
        return SegmentSizes(
            seg, nan_n, nan_n.copy(), np.full(n_seg, np.nan),
            np.full(n_edges, np.nan), nan_n.copy(), np.full(n_edges, np.nan),
            int(window),
        )  # fmt: skip
    sizes = np.where(snapshot.sizes > 0, snapshot.sizes, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        node_vs_frame = np.log2(
            sizes / frame_window_median(snapshot.times, sizes, window)
        )
        segment_value = group_median(seg.segment_index, node_vs_frame, n_seg)
        node_track_size = segment_value[seg.segment_index]
        segment_size = group_median(seg.segment_index, sizes, n_seg)
        node_vs_segment = np.log2(sizes / segment_size[seg.segment_index])
    # per link: the value of its segment (the snapshot's link_segments)
    link_value = segment_value[np.searchsorted(seg.ids, seg.link_segments)]
    return SegmentSizes(
        segments=seg,
        node_vs_frame=node_vs_frame,
        node_track_size=node_track_size,
        segment_track_size=segment_value,
        link_track_size=link_value,
        node_size_vs_segment=node_vs_segment,
        link_size_vs_segment=per_link(node_vs_segment),
        window=int(window),
    )
