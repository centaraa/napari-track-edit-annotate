"""The review list: links (or nodes) to look at, grouped into items.

Scores stay per link. For reviewing only, high-scoring links that follow each other on
the same segment (a chain of continuation links, see TracksSnapshot.segment_ids; e.g.
a jump out and back: two links) are shown as one item, and for qc_swap each pair of
neighbouring tracks compared for qc_swap (over consecutive frames) is one item with
both tracks. Segments rather than track ids, because a merge can give two nodes of the
same frame one track id.

Each score has a direction (DIRECTIONS): its bad side is high values ("above", the
default: listed at or above the threshold), low values ("below": listed below the
threshold) or both ("both": |value| at or above the threshold).

Some lists group differently, or are not one score per link:

- division features (qc_div_*): one item per division, all its links;
- "Segment size" (qc_track_size): one item per segment, all its links (a segment of
  one node without links: an item about that node);
- "Suspicious divisions" (SUSPICIOUS): one item per division that breaks a rule
  (daughters too close, daughter sizes against the mother, an ambiguous division
  link), the rules that fired named in the item's note;
- "Short division cascades" (CASCADE): two divisions a few frames apart, one item per
  cascade (see proofreading.divisions);
- "Possible missed divisions" (MISSED_DIVISION): a link whose nucleus shrinks, with a
  track start next to its target that could be the second daughter;
- "Track starts and ends" (LIFECYCLE): node-level items (no links), a start or end in
  mid-movie with the nodes that could continue it (see proofreading.lifecycle).

Where "reviewed" is read: an item about links is reviewed when every link's target
has qc_reviewed; a node-level item by its own flag (REVIEW_KEYS); an item of a
division list (DIVISION_LISTS) also when every division of it (ReviewItem.divisions)
has qc_division_reviewed on its mother and all its current daughters qc_reviewed.

Every link is in at most one item of a list. Every list is sorted worst first, ties
by the first frame, then by the first node id (see sort_items), so that the order
does not depend on the order of the snapshot's nodes or links.

Frame window: the scores are computed over the whole movie (the comparisons with
neighbouring links need the frames around), but a list can be limited to the frames
to proofread (``frames=(first, last)``, both included; see proofreading.geff_meta).
An item is listed when at least one of its links' TARGET frames is inside, and then
with all its links (an item partly inside is kept whole); a node-level item (a start
or end, a segment of one node) when its node's frame is inside; a "Segment size"
item when any node of the segment is inside. Items are picked after the links are
grouped, so the window never splits an item.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from napari_track_edit.proofreading.divisions import (
    CASCADE,
    CASCADE_MESSAGE,
    DIV_CYCLE,
    DIV_SEP_MIN,
    DIV_SIZE_SUM,
    DIVISION_FEATURES,
    short_cascades,
)
from napari_track_edit.proofreading.lifecycle import (
    KIND_NAMES,
    SegmentSizes,
    segment_sizes,
    starts_and_ends,
)
from napari_track_edit.proofreading.scores import (
    AMBIGUITY,
    SIZE_RATIO,
    SIZE_VS_SEGMENT,
    STEP,
    SWAP,
    TRACK_SIZE,
    LinkScores,
    SwapEvent,
)
from napari_track_edit.proofreading.snapshot import (
    CONTINUATION,
    DIVISION,
    TracksSnapshot,
)
from napari_track_edit.proofreading.storage import (
    END_REVIEWED,
    NODE_REVIEWED,
    REVIEWED,
    START_REVIEWED,
)

#: Raw scores (not z-scores) whose list leaves out division links: a mother's link
#: to a daughter is expected to be long and to halve the size, so most divisions
#: would be listed. Their values are still stored (e.g. for a classifier).
SKIP_DIVISIONS = (STEP, SIZE_RATIO)

#: Directions of a score: which side of the threshold is listed.
ABOVE = "above"
BELOW = "below"
BOTH = "both"

#: Lists that are not one score per link (see the module docstring).
SUSPICIOUS = "qc_div_suspicious"
MISSED_DIVISION = "qc_missed_division"
LIFECYCLE = "qc_lifecycle"

#: The direction of every score and list whose bad side is not "above".
DIRECTIONS: dict[str, str] = {
    SIZE_RATIO: BOTH,
    TRACK_SIZE: BOTH,
    SIZE_VS_SEGMENT: BOTH,
    DIV_SIZE_SUM: BOTH,
    DIV_SEP_MIN: BELOW,
    DIV_CYCLE: BELOW,
    CASCADE: BELOW,
    MISSED_DIVISION: BELOW,
}

#: Kinds of node-level items (ReviewItem.kind).
START_KIND = "start"
END_KIND = "end"
SEGMENT_KIND = "segment"

#: Where "reviewed" is stored for each kind of node-level item: apart from
#: qc_reviewed (about the node's incoming link), and apart from each other, so that
#: confirming a lone node's start does not confirm its end.
REVIEW_KEYS = {
    START_KIND: START_REVIEWED,
    END_KIND: END_REVIEWED,
    SEGMENT_KIND: NODE_REVIEWED,
}

#: The lists whose items are about divisions (ReviewItem.divisions): an item of
#: them is reviewed when all its links' targets have qc_reviewed, OR all its
#: divisions are confirmed as a whole: the mother has qc_division_reviewed
#: ("Division reviewed" or "Links correct") and every current daughter still has
#: qc_reviewed (marks.confirmed_divisions; a daughter added later reopens it). "Possible missed divisions" is not
#: one of them: its item is a continuation link (reviewed by qc_reviewed on its
#: target), there is no division to confirm.
DIVISION_LISTS = frozenset({SUSPICIOUS, CASCADE, *DIVISION_FEATURES})


def in_frames(times, frames: tuple[int, int] | None) -> np.ndarray:
    """Which frames lie inside the window (both ends included); all of them when
    ``frames`` is None (the whole movie)."""
    times = np.asarray(times)
    if frames is None:
        return np.ones(times.shape, dtype=bool)
    first, last = frames
    return (times >= first) & (times <= last)


def link_target_times(snapshot: TracksSnapshot, edges: np.ndarray) -> np.ndarray:
    """(E,) frame of the target of each (source, target) link; -1 for a target that
    is not in the snapshot."""
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if np.array_equal(edges, snapshot.edges):
        return snapshot.times[snapshot.target_rows]
    rows = snapshot.rows_of(edges[:, 1])
    times = np.full(len(edges), -1, dtype=np.int64)
    found = rows >= 0
    times[found] = snapshot.times[rows[found]]
    return times


def items_in_frames(
    snapshot: TracksSnapshot, items: list[ReviewItem], frames: tuple[int, int] | None
) -> list[ReviewItem]:
    """The link items with a link whose target is inside the window, in order (one
    lookup for all their links)."""
    if frames is None or not items:
        return items
    targets = np.fromiter((t for item in items for _, t in item.links), dtype=np.int64)
    rows = snapshot.rows_of(targets)
    inside = np.zeros(len(targets), dtype=bool)
    found = rows >= 0
    inside[found] = in_frames(snapshot.times[rows[found]], frames)
    offsets = np.cumsum([0] + [len(item.links) for item in items])
    keep = [
        bool(inside[a:b].any())
        for a, b in zip(offsets[:-1].tolist(), offsets[1:].tolist(), strict=True)
    ]
    return [item for item, k in zip(items, keep, strict=True) if k]


def segments_in_frames(segments, times, frames: tuple[int, int] | None) -> np.ndarray:
    """(S,) whether any node of each segment (lifecycle.Segments, rows of the
    snapshot whose ``times`` are given) lies inside the window."""
    n_segments = len(segments.ids)
    if frames is None:
        return np.ones(n_segments, dtype=bool)
    inside = np.zeros(n_segments, dtype=bool)
    rows = np.flatnonzero(in_frames(times, frames))
    inside[segments.segment_index[rows]] = True
    return inside


def direction_of(feature: str) -> str:
    """The direction of a score or list (DIRECTIONS; "above" if not listed)."""
    return DIRECTIONS.get(feature, ABOVE)


def exceeds(values: np.ndarray, threshold: float, direction: str) -> np.ndarray:
    """Which values are on the bad side of the threshold: at or above it ("above"),
    below it ("below"), or |value| at or above it ("both"). NaN never is."""
    values = np.asarray(values, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        if direction == BELOW:
            return values < threshold
        if direction == BOTH:
            return np.abs(values) >= threshold
        if direction != ABOVE:
            raise ValueError(f"unknown direction {direction!r}")
        return values >= threshold


@dataclass(frozen=True)
class ReviewSettings:
    """Settings of the lists that are built from more than one score.

    Distances are in nucleus diameters of the frame.

    Attributes:
        suspicious_sep_min: "Suspicious divisions": daughters closer than this.
        suspicious_size_sum: "Suspicious divisions": |log2(sum of the daughters'
            sizes / the mother's size)| above this.
        suspicious_ambiguity: "Suspicious divisions": a division link's
            qc_ambiguity above this.
        missed_radius: "Possible missed divisions": a track start within this many
            diameters of the shrinking link's target, in its frame or the next.
        edge_frames: "Track starts and ends": only starts later than the first frame
            + this, ends earlier than the last frame - this.
        min_border: "Track starts and ends": only nodes more than this many
            diameters from the border (of the box around all nodes).
        lifecycle_radius: "Track starts and ends": nodes within this many
            diameters that could continue a start or end.
        gap_frames: "Track starts and ends": look this many frames before a start /
            after an end for them.
        border_yx_only: "Track starts and ends": the border distance in y and x
            only (3D), e.g. when nuclei can enter through the top and bottom.
    """

    suspicious_sep_min: float = 0.75
    suspicious_size_sum: float = 0.8
    suspicious_ambiguity: float = 3.0
    missed_radius: float = 1.5
    edge_frames: int = 2
    min_border: float = 1.0
    lifecycle_radius: float = 1.5
    gap_frames: int = 3
    border_yx_only: bool = False


@dataclass(frozen=True)
class ReviewItem:
    """Links (or a node) to look at together.

    Attributes:
        feature: The score the item was picked by.
        score: The value the item is listed with: the highest score of its links
            (the lowest for a "below" score, the largest |value| for "both").
        links: The links, as (source, target) node ids; () for a node-level item.
        track_id: Track of the links (of their targets; of the source for a link
            into a merge).
        time_range: First frame of the links' sources and last frame of their
            targets.
        other_track_ids: Further tracks involved (the second track of a swap).
        context_nodes: Further nodes to show with the links (both tracks of a swap,
            a few frames before and after).
        direction: The bad side of the score: "above", "below" or "both".
        note: A short message for the user (e.g. which rules fired).
        node: For a node-level item (a track start or end, a segment of one node):
            the node, where its review is read and written (review_key).
        kind: Of a node-level item: "start", "end" or "segment".
        degrees: Of a "segment" item: the node's number of parents and children
            when it was listed; its links changed when these change.
    """

    feature: str
    score: float
    links: tuple[tuple[int, int], ...]
    track_id: int
    time_range: tuple[int, int]
    other_track_ids: tuple[int, ...] = ()
    context_nodes: tuple[int, ...] = ()
    direction: str = ABOVE
    note: str = ""
    node: int | None = None
    kind: str = ""
    degrees: tuple[int, int] = ()

    @property
    def track_ids(self) -> tuple[int, ...]:
        """All tracks of the item."""
        return (self.track_id, *self.other_track_ids)

    @property
    def nodes(self) -> tuple[int, ...]:
        """All nodes to show: the context nodes and those of the links, in order,
        without repeats."""
        seen: dict[int, None] = dict.fromkeys(self.context_nodes)
        for source, target in self.links:
            seen.setdefault(source)
            seen.setdefault(target)
        return tuple(seen)

    @property
    def targets(self) -> tuple[int, ...]:
        """The nodes the links end in: where their review and labels are stored."""
        return tuple(target for _, target in self.links)

    @property
    def is_node_item(self) -> bool:
        """An item about a node, without links (see node and kind)."""
        return not self.links and self.node is not None

    @property
    def review_nodes(self) -> tuple[int, ...]:
        """Where "reviewed" is stored: the links' targets, or the node of a
        node-level item."""
        if self.is_node_item:
            return (self.node,)
        return self.targets

    @property
    def review_key(self) -> str:
        """The bool node attribute that holds "reviewed": qc_reviewed for links (on
        their targets), REVIEW_KEYS for a node-level item."""
        if self.is_node_item:
            return REVIEW_KEYS.get(self.kind, NODE_REVIEWED)
        return REVIEWED

    @property
    def divisions(self) -> tuple[int, ...]:
        """The dividing nodes (mothers) of an item of a division list: the links'
        source for "Suspicious divisions", "Daughters too close" and "Daughter sizes
        vs mother" (one item per division), every division of a "Short division
        cascades" item; () for other items. The item also counts as reviewed when
        all of them are confirmed (see DIVISION_LISTS)."""
        if self.feature == CASCADE:
            return tuple(self.context_nodes)
        if self.feature in DIVISION_LISTS:
            return tuple(dict.fromkeys(source for source, _ in self.links))
        return ()

    @property
    def units(self) -> tuple:
        """What the item is about, to tell items apart across lists: its links, or
        ("node", node, kind) for a node-level item."""
        if self.is_node_item:
            return (("node", self.node, self.kind),)
        return self.links

    @property
    def severity(self) -> float:
        """How bad the item is, for sorting (larger is worse): the score, or minus
        the score for a "below" score."""
        return -self.score if self.direction == BELOW else self.score

    @property
    def first_node(self) -> int:
        """The source of the first link, or the node of a node-level item."""
        if self.links:
            return int(self.links[0][0])
        return -1 if self.node is None else int(self.node)


def sort_items(items: list[ReviewItem]) -> list[ReviewItem]:
    """Worst first (ReviewItem.severity); ties by the first frame, then the first
    node id, then the kind: an order that does not depend on the order of the
    snapshot's rows or links (e.g. after an undo re-adds a link at the end)."""
    return sorted(
        items,
        key=lambda item: (
            -item.severity,
            item.time_range[0],
            item.first_node,
            item.kind,
        ),
    )


def _snapshot_links(snapshot: TracksSnapshot, edges: np.ndarray) -> np.ndarray:
    """Index in snapshot.edges of each (source, target) of edges. Scores from
    compute_link_scores are aligned with the snapshot's edges already; others (e.g.
    in another order) are looked up.

    Raises:
        ValueError: A link is not in the snapshot (scores of other tracks).
    """
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if len(edges) == 0:
        return np.zeros(0, dtype=np.int64)
    n = len(snapshot.node_ids)
    rows = snapshot.rows_of(edges.ravel()).reshape(-1, 2)
    missing = (rows < 0).any(axis=1)
    if len(snapshot.edges):
        reference = snapshot.source_rows * n + snapshot.target_rows
        sorter = np.argsort(reference, kind="stable")
        keys = rows[:, 0] * n + rows[:, 1]
        position = np.clip(
            np.searchsorted(reference, keys, sorter=sorter), 0, len(sorter) - 1
        )
        result = sorter[position]
        missing |= reference[result] != keys
    else:
        result = np.zeros(len(edges), dtype=np.int64)
        missing[:] = True
    if missing.any():
        source, target = (int(v) for v in edges[np.flatnonzero(missing)[0]])
        raise ValueError(
            f"{int(missing.sum())} scored link(s) are not in the snapshot, e.g. "
            f"{source} -> {target}: the scores belong to other tracks"
        )
    return result


def _aligned(snapshot: TracksSnapshot, scores: LinkScores, key: str) -> np.ndarray:
    """(E,) values of one score per link of the snapshot (NaN where the scores lack
    the link or the score)."""
    n = len(snapshot.edges)
    values = scores.values.get(key)
    if values is None:
        return np.full(n, np.nan)
    values = np.asarray(values, dtype=np.float64)
    if np.array_equal(scores.edges, snapshot.edges):
        return values
    out = np.full(n, np.nan)
    out[_snapshot_links(snapshot, scores.edges)] = values
    return out


def review_items(
    snapshot: TracksSnapshot,
    scores: LinkScores,
    feature: str,
    threshold: float,
    max_gap: int = 1,
    direction: str | None = None,
    settings: ReviewSettings | None = None,
    frames: tuple[int, int] | None = None,
) -> list[ReviewItem]:
    """The items of one list: links whose ``feature`` is on its bad side of
    ``threshold``, grouped per segment (or as described in the module docstring).

    Links of the same segment (TracksSnapshot.link_segments: a division link belongs
    to the daughter's, a link into a merge to its source's) whose frames are at most
    ``max_gap`` apart form one item.
    For qc_swap, the items are the pairs of neighbouring tracks compared (none if the
    swap score is off). Lists by a raw score (qc_step, qc_size_ratio) leave out
    division links (see SKIP_DIVISIONS).

    Args:
        snapshot: The snapshot the scores were computed on.
        scores: The scores.
        feature: A score key, or one of SUSPICIOUS, CASCADE, MISSED_DIVISION,
            LIFECYCLE.
        threshold: The list threshold, in the units of the feature (for LIFECYCLE
            the shortest segment, in frames; for CASCADE the cycle length below
            which two divisions are listed, in frames).
        max_gap: See above.
        direction: "above", "below" or "both"; None: the feature's own
            (direction_of).
        settings: Of the lists built from several scores; None: the defaults.
        frames: The frames to proofread, (first, last) both included: only items
            with a link whose target frame is inside (see the module docstring);
            None: the whole movie.

    Returns:
        The items, worst first (highest score, lowest for a "below" score).
    """
    settings = settings or ReviewSettings()
    direction = direction or direction_of(feature)
    if feature == SWAP:
        return _swap_items(snapshot, scores, threshold, frames)
    if feature == LIFECYCLE:
        return lifecycle_items(snapshot, scores, threshold, settings, frames)
    if feature == CASCADE:
        return cascade_items(snapshot, threshold, frames)
    if feature == SUSPICIOUS:
        return suspicious_division_items(snapshot, scores, threshold, settings, frames)
    if feature == MISSED_DIVISION:
        return missed_division_items(snapshot, scores, threshold, settings, frames)
    if feature == TRACK_SIZE:
        return segment_size_items(snapshot, scores, threshold, direction, frames)
    values = scores.values[feature]
    picked = np.flatnonzero(exceeds(values, threshold, direction))
    if len(picked) == 0:
        return []
    # the link of the snapshot each picked score is about
    if np.array_equal(scores.edges, snapshot.edges):
        links = picked  # aligned, as from compute_link_scores
    else:
        links = _snapshot_links(snapshot, scores.edges[picked])
    if feature in SKIP_DIVISIONS:
        keep = snapshot.link_kinds[links] != DIVISION
        picked, links = picked[keep], links[keep]
        if len(picked) == 0:
            return []
    sources = scores.edges[picked, 0]
    targets = scores.edges[picked, 1]
    source_rows = snapshot.source_rows[links]
    target_rows = snapshot.target_rows[links]
    times = snapshot.times[source_rows]
    target_times = snapshot.times[target_rows]
    into_merge = snapshot.n_parents[target_rows] >= 2
    tracks = snapshot.track_ids[np.where(into_merge, source_rows, target_rows)]
    per_division = feature in DIVISION_FEATURES
    if per_division:
        # one item per division: its links share the mother (and her frame); the
        # item's track is the mother's, the daughters' are the other tracks
        groups = snapshot.node_ids[source_rows]
        mother_tracks = snapshot.track_ids[source_rows]
        tracks_of_targets = snapshot.track_ids[target_rows]
    else:
        groups = snapshot.link_segments[links]
    order = np.lexsort((targets, times, groups))

    # groups of consecutive links in that order: same group, frames close enough
    g, t = groups[order], times[order]
    new_group = np.r_[True, (g[1:] != g[:-1]) | (np.diff(t) > max_gap)]
    starts = np.flatnonzero(new_group)
    stops = np.r_[starts[1:], len(order)]
    v = np.asarray(values, dtype=np.float64)[picked[order]]
    if direction == BELOW:
        score = np.minimum.reduceat(v, starts)
    elif direction == BOTH:
        score = np.maximum.reduceat(np.abs(v), starts)
    else:
        score = np.maximum.reduceat(v, starts)
    first = order[starts]
    t_first = times[first]
    t_last = np.maximum.reduceat(target_times[order], starts)
    item_tracks = (mother_tracks if per_division else tracks)[first]
    # worst first, then by the first frame and the first node (see sort_items)
    severity = -score if direction == BELOW else score
    ranked = np.lexsort((sources[first], t_first, -severity))
    if frames is not None:
        # groups with a link whose target is inside the window, kept whole
        inside = np.logical_or.reduceat(in_frames(target_times[order], frames), starts)
        ranked = ranked[inside[ranked]]

    pairs = list(zip(sources[order].tolist(), targets[order].tolist(), strict=True))
    target_tracks = tracks_of_targets[order].tolist() if per_division else None
    starts_l, stops_l = starts.tolist(), stops.tolist()
    score_l, t0_l, t1_l = score.tolist(), t_first.tolist(), t_last.tolist()
    track_l = item_tracks.tolist()
    items: list[ReviewItem] = []
    for i in ranked.tolist():
        a, b = starts_l[i], stops_l[i]
        track = track_l[i]
        others: tuple[int, ...] = ()
        if target_tracks is not None:
            others = tuple(dict.fromkeys(x for x in target_tracks[a:b] if x != track))
        items.append(
            ReviewItem(
                feature=feature,
                score=score_l[i],
                links=tuple(pairs[a:b]),
                track_id=track,
                time_range=(t0_l[i], t1_l[i]),
                other_track_ids=others,
                direction=direction,
            )
        )
    return items


def _swap_items(
    snapshot: TracksSnapshot,
    scores: LinkScores,
    threshold: float,
    frames: tuple[int, int] | None = None,
) -> list[ReviewItem]:
    """One item per pair of segments and stretch of consecutive frames, both
    tracks (with a link whose target is inside ``frames``)."""

    def pair(event: SwapEvent) -> tuple:
        return event.segments or event.track_ids

    picked = sorted(
        (e for e in scores.swap_pairs.events(snapshot, threshold) if e.links),
        key=lambda e: (pair(e), e.frame),
    )
    groups: list[list[SwapEvent]] = []
    for event in picked:
        last = groups[-1][-1] if groups else None
        if (
            last is not None
            and pair(last) == pair(event)
            and event.frame - last.frame <= 1
        ):
            groups[-1].append(event)
        else:
            groups.append([event])
    items = []
    for group in groups:
        links = tuple(dict.fromkeys(link for e in group for link in e.links))
        nodes = tuple(dict.fromkeys(node for e in group for node in e.nodes))
        end = max(e.frame + 1 if e.end_frame is None else e.end_frame for e in group)
        items.append(
            ReviewItem(
                feature=SWAP,
                score=max(e.value for e in group),
                links=links,
                track_id=group[0].track_ids[0],
                other_track_ids=group[0].track_ids[1:],
                time_range=(group[0].frame, end),
                context_nodes=nodes,
            )
        )
    return sort_items(items_in_frames(snapshot, items, frames))


# ---------------------------------------------------------------- segment size


def _segment_sizes(snapshot: TracksSnapshot, scores: LinkScores) -> SegmentSizes | None:
    """The scores' per-segment sizes if they belong to this snapshot, else computed
    now, with the scores' window (the setting they were computed with); None when
    the segment size score was off."""
    sizes = scores.segment_sizes
    if sizes is not None and np.array_equal(
        sizes.segments.node_segment, snapshot.segment_ids
    ):
        return sizes
    values = scores.values.get(TRACK_SIZE)
    if sizes is None and values is not None and not np.isfinite(values).any():
        return None  # switched off (or no sizes): nothing to list
    if sizes is None:
        return segment_sizes(snapshot)
    return segment_sizes(snapshot, window=sizes.window)


def segment_size_items(
    snapshot: TracksSnapshot,
    scores: LinkScores,
    threshold: float,
    direction: str = BOTH,
    frames: tuple[int, int] | None = None,
) -> list[ReviewItem]:
    """ "Segment size": one item per segment whose qc_track_size is on the bad side
    of the threshold, with all links of the segment (TracksSnapshot.link_segments);
    a segment without links of its own (one node) is an item about its node, which
    records the node's degrees (ReviewItem.degrees): the node can have links of
    other segments, e.g. a root that divides at once, or a merge node. With
    ``frames``: only segments with a node inside the window."""
    sizes = _segment_sizes(snapshot, scores)
    if sizes is None or len(sizes.segments.ids) == 0:
        return []
    seg = sizes.segments
    value = sizes.segment_track_size
    picked = exceeds(value, threshold, direction)
    if frames is not None:
        picked &= segments_in_frames(seg, snapshot.times, frames)
    picked = np.flatnonzero(picked)
    if len(picked) == 0:
        return []
    # links of the picked segments, grouped by segment, by time
    link_index = np.searchsorted(seg.ids, seg.link_segments)
    chosen = np.zeros(len(seg.ids), dtype=bool)
    chosen[picked] = True
    links = np.flatnonzero(chosen[link_index]) if len(link_index) else link_index
    src_t = snapshot.times[snapshot.source_rows[links]]
    links = links[np.lexsort((snapshot.edges[links, 1], src_t, link_index[links]))]
    starts = np.searchsorted(link_index[links], picked, side="left")
    stops = np.searchsorted(link_index[links], picked, side="right")
    items = []
    for s, a, b in zip(picked.tolist(), starts.tolist(), stops.tolist(), strict=True):
        own = links[a:b]
        first = int(seg.first_row[s])
        v = float(value[s])
        length = int(seg.length[s])
        note = (
            f"segment of {int(seg.n_nodes[s])} node(s) over {length} frame(s): its "
            f"nuclei are {2.0**v:.2f}× the size of the nuclei in their frames "
            f"(log2 {v:+.2f})"
        )
        t0 = int(seg.first_time[s])
        t1 = int(seg.last_time[s])
        degrees: tuple[int, int] = ()
        if len(own):
            t0 = min(t0, int(snapshot.times[snapshot.source_rows[own]].min()))
            t1 = max(t1, int(snapshot.times[snapshot.target_rows[own]].max()))
            node, kind, context = None, "", ()
        else:
            node = int(snapshot.node_ids[first])
            kind, context = SEGMENT_KIND, (node,)
            degrees = (int(snapshot.n_parents[first]), int(snapshot.n_children[first]))
        items.append(
            ReviewItem(
                feature=TRACK_SIZE,
                score=abs(v) if direction == BOTH else v,
                links=tuple((int(u), int(w)) for u, w in snapshot.edges[own].tolist()),
                track_id=int(snapshot.track_ids[first]),
                time_range=(t0, t1),
                context_nodes=context,
                direction=direction,
                note=note,
                node=node,
                kind=kind,
                degrees=degrees,
            )
        )
    return sort_items(items)


# ---------------------------------------------------------------- divisions


def _other_tracks(snapshot: TracksSnapshot, nodes, track: int) -> tuple[int, ...]:
    """The tracks of these nodes other than ``track``, in order, without repeats."""
    rows = snapshot.rows_of(list(nodes))
    return tuple(
        dict.fromkeys(t for t in snapshot.track_ids[rows].tolist() if t != track)
    )


def cascade_items(
    snapshot: TracksSnapshot,
    threshold: float,
    frames: tuple[int, int] | None = None,
) -> list[ReviewItem]:
    """ "Short division cascades": one item per cascade of divisions less than
    ``threshold`` frames apart (see divisions.short_cascades); the item's score is
    its shortest cycle length, in frames. With ``frames``: only cascades with a
    link whose target is inside the window."""
    items = []
    for cascade in short_cascades(snapshot, max_frames=threshold):
        first = int(snapshot.rows_of([cascade.divisions[0]])[0])
        track = int(snapshot.track_ids[first])
        cycles = ", ".join(str(c) for c in cascade.cycles)
        pairs = "; ".join(f"{a} → {b}" for a, b in cascade.pairs)
        items.append(
            ReviewItem(
                feature=CASCADE,
                score=float(min(cascade.cycles)),
                links=cascade.links,
                track_id=track,
                time_range=cascade.time_range,
                other_track_ids=_other_tracks(snapshot, cascade.nodes, track),
                context_nodes=cascade.divisions,
                direction=BELOW,
                note=(
                    f"divisions {pairs} only {cycles} frame(s) apart: {CASCADE_MESSAGE}"
                ),
            )
        )
    return sort_items(items_in_frames(snapshot, items, frames))


def _ratio(a: np.ndarray, b) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(a, dtype=np.float64) / b


def suspicious_division_items(
    snapshot: TracksSnapshot,
    scores: LinkScores,
    threshold: float,
    settings: ReviewSettings | None = None,
    frames: tuple[int, int] | None = None,
) -> list[ReviewItem]:
    """ "Suspicious divisions": one item per division (all its links) that breaks
    at least one rule:

    - daughters closer than ``suspicious_sep_min`` diameters (qc_div_sep_min);
    - |log2(daughters' sizes / mother's size)| above ``suspicious_size_sum``
      (qc_div_size_sum);
    - the largest qc_ambiguity of its links above ``suspicious_ambiguity``.

    Score = number of rules broken + the largest ratio of a value to its rule's
    threshold (threshold / value for the separation), so at least 2 for every
    division listed. Listed when the score is at least ``threshold``; the note
    names the rules broken. With ``frames``: only divisions with a daughter inside
    the window.
    """
    s = settings or ReviewSettings()
    div = np.flatnonzero(snapshot.n_children[snapshot.source_rows] >= 2)
    if len(div) == 0:
        return []
    sep = _aligned(snapshot, scores, DIV_SEP_MIN)[div]
    size = _aligned(snapshot, scores, DIV_SIZE_SUM)[div]
    amb = _aligned(snapshot, scores, AMBIGUITY)[div]
    mothers, group = np.unique(snapshot.source_rows[div], return_inverse=True)
    group = group.ravel()
    m = len(mothers)
    # per division: its value (the same on every link; NaN only if all are) and the
    # largest ambiguity of its links
    sep_d, size_d, amb_d = (np.full(m, np.nan) for _ in range(3))
    np.fmin.at(sep_d, group, sep)
    np.fmax.at(size_d, group, size)
    np.fmax.at(amb_d, group, amb)
    ratios = np.stack(
        [
            _ratio(s.suspicious_sep_min, sep_d),
            _ratio(np.abs(size_d), s.suspicious_size_sum),
            _ratio(amb_d, s.suspicious_ambiguity),
        ],
        axis=1,
    )
    with np.errstate(invalid="ignore"):
        fired = np.stack(
            [
                sep_d < s.suspicious_sep_min,
                np.abs(size_d) > s.suspicious_size_sum,
                amb_d > s.suspicious_ambiguity,
            ],
            axis=1,
        )
    n_fired = fired.sum(axis=1)
    largest = np.where(fired, ratios, -np.inf).max(axis=1)
    score = n_fired + largest
    picked = (n_fired >= 1) & (score >= threshold)
    if frames is not None:
        inside = np.zeros(m, dtype=bool)
        daughters_inside = in_frames(snapshot.times[snapshot.target_rows[div]], frames)
        inside[group[daughters_inside]] = True
        picked &= inside
    picked = np.flatnonzero(picked)
    items = []
    for d in picked.tolist():
        own = div[group == d]
        own = own[np.argsort(snapshot.edges[own, 1], kind="stable")]
        mother = int(mothers[d])
        track = int(snapshot.track_ids[mother])
        reasons = []
        if fired[d, 0]:
            reasons.append(
                f"daughters {sep_d[d]:.2f} × diameter apart (below "
                f"{s.suspicious_sep_min:g})"
            )
        if fired[d, 1]:
            reasons.append(
                f"daughters' sizes {2.0 ** size_d[d]:.2f}× the mother's (log2 "
                f"{size_d[d]:+.2f}, beyond ±{s.suspicious_size_sum:g})"
            )
        if fired[d, 2]:
            reasons.append(
                f"link ambiguity {amb_d[d]:.2f} (above {s.suspicious_ambiguity:g})"
            )
        targets = snapshot.target_rows[own]
        items.append(
            ReviewItem(
                feature=SUSPICIOUS,
                score=float(score[d]),
                links=tuple((int(u), int(w)) for u, w in snapshot.edges[own].tolist()),
                track_id=track,
                time_range=(
                    int(snapshot.times[mother]),
                    int(snapshot.times[targets].max()),
                ),
                other_track_ids=tuple(
                    dict.fromkeys(
                        int(t) for t in snapshot.track_ids[targets] if int(t) != track
                    )
                ),
                note="; ".join(reasons),
            )
        )
    return sort_items(items)


def missed_division_items(
    snapshot: TracksSnapshot,
    scores: LinkScores,
    threshold: float,
    settings: ReviewSettings | None = None,
    frames: tuple[int, int] | None = None,
) -> list[ReviewItem]:
    """ "Possible missed divisions": a continuation link whose qc_size_ratio is
    below ``threshold`` (log2: the nucleus shrinks) with a track start (a node
    without parent) within ``missed_radius`` diameters of its target, in the
    target's frame or the next: the start could be the second daughter. One item
    per link, the starts as context; score = the size ratio (lowest first). With
    ``frames``: only links whose target is inside the window."""
    s = settings or ReviewSettings()
    ratio = _aligned(snapshot, scores, SIZE_RATIO)
    links = np.flatnonzero(
        (snapshot.link_kinds == CONTINUATION)
        & exceeds(ratio, threshold, BELOW)
        & in_frames(snapshot.times[snapshot.target_rows], frames)
    )
    if len(links) == 0 or not (snapshot.n_parents == 0).any():
        return []
    times, positions = snapshot.times, snapshot.positions
    targets = snapshot.target_rows[links]
    t_target = times[targets]
    diameter = snapshot.diameters_at(t_target)
    # track starts near each target, in its frame or the next. Queried from the
    # starts (fewer than the links) in the kd-tree of all nodes (TracksSnapshot.
    # rows_near): the target of a continuation link has one link, so a node is the
    # target of at most one listed link
    link_of_row = np.full(len(snapshot.node_ids), -1, dtype=np.int64)
    link_of_row[targets] = np.arange(len(links))
    roots = np.flatnonzero(snapshot.n_parents == 0)
    pair_link, pair_row = [], []
    for gap in (0, 1):
        at = times[roots] - gap  # the target's frame
        found_root, found_row = snapshot.rows_near(
            positions[roots], at, s.missed_radius * snapshot.diameters_at(at)
        )
        found_link = link_of_row[found_row]
        keep = (found_link >= 0) & (found_row != roots[found_root])
        pair_link.append(found_link[keep])
        pair_row.append(roots[found_root[keep]])
    p_link = np.concatenate(pair_link)
    p_row = np.concatenate(pair_row)
    if len(p_link) == 0:
        return []
    p_dist = (
        np.linalg.norm(positions[p_row] - positions[targets[p_link]], axis=1)
        / diameter[p_link]
    )
    order = np.lexsort((snapshot.node_ids[p_row], p_dist, p_link))
    p_link, p_row, p_dist = p_link[order], p_row[order], p_dist[order]
    offsets = np.r_[0, np.cumsum(np.bincount(p_link, minlength=len(links)))]

    # plain Python values for the per-item loop
    cand_ids = snapshot.node_ids[p_row].tolist()
    cand_times = times[p_row].tolist()
    cand_tracks = snapshot.track_ids[p_row].tolist()
    cand_dist = p_dist.tolist()
    edges = snapshot.edges[links].tolist()
    source_times = times[snapshot.source_rows[links]].tolist()
    target_times = t_target.tolist()
    tracks = snapshot.track_ids[targets].tolist()
    values = ratio[links].tolist()
    items = []
    for i in np.flatnonzero(np.diff(offsets) > 0).tolist():
        a, b = int(offsets[i]), int(offsets[i + 1])
        t, track, value = target_times[i], tracks[i], values[i]
        ids = tuple(cand_ids[a:b])
        parts = ", ".join(
            f"{node} (t{ct - t:+d}, {d:.1f} × diameter)"
            for node, ct, d in zip(ids, cand_times[a:b], cand_dist[a:b], strict=True)
        )
        items.append(
            ReviewItem(
                feature=MISSED_DIVISION,
                score=value,
                links=((edges[i][0], edges[i][1]),),
                track_id=track,
                time_range=(source_times[i], max(t, *cand_times[a:b])),
                other_track_ids=tuple(
                    dict.fromkeys(x for x in cand_tracks[a:b] if x != track)
                ),
                context_nodes=ids,
                direction=BELOW,
                note=(
                    f"shrinks to {2.0**value:.2f}× (log2 {value:+.2f}); track "
                    f"start(s) nearby that could be the second daughter: {parts}"
                ),
            )
        )
    return sort_items(items)


# ---------------------------------------------------------------- starts and ends


def lifecycle_items(
    snapshot: TracksSnapshot,
    scores: LinkScores | None,
    threshold: float,
    settings: ReviewSettings | None = None,
    frames: tuple[int, int] | None = None,
) -> list[ReviewItem]:
    """ "Track starts and ends": one node-level item per start or end in mid-movie
    (see lifecycle.starts_and_ends) of a segment at least ``threshold`` frames
    long, with the nodes that could continue it as context; score = the segment's
    length, longest first. With ``frames``: only starts and ends whose node is
    inside the window ("mid-movie" still refers to the whole movie)."""
    s = settings or ReviewSettings()
    segments = None
    sizes = None if scores is None else scores.segment_sizes
    if sizes is not None and np.array_equal(
        sizes.segments.node_segment, snapshot.segment_ids
    ):
        segments = sizes.segments
    axes = (1, 2) if s.border_yx_only and snapshot.positions.shape[1] == 3 else None
    found = starts_and_ends(
        snapshot,
        segments,
        edge_frames=s.edge_frames,
        min_length=threshold,
        min_border=s.min_border,
        radius=s.lifecycle_radius,
        gap_frames=s.gap_frames,
        axes=axes,
    )
    if len(found) == 0:
        return []
    # the frames shown: up to gap_frames before a start / after an end, within the
    # movie's frames
    t_first, t_last = int(snapshot.times.min()), int(snapshot.times.max())
    # plain Python values for the per-item loop (no LifecycleItem objects)
    tracks = snapshot.track_ids[found.rows].tolist()
    nodes = found.node_ids.tolist()
    kinds = [KIND_NAMES[k] for k in found.kinds.tolist()]
    times = found.times.tolist()
    lengths = found.lengths.tolist()
    borders = found.border.tolist()
    notes = found.descriptions()
    cand_ids = found.cand_node_ids.tolist()
    offsets = found.offsets.tolist()
    items = []
    for i in np.flatnonzero(in_frames(found.times, frames)).tolist():
        t, kind, node = times[i], kinds[i], nodes[i]
        if kind == START_KIND:
            time_range = (max(t - s.gap_frames, t_first), t)
        else:
            time_range = (t, min(t + s.gap_frames, t_last))
        border = (
            ""
            if math.isinf(borders[i])
            else f"; {borders[i]:.1f} × diameter from the border"
        )
        items.append(
            ReviewItem(
                feature=LIFECYCLE,
                score=float(lengths[i]),
                links=(),
                track_id=tracks[i],
                time_range=time_range,
                context_nodes=(node, *cand_ids[offsets[i] : offsets[i + 1]]),
                note=notes[i] + border,
                node=node,
                kind=kind,
            )
        )
    return sort_items(items)
