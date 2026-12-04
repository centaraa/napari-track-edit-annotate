"""The review list: links with high scores, grouped into items to look at.

Scores stay per link. For reviewing only, high-scoring links that follow each other on
the same track (e.g. a jump out and back: two links) are shown as one item, and for
qc_swap each pair of neighbouring tracks compared for qc_swap (over consecutive
frames) is one item with both tracks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from napari_track_edit.proofreading.scores import (
    SIZE_RATIO,
    STEP,
    SWAP,
    LinkScores,
    SwapEvent,
)
from napari_track_edit.proofreading.snapshot import TracksSnapshot

#: Raw scores (not z-scores) whose list leaves out division links: a mother's link
#: to a daughter is expected to be long and to halve the size, so most divisions
#: would be listed. Their values are still stored (e.g. for a classifier).
SKIP_DIVISIONS = (STEP, SIZE_RATIO)


@dataclass(frozen=True)
class ReviewItem:
    """Links to look at together.

    Attributes:
        feature: The score the item was picked by.
        score: The highest score of its links.
        links: The links, as (source, target) node ids.
        track_id: Track of the links.
        time_range: First frame of the links' sources and last frame of their
            targets.
        other_track_ids: Further tracks involved (the second track of a swap).
        context_nodes: Further nodes to show with the links (both tracks of a swap,
            a few frames before and after).
    """

    feature: str
    score: float
    links: tuple[tuple[int, int], ...]
    track_id: int
    time_range: tuple[int, int]
    other_track_ids: tuple[int, ...] = ()
    context_nodes: tuple[int, ...] = ()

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


def review_items(
    snapshot: TracksSnapshot,
    scores: LinkScores,
    feature: str,
    threshold: float,
    max_gap: int = 1,
) -> list[ReviewItem]:
    """Links whose ``feature`` is at least ``threshold``, grouped per track.

    Links of the same track whose frames are at most ``max_gap`` apart form one item.
    For qc_swap, the items are the pairs of neighbouring tracks compared (none if the
    swap score is off). Lists by a raw score (qc_step, qc_size_ratio) leave out
    division links (see SKIP_DIVISIONS).

    Returns:
        The items, highest score first.
    """
    if feature == SWAP:
        return _swap_items(snapshot, scores, threshold)
    values = scores.values[feature]
    if feature == SIZE_RATIO:
        # growing and shrinking count alike
        values = np.abs(values)
    picked = np.flatnonzero(np.nan_to_num(values, nan=-np.inf) >= threshold)
    if len(picked) == 0:
        return []
    sources = scores.edges[picked, 0]
    targets = scores.edges[picked, 1]
    # node id -> row without a Python loop
    order_ids = np.argsort(snapshot.node_ids, kind="stable")
    sorted_ids = snapshot.node_ids[order_ids]
    source_rows = order_ids[np.searchsorted(sorted_ids, sources)]
    target_rows = order_ids[np.searchsorted(sorted_ids, targets)]
    if feature in SKIP_DIVISIONS:
        linear = snapshot.n_children[source_rows] == 1
        picked, sources, targets = picked[linear], sources[linear], targets[linear]
        source_rows, target_rows = source_rows[linear], target_rows[linear]
        if len(picked) == 0:
            return []
    times = snapshot.times[source_rows]
    target_times = snapshot.times[target_rows]
    tracks = snapshot.track_ids[target_rows]
    order = np.lexsort((times, tracks))

    items: list[ReviewItem] = []
    group: list[int] = []

    def close_group() -> None:
        if not group:
            return
        links = tuple((int(sources[k]), int(targets[k])) for k in group)
        t_first = int(times[group[0]])
        t_last = int(max(target_times[k] for k in group))
        items.append(
            ReviewItem(
                feature=feature,
                score=float(np.max(values[picked[group]])),
                links=links,
                track_id=int(tracks[group[0]]),
                time_range=(t_first, t_last),
            )
        )

    for k in order:
        if group and (
            tracks[k] != tracks[group[-1]] or times[k] - times[group[-1]] > max_gap
        ):
            close_group()
            group = []
        group.append(int(k))
    close_group()
    items.sort(key=lambda item: item.score, reverse=True)
    return items


def _swap_items(
    snapshot: TracksSnapshot, scores: LinkScores, threshold: float
) -> list[ReviewItem]:
    """One item per pair of tracks and stretch of consecutive frames, both tracks."""
    picked = sorted(
        (e for e in scores.swap_pairs.events(snapshot, threshold) if e.links),
        key=lambda e: (e.track_ids, e.frame),
    )
    groups: list[list[SwapEvent]] = []
    for event in picked:
        last = groups[-1][-1] if groups else None
        if (
            last is not None
            and last.track_ids == event.track_ids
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
    items.sort(key=lambda item: item.score, reverse=True)
    return items
