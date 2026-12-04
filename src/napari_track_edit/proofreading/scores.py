"""Per-link scores: one float per link (edge) for each feature, for every link.

No threshold is applied here: every link gets its values, so they can be stored as
edge attributes, compared with what a person corrected, and used to train a
classifier later. The review list (proofreading.review) picks the high ones.

Robust z-score
--------------
A link's value is compared with the values of the links around it on the same track:
``window`` links before and ``window`` after (3 on each side, 6 in all, by default),
the link itself left out; near a track end, more links on the other side, so that it
is still 6. With
the median and the MAD (median absolute deviation, median(|x - median|)) of those
values::

    z = (x - median) / (1.4826 * max(MAD, floor))

1.4826 * MAD estimates the standard deviation for normally distributed values, but a
single outlier in the window barely changes it. The floor keeps a link from scoring
high for a tiny wobble when its neighbours hardly vary. Links with fewer than
``min_reference`` neighbours, and links at divisions, get NaN.

Features (all arrays are aligned with TracksSnapshot.edges):

- ``qc_step``: distance per frame between the two nodes (µm or px per frame).
- ``qc_step_z``: robust z of qc_step; floor 0.05 nucleus diameters (of the frame).
- ``qc_size_ratio``: log2(size of target / size of source), if the tracks have sizes.
- ``qc_size_z``: robust z of |qc_size_ratio|; floor 0.1 (about 7 % size change).
- ``qc_swap``: for links of two neighbouring tracks, how much better the swapped
  links fit their motion (see swap_scores); 0 for links never compared.
- ``qc_score``: the largest of the chosen z-scores (ScoreSettings.combine; by
  default qc_step_z and qc_size_z), NaN only if all are.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from napari_track_edit.proofreading.snapshot import TracksSnapshot

ProgressCallback = Callable[[float], None]
StopCallback = Callable[[], bool]

#: 1.4826 * MAD estimates the standard deviation of normally distributed values.
MAD_TO_SD = 1.4826

STEP = "qc_step"
STEP_Z = "qc_step_z"
SIZE_RATIO = "qc_size_ratio"
SIZE_Z = "qc_size_z"
SWAP = "qc_swap"
SCORE = "qc_score"
FEATURES = (STEP, STEP_Z, SIZE_RATIO, SIZE_Z, SWAP, SCORE)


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
    """

    window: int = 3
    min_reference: int = 2
    step_floor: float = 0.05
    size_floor: float = 0.1
    step: bool = True
    size: bool = True
    swap: bool = True
    combine: tuple[str, ...] = (STEP_Z, SIZE_Z)
    neighbour: float = 1.5
    swap_floor: float = 0.1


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
        nodes: Both tracks' nodes from a few frames before to a few frames after.
        end_frame: The later frame of the two links' targets (more than frame + 1
            for links that skip frames); None: frame + 1.
    """

    track_ids: tuple[int, int]
    frame: int
    value: float
    links: tuple[tuple[int, int], ...]
    nodes: tuple[int, ...]
    end_frame: int | None = None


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
    """

    track_ids: np.ndarray
    frames: np.ndarray
    end_frames: np.ndarray
    values: np.ndarray
    links: np.ndarray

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
        # (track, frame) -> node, only for the tracks of the picked pairs
        involved = np.unique(self.track_ids[picked])
        rows = np.flatnonzero(np.isin(snapshot.track_ids, involved))
        node_at = {
            (track, t): node
            for track, t, node in zip(
                snapshot.track_ids[rows].tolist(),
                snapshot.times[rows].tolist(),
                snapshot.node_ids[rows].tolist(),
                strict=True,
            )
        }
        events = []
        for k in picked.tolist():
            first, second = self.track_ids[k].tolist()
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
                        node_at[track, f]
                        for track in (first, second)
                        for f in frames
                        if (track, f) in node_at
                    ),
                    end_frame=int(self.end_frames[k]),
                )
            )
        return events


@dataclass
class LinkScores:
    """Score arrays per link, aligned with ``edges`` (source, target node ids).

    ``swap_pairs`` holds each pair of neighbouring tracks compared for qc_swap, so
    that both tracks can be shown together.
    """

    edges: np.ndarray
    values: dict[str, np.ndarray] = field(default_factory=dict)
    swap_pairs: SwapPairs = field(default_factory=SwapPairs.empty)

    def __len__(self) -> int:
        return len(self.edges)


def linear_links(snapshot: TracksSnapshot) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Source rows, target rows and whether each link is linear (no division).

    Arrays are aligned with snapshot.edges.
    """
    if len(snapshot.edges) == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, np.zeros(0, dtype=bool)
    order = np.argsort(snapshot.node_ids, kind="stable")
    sorted_ids = snapshot.node_ids[order]
    src = order[np.searchsorted(sorted_ids, snapshot.edges[:, 0])]
    tgt = order[np.searchsorted(sorted_ids, snapshot.edges[:, 1])]
    linear = snapshot.n_children[src] == 1
    return src, tgt, linear


def robust_z(
    values: np.ndarray,
    groups: np.ndarray,
    order_key: np.ndarray,
    floor: np.ndarray | float,
    window: int = 3,
    min_reference: int = 2,
    valid: np.ndarray | None = None,
) -> np.ndarray:
    """Robust z-score of each value against its neighbours in the same group.

    The neighbours are the ``2 * window`` nearest links of the same group, the link
    itself left out: ``window`` on each side, or more on one side near the start or
    end of a group, so that links at track ends are compared with as many links.

    Args:
        values: (E,) one value per link.
        groups: (E,) group of each link (e.g. the track id); only links of the same
            group are neighbours.
        order_key: (E,) order of the links within a group (e.g. the time).
        floor: Smallest spread (per link or one number), in the units of values.
        window: Neighbours before and after a link that it is compared with.
        min_reference: Fewest neighbours needed; fewer gives NaN.
        valid: (E,) links that take part; others get NaN and are not neighbours.
            Links with a NaN value never take part.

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
    order = idx[np.lexsort((order_key[idx], groups[idx]))]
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
    median = np.nanmedian(neighbours, axis=1)
    mad = np.nanmedian(np.abs(neighbours - median[:, None]), axis=1)
    floor = np.broadcast_to(np.asarray(floor, dtype=np.float64), (n,))[order]
    spread = MAD_TO_SD * np.maximum(np.nan_to_num(mad), floor)
    result = (sorted_values - median) / spread
    result[~enough] = np.nan
    z[order] = result
    return z


def step_scores(
    snapshot: TracksSnapshot, settings: ScoreSettings
) -> dict[str, np.ndarray]:
    """qc_step and qc_step_z for every link."""
    src, tgt, linear = linear_links(snapshot)
    dt = snapshot.times[tgt] - snapshot.times[src]
    with np.errstate(divide="ignore", invalid="ignore"):
        step = np.linalg.norm(
            snapshot.positions[tgt] - snapshot.positions[src], axis=1
        ) / np.where(dt > 0, dt, np.nan)
    diameters = snapshot.diameters_at(snapshot.times[src])
    z = robust_z(
        step,
        snapshot.track_ids[tgt],
        snapshot.times[src],
        floor=settings.step_floor * diameters,
        window=settings.window,
        min_reference=settings.min_reference,
        valid=linear & (dt > 0),
    )
    return {STEP: step, STEP_Z: z}


def size_scores(
    snapshot: TracksSnapshot, settings: ScoreSettings
) -> dict[str, np.ndarray]:
    """qc_size_ratio and qc_size_z for every link (NaN without sizes)."""
    src, tgt, linear = linear_links(snapshot)
    n = len(src)
    if snapshot.sizes is None:
        return {SIZE_RATIO: np.full(n, np.nan), SIZE_Z: np.full(n, np.nan)}
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.log2(snapshot.sizes[tgt] / snapshot.sizes[src])
    z = robust_z(
        np.abs(ratio),
        snapshot.track_ids[tgt],
        snapshot.times[src],
        floor=settings.size_floor,
        window=settings.window,
        min_reference=settings.min_reference,
        valid=linear & np.isfinite(ratio),
    )
    return {SIZE_RATIO: ratio, SIZE_Z: z}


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
) -> tuple[np.ndarray, SwapPairs]:
    """qc_swap for every link: how much better swapped links would fit.

    For every pair of tracks that are neighbours in a frame (centres less than
    ``neighbour`` nucleus diameters apart) and both have a link to their next node,
    each track's position in that next frame is predicted from its motion in the
    link before. Then::

        qc_swap = (error of the current links) / (error of the swapped links + floor)

    with floor = ``swap_floor`` nucleus diameters. Above 1, the swapped links fit
    the motion better. Each of the two links gets the largest value of its pairs; links
    never compared get 0. Division links are left out (a mother's motion does not
    predict a daughter's).

    Returns:
        qc_swap per link, and every pair of neighbouring tracks compared.
    """
    src, tgt, linear = linear_links(snapshot)
    swap = np.zeros(len(src))
    if len(src) == 0:
        return swap, SwapPairs.empty()
    n = len(snapshot.node_ids)
    positions = snapshot.positions
    times = snapshot.times
    # per node row: the link leaving it and the one arriving (linear links only)
    link_out = np.full(n, -1, dtype=np.int64)
    link_out[src[linear]] = np.flatnonzero(linear)
    link_in = np.full(n, -1, dtype=np.int64)
    link_in[tgt[linear]] = np.flatnonzero(linear)

    pairs_a, pairs_b, pair_times = [], [], []
    for k, (t, rows) in enumerate(sorted(snapshot.frames().items())):
        if k % 50 == 0:
            _check(should_stop)
        rows = rows[link_out[rows] >= 0]
        if len(rows) < 2:
            continue
        radius = settings.neighbour * snapshot.diameter_at(t)
        pairs = cKDTree(positions[rows]).query_pairs(radius, output_type="ndarray")
        if len(pairs):
            pairs_a.append(rows[pairs[:, 0]])
            pairs_b.append(rows[pairs[:, 1]])
            pair_times.append(np.full(len(pairs), t))
    if not pairs_a:
        return swap, SwapPairs.empty()
    a = np.concatenate(pairs_a)
    b = np.concatenate(pairs_b)
    pair_t = np.concatenate(pair_times)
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

    # the pairs as arrays, the smaller track id first
    node_ids = snapshot.node_ids
    track_ids = snapshot.track_ids
    flip = track_ids[a] > track_ids[b]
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
    )
    return swap, pairs


#: Scores qc_score can combine: z-scores, on the same scale.
COMBINABLE = (STEP_Z, SIZE_Z)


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
    values = (
        step_scores(snapshot, settings)
        if settings.step
        else {STEP: nan(), STEP_Z: nan()}
    )
    report(0.3)
    values.update(
        size_scores(snapshot, settings)
        if settings.size
        else {SIZE_RATIO: nan(), SIZE_Z: nan()}
    )
    report(0.5)
    if settings.swap:
        values[SWAP], pairs = swap_scores_and_pairs(snapshot, settings, should_stop)
    else:
        values[SWAP], pairs = np.zeros(n), SwapPairs.empty()
    # fmax ignores a NaN when the other value is a number, and gives NaN only when
    # all are NaN, without nanmax's "All-NaN slice" warning
    combined = nan()
    for key in settings.combine:
        if key in COMBINABLE:
            combined = np.fmax(combined, values[key])
    values[SCORE] = combined
    report(1.0)
    return LinkScores(edges=snapshot.edges.copy(), values=values, swap_pairs=pairs)
