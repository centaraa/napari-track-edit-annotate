"""Division features, frame gaps and short division cascades (no Qt).

Every function takes a TracksSnapshot and works on its plain arrays. Degrees and
the only parent of each node are the snapshot's own (TracksSnapshot.n_parents,
n_children, parent_row: np.bincount, cached on the snapshot), so the results do not
depend on the order of the nodes or edges, and a node with two or more parents (a
merge) never breaks them.

Per division event (a source node with two or more children; all children count):

- ``qc_div_children``: number of children k.
- ``qc_div_size_sum``: log2(sum of the children's sizes / the mother's size); about 0
  for a division, NaN if a size is unknown or a child is a merge node (two or more
  parents: its size is not that of one daughter).
- ``qc_div_size_asym``: log2(largest / smallest child size), >= 0; NaN if a child's
  size is unknown or a child is a merge node.
- ``qc_div_sep_min``, ``qc_div_sep_max``: smallest and largest distance between two
  children, in nucleus diameters of the children's frame (the earliest child frame,
  see TracksSnapshot.diameters_at).
- ``qc_div_cycle``: cycle length, the frames from the previous division to this one:
  t(mother) - t(previous dividing node), found by walking back from the mother along
  links whose target has a single parent and whose source has a single child. NaN
  when the walk reaches a root (no parent) or a merge (a node with 2+ parents) first.

These values are written to every link of the division (aligned with
snapshot.edges); all other links get NaN. Per link:

- ``qc_skip``: frames skipped by the link, dt - 1 (0 for consecutive frames).

Short division cascades: two divisions whose cycle length is below a number of
frames (default CASCADE_FRAMES): the second divides from a child lineage of the
first only a few frames later. Divisions into three or more cannot be made by the
tracker or by hand at the moment, so a cascade is a workaround for one (or an
under-segmented nucleus). Cascades that share a division are one event.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from napari_track_edit.proofreading.snapshot import TracksSnapshot

DIV_CHILDREN = "qc_div_children"
DIV_SIZE_SUM = "qc_div_size_sum"
DIV_SIZE_ASYM = "qc_div_size_asym"
DIV_SEP_MIN = "qc_div_sep_min"
DIV_SEP_MAX = "qc_div_sep_max"
DIV_CYCLE = "qc_div_cycle"
SKIP = "qc_skip"
#: Per-division features, written to each division link (NaN on other links).
DIVISION_FEATURES = (
    DIV_CHILDREN,
    DIV_SIZE_SUM,
    DIV_SIZE_ASYM,
    DIV_SEP_MIN,
    DIV_SEP_MAX,
    DIV_CYCLE,
)
#: Every per-link feature of this module.
FEATURES = (*DIVISION_FEATURES, SKIP)

#: Key of the "Short division cascades" list.
CASCADE = "qc_div_cascade"
#: Cycle lengths below this many frames make a cascade.
CASCADE_FRAMES = 5
CASCADE_MESSAGE = "possible 3-way division (workaround) or under-segmentation"

#: Pointer jumping doubles the walked distance per round: 64 rounds cover any
#: graph; more can only mean a cycle of links, which then stays unresolved (NaN).
_MAX_JUMPS = 64


@dataclass(frozen=True)
class Degrees:
    """Rows and degrees of a snapshot's edges, independent of their order.

    Attributes:
        source_rows: (E,) row of each edge's source.
        target_rows: (E,) row of each edge's target.
        in_degree: (N,) number of parents of each node.
        out_degree: (N,) number of children of each node.
        parent: (N,) row of the only parent, -1 for roots and merge nodes (two or
            more parents).
    """

    source_rows: np.ndarray
    target_rows: np.ndarray
    in_degree: np.ndarray
    out_degree: np.ndarray
    parent: np.ndarray


def degrees(snapshot: TracksSnapshot) -> Degrees:
    """Edge rows, in-/out-degrees and the only parent of each node (the snapshot's
    own arrays, see TracksSnapshot.parent_row)."""
    return Degrees(
        source_rows=snapshot.source_rows,
        target_rows=snapshot.target_rows,
        in_degree=snapshot.n_parents,
        out_degree=snapshot.n_children,
        parent=snapshot.parent_row,
    )


def previous_division_rows(
    snapshot: TracksSnapshot, deg: Degrees | None = None
) -> np.ndarray:
    """Row of the nearest dividing ancestor of each node, or -1.

    Walks back from each node: to its only parent p; if p divides (2+ children),
    that is the answer; if p has one child, the walk goes on from p. It stops with
    -1 at a root or at a node with two or more parents (a merge). Vectorised by
    pointer jumping (O(N log L) for walks of length L); a cycle of links (not
    possible with increasing times) is left at -1.
    """
    deg = deg or degrees(snapshot)
    n = len(snapshot.node_ids)
    parent = deg.parent
    result = np.full(n, -1, dtype=np.int64)
    has_parent = parent >= 0
    parent_divides = np.zeros(n, dtype=bool)
    parent_divides[has_parent] = deg.out_degree[parent[has_parent]] >= 2
    result[parent_divides] = parent[parent_divides]
    resolved = ~has_parent | parent_divides
    pointer = parent.copy()
    for _ in range(_MAX_JUMPS):
        open_rows = np.flatnonzero(~resolved)
        if len(open_rows) == 0:
            break
        nxt = pointer[open_rows]
        done = resolved[nxt]
        result[open_rows[done]] = result[nxt[done]]
        resolved[open_rows[done]] = True
        pointer[open_rows[~done]] = pointer[nxt[~done]]
    return result


@dataclass(frozen=True)
class DivisionEvents:
    """One row per division (a node with two or more children).

    Sorted by time, then mother node id.

    Attributes:
        mother_rows: (M,) snapshot row of each dividing node.
        mother_ids: (M,) node id of each dividing node.
        times: (M,) frame of each dividing node.
        n_children: (M,) number of children.
        size_sum: (M,) log2(sum of children sizes / mother size).
        size_asym: (M,) log2(largest / smallest child size).
        sep_min: (M,) smallest distance between two children, in diameters.
        sep_max: (M,) largest distance between two children, in diameters.
        cycle: (M,) frames since the previous division (NaN: root or merge first).
        previous_rows: (M,) row of the previous dividing node, -1 if none.
        next_cycle: (M,) fewest frames to the next division in a child lineage
            (NaN if none).
    """

    mother_rows: np.ndarray
    mother_ids: np.ndarray
    times: np.ndarray
    n_children: np.ndarray
    size_sum: np.ndarray
    size_asym: np.ndarray
    sep_min: np.ndarray
    sep_max: np.ndarray
    cycle: np.ndarray
    previous_rows: np.ndarray
    next_cycle: np.ndarray

    def __len__(self) -> int:
        return len(self.mother_rows)


def division_events(
    snapshot: TracksSnapshot,
    deg: Degrees | None = None,
    previous: np.ndarray | None = None,
) -> DivisionEvents:
    """The features of every division event (see the module docstring)."""
    deg = deg or degrees(snapshot)
    previous = previous_division_rows(snapshot, deg) if previous is None else previous
    times = snapshot.times
    is_div = deg.out_degree >= 2
    div_links = np.flatnonzero(is_div[deg.source_rows])
    mothers = np.flatnonzero(is_div)
    mothers = mothers[np.lexsort((snapshot.node_ids[mothers], times[mothers]))]
    m = len(mothers)
    event_of_row = np.full(len(snapshot.node_ids), -1, dtype=np.int64)
    event_of_row[mothers] = np.arange(m)

    # children grouped per event, in a fixed order (child node id)
    link_event = event_of_row[deg.source_rows[div_links]]
    child_rows = deg.target_rows[div_links]
    order = np.lexsort((snapshot.node_ids[child_rows], link_event))
    child_rows = child_rows[order]
    k = deg.out_degree[mothers]
    start = np.cumsum(k) - k  # first child of each event in child_rows

    size_sum, size_asym, sep_min, sep_max = (np.full(m, np.nan) for _ in range(4))
    sizes = snapshot.sizes
    for kk in np.unique(k):
        events = np.flatnonzero(k == kk)
        rows = child_rows[start[events, None] + np.arange(kk)]  # (n_k, kk)
        if sizes is not None:
            # a merged daughter holds more than one nucleus: its size is unknown
            child_sizes = np.where(deg.in_degree[rows] >= 2, np.nan, sizes[rows])
            # NaN propagates: one unknown size makes the value unknown
            with np.errstate(divide="ignore", invalid="ignore"):
                size_sum[events] = np.log2(
                    child_sizes.sum(axis=1) / sizes[mothers[events]]
                )
                size_asym[events] = np.log2(
                    child_sizes.max(axis=1) / child_sizes.min(axis=1)
                )
        pos = snapshot.positions[rows]  # (n_k, kk, D)
        dist = np.linalg.norm(pos[:, :, None, :] - pos[:, None, :, :], axis=-1)
        iu, ju = np.triu_indices(int(kk), k=1)
        pair = dist[:, iu, ju]  # (n_k, pairs)
        diam = snapshot.diameters_at(times[rows].min(axis=1))
        sep_min[events] = pair.min(axis=1) / diam
        sep_max[events] = pair.max(axis=1) / diam

    prev = previous[mothers]
    cycle = np.where(prev >= 0, times[mothers] - times[np.maximum(prev, 0)], np.nan)
    cycle = cycle.astype(np.float64)

    # next division in a child lineage: divisions whose previous division is this one
    next_cycle = np.full(m, np.inf)
    later = prev >= 0
    np.minimum.at(next_cycle, event_of_row[prev[later]], cycle[later])
    next_cycle[np.isinf(next_cycle)] = np.nan

    return DivisionEvents(
        mother_rows=mothers,
        mother_ids=snapshot.node_ids[mothers].copy(),
        times=times[mothers].copy(),
        n_children=k.astype(np.float64),
        size_sum=size_sum,
        size_asym=size_asym,
        sep_min=sep_min,
        sep_max=sep_max,
        cycle=cycle,
        previous_rows=prev,
        next_cycle=next_cycle,
    )


def skip_frames(snapshot: TracksSnapshot, deg: Degrees | None = None) -> np.ndarray:
    """qc_skip per link: frames skipped, dt - 1 (aligned with snapshot.edges)."""
    deg = deg or degrees(snapshot)
    dt = snapshot.times[deg.target_rows] - snapshot.times[deg.source_rows]
    return (dt - 1).astype(np.float64)


def division_link_values(
    snapshot: TracksSnapshot,
    events: DivisionEvents | None = None,
    deg: Degrees | None = None,
) -> dict[str, np.ndarray]:
    """Every feature of this module per link, aligned with snapshot.edges.

    Division features are those of the link's division (the same on each of its
    links), NaN on links whose source has a single child.
    """
    deg = deg or degrees(snapshot)
    events = events if events is not None else division_events(snapshot, deg)
    event_of_row = np.full(len(snapshot.node_ids), -1, dtype=np.int64)
    event_of_row[events.mother_rows] = np.arange(len(events))
    link_event = event_of_row[deg.source_rows]
    is_div = link_event >= 0
    values: dict[str, np.ndarray] = {}
    for key, per_event in (
        (DIV_CHILDREN, events.n_children),
        (DIV_SIZE_SUM, events.size_sum),
        (DIV_SIZE_ASYM, events.size_asym),
        (DIV_SEP_MIN, events.sep_min),
        (DIV_SEP_MAX, events.sep_max),
        (DIV_CYCLE, events.cycle),
    ):
        out = np.full(len(link_event), np.nan)
        out[is_div] = per_event[link_event[is_div]]
        values[key] = out
    values[SKIP] = skip_frames(snapshot, deg)
    return values


@dataclass(frozen=True)
class Cascade:
    """Divisions that follow each other within a few frames.

    Attributes:
        divisions: Node ids of the dividing nodes, by time.
        division_times: Their frames.
        pairs: (earlier, later) dividing node ids of each short cycle.
        cycles: Cycle length in frames of each pair.
        links: All links of the divisions and the links between them, as
            (source, target) node ids, sorted.
        time_range: Frame of the first division and last frame of its links.

    What a cascade may be: CASCADE_MESSAGE. The "Short division cascades" list
    scores it by its shortest cycle (the lower, the worse).
    """

    divisions: tuple[int, ...]
    division_times: tuple[int, ...]
    pairs: tuple[tuple[int, int], ...]
    cycles: tuple[int, ...]
    links: tuple[tuple[int, int], ...]
    time_range: tuple[int, int]

    @property
    def shortest_cycle(self) -> int:
        """The shortest cycle length of the cascade, in frames."""
        return min(self.cycles)

    @property
    def nodes(self) -> tuple[int, ...]:
        """All nodes of the links, without repeats."""
        return tuple(dict.fromkeys(n for link in self.links for n in link))


def short_cascades(
    snapshot: TracksSnapshot,
    max_frames: int = CASCADE_FRAMES,
    events: DivisionEvents | None = None,
    deg: Degrees | None = None,
) -> list[Cascade]:
    """Divisions whose cycle length is below max_frames, grouped into cascades.

    A pair is a division and the previous division of its own lineage (equivalently,
    a division and the next division of one of its children) less than max_frames
    apart. Pairs that share a division form one cascade, so each link is in at most
    one cascade.

    Returns:
        The cascades, shortest cycle first, then by time.
    """
    deg = deg or degrees(snapshot)
    events = events if events is not None else division_events(snapshot, deg)
    short = np.flatnonzero(
        (events.previous_rows >= 0) & (events.cycle < max_frames)
    )  # NaN compares False
    if len(short) == 0:
        return []
    m = len(events)
    event_of_row = np.full(len(snapshot.node_ids), -1, dtype=np.int64)
    event_of_row[events.mother_rows] = np.arange(m)
    later = short
    earlier = event_of_row[events.previous_rows[short]]
    graph = coo_matrix((np.ones(len(short)), (earlier, later)), shape=(m, m))
    _, label = connected_components(graph, directed=False)

    ids, times = snapshot.node_ids, snapshot.times
    in_cascade = np.zeros(m, dtype=bool)
    in_cascade[earlier] = True
    in_cascade[later] = True
    # division links of the cascade divisions, grouped by cascade
    link_event = np.where(
        deg.out_degree[deg.source_rows] >= 2, event_of_row[deg.source_rows], -1
    )
    picked = np.flatnonzero(link_event >= 0)
    picked = picked[in_cascade[link_event[picked]]]
    links_of: dict[int, set[tuple[int, int]]] = {}
    for k in picked.tolist():
        links_of.setdefault(int(label[link_event[k]]), set()).add(
            (int(deg.source_rows[k]), int(deg.target_rows[k]))
        )
    pairs_of: dict[int, list[int]] = {}
    for e in short.tolist():
        pairs_of.setdefault(int(label[e]), []).append(e)

    cascades = []
    for comp, members_pairs in pairs_of.items():
        links = links_of[comp]  # as (source row, target row)
        pairs, cycles = [], []
        for e in members_pairs:
            row, stop = int(events.mother_rows[e]), int(events.previous_rows[e])
            pairs.append((int(ids[stop]), int(ids[row])))
            cycles.append(int(events.cycle[e]))
            # links between the two divisions (single-parent, single-child walk);
            # the earlier division's own links are in already
            seen: set[int] = set()
            while row not in seen:
                seen.add(row)
                p = int(deg.parent[row])
                if p < 0 or p == stop:
                    break
                links.add((p, row))
                row = p
        end = max(int(times[t]) for _, t in links)
        member_rows = events.mother_rows[np.flatnonzero(in_cascade & (label == comp))]
        member_rows = member_rows[np.lexsort((ids[member_rows], times[member_rows]))]
        pair_order = sorted(range(len(pairs)), key=lambda i: (cycles[i], pairs[i]))
        cascades.append(
            Cascade(
                divisions=tuple(int(v) for v in ids[member_rows]),
                division_times=tuple(int(v) for v in times[member_rows]),
                pairs=tuple(pairs[i] for i in pair_order),
                cycles=tuple(cycles[i] for i in pair_order),
                links=tuple(sorted((int(ids[s]), int(ids[t])) for s, t in links)),
                time_range=(int(times[member_rows[0]]), end),
            )
        )
    cascades.sort(key=lambda c: (c.shortest_cycle, c.time_range[0], c.divisions))
    return cascades
