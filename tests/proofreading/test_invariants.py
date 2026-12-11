"""Invariants across the proofreading modules (snapshot, scores, review, storage),
checked on many random tracking solutions and on the shared Tracks fixtures.

Random cases come from seeded numpy generators (no hypothesis in the environment):
lineages with divisions, frame gaps, unknown sizes, unsorted rows and large,
non-contiguous node ids, in 1D, 2D and 3D; optionally with merges (nodes with two
parents, as a person can make them) and division cascades (a daughter dividing again
a frame or two later).
"""

from __future__ import annotations

import contextlib
import math

import numpy as np
import pytest
from funtracks.data_model import Tracks
from funtracks.user_actions import UserAddEdge, UserAddNode, UserDeleteEdge
from funtracks.utils.tracksdata_utils import create_empty_graph

from napari_track_edit.proofreading import (
    FEATURES,
    ScoreSettings,
    TracksSnapshot,
    compute_link_scores,
    review_items,
)
from napari_track_edit.proofreading.divisions import (
    CASCADE,
    DIV_SEP_MIN,
    DIV_SIZE_SUM,
)
from napari_track_edit.proofreading.review import (
    LIFECYCLE,
    MISSED_DIVISION,
    SKIP_DIVISIONS,
    SUSPICIOUS,
)
from napari_track_edit.proofreading.scores import (
    AMBIGUITY,
    COMBINABLE,
    REL_STEP,
    REL_STEP_Z,
    SCORE,
    SIZE_RATIO,
    SIZE_Z,
    STEP,
    STEP_Z,
    SWAP,
    TRACK_SIZE,
)
from napari_track_edit.proofreading.snapshot import CONTINUATION
from napari_track_edit.proofreading.storage import (
    NEW_NODE,
    NO_PARENT,
    NODE_FEATURES,
    PARENT0,
    node_key,
    parents_of,
    set_baseline,
    write_link_scores,
)

SEEDS = range(12)

# ------------------------------------------------------------------ random data


def _random_lineages(
    rng, n_space: int = 2, n_roots: int | None = None, merges: bool = False
):
    """Nodes (id, time, position, track) and edges of random lineages.

    Tracklets move as random walks with an occasional jump, skip a frame now and
    then, and some end in a division into two daughter tracklets, some of them very
    short (a cascade). Node ids are large and not contiguous. With merges, a few
    track ends (and sometimes a node with a child already) get a link to a node of
    another track in the next frame that has a parent: a merge, with the track
    ids funtracks 2.2.1 would leave (the merged node keeps its own).
    """
    n_roots = int(rng.integers(1, 6)) if n_roots is None else n_roots
    nodes: list[tuple[int, int, np.ndarray, int]] = []
    edges: list[tuple[int, int]] = []
    next_id = int(rng.integers(1, 10**9))
    next_track = 1
    # (parent node, start time, start position)
    todo = [
        (None, int(rng.integers(0, 4)), rng.uniform(0, 50, n_space))
        for _ in range(n_roots)
    ]
    while todo:
        parent, t, pos = todo.pop()
        track = next_track
        next_track += 1
        # now and then a daughter divides again right away (a cascade)
        length = int(rng.integers(1, 3 if rng.random() < 0.2 else 12))
        previous = parent
        for _ in range(length):
            next_id += int(rng.integers(1, 1000))
            nodes.append((next_id, t, pos.copy(), track))
            if previous is not None:
                edges.append((previous, next_id))
            previous = next_id
            jump = rng.random() < 0.1
            pos = pos + rng.normal(0, 8.0 if jump else 0.7, n_space)
            t += 2 if rng.random() < 0.1 else 1
        if len(nodes) < 120 and rng.random() < 0.35:
            for _ in range(2):
                todo.append((previous, t, pos + rng.normal(0, 1.0, n_space)))
    if merges:
        edges += _merge_edges(rng, nodes, edges)
    return nodes, edges


def _merge_edges(rng, nodes, edges) -> list[tuple[int, int]]:
    """A few extra links into nodes that have a parent already (merges)."""
    time_of = {node[0]: node[1] for node in nodes}
    has_parent = {t for _, t in edges}
    n_children: dict[int, int] = {}
    for s, _ in edges:
        n_children[s] = n_children.get(s, 0) + 1
    added: list[tuple[int, int]] = []
    existing = set(edges)
    sources = [n for n, _, _, _ in nodes if n_children.get(n, 0) == 0]
    sources += [n for n, _, _, _ in nodes if rng.random() < 0.03]
    for source in rng.permutation(sources)[: int(rng.integers(1, 5))].tolist():
        targets = [
            n
            for n in has_parent
            if time_of[n] in (time_of[source] + 1, time_of[source] + 2)
            and (source, n) not in existing
        ]
        if targets:
            target = int(rng.choice(targets))
            added.append((source, target))
            existing.add((source, target))
    return added


def _random_snapshot(
    rng, n_space: int = 2, sizes: bool = True, merges: bool = False
) -> TracksSnapshot:
    nodes, edges = _random_lineages(rng, n_space, merges=merges)
    order = rng.permutation(len(nodes))  # rows not sorted by id or time
    nodes = [nodes[i] for i in order]
    edges = [edges[i] for i in rng.permutation(len(edges))]
    n = len(nodes)
    size_values = None
    if sizes:
        size_values = rng.uniform(50, 150, n)
        size_values[rng.random(n) < 0.1] = np.nan
    return TracksSnapshot.from_arrays(
        node_ids=[node[0] for node in nodes],
        times=[node[1] for node in nodes],
        positions=np.array([node[2] for node in nodes]).reshape(n, n_space),
        track_ids=[node[3] for node in nodes],
        edges=edges,
        has_scale=True,
        diameters=None if size_values is None else (4 * size_values / np.pi) ** 0.5,
        sizes=size_values,
        default_diameter=float(rng.uniform(2, 10)),
        diameter_window=int(rng.integers(0, 4)),
    )


def _random_settings(rng) -> ScoreSettings:
    window = int(rng.integers(1, 6))
    return ScoreSettings(
        window=window,
        min_reference=int(rng.integers(1, 2 * window + 1)),
        step_floor=float(rng.uniform(0.001, 0.5)),
        size_floor=float(rng.uniform(0.001, 0.5)),
        neighbour=float(rng.uniform(0.5, 20.0)),
        swap_floor=float(rng.uniform(0.001, 1.0)),
        combine=tuple(k for k in COMBINABLE if rng.random() < 0.7),
    )


def _rows(snapshot: TracksSnapshot) -> dict[int, int]:
    return {int(node): row for row, node in enumerate(snapshot.node_ids)}


def _division_sources(snapshot: TracksSnapshot) -> set[int]:
    return {int(n) for n in snapshot.node_ids[snapshot.n_children > 1]}


def _scored(seed: int, n_space: int = 2, sizes: bool = True, merges: bool = False):
    rng = np.random.default_rng(seed)
    snapshot = _random_snapshot(rng, n_space, sizes, merges)
    settings = _random_settings(rng)
    return rng, snapshot, settings, compute_link_scores(snapshot, settings)


# ------------------------------------------------------------------ scores


@pytest.mark.parametrize("merges", [False, True])
@pytest.mark.parametrize("n_space", [1, 2, 3])
@pytest.mark.parametrize("seed", SEEDS)
def test_scores_aligned_with_snapshot_edges(seed, n_space, merges):
    """One value per feature and link, row k describing snapshot.edges[k]; the raw
    values match a per-link computation by hand; links into a merge have no size
    ratio and no swap, only continuation links a relative step."""
    _, snapshot, settings, scores = _scored(
        seed, n_space, sizes=seed % 2 == 0, merges=merges
    )
    np.testing.assert_array_equal(scores.edges, snapshot.edges)
    assert scores.edges is not snapshot.edges
    assert set(scores.values) == set(FEATURES)
    for values in scores.values.values():
        assert values.shape == (len(snapshot.edges),)

    rows = _rows(snapshot)
    divisions = _division_sources(snapshot)
    n_parents = {
        int(n): int(c)
        for n, c in zip(snapshot.node_ids, snapshot.n_parents, strict=True)
    }
    for k, (source, target) in enumerate(snapshot.edges.tolist()):
        s, t = rows[source], rows[target]
        dt = snapshot.times[t] - snapshot.times[s]
        distance = np.linalg.norm(snapshot.positions[t] - snapshot.positions[s])
        assert scores.values[STEP][k] == pytest.approx(distance / dt)
        assert scores.values[AMBIGUITY][k] >= 0
        if source in divisions or n_parents[target] > 1:
            assert math.isnan(scores.values[REL_STEP][k])
            assert scores.values[SWAP][k] == 0
        if n_parents[target] > 1 or snapshot.sizes is None:
            assert math.isnan(scores.values[SIZE_RATIO][k])
        else:
            expected = np.log2(snapshot.sizes[t] / snapshot.sizes[s])
            np.testing.assert_allclose(
                scores.values[SIZE_RATIO][k], expected, equal_nan=True
            )
        if source in divisions:
            # z-scores and swaps leave out division links
            assert math.isnan(scores.values[STEP_Z][k])
            assert math.isnan(scores.values[SIZE_Z][k])
            assert scores.values[SWAP][k] == 0

    combined = np.full(len(snapshot.edges), np.nan)
    for key in settings.combine:
        combined = np.fmax(combined, scores.values[key])
    np.testing.assert_array_equal(scores.values[SCORE], combined)


@pytest.mark.parametrize("seed", SEEDS)
def test_swap_value_is_the_largest_of_its_pairs(seed):
    """Each link's qc_swap is the largest value of the pairs it was compared in
    (0 if none), and every pair names two links of the snapshot whose sources are in
    the pair's frame, on the pair's tracks, the smaller track id first."""
    _, snapshot, _, scores = _scored(seed)
    pairs = scores.swap_pairs
    rows = _rows(snapshot)
    edge_row = {tuple(e): k for k, e in enumerate(snapshot.edges.tolist())}
    expected = np.zeros(len(snapshot.edges))
    for k in range(len(pairs)):
        first, second = pairs.track_ids[k].tolist()
        assert first < second
        targets = []
        for (source, target), track in zip(
            pairs.links[k].tolist(), (first, second), strict=True
        ):
            link = edge_row[(source, target)]
            expected[link] = max(expected[link], pairs.values[k])
            assert snapshot.track_ids[rows[source]] == track
            assert snapshot.times[rows[source]] == pairs.frames[k]
            targets.append(snapshot.times[rows[target]])
        assert pairs.end_frames[k] == max(targets)
    np.testing.assert_allclose(scores.values[SWAP], expected)
    assert np.all(scores.values[SWAP] >= 0)


@pytest.mark.parametrize("merges", [False, True])
@pytest.mark.parametrize("seed", SEEDS)
def test_scores_do_not_depend_on_row_or_edge_order(seed, merges):
    rng, snapshot, settings, scores = _scored(seed, merges=merges)
    node_order = rng.permutation(len(snapshot.node_ids))
    edge_order = rng.permutation(len(snapshot.edges))
    shuffled = TracksSnapshot.from_arrays(
        node_ids=snapshot.node_ids[node_order],
        times=snapshot.times[node_order],
        positions=snapshot.positions[node_order],
        track_ids=snapshot.track_ids[node_order],
        edges=snapshot.edges[edge_order],
        has_scale=True,
        diameters=None
        if snapshot.diameters is None
        else snapshot.diameters[node_order],
        sizes=None if snapshot.sizes is None else snapshot.sizes[node_order],
        default_diameter=snapshot.default_diameter,
        diameter_window=snapshot.diameter_window,
    )
    again = compute_link_scores(shuffled, settings)
    np.testing.assert_array_equal(again.edges, snapshot.edges[edge_order])
    for key in FEATURES:
        np.testing.assert_allclose(
            again.values[key], scores.values[key][edge_order], equal_nan=True
        )
    # the derived lookups too: per node and per link, whatever the order
    np.testing.assert_array_equal(
        shuffled.segment_ids, snapshot.segment_ids[node_order]
    )
    np.testing.assert_array_equal(shuffled.n_parents, snapshot.n_parents[node_order])
    np.testing.assert_array_equal(shuffled.link_kinds, snapshot.link_kinds[edge_order])
    parent_ids = np.where(
        snapshot.parent_row >= 0, snapshot.node_ids[snapshot.parent_row], -1
    )
    shuffled_parent_ids = np.where(
        shuffled.parent_row >= 0, shuffled.node_ids[shuffled.parent_row], -1
    )
    np.testing.assert_array_equal(shuffled_parent_ids, parent_ids[node_order])


# ------------------------------------------------------------------ review list


@pytest.mark.parametrize("merges", [False, True])
@pytest.mark.parametrize(
    "feature",
    [SCORE, STEP_Z, STEP, SIZE_Z, SIZE_RATIO, REL_STEP, REL_STEP_Z, AMBIGUITY],
)
@pytest.mark.parametrize("seed", SEEDS)
def test_review_items_cover_each_picked_link_once(seed, feature, merges):
    """The items hold every link at or above the threshold exactly once (division
    links left out of raw-score lists), grouped per segment into runs whose frames
    are at most max_gap apart, highest score first."""
    rng, snapshot, _, scores = _scored(seed, merges=merges)
    values = scores.values[feature]
    if feature == SIZE_RATIO:
        values = np.abs(values)
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        pytest.skip("no values of this feature")
    threshold = float(np.quantile(finite, rng.uniform(0.3, 0.95)))
    max_gap = int(rng.integers(0, 4))

    items = review_items(snapshot, scores, feature, threshold, max_gap=max_gap)

    divisions = _division_sources(snapshot)
    picked = {
        tuple(edge)
        for edge, value in zip(snapshot.edges.tolist(), values, strict=True)
        if np.isfinite(value) and value >= threshold
    }
    if feature in SKIP_DIVISIONS:
        picked = {link for link in picked if link[0] not in divisions}
    listed = [link for item in items for link in item.links]
    assert len(listed) == len(set(listed))
    assert set(listed) == picked

    rows = _rows(snapshot)
    value_of = dict(zip(map(tuple, snapshot.edges.tolist()), values, strict=True))
    segment_of = dict(
        zip(map(tuple, snapshot.edges.tolist()), snapshot.link_segments, strict=True)
    )
    by_segment: dict[int, list[tuple[int, int, int]]] = {}
    for item in items:
        assert item.feature == feature
        times = [int(snapshot.times[rows[s]]) for s, _ in item.links]
        assert times == sorted(times)
        assert all(b - a <= max_gap for a, b in zip(times, times[1:], strict=False))
        (segment,) = {segment_of[link] for link in item.links}
        for source, target in item.links:
            # the track of the target; of the source for a link into a merge
            node = source if snapshot.n_parents[rows[target]] > 1 else target
            assert snapshot.track_ids[rows[node]] == item.track_id
        assert item.score == pytest.approx(max(value_of[link] for link in item.links))
        end = max(int(snapshot.times[rows[t]]) for _, t in item.links)
        assert item.time_range == (times[0], end)
        by_segment.setdefault(segment, []).append((times[0], times[-1], 0))
    # items of one segment are separate runs: more than max_gap frames apart
    for runs in by_segment.values():
        runs.sort()
        for (_, last, _), (first, _, _) in zip(runs, runs[1:], strict=False):
            assert first - last > max_gap
    scores_in_order = [item.score for item in items]
    assert scores_in_order == sorted(scores_in_order, reverse=True)


#: The lists that are not one item per run of links on a segment, each at a
#: threshold that lists much (the lowest for "above", high for "below").
GROUPED_LISTS = {
    TRACK_SIZE: 0.0,
    SUSPICIOUS: 0.0,
    DIV_SEP_MIN: 100.0,
    DIV_SIZE_SUM: 0.0,
    CASCADE: 50.0,
    MISSED_DIVISION: 0.0,
    LIFECYCLE: 1.0,
}


@pytest.mark.parametrize("merges", [False, True])
@pytest.mark.parametrize("feature", list(GROUPED_LISTS))
@pytest.mark.parametrize("seed", SEEDS)
def test_grouped_lists_hold_each_link_at_most_once(seed, feature, merges):
    """Every list built per division, cascade, segment or node: each link of the
    snapshot in at most one item, worst first, node-level items about nodes of
    the snapshot (and only those have no links), and the same items whatever the
    order of the rows and links."""
    rng, snapshot, settings, scores = _scored(seed, merges=merges)
    threshold = GROUPED_LISTS[feature]
    items = review_items(snapshot, scores, feature, threshold)
    edges = set(map(tuple, snapshot.edges.tolist()))
    listed = [link for item in items for link in item.links]
    assert len(listed) == len(set(listed))
    assert set(listed) <= edges
    nodes = set(snapshot.node_ids.tolist())
    for item in items:
        assert item.feature == feature
        assert set(item.nodes) <= nodes
        if not item.links:
            assert item.node in nodes
            assert item.review_nodes == (item.node,)
        else:
            assert item.review_nodes == item.targets
    severity = [item.severity for item in items]
    assert severity == sorted(severity, reverse=True)
    if feature in (DIV_SEP_MIN, DIV_SIZE_SUM, SUSPICIOUS):
        # one item per division, with all its links
        for item in items:
            (mother,) = {s for s, _ in item.links}
            rows = _rows(snapshot)
            assert len(item.links) == snapshot.n_children[rows[mother]]

    node_order = rng.permutation(len(snapshot.node_ids))
    shuffled = TracksSnapshot.from_arrays(
        node_ids=snapshot.node_ids[node_order],
        times=snapshot.times[node_order],
        positions=snapshot.positions[node_order],
        track_ids=snapshot.track_ids[node_order],
        edges=snapshot.edges[rng.permutation(len(snapshot.edges))],
        has_scale=True,
        diameters=None
        if snapshot.diameters is None
        else snapshot.diameters[node_order],
        sizes=None if snapshot.sizes is None else snapshot.sizes[node_order],
        default_diameter=snapshot.default_diameter,
        diameter_window=snapshot.diameter_window,
    )
    again = review_items(
        shuffled, compute_link_scores(shuffled, settings), feature, threshold
    )

    def key(found):
        return sorted(
            (
                repr(sorted(item.units)),
                round(item.score, 6),
                item.note,
                tuple(sorted(item.context_nodes)),
            )
            for item in found
        )

    assert key(again) == key(items)


@pytest.mark.parametrize("merges", [False, True])
@pytest.mark.parametrize("seed", SEEDS)
def test_swap_items_cover_each_picked_pair_once(seed, merges):
    """Every pair at or above the threshold is in exactly one item, with both its
    tracks; an item's pairs are of the same two tracks over consecutive frames."""
    rng, snapshot, _, scores = _scored(seed, merges=merges)
    pairs = scores.swap_pairs
    if len(pairs) == 0:
        pytest.skip("no neighbouring tracks")
    threshold = float(np.quantile(pairs.values, rng.uniform(0.0, 0.9)))

    items = review_items(snapshot, scores, SWAP, threshold)

    picked = np.flatnonzero(pairs.values >= threshold)
    for k in picked:
        tracks = tuple(pairs.track_ids[k].tolist())
        links = {tuple(link) for link in pairs.links[k].tolist()}
        holding = [
            item
            for item in items
            if item.track_ids == tracks and links <= set(item.links)
        ]
        assert len(holding) == 1
        item = holding[0]
        assert item.score >= pairs.values[k]
        assert item.time_range[0] <= pairs.frames[k] < item.time_range[1]
        assert set(item.nodes) >= {n for link in links for n in link}
    # nothing below the threshold: every item holds a picked pair
    picked_links = {
        (tuple(pairs.track_ids[k].tolist()), tuple(link))
        for k in picked
        for link in pairs.links[k].tolist()
    }
    for item in items:
        assert {(item.track_ids, link) for link in item.links} <= picked_links
    assert [i.score for i in items] == sorted((i.score for i in items), reverse=True)


# ------------------------------------------------------------------ storage


def _random_tracks(rng, n_space: int = 2) -> Tracks:
    """Tracks (without a scale) of random lineages, ids made small for funtracks."""
    nodes, edges = _random_lineages(rng, n_space, n_roots=3)
    new_id = {node[0]: k + 1 for k, node in enumerate(nodes)}
    graph = create_empty_graph(node_attributes=["pos"], ndim=n_space + 1)
    graph.bulk_add_nodes(
        nodes=[
            {"t": t, "pos": [float(v) for v in pos], "solution": True}
            for _, t, pos, _ in nodes
        ],
        indices=[new_id[node[0]] for node in nodes],
    )
    if edges:
        graph.bulk_add_edges(
            [
                {"source_id": new_id[s], "target_id": new_id[t], "solution": True}
                for s, t in edges
            ]
        )
    t_max = max(node[1] for node in nodes) + 1
    graph._update_metadata(shape=(t_max, *([100] * n_space)))
    return Tracks(graph=graph, ndim=n_space + 1, time_attr="t")


def _random_edits(rng, tracks: Tracks) -> int:
    """Delete some links, link some roots to a node of the frame before, add a new
    node linked to an existing one. Returns how many edits were applied."""
    applied = 0
    links = [tuple(e) for e in np.asarray(tracks.graph_solution.edge_list()).tolist()]
    for k in rng.permutation(len(links))[: max(1, len(links) // 5)]:
        with contextlib.suppress(Exception):  # an edit funtracks refuses
            UserDeleteEdge(tracks, links[k])
            applied += 1
    parents = parents_of(tracks)
    times = dict(
        zip(
            [int(n) for n in tracks.graph_solution.node_ids()],
            tracks.get_nodes_attr(list(parents), tracks.features.time_key),
            strict=True,
        )
    )
    roots = [n for n, p in parents.items() if p == NO_PARENT and times[n] > 0]
    for root in rng.permutation(roots)[:3].tolist():
        before = [n for n, t in times.items() if t == times[root] - 1]
        if before:
            with contextlib.suppress(Exception):
                UserAddEdge(tracks, (int(rng.choice(before)), root))
                applied += 1
    leaf = max(times, key=times.get)
    new = max(times) + 1
    with contextlib.suppress(Exception):
        UserAddNode(
            tracks,
            node=new,
            attributes={
                "t": times[leaf] + 1,
                "pos": [1.0] * (tracks.ndim - 1),
                tracks.features.tracklet_key: 10**6,
            },
        )
        UserAddEdge(tracks, (leaf, new))
        applied += 1
    return applied


def _node_table(tracks: Tracks, key: str) -> dict[int, float]:
    nodes = [int(n) for n in tracks.graph_solution.node_ids()]
    return dict(zip(nodes, tracks.get_nodes_attr(nodes, key), strict=True))


def _assert_qc_in_only_for_original_links(
    tracks: Tracks, scores, before: dict[str, dict[int, float]] | None = None
) -> None:
    """A node whose original link (from qc_parent0) was scored has that link's
    values in qc_in_*; any other node keeps what it had (``before``; NaN if None)."""
    original = _node_table(tracks, PARENT0)
    edge_row = {tuple(e): k for k, e in enumerate(scores.edges.tolist())}
    for feature in NODE_FEATURES:
        stored = _node_table(tracks, node_key(feature))
        for node, parent in original.items():
            parent = NEW_NODE if parent is None else int(parent)
            k = edge_row.get((parent, node))
            value = stored[node]
            if k is not None:
                expected = scores.values[feature][k]
            else:
                expected = math.nan if before is None else before[feature][node]
            np.testing.assert_allclose(
                math.nan if value is None else value,
                expected,
                equal_nan=True,
                err_msg=f"node {node}, {feature}",
            )


def _qc_in(tracks: Tracks) -> dict[str, dict[int, float]]:
    return {f: _node_table(tracks, node_key(f)) for f in NODE_FEATURES}


@pytest.mark.parametrize("n_space", [2, 3])
@pytest.mark.parametrize("seed", range(6))
def test_qc_in_only_for_original_links_and_live_writes_keep_them(seed, n_space):
    """Scores of a run whose snapshot was taken before the edits (the user edited
    while it ran) and of a later run: qc_in_* only ever hold the values of each
    node's original link; a live write (nodes=False) changes only the edges."""
    rng = np.random.default_rng(seed)
    tracks = _random_tracks(rng, n_space)
    before = TracksSnapshot.from_tracks(tracks)
    assert _random_edits(rng, tracks) > 0
    set_baseline(tracks, before)
    first = compute_link_scores(before)
    write_link_scores(tracks, first)
    _assert_qc_in_only_for_original_links(tracks, first)

    # the edges hold the scores of the links that still exist
    alive = {tuple(e) for e in np.asarray(tracks.graph_solution.edge_list()).tolist()}
    for k, edge in enumerate(map(tuple, first.edges.tolist())):
        if edge in alive:
            np.testing.assert_allclose(
                tracks.get_edge_attr(edge, STEP), first.values[STEP][k]
            )

    # a live update after more edits: qc_in_* untouched, edges updated
    stored = _qc_in(tracks)
    _random_edits(rng, tracks)
    now = TracksSnapshot.from_tracks(tracks)
    live = compute_link_scores(now, ScoreSettings(step_floor=0.3))
    write_link_scores(tracks, live, nodes=False)
    after = _qc_in(tracks)
    for key in NODE_FEATURES:
        for node, value in after[key].items():
            np.testing.assert_allclose(
                value, stored[key].get(node, math.nan), equal_nan=True
            )
    for k, edge in enumerate(map(tuple, live.edges.tolist())):
        np.testing.assert_allclose(
            tracks.get_edge_attr(edge, STEP_Z), live.values[STEP_Z][k], equal_nan=True
        )

    # a full scoring of the edited tracks: original links that still exist get the
    # new values; nodes whose original link is gone keep those of the first scoring
    write_link_scores(tracks, live)
    _assert_qc_in_only_for_original_links(tracks, live, before=after)


# ------------------------------------------------------------------ fixtures


TRACKS_FIXTURES = [
    "solution_tracks_2d",
    "solution_tracks_3d",
    "solution_tracks_3d_with_division",
    "solution_tracks_2d_without_segmentation",
    "solution_tracks_3d_without_segmentation",
]


def _tracks_without_edges(n_space: int) -> Tracks:
    graph = create_empty_graph(node_attributes=["pos"], ndim=n_space + 1)
    graph.bulk_add_nodes(
        nodes=[
            {"t": t, "pos": [float(t)] * n_space, "solution": True} for t in range(3)
        ],
        indices=[1, 2, 3],
    )
    graph._update_metadata(shape=(3, *([10] * n_space)))
    return Tracks(graph=graph, ndim=n_space + 1, time_attr="t")


@pytest.mark.parametrize("voxel", [False, True])
@pytest.mark.parametrize("name", [*TRACKS_FIXTURES, "no_edges_2d", "no_edges_3d"])
def test_full_pipeline_on_tracks(request, name, voxel):
    """Snapshot, scores, review list and storage on 2D and 3D tracks with and
    without segmentation (sizes), divisions and links, with and without a voxel
    size: the scores fit the tracks' own links and positions."""
    if name.startswith("no_edges"):
        tracks = _tracks_without_edges(2 if name.endswith("2d") else 3)
    else:
        tracks = request.getfixturevalue(name)
    n_space = tracks.ndim - 1
    voxel_size = [0.5 * (i + 1) for i in range(n_space)] if voxel else None
    snapshot = TracksSnapshot.from_tracks(tracks, voxel_size=voxel_size)
    factor = np.ones(n_space) if voxel_size is None else np.asarray(voxel_size)
    scores = compute_link_scores(snapshot)

    edges = {tuple(e) for e in np.asarray(tracks.graph_solution.edge_list()).tolist()}
    assert {tuple(e) for e in scores.edges.tolist()} == edges
    for k, (source, target) in enumerate(scores.edges.tolist()):
        a, b = np.asarray(tracks.get_positions([source, target]), dtype=float)
        dt = tracks.get_time(target) - tracks.get_time(source)
        assert scores.values[STEP][k] == pytest.approx(
            np.linalg.norm((b - a) * factor) / dt
        )
    has_sizes = "num_pixels" in tracks.features or "area" in tracks.features
    assert (snapshot.sizes is not None) == has_sizes
    if not has_sizes:
        assert np.isnan(scores.values[SIZE_RATIO]).all()

    for feature in (SCORE, STEP, SWAP):
        for item in review_items(snapshot, scores, feature, -np.inf):
            assert set(item.links) <= edges

    assert set_baseline(tracks, snapshot)
    write_link_scores(tracks, scores)
    _assert_qc_in_only_for_original_links(tracks, scores)


# ------------------------------------------------------------------ segments


@pytest.mark.parametrize("merges", [False, True])
@pytest.mark.parametrize("seed", SEEDS)
def test_segments_are_chains_of_continuation_links(seed, merges):
    """Continuation links join nodes of one segment, every other link joins two
    segments; a segment has one node per frame and is named by its earliest node;
    without merges, segments are the tracks' tracklets."""
    _, snapshot, _, _ = _scored(seed, merges=merges)
    segments = snapshot.segment_ids
    same = segments[snapshot.source_rows] == segments[snapshot.target_rows]
    np.testing.assert_array_equal(same, snapshot.link_kinds == CONTINUATION)
    keys = list(zip(segments.tolist(), snapshot.times.tolist(), strict=True))
    assert len(set(keys)) == len(keys)
    rows = _rows(snapshot)
    for segment in np.unique(segments).tolist():
        members = np.flatnonzero(segments == segment)
        first = members[np.argmin(snapshot.times[members])]
        assert snapshot.node_ids[first] == segment
        assert rows[segment] == first
    if not merges:
        # one segment per track and one track per segment
        pairs = set(zip(segments.tolist(), snapshot.track_ids.tolist(), strict=True))
        assert len(pairs) == len(set(segments.tolist()))
        assert len(pairs) == len(set(snapshot.track_ids.tolist()))


def test_random_merges_happen():
    """The merge cases above do have merges (most seeds), into nodes that keep one
    track id with their other parent's branch or not."""
    with_merges = [
        (_scored(seed, merges=True)[1].n_parents >= 2).any() for seed in SEEDS
    ]
    assert sum(with_merges) >= len(SEEDS) // 2
