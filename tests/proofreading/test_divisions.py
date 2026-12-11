"""Division features, qc_skip and short division cascades (proofreading.divisions)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from napari_track_edit.proofreading.divisions import (
    DIV_CHILDREN,
    DIV_CYCLE,
    DIV_SEP_MAX,
    DIV_SEP_MIN,
    DIV_SIZE_ASYM,
    DIV_SIZE_SUM,
    DIVISION_FEATURES,
    FEATURES,
    SKIP,
    degrees,
    division_events,
    division_link_values,
    previous_division_rows,
    short_cascades,
)
from napari_track_edit.proofreading.snapshot import TracksSnapshot

DIAM = 2.0  # diameter of every node in the hand-made cases


def _snap(nodes, edges, sizes=None, rng=None) -> TracksSnapshot:
    """Snapshot from {id: (t, x, y)}; rows and edges shuffled if rng is given."""
    ids = np.array(list(nodes), dtype=np.int64)
    data = np.array([nodes[i] for i in ids], dtype=np.float64)
    edges = np.array(edges, dtype=np.int64).reshape(-1, 2)
    size_arr = None
    if sizes is not None:
        size_arr = np.array([sizes.get(int(i), np.nan) for i in ids], dtype=float)
    if rng is not None:
        perm = rng.permutation(len(ids))
        ids, data = ids[perm], data[perm]
        size_arr = None if size_arr is None else size_arr[perm]
        edges = edges[rng.permutation(len(edges))]
    return TracksSnapshot.from_arrays(
        node_ids=ids,
        times=data[:, 0].astype(int),
        positions=data[:, 1:],
        track_ids=np.zeros(len(ids), dtype=int),
        edges=edges,
        diameters=np.full(len(ids), DIAM),
        sizes=size_arr,
        default_diameter=DIAM,
    )


def _by_link(snap: TracksSnapshot, values: dict[str, np.ndarray]) -> dict:
    """{(source, target): {feature: value}} so that edge order does not matter."""
    return {
        (int(s), int(t)): {k: values[k][i] for k in values}
        for i, (s, t) in enumerate(snap.edges)
    }


def _same(a: float, b: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or a == pytest.approx(b)


# ------------------------------------------------------------------ fixtures


def _binary():
    """Root 1 (t0) -> 2 (t1) -> 10 (t2) divides into 11 and 12 (t3); 11 -> 13 at t5
    (skips a frame)."""
    nodes = {
        1: (0, 0, 0),
        2: (1, 0, 0),
        10: (2, 0, 0),
        11: (3, 3, 0),
        12: (3, -1, 0),
        13: (5, 3, 0),
    }
    edges = [(1, 2), (2, 10), (10, 11), (10, 12), (11, 13)]
    sizes = {1: 100, 2: 100, 10: 100, 11: 60, 12: 40, 13: 60}
    return nodes, edges, sizes


def _cascade(gap: int):
    """Division A (id 100, t3) into 101, 102 (t4); 101's lineage divides again
    ``gap`` frames after A (node 200), into 201, 202."""
    nodes = {1: (0, 0, 0), 2: (1, 0, 0), 3: (2, 0, 0), 100: (3, 0, 0)}
    edges = [(1, 2), (2, 3), (3, 100)]
    nodes[101] = (4, 2, 0)
    nodes[102] = (4, -2, 0)
    edges += [(100, 101), (100, 102)]
    prev = 101
    for t in range(5, 3 + gap + 1):  # chain from 101 to the dividing node
        nodes[1000 + t] = (t, 2, 0)
        edges.append((prev, 1000 + t))
        prev = 1000 + t
    b = prev if gap > 1 else 101
    nodes[201] = (3 + gap + 1, 4, 0)
    nodes[202] = (3 + gap + 1, 0, 0)
    edges += [(b, 201), (b, 202)]
    nodes[103] = (5, -2, 0)  # 102 goes on without dividing
    edges.append((102, 103))
    return nodes, edges, b


# ------------------------------------------------------------------ degrees


def test_degrees_and_only_parent():
    nodes = {1: (0, 0, 0), 2: (0, 1, 0), 3: (1, 0, 0), 4: (2, 0, 0), 5: (2, 1, 0)}
    snap = _snap(nodes, [(1, 3), (2, 3), (3, 4), (3, 5)])
    deg = degrees(snap)
    row = {int(n): i for i, n in enumerate(snap.node_ids)}
    assert deg.in_degree[row[3]] == 2
    assert deg.out_degree[row[3]] == 2
    assert deg.parent[row[3]] == -1  # merge node: no single parent
    assert deg.parent[row[4]] == row[3]
    assert deg.parent[row[1]] == -1


# ------------------------------------------------------------------ binary division


def test_binary_division_features():
    nodes, edges, sizes = _binary()
    snap = _snap(nodes, edges, sizes)
    values = _by_link(snap, division_link_values(snap))
    for link in [(10, 11), (10, 12)]:
        v = values[link]
        assert v[DIV_CHILDREN] == 2
        assert v[DIV_SIZE_SUM] == pytest.approx(0.0)  # (60 + 40) / 100
        assert v[DIV_SIZE_ASYM] == pytest.approx(math.log2(60 / 40))
        assert v[DIV_SEP_MIN] == pytest.approx(4.0 / DIAM)  # children 4 apart
        assert v[DIV_SEP_MAX] == pytest.approx(4.0 / DIAM)
        assert math.isnan(v[DIV_CYCLE])  # walk back reaches the root 1
        assert v[SKIP] == 0
    for link in [(1, 2), (2, 10), (11, 13)]:
        assert all(math.isnan(values[link][k]) for k in DIVISION_FEATURES)
    assert values[(11, 13)][SKIP] == 1
    assert set(division_link_values(snap)) == set(FEATURES)


def test_binary_division_events():
    nodes, edges, sizes = _binary()
    snap = _snap(nodes, edges, sizes)
    ev = division_events(snap)
    assert len(ev) == 1
    assert ev.mother_ids.tolist() == [10]
    assert ev.times.tolist() == [2]
    assert math.isnan(ev.next_cycle[0])
    assert short_cascades(snap) == []


def test_mother_without_size():
    nodes, edges, sizes = _binary()
    del sizes[10]
    snap = _snap(nodes, edges, sizes)
    v = _by_link(snap, division_link_values(snap))[(10, 11)]
    assert math.isnan(v[DIV_SIZE_SUM])
    assert v[DIV_SIZE_ASYM] == pytest.approx(math.log2(1.5))


def test_child_without_size_and_no_sizes():
    nodes, edges, sizes = _binary()
    del sizes[12]
    snap = _snap(nodes, edges, sizes)
    v = _by_link(snap, division_link_values(snap))[(10, 11)]
    assert math.isnan(v[DIV_SIZE_SUM])
    assert math.isnan(v[DIV_SIZE_ASYM])
    snap = _snap(nodes, edges)  # no sizes at all
    v = _by_link(snap, division_link_values(snap))[(10, 11)]
    assert math.isnan(v[DIV_SIZE_SUM])
    assert v[DIV_SEP_MIN] == pytest.approx(2.0)


def test_three_children():
    nodes = {
        1: (0, 0, 0),
        2: (1, 0, 0),
        3: (1, 3, 0),
        4: (1, 0, 4),
    }
    snap = _snap(nodes, [(1, 2), (1, 3), (1, 4)], {1: 70, 2: 10, 3: 20, 4: 40})
    v = _by_link(snap, division_link_values(snap))
    for link in [(1, 2), (1, 3), (1, 4)]:
        assert v[link][DIV_CHILDREN] == 3
        assert v[link][DIV_SIZE_SUM] == pytest.approx(0.0)
        assert v[link][DIV_SIZE_ASYM] == pytest.approx(2.0)  # 40 / 10
        assert v[link][DIV_SEP_MIN] == pytest.approx(3.0 / DIAM)  # 3-4-5 triangle
        assert v[link][DIV_SEP_MAX] == pytest.approx(5.0 / DIAM)


# ------------------------------------------------------------------ cycles, cascades


@pytest.mark.parametrize("gap", [1, 2, 5])
def test_cascade_cycle_length(gap):
    nodes, edges, b = _cascade(gap)
    snap = _snap(nodes, edges)
    v = _by_link(snap, division_link_values(snap))
    assert math.isnan(v[(100, 101)][DIV_CYCLE])  # root above A
    assert v[(b, 201)][DIV_CYCLE] == gap
    assert v[(b, 202)][DIV_CYCLE] == gap
    ev = division_events(snap)
    a = ev.mother_ids.tolist().index(100)
    assert ev.next_cycle[a] == gap

    cascades = short_cascades(snap, max_frames=5)
    if gap >= 5:
        assert cascades == []
        return
    assert len(cascades) == 1
    c = cascades[0]
    assert c.divisions == (100, b)
    assert c.pairs == ((100, b),)
    assert c.cycles == (gap,)
    assert c.shortest_cycle == gap
    chain = [(s, t) for s, t in edges if s >= 1000 or t >= 1000]
    expected = {(100, 101), (100, 102), (b, 201), (b, 202), *chain}
    assert set(c.links) == expected
    assert c.time_range == (3, 3 + gap + 1)
    assert short_cascades(snap, max_frames=gap) == []  # strictly below max_frames


def test_three_divisions_form_one_cascade():
    """A divides; both its children divide 1 and 2 frames later: one cascade."""
    nodes = {
        1: (0, 0, 0),
        2: (1, 1, 0),
        3: (1, -1, 0),
        4: (2, 1, 0),
        5: (2, 2, 0),
        6: (2, -1, 0),
        7: (3, -1, 0),
        8: (3, -2, 0),
    }
    edges = [(1, 2), (1, 3), (2, 4), (2, 5), (3, 6), (6, 7), (6, 8)]
    snap = _snap(nodes, edges)
    cascades = short_cascades(snap)
    assert len(cascades) == 1
    c = cascades[0]
    assert c.divisions == (1, 2, 6)
    assert c.pairs == ((1, 2), (1, 6))
    assert c.cycles == (1, 2)
    assert c.shortest_cycle == 1
    assert set(c.links) == set(edges)


def test_merge_in_walk_back():
    """G divides (t0) into p1, q; p1 and root p2 merge into m (t2); m -> D (t3)
    divides. D's walk back meets the merge before G: NaN."""
    nodes = {
        "G": (0, 0, 0),
        "p1": (1, 0, 0),
        "q": (1, 5, 0),
        "p2": (1, 1, 0),
        "m": (2, 0, 0),
        "D": (3, 0, 0),
        "d1": (4, 1, 0),
        "d2": (4, -1, 0),
    }
    ids = {k: i + 1 for i, k in enumerate(nodes)}
    num = {ids[k]: v for k, v in nodes.items()}
    edges = [("G", "p1"), ("G", "q"), ("p1", "m"), ("p2", "m"), ("m", "D")]
    edges += [("D", "d1"), ("D", "d2")]
    snap = _snap(num, [(ids[s], ids[t]) for s, t in edges])
    v = _by_link(snap, division_link_values(snap))
    assert math.isnan(v[(ids["D"], ids["d1"])][DIV_CYCLE])
    assert short_cascades(snap, max_frames=10) == []
    # without the second parent, the walk reaches G: 3 frames
    single = [(ids[s], ids[t]) for s, t in edges if s != "p2"]
    snap = _snap(num, single)
    v = _by_link(snap, division_link_values(snap))
    assert v[(ids["D"], ids["d1"])][DIV_CYCLE] == 3


def test_dividing_merge_node():
    """A node with two parents that divides has no cycle length; a child of it
    that divides a frame later counts it as its previous division."""
    nodes = {1: (0, 0, 0), 2: (0, 1, 0), 3: (1, 0, 0), 4: (2, 1, 0), 5: (2, -1, 0)}
    nodes |= {6: (3, 1, 0), 7: (3, 2, 0)}
    edges = [(1, 3), (2, 3), (3, 4), (3, 5), (4, 6), (4, 7)]
    snap = _snap(nodes, edges)
    v = _by_link(snap, division_link_values(snap))
    assert math.isnan(v[(3, 4)][DIV_CYCLE])
    assert v[(4, 6)][DIV_CYCLE] == 1
    # links into the merge node are not division links
    assert math.isnan(v[(1, 3)][DIV_CHILDREN])
    (c,) = short_cascades(snap)
    assert c.divisions == (3, 4)


def test_cycle_of_links_terminates():
    """A cycle of links (impossible with increasing times) must not hang: NaN."""
    nodes = {1: (0, 0, 0), 2: (1, 0, 0), 3: (2, 0, 0), 4: (3, 1, 0), 5: (3, -1, 0)}
    snap = _snap(nodes, [(1, 2), (2, 3), (3, 1), (3, 4), (3, 5)])
    prev = previous_division_rows(snap)
    row = {int(n): i for i, n in enumerate(snap.node_ids)}
    # 3 divides; 1 is its child, 2 follows 1: both find 3
    assert prev[row[1]] == row[3]
    assert prev[row[2]] == row[3]
    # a pure cycle without division stays unresolved
    snap = _snap({1: (0, 0, 0), 2: (1, 0, 0)}, [(1, 2), (2, 1)])
    assert (previous_division_rows(snap) == -1).all()
    assert short_cascades(snap) == []


def test_empty():
    snap = _snap({1: (0, 0, 0)}, [])
    values = division_link_values(snap)
    assert all(len(v) == 0 for v in values.values())
    assert len(division_events(snap)) == 0
    assert short_cascades(snap) == []


# ------------------------------------------------------------------ order independence


def _random_forest(rng, n_roots=6, n_frames=30):
    """Random lineages with divisions (2 or 3 children), frame gaps and a few
    merges; non-contiguous ids."""
    nodes, edges, sizes = {}, [], {}
    next_id = [1000]

    def new(t, x, y):
        nid = next_id[0]
        next_id[0] += int(rng.integers(1, 7))
        nodes[nid] = (t, x, y)
        sizes[nid] = float(rng.uniform(50, 150)) if rng.random() > 0.1 else np.nan
        return nid

    tips = [new(0, rng.normal() * 20, rng.normal() * 20) for _ in range(n_roots)]
    t_of = dict.fromkeys(tips, 0)
    while tips:
        n = tips.pop()
        t = t_of[n]
        if t >= n_frames:
            continue
        r = rng.random()
        k = 1 if r < 0.85 else (2 if r < 0.98 else 3)
        for _ in range(k):
            dt = 1 if rng.random() > 0.1 else 2
            x, y = nodes[n][1:]
            c = new(t + dt, x + rng.normal(), y + rng.normal())
            edges.append((n, c))
            t_of[c] = t + dt
            tips.append(c)
    # a few merges: an extra parent from the previous frame
    ids = list(nodes)
    for c in rng.choice(ids, size=3, replace=False):
        cand = [p for p in ids if nodes[p][0] == nodes[c][0] - 1]
        if cand:
            p = int(rng.choice(cand))
            if (p, int(c)) not in edges:
                edges.append((p, int(c)))
    return nodes, edges, sizes


def _naive_previous(snap: TracksSnapshot) -> np.ndarray:
    deg = degrees(snap)
    out = np.full(len(snap.node_ids), -1)
    for r in range(len(snap.node_ids)):
        x, seen = r, set()
        while x not in seen:
            seen.add(x)
            p = deg.parent[x]
            if p < 0:
                break
            if deg.out_degree[p] >= 2:
                out[r] = p
                break
            x = p
    return out


@pytest.mark.parametrize("seed", range(8))
def test_order_independence(seed):
    rng = np.random.default_rng(seed)
    nodes, edges, sizes = _random_forest(rng)
    a = _snap(nodes, edges, sizes)
    b = _snap(nodes, edges, sizes, rng=rng)
    va, vb = _by_link(a, division_link_values(a)), _by_link(b, division_link_values(b))
    assert va.keys() == vb.keys()
    for link in va:
        for key in FEATURES:
            assert _same(va[link][key], vb[link][key]), (link, key)
    ea, eb = division_events(a), division_events(b)
    assert ea.mother_ids.tolist() == eb.mother_ids.tolist()
    np.testing.assert_allclose(ea.cycle, eb.cycle, equal_nan=True)
    np.testing.assert_allclose(ea.next_cycle, eb.next_cycle, equal_nan=True)
    assert short_cascades(a, 6) == short_cascades(b, 6)
    # pointer jumping equals a plain walk
    assert (previous_division_rows(b) == _naive_previous(b)).all()
    # each link in at most one cascade
    links = [link for c in short_cascades(b, 6) for link in c.links]
    assert len(links) == len(set(links))
