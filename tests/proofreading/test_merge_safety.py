"""Merge-safety of the proofreading feature: tracks in which a node has two parents.

The tracker never makes merges, but a person can (once napari-track-edit #592 and
funtracks #326 are released), and a geff or tracksdata graph can contain them today:
funtracks 2.2.1 refuses a second parent in UserAddEdge, but loads a graph that has one
(and then puts both parent branches into one tracklet). The fixtures here build such
graphs directly with tracksdata.

Merge-safe means: no crash, no misleading scores and no false status. The tests use
behaviour and the public API only (TracksSnapshot.from_tracks/from_arrays,
compute_link_scores, review_items, storage.set_baseline/link_status/
write_link_scores, the Proofreading tab), so that they stay valid when the modules
are rewritten.

Cases:
    merge: two cells A and B (6 frames each) whose links meet in node M (2 parents),
        which goes on for 5 more frames; an unrelated cell C moves alongside.
    diamond: a cell divides into D1 and D2, which merge again in node M after 6
        frames, then go on; an unrelated cell C moves alongside.

Track ids for from_arrays snapshots come in two styles:
    "tracks": the tracklet ids funtracks gives on load (2.2.1: both parent branches
        and the merged part in one tracklet);
    "split": a new tracklet at every division and merge node (funtracks #326).

Most of these tests failed on the code before the merge-safe rewrite (one parent per
node, windows and items grouped by track id, status from "the" parent), because of
the bugs listed in the merges design note (merges.md, section 2).
"""

from __future__ import annotations

import contextlib
import functools
import math
import traceback
from dataclasses import dataclass

import numpy as np
import pytest
from funtracks.data_model import Tracks
from funtracks.user_actions import UserDeleteEdge
from funtracks.utils.tracksdata_utils import create_empty_graph

from napari_track_edit.proofreading import (
    FEATURES,
    ScoreSettings,
    TracksSnapshot,
    compute_link_scores,
    review_items,
)
from napari_track_edit.proofreading.scores import (
    SCORE,
    SIZE_RATIO,
    SIZE_Z,
    STEP,
    STEP_Z,
    SWAP,
)
from napari_track_edit.proofreading.snapshot import diameters_from_sizes
from napari_track_edit.proofreading.storage import (
    CHANGED,
    KEPT,
    NEW,
    NODE_FEATURES,
    link_status,
    node_key,
    set_baseline,
    write_link_scores,
)

LINK_CHANGED = "link changed"  # the review list's status of an item whose link is gone
LOW = -1000.0  # a list threshold below every score: list every link with a value
CASES = ("merge", "diamond")
DIMS = (2, 3)
STYLES = ("tracks", "split")
LIST_FEATURES = (SCORE, STEP_Z, STEP, SIZE_Z, SIZE_RATIO)  # one item per track run

# ------------------------------------------------------------------ fixtures


@dataclass(frozen=True)
class Case:
    """A small tracking solution with a merge node.

    Attributes:
        times, positions, sizes: per node id; positions in the space axes.
        edges: (source, target) links.
        merge_node: The node with two parents.
        merge_links: Its two incoming links.
        branches: Nodes of the two cells that merge (without the merge node).
        after: Nodes after the merge node (not the merge node itself).
        split_track_ids: Tracklet ids with a new tracklet at every division and
            merge node (as funtracks #326 assigns them).
        n_space: 2 or 3.
        kind: "merge" or "diamond".
    """

    times: dict[int, int]
    positions: dict[int, tuple[float, ...]]
    sizes: dict[int, float]
    edges: tuple[tuple[int, int], ...]
    merge_node: int
    merge_links: tuple[tuple[int, int], tuple[int, int]]
    branches: tuple[frozenset[int], frozenset[int]]
    after: frozenset[int]
    split_track_ids: dict[int, int]
    n_space: int
    kind: str

    @property
    def nodes(self) -> list[int]:
        return sorted(self.times)

    @property
    def n_frames(self) -> int:
        return max(self.times.values()) + 1


def _wobble(node: int) -> float:
    """A small deterministic offset, so that steps are not all equal."""
    return 0.4 * math.sin(1.7 * node)


def _chain(first_id, first_t, n, y, x0=0.0, dx=2.0):
    """n nodes moving along x at y: {id: (t, y, x)}."""
    return {
        first_id + i: (first_t + i, y, x0 + dx * i + _wobble(first_id + i))
        for i in range(n)
    }


def _links(ids) -> list[tuple[int, int]]:
    ids = sorted(ids)
    return list(zip(ids[:-1], ids[1:], strict=True))


@functools.cache
def make_case(kind: str, n_space: int) -> Case:
    """The merge or diamond case (see the module docstring), in 2D or 3D."""
    if kind == "merge":
        a = _chain(10, 0, 6, 50.0)  # A: 10..15, t 0..5
        b = _chain(20, 0, 6, 56.0)  # B: 20..25, neighbour of A
        m = {50: (6, 53.0, 12.0)}
        after = _chain(51, 7, 5, 53.0, x0=14.0)  # 51..55, t 7..11
        c = _chain(60, 0, 12, 43.0)  # C: unrelated neighbour, t 0..11
        edges = _links(a) + _links(b) + [(15, 50), (25, 50), (50, 51)]
        edges += _links(after) + _links(c)
        branches = (frozenset(a), frozenset(b))
        split = {**dict.fromkeys(a, 1), **dict.fromkeys(b, 2)}
        split |= {**dict.fromkeys([50, *after], 3), **dict.fromkeys(c, 4)}
        merge_links = ((15, 50), (25, 50))
        rows = {**a, **b, **m, **after, **c}
    elif kind == "diamond":
        p = _chain(1, 0, 4, 50.0)  # P: 1..4, t 0..3, divides at 4
        d1 = _chain(30, 4, 6, 54.0, x0=8.0)  # D1: 30..35, t 4..9
        d2 = _chain(40, 4, 6, 46.0, x0=8.0)  # D2: 40..45
        m = {80: (10, 50.0, 20.0)}
        after = _chain(81, 11, 5, 50.0, x0=22.0)  # 81..85, t 11..15
        c = _chain(90, 0, 16, 39.0)  # C: unrelated neighbour of D2 and after
        edges = _links(p) + [(4, 30), (4, 40)] + _links(d1) + _links(d2)
        edges += [(35, 80), (45, 80), (80, 81)] + _links(after) + _links(c)
        branches = (frozenset(d1), frozenset(d2))
        split = {**dict.fromkeys(p, 1), **dict.fromkeys(d1, 2)}
        split |= {**dict.fromkeys(d2, 3), **dict.fromkeys([80, *after], 4)}
        split |= dict.fromkeys(c, 5)
        merge_links = ((35, 80), (45, 80))
        rows = {**p, **d1, **d2, **m, **after, **c}
    else:
        raise ValueError(kind)
    merge_node = merge_links[0][1]
    positions = {}
    for node, (_t, y, x) in rows.items():
        z = (5.0 + 0.3 * math.cos(node),) if n_space == 3 else ()
        positions[node] = (*z, y, x)
    # sizes: ~80 (area) per cell, the merge node about as big as both parents
    sizes = {node: 80.0 + 6.0 * math.sin(2.3 * node) for node in rows}
    sizes[merge_node] = 160.0
    return Case(
        times={node: t for node, (t, _y, _x) in rows.items()},
        positions=positions,
        sizes=sizes,
        edges=tuple(edges),
        merge_node=merge_node,
        merge_links=merge_links,
        branches=branches,
        after=frozenset(after),
        split_track_ids=split,
        n_space=n_space,
        kind=kind,
    )


def make_tracks(case: Case, without: tuple[tuple[int, int], ...] = ()) -> Tracks:
    """Tracks with the case's nodes (with an ``area`` feature) and links, built
    directly with tracksdata (funtracks' user actions refuse a second parent)."""
    graph = create_empty_graph(node_attributes=["pos", "area"], ndim=case.n_space + 1)
    graph.bulk_add_nodes(
        nodes=[
            {
                "t": case.times[n],
                "pos": list(case.positions[n]),
                "area": case.sizes[n],
                "solution": True,
            }
            for n in case.nodes
        ],
        indices=case.nodes,
    )
    graph.bulk_add_edges(
        [
            {"source_id": s, "target_id": t, "solution": True}
            for s, t in case.edges
            if (s, t) not in without
        ]
    )
    extent = (20,) * (case.n_space - 2) + (100, 100)
    graph._update_metadata(shape=(case.n_frames, *extent))
    tracks = Tracks(graph=graph, ndim=case.n_space + 1, time_attr="t")
    if "area" not in tracks.features:
        tracks.add_feature(
            "area",
            {
                "feature_type": "node",
                "value_type": "float",
                "num_values": 1,
                "display_name": "Area",
                "default_value": float("nan"),
            },
        )
    return tracks


@functools.cache
def _loaded_track_ids(kind: str, n_space: int) -> dict[int, int]:
    """The tracklet ids the installed funtracks gives the case on load."""
    case = make_case(kind, n_space)
    tracks = make_tracks(case)
    ids = tracks.get_track_ids(case.nodes)
    return dict(zip(case.nodes, (int(i) for i in ids), strict=True))


def make_snapshot(
    case: Case,
    style: str = "split",
    seed: int | None = None,
    positions: dict[int, tuple[float, ...]] | None = None,
) -> TracksSnapshot:
    """A snapshot of the case (see the module docstring for the styles).

    Args:
        seed: Shuffle the node rows and the edges with this seed (None: in order).
        positions: Positions that replace the case's for some nodes.
    """
    track_ids = (
        _loaded_track_ids(case.kind, case.n_space)
        if style == "tracks"
        else case.split_track_ids
    )
    nodes = list(case.nodes)
    edges = list(case.edges)
    if seed is not None:
        rng = np.random.default_rng(seed)
        nodes = [nodes[i] for i in rng.permutation(len(nodes))]
        edges = [edges[i] for i in rng.permutation(len(edges))]
    pos = {**case.positions, **(positions or {})}
    sizes = np.array([case.sizes[n] for n in nodes])
    return TracksSnapshot.from_arrays(
        node_ids=nodes,
        times=[case.times[n] for n in nodes],
        positions=np.array([pos[n] for n in nodes], dtype=float),
        track_ids=[track_ids[n] for n in nodes],
        edges=edges,
        has_scale=True,
        diameters=diameters_from_sizes(sizes, case.n_space),
        sizes=sizes,
        default_diameter=10.0,
    )


# ------------------------------------------------------------------ helpers


def by_link(scores) -> dict[tuple[int, int], dict[str, float]]:
    """Every feature of every link, keyed by (source, target)."""
    return {
        (int(s), int(t)): {k: float(v[i]) for k, v in scores.values.items()}
        for i, (s, t) in enumerate(scores.edges.tolist())
    }


def same(a: float, b: float) -> bool:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def assert_same_values(a: dict, b: dict, links, features=FEATURES) -> None:
    diff = [
        (link, f, a[link][f], b[link][f])
        for link in links
        for f in features
        if not same(a[link][f], b[link][f])
    ]
    assert not diff, f"values differ (link, feature, before, after): {diff[:8]}"


def branch_links(case: Case, item_links) -> list[int]:
    """Which branches (0, 1) an item has links within (both ends in the branch)."""
    return sorted(
        {
            k
            for s, t in item_links
            for k, nodes in enumerate(case.branches)
            if s in nodes and t in nodes
        }
    )


def statuses_at(status: dict, node: int) -> list[str]:
    """link_status entries about the incoming link(s) of a node: keyed by the node,
    or by (source, target) links into it (a per-link status)."""
    return [
        value
        for key, value in status.items()
        if key == node or (isinstance(key, tuple) and len(key) == 2 and key[1] == node)
    ]


def node_parent_links(tracks: Tracks, node: int) -> set[tuple[int, int]]:
    return {(int(p), node) for p in tracks.predecessors(node)}


def zigzag(case: Case, nodes, amplitude: float = 7.0) -> dict:
    """Positions of these nodes moved back and forth along x."""
    result = {}
    for i, node in enumerate(sorted(nodes)):
        *rest, x = case.positions[node]
        result[node] = (*rest, x + (amplitude if i % 2 else 0.0))
    return result


case_params = pytest.mark.parametrize(
    ("kind", "n_space"), [(k, d) for k in CASES for d in DIMS]
)

# =================================================================== scoring


@case_params
def test_load_and_score_tracks_with_a_merge(kind, n_space):
    """Tracks with a merge load, snapshot and score without errors, with every
    score switched on and off; every list option lists each link at most once."""
    case = make_case(kind, n_space)
    tracks = make_tracks(case)
    snapshot = TracksSnapshot.from_tracks(tracks)
    assert {tuple(e) for e in snapshot.edges.tolist()} == set(case.edges)
    for settings in (
        ScoreSettings(),
        ScoreSettings(window=1, min_reference=1, neighbour=20.0),
        ScoreSettings(step=False, size=False, swap=False),
    ):
        scores = compute_link_scores(snapshot, settings)
        assert len(scores) == len(case.edges)
        for key, values in scores.values.items():
            assert len(values) == len(case.edges), key
            assert not np.isinf(np.asarray(values, dtype=float)).any(), key
        for feature in (*LIST_FEATURES, SWAP):
            items = review_items(snapshot, scores, feature, LOW)
            listed = [link for item in items for link in item.links]
            if feature != SWAP:  # a swap item shows links shared with other pairs
                assert len(listed) == len(set(listed)), feature
            assert set(listed) <= set(case.edges), feature


@case_params
def test_write_scores_keeps_each_merge_link(kind, n_space):
    """Writing the scores to tracks with a merge: each merge link keeps its own
    edge values, and the merge node's qc_in_* come from one of its original links,
    not a mix of both."""
    case = make_case(kind, n_space)
    tracks = make_tracks(case)
    snapshot = TracksSnapshot.from_tracks(tracks)
    scores = compute_link_scores(snapshot)
    set_baseline(tracks, snapshot)
    write_link_scores(tracks, scores)
    values = by_link(scores)
    for link in case.merge_links:
        for f in FEATURES:
            assert same(float(tracks.get_edge_attr(link, f)), values[link][f]), (
                link,
                f,
            )
    # qc_in_* only for NODE_FEATURES (classifier-only features are edge attributes)
    qc_in = {
        f: float(tracks.get_node_attr(case.merge_node, node_key(f)))
        for f in NODE_FEATURES
    }
    matching = [
        link
        for link in case.merge_links
        if all(same(qc_in[f], values[link][f]) for f in NODE_FEATURES)
    ]
    all_nan = all(math.isnan(v) for v in qc_in.values())
    assert matching or all_nan, qc_in


@pytest.mark.parametrize("style", STYLES)
@case_params
def test_scores_do_not_depend_on_row_or_edge_order(kind, n_space, style):
    """The same tracks with the node rows and links in another order: the same
    values for every link, and the same swap items."""
    case = make_case(kind, n_space)
    base = make_snapshot(case, style)
    settings = ScoreSettings(neighbour=2.0)
    expected = by_link(compute_link_scores(base, settings))
    expected_swaps = _swap_items(base, compute_link_scores(base, settings))
    for seed in range(8):
        snapshot = make_snapshot(case, style, seed=seed)
        scores = compute_link_scores(snapshot, settings)
        assert_same_values(expected, by_link(scores), case.edges)
        assert _swap_items(snapshot, scores) == expected_swaps, seed


def _swap_items(snapshot, scores) -> set:
    return {
        (frozenset(item.links), item.time_range, round(item.score, 9))
        for item in review_items(snapshot, scores, SWAP, LOW)
    }


@pytest.mark.parametrize("style", STYLES)
@case_params
def test_merge_links_have_no_size_ratio(kind, n_space, style):
    """A merge link compares the merged node with one of its parents: no size
    ratio (NaN), and so no size z-score either. Other links have one."""
    case = make_case(kind, n_space)
    values = by_link(compute_link_scores(make_snapshot(case, style)))
    for link in case.merge_links:
        assert math.isnan(values[link][SIZE_RATIO]), link
        assert math.isnan(values[link][SIZE_Z]), link
    others = [link for link in case.edges if link[1] != case.merge_node]
    assert all(np.isfinite(values[link][SIZE_RATIO]) for link in others)


@pytest.mark.parametrize("style", STYLES)
@case_params
def test_merge_links_are_not_compared_for_swap(kind, n_space, style):
    """Both parents of a merge link to the same node, so swapping makes no sense:
    merge links get no qc_swap above 0 and are in no swap item."""
    case = make_case(kind, n_space)
    snapshot = make_snapshot(case, style)
    scores = compute_link_scores(snapshot, ScoreSettings(neighbour=2.0))
    values = by_link(scores)
    # the parents of the merge are neighbours: without the merge they would be paired
    assert any(v[SWAP] > 0 for v in values.values())
    for link in case.merge_links:
        assert not values[link][SWAP] > 0, link
    for item in review_items(snapshot, scores, SWAP, LOW):
        assert not set(item.links) & set(case.merge_links), item.links


#: qc_score of the segment's own z-scores only: the relative step z-score, part of
#: qc_score by default since 2026-12-10, subtracts the local drift, i.e. the motion
#: of the neighbouring cells, so it rightly changes when another cell moves.
SEGMENT_Z = ScoreSettings(combine=(STEP_Z, SIZE_Z))


@pytest.mark.parametrize("style", STYLES)
@case_params
def test_merge_link_step_z_ignores_the_motion_after_the_merge(kind, n_space, style):
    """The step z-score of a merge link is not computed against the merged
    segment's later links: moving the nodes after the merge node does not change
    it (nor any other score of links that end at or before the merge node)."""
    case = make_case(kind, n_space)
    base = by_link(compute_link_scores(make_snapshot(case, style), SEGMENT_Z))
    moved_snapshot = make_snapshot(case, style, positions=zigzag(case, case.after))
    moved = by_link(compute_link_scores(moved_snapshot, SEGMENT_Z))
    before_merge = [link for link in case.edges if link[1] not in case.after]
    assert_same_values(base, moved, before_merge, (STEP, STEP_Z, SIZE_Z, SCORE))


@pytest.mark.parametrize("style", STYLES)
@case_params
def test_steps_after_a_merge_ignore_the_merge_links(kind, n_space, style):
    """The z-scores of the links after a merge do not depend on how long the merge
    links are: moving both parent branches sideways (the merge node and later nodes
    stay) changes only the scores of links before the merge node. A window of one
    link on each side, so that a single neighbour counts."""
    case = make_case(kind, n_space)
    settings = ScoreSettings(window=1, min_reference=2)
    base = by_link(compute_link_scores(make_snapshot(case, style), settings))
    shifted = {}
    for k, branch in enumerate(case.branches):
        for node in branch:
            *rest, y, x = case.positions[node]
            shifted[node] = (*rest, y + (9.0 if k == 0 else -9.0), x)
    moved_snapshot = make_snapshot(case, style, positions=shifted)
    moved = by_link(compute_link_scores(moved_snapshot, settings))
    after_merge = [link for link in case.edges if link[0] in case.after]
    after_merge.append((case.merge_node, min(case.after)))
    assert_same_values(base, moved, after_merge, (STEP, STEP_Z, SIZE_Z, SCORE))


@pytest.mark.parametrize(
    "style",
    [
        "tracks",
        "split",
    ],
)
@case_params
def test_branch_scores_ignore_the_other_branch(kind, n_space, style):
    """The two cells that merge are scored independently: moving one cell before
    the merge (not its last node) does not change any score of the other cell's
    links, its merge link included."""
    case = make_case(kind, n_space)
    base = by_link(compute_link_scores(make_snapshot(case, style), SEGMENT_Z))
    for k, branch in enumerate(case.branches):
        last = max(branch)
        moved_snapshot = make_snapshot(
            case, style, positions=zigzag(case, branch - {last})
        )
        moved = by_link(compute_link_scores(moved_snapshot, SEGMENT_Z))
        other = case.branches[1 - k]
        links = [(s, t) for s, t in case.edges if s in other]
        assert_same_values(base, moved, links, (STEP, STEP_Z, SIZE_Z, SCORE))


# =================================================================== review list


@pytest.mark.parametrize("feature", LIST_FEATURES)
@pytest.mark.parametrize(
    "style",
    [
        "tracks",
        "split",
    ],
)
@case_params
def test_review_items_never_mix_the_two_cells(kind, n_space, style, feature):
    """An item never holds links of both cells that merge (both merge links in one
    item is fine: they are about the same merge node)."""
    case = make_case(kind, n_space)
    snapshot = make_snapshot(case, style)
    items = review_items(snapshot, compute_link_scores(snapshot), feature, LOW)
    assert items
    for item in items:
        assert len(branch_links(case, item.links)) <= 1, item.links


# =================================================================== baseline and status


@pytest.mark.parametrize(
    "order",
    [
        "graph",
        "reversed",
    ],
)
@case_params
def test_baseline_of_a_merge_is_kept_when_nothing_changed(kind, n_space, order):
    """set_baseline from a snapshot of the tracks (its links in the graph's order or
    reversed): without an edit, nothing counts as changed or new (every link is
    kept; a merge node may instead be reported as explicitly unrecorded)."""
    case = make_case(kind, n_space)
    tracks = make_tracks(case)
    snapshot = TracksSnapshot.from_tracks(tracks)
    if order == "reversed":
        snapshot = TracksSnapshot.from_arrays(
            node_ids=snapshot.node_ids[::-1],
            times=snapshot.times[::-1],
            positions=snapshot.positions[::-1],
            track_ids=snapshot.track_ids[::-1],
            edges=snapshot.edges[::-1],
            sizes=None if snapshot.sizes is None else snapshot.sizes[::-1],
        )
    assert set_baseline(tracks, snapshot)
    status = link_status(tracks)
    assert status
    false = {k: v for k, v in status.items() if v in (CHANGED, NEW)}
    assert not false, false
    others = {k: v for k, v in status.items() if k != case.merge_node}
    assert set(others.values()) == {KEPT}


@pytest.mark.parametrize("which", [0, 1])
@case_params
def test_deleting_either_merge_link_is_a_change(kind, n_space, which):
    """Deleting either incoming link of a merge counts as a change of the original
    links (whichever parent a single-valued baseline would record); after undo
    nothing counts as changed."""
    case = make_case(kind, n_space)
    tracks = make_tracks(case)
    assert set_baseline(tracks, TracksSnapshot.from_tracks(tracks))
    link = case.merge_links[which]
    UserDeleteEdge(tracks, link)
    found = statuses_at(link_status(tracks), case.merge_node)
    assert found, "no status for the merge node's links"
    assert any(v != KEPT for v in found), found
    assert tracks.undo()
    assert node_parent_links(tracks, case.merge_node) == set(case.merge_links)
    found = statuses_at(link_status(tracks), case.merge_node)
    assert found
    assert not set(found) & {CHANGED, NEW}, found


@pytest.mark.parametrize("which", [0, 1])
@case_params
def test_replacing_a_merge_parent_is_never_kept(kind, n_space, which):
    """One parent of a merge is replaced by another node of the same frame (an
    unrelated cell): the merge node still has two parents, but not the original
    ones, so its links are not reported as all kept."""
    from funtracks.actions import AddEdge

    case = make_case(kind, n_space)
    tracks = make_tracks(case)
    assert set_baseline(tracks, TracksSnapshot.from_tracks(tracks))
    removed = case.merge_links[which]
    t = case.times[removed[0]]
    other_cell = case.nodes[-1]  # the unrelated cell C has the highest ids
    newcomer = next(
        n
        for n in case.nodes
        if case.times[n] == t
        and n not in case.branches[0] | case.branches[1]
        and case.split_track_ids[n] == case.split_track_ids[other_cell]
    )
    UserDeleteEdge(tracks, removed)
    # funtracks 2.2.1's UserAddEdge refuses a second parent; the basic action adds it
    tracks.action_history.add_new_action(AddEdge(tracks, (newcomer, case.merge_node)))
    assert len(node_parent_links(tracks, case.merge_node)) == 2
    found = statuses_at(link_status(tracks), case.merge_node)
    assert found, "no status for the merge node's links"
    assert set(found) != {KEPT}, found


# =================================================================== Proofreading tab


_SESSIONS: list = []


@pytest.fixture
def _close_sessions(qtbot):
    yield
    for session in _SESSIONS:
        session.close()
        qtbot.waitUntil(lambda s=session: not s.running, timeout=10_000)
    _SESSIONS.clear()


def _make_widget(make_napari_viewer, qtbot, tracks: Tracks):
    """The Proofreading tab on tracks (live re-scoring off), voxel size 1."""
    from napari_track_edit.application_menus.proofreading_session import SCORE_INFO
    from napari_track_edit.application_menus.proofreading_widget import (
        ProofreadingWidget,
    )
    from napari_track_edit.data_views.views_coordinator.tracks_viewer import (
        TracksViewer,
    )

    viewer = make_napari_viewer()
    TracksViewer.get_instance(viewer).update_tracks(tracks, name="merge")
    widget = ProofreadingWidget(viewer)
    _SESSIONS.append(widget.session)
    widget.live.setChecked(False)
    qtbot.addWidget(widget)
    session = widget.session
    for i in range(3):  # z, y, x of the entered voxel size
        session.set_voxel(i, 1.0)
    for key in SCORE_INFO:
        session.set_threshold(key, LOW)
    return widget


def _run(widget, qtbot) -> None:
    widget.run()
    qtbot.waitUntil(lambda: not widget.running, timeout=20_000)
    qtbot.wait(5)


def _lists(widget):
    """(option, items, status) for every "List by" option, at the lowest
    threshold."""
    result = []
    combo = widget.review_by
    for index in range(combo.count()):
        combo.setCurrentIndex(index)
        widget.refresh_status()
        result.append(
            (combo.currentData(), list(widget.model.items), list(widget.model.status))
        )
    return result


def _assert_status_matches_links(widget, tracks: Tracks) -> list[tuple]:
    """Every item of every option: "link changed" exactly when one of its links no
    longer exists. Returns (option, links, status) of every item."""
    graph = tracks.graph_solution
    seen = []
    wrong = []
    for key, items, status in _lists(widget):
        for item, text in zip(items, status, strict=True):
            gone = not all(graph.has_edge(s, t) for s, t in item.links)
            seen.append((key, item.links, text))
            if gone != (text == LINK_CHANGED):
                wrong.append((key, item.links, text))
    assert not wrong, f"items with a wrong status (option, links, status): {wrong}"
    return seen


@pytest.mark.usefixtures("_close_sessions")
@pytest.mark.parametrize("kind", CASES)
def test_existing_merge_links_never_show_link_changed(make_napari_viewer, qtbot, kind):
    """After scoring tracks with a merge, no item of any list option is "link
    changed": both merge links exist."""
    tracks = make_tracks(make_case(kind, 2))
    widget = _make_widget(make_napari_viewer, qtbot, tracks)
    _run(widget, qtbot)
    seen = _assert_status_matches_links(widget, tracks)
    assert any(set(links) & set(make_case(kind, 2).merge_links) for _, links, _ in seen)


@pytest.mark.usefixtures("_close_sessions")
@pytest.mark.parametrize("which", [0, 1])
@pytest.mark.parametrize("kind", CASES)
def test_deleting_a_merge_link_shows_link_changed(
    make_napari_viewer, qtbot, kind, which
):
    """Deleting either incoming link of a merge: every item holding it is "link
    changed", and no item whose links all exist."""
    widget, tracks, link = _score_and_delete(make_napari_viewer, qtbot, kind, which)
    graph = tracks.graph_solution
    holding = []
    other_wrong = []
    for key, items, status in _lists(widget):
        for item, text in zip(items, status, strict=True):
            if link in item.links:
                holding.append((key, text))
            elif all(graph.has_edge(s, t) for s, t in item.links) and (
                text == LINK_CHANGED
            ):
                other_wrong.append((key, item.links))
    assert holding, "the merge link is in no list"
    assert all(text == LINK_CHANGED for _, text in holding), holding
    assert not other_wrong, other_wrong


@pytest.mark.usefixtures("_close_sessions")
@pytest.mark.parametrize("which", [0, 1])
@pytest.mark.parametrize("kind", CASES)
def test_undoing_a_merge_link_deletion_reopens_its_items(
    make_napari_viewer, qtbot, kind, which
):
    """Delete either incoming link of a merge, then undo: both links exist again
    and no item is "link changed"."""
    case = make_case(kind, 2)
    widget, tracks, _link = _score_and_delete(make_napari_viewer, qtbot, kind, which)
    assert tracks.undo()
    qtbot.wait(20)
    assert node_parent_links(tracks, case.merge_node) == set(case.merge_links)
    _assert_status_matches_links(widget, tracks)


def _score_and_delete(make_napari_viewer, qtbot, kind: str, which: int):
    """Score 2D tracks of the case in the Proofreading tab, then delete one of the
    merge links (UserDeleteEdge, as the editing tools do)."""
    case = make_case(kind, 2)
    tracks = make_tracks(case)
    widget = _make_widget(make_napari_viewer, qtbot, tracks)
    _run(widget, qtbot)
    link = case.merge_links[which]
    UserDeleteEdge(tracks, link)
    qtbot.wait(20)  # the deferred status refresh
    assert not tracks.graph_solution.has_edge(*link)
    return widget, tracks, link


@pytest.mark.usefixtures("_close_sessions")
@pytest.mark.parametrize("kind", CASES)
def test_adding_a_merge_keeps_the_original_link_open(make_napari_viewer, qtbot, kind):
    """Tracks without the second merge link are scored; then the link is added (a
    merge made by hand). The original link into the merge node still exists, so its
    item is not "link changed"."""
    from funtracks.actions import AddEdge

    case = make_case(kind, 2)
    added = case.merge_links[1]
    tracks = make_tracks(case, without=(added,))
    widget = _make_widget(make_napari_viewer, qtbot, tracks)
    _run(widget, qtbot)
    # funtracks 2.2.1's UserAddEdge refuses a second parent; the basic action adds it
    tracks.action_history.add_new_action(AddEdge(tracks, added))
    tracks.refresh.emit()
    qtbot.wait(20)
    assert node_parent_links(tracks, case.merge_node) == set(case.merge_links)
    seen = _assert_status_matches_links(widget, tracks)
    assert any(case.merge_links[0] in links for _, links, _ in seen)


# =================================================================== the full app


@contextlib.contextmanager
def _no_qt_exceptions(qtbot):
    with qtbot.capture_exceptions() as exceptions:
        yield exceptions
    assert not exceptions, "Exceptions in Qt slots:\n" + "\n".join(
        "".join(traceback.format_exception(*e)) for e in exceptions
    )


@pytest.mark.parametrize("n_space", DIMS)
def test_full_app_journey_on_tracks_with_a_merge(make_napari_viewer, qtbot, n_space):
    """The whole app with merge tracks loaded: Score all links, browse every "List
    by" option (Show, Skip, Previous, click every row), "Links correct", delete and
    undo/redo each merge link with live re-scoring. No exception in any Qt slot;
    the item of a deleted merge link is "link changed"."""
    from qtpy.QtCore import Qt

    from napari_track_edit.application_menus import StartupWidget
    from napari_track_edit.application_menus.proofreading_session import (
        ProofreadingSession,
    )
    from napari_track_edit.application_menus.proofreading_widget import (
        ProofreadingWidget,
    )
    from napari_track_edit.data_views.views_coordinator.tracks_viewer import (
        TracksViewer,
    )

    case = make_case("diamond" if n_space == 3 else "merge", n_space)
    tracks = make_tracks(case)
    viewer = make_napari_viewer(show=True)
    session = None
    try:
        with _no_qt_exceptions(qtbot):
            StartupWidget(viewer, mode="all")
            qtbot.wait(20)
            tv = TracksViewer.get_instance(viewer)
            session = ProofreadingSession.get_instance(viewer)
            tv.tracks_list.add_tracks(tracks, "merge")
            qtbot.wait(10)
            assert tv.tracks is tracks
            pr = viewer.window._qt_window.findChild(ProofreadingWidget)
            assert pr is not None

            def idle() -> bool:
                timer = getattr(session, "_rescore_timer", None)
                return not session.running and not (timer and timer.isActive())

            def wait_idle() -> None:
                qtbot.waitUntil(idle, timeout=60_000)
                qtbot.wait(10)

            qtbot.mouseClick(pr.run_button, Qt.LeftButton)
            wait_idle()
            assert session.scores is not None
            assert len(session.scores) == len(case.edges)

            combo = pr.review_by
            for index in range(combo.count()):
                combo.setCurrentIndex(index)
                qtbot.wait(5)
                for button in (pr.show_button, pr.skip_button, pr.previous_button):
                    if button.isEnabled():
                        qtbot.mouseClick(button, Qt.LeftButton)
                for row in range(pr.model.rowCount()):
                    pr.table.selectRow(row)
                    qtbot.wait(1)
                if pr.correct_button.isEnabled():
                    qtbot.mouseClick(pr.correct_button, Qt.LeftButton)
                qtbot.wait(5)

            # list every link by step length, then delete each merge link
            session.set_threshold(STEP, LOW)
            combo.setCurrentIndex(combo.findData(STEP))
            qtbot.wait(5)
            for link in case.merge_links:
                rows = [
                    r for r, item in enumerate(pr.model.items) if link in item.links
                ]
                assert rows, f"{link} is not listed by step length"
                pr.table.selectRow(rows[0])
                qtbot.wait(5)
                UserDeleteEdge(tracks, link)
                wait_idle()
                assert not tracks.graph_solution.has_edge(*link)
                holding = [
                    status
                    for item, status in zip(
                        pr.model.items, pr.model.status, strict=True
                    )
                    if link in item.links
                ]
                assert holding, f"the item of {link} left the list"
                assert set(holding) == {LINK_CHANGED}, holding
                tv.undo()
                wait_idle()
                assert tracks.graph_solution.has_edge(*link)
                tv.redo()
                wait_idle()
                tv.undo()
                wait_idle()
                assert node_parent_links(tracks, case.merge_node) == set(
                    case.merge_links
                )
            # browse once more after the edits
            for index in range(combo.count()):
                combo.setCurrentIndex(index)
                qtbot.wait(5)
                if pr.skip_button.isEnabled():
                    qtbot.mouseClick(pr.skip_button, Qt.LeftButton)
    finally:
        if session is not None:
            session.close()
            qtbot.waitUntil(lambda: not session.running, timeout=60_000)
