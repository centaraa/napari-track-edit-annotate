"""QA round 2: tests for branches of the proofreading package (no Qt) that the other
test files leave out: empty and degenerate inputs, scores aligned in another edge
order, re-used node ids in compare, switched-off scores, and node-level items.

Nucleus diameter = the snapshot's default (10) unless said otherwise.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from napari_track_edit.proofreading import (
    LinkScores,
    ScoreSettings,
    TracksSnapshot,
    compute_link_scores,
    review_items,
)
from napari_track_edit.proofreading import compare as compare_module
from napari_track_edit.proofreading.compare import (
    ADDED,
    DELETED,
    KEPT,
    REMOVED,
    CompareError,
    Comparison,
    compare,
    reviewed_nodes,
)
from napari_track_edit.proofreading.divisions import (
    CASCADE,
    DIV_SEP_MIN,
    DIV_SIZE_SUM,
    division_events,
    short_cascades,
)
from napari_track_edit.proofreading.lifecycle import (
    END,
    START,
    starts_and_ends,
    still_open,
)
from napari_track_edit.proofreading.review import (
    LIFECYCLE,
    MISSED_DIVISION,
    SEGMENT_KIND,
    SUSPICIOUS,
    ReviewSettings,
    exceeds,
    segment_size_items,
)
from napari_track_edit.proofreading.scores import (
    AMBIGUITY,
    SIZE_RATIO,
    STEP,
    TRACK_SIZE,
)

D = 10.0


def _snap(ids, times, pos, edges=(), sizes=None, tracks=None, **kwargs):
    ids = list(ids)
    return TracksSnapshot.from_arrays(
        ids,
        times,
        np.asarray(pos, dtype=float),
        ids if tracks is None else tracks,
        edges,
        has_scale=True,
        sizes=None if sizes is None else np.asarray(sizes, dtype=float),
        default_diameter=kwargs.pop("default_diameter", D),
        **kwargs,
    )


def _empty(n_space: int = 2) -> TracksSnapshot:
    return _snap([], [], np.zeros((0, n_space)), sizes=np.zeros(0))


def _background(n_tracks: int = 6, n_frames: int = 6, spacing: float = 30.0):
    """Straight tracks of size-100 nuclei, far apart: (ids, times, pos, edges,
    sizes) lists to extend."""
    ids, times, pos, edges, sizes = [], [], [], [], []
    for k in range(n_tracks):
        for t in range(n_frames):
            node = 1000 + 100 * k + t
            ids.append(node)
            times.append(t)
            pos.append((k * spacing, 0.0))
            sizes.append(100.0)
            if t:
                edges.append((node - 1, node))
    return ids, times, pos, edges, sizes


# ---------------------------------------------------------------- empty inputs


@pytest.mark.parametrize(
    ("feature", "threshold"),
    [
        (STEP, 1.0),
        (TRACK_SIZE, 1.5),
        (SUSPICIOUS, 2.0),
        (MISSED_DIVISION, -0.5),
        (LIFECYCLE, 5.0),
        (CASCADE, 5.0),
        (DIV_SEP_MIN, 0.75),
    ],
)
def test_lists_of_an_empty_snapshot_are_empty(feature, threshold):
    snap = _empty()
    scores = compute_link_scores(snap)
    assert len(scores) == 0
    assert review_items(snap, scores, feature, threshold) == []


def test_empty_snapshot_derived_arrays():
    snap = _empty(3)
    assert snap.segment_ids.shape == (0,)
    assert snap.link_segments.shape == (0,)
    assert snap.parent_row.shape == (0,)
    assert snap.link_kinds.shape == (0,)
    assert len(division_events(snap)) == 0
    assert short_cascades(snap) == []
    assert len(starts_and_ends(snap)) == 0
    assert still_open(snap, [1, 2], ["start", "end"]).tolist() == [False, False]


def test_exceeds_rejects_an_unknown_direction():
    with pytest.raises(ValueError, match="unknown direction"):
        exceeds(np.array([1.0]), 0.5, "sideways")


# ---------------------------------------------------------------- snapshot


def test_link_kind_of_a_division_into_a_merge():
    """A link out of a dividing node into a merge node is a DIVISION (documented),
    and the merge node has no single parent."""
    from napari_track_edit.proofreading.snapshot import CONTINUATION, DIVISION, MERGE

    # 1 divides into 2 and 3; 3 and 4 both link into 5 (merge)
    snap = _snap(
        [1, 2, 3, 4, 5],
        [0, 1, 1, 1, 2],
        [(0, 0), (0, 5), (0, 15), (0, 30), (0, 20)],
        [(1, 2), (1, 3), (3, 5), (4, 5)],
    )
    kinds = dict(
        zip(map(tuple, snap.edges.tolist()), snap.link_kinds.tolist(), strict=True)
    )
    assert kinds[(1, 2)] == DIVISION
    assert kinds[(1, 3)] == DIVISION
    assert kinds[(3, 5)] == MERGE
    assert kinds[(4, 5)] == MERGE
    assert CONTINUATION not in kinds.values()
    rows = {int(n): r for r, n in enumerate(snap.node_ids)}
    assert snap.parent_row[rows[5]] == -1
    assert snap.n_parents[rows[5]] == 2
    # the merge links end their sources' segments; the merge node starts its own
    segments = dict(
        zip(map(tuple, snap.edges.tolist()), snap.link_segments.tolist(), strict=True)
    )
    assert segments[(3, 5)] == snap.segment_ids[rows[3]] == 3
    assert segments[(4, 5)] == 4
    assert snap.segment_ids[rows[5]] == 5


# ---------------------------------------------------------------- review lists


def _division_scene():
    """Background tracks plus mother 1-2-3 (frames 0-2) dividing into 4 and 5 in
    frame 3, 2 px apart (0.2 D), daughter sizes summing to 4x the mother."""
    ids, times, pos, edges, sizes = _background()
    ids += [1, 2, 3, 4, 5]
    times += [0, 1, 2, 3, 3]
    pos += [(300, 300), (300, 300), (300, 300), (299, 300), (301, 300)]
    edges += [(1, 2), (2, 3), (3, 4), (3, 5)]
    sizes += [100, 100, 100, 200, 200]
    return ids, times, pos, edges, sizes


def test_suspicious_divisions_with_scores_in_another_edge_order():
    """The lists built from several scores look each score up by (source, target)
    when the scores' edges are not in the snapshot's order (_aligned)."""
    ids, times, pos, edges, sizes = _division_scene()
    snap = _snap(ids, times, pos, edges, sizes)
    scores = compute_link_scores(snap)
    expected = review_items(snap, scores, SUSPICIOUS, 2.0)
    assert len(expected) == 1
    order = np.random.default_rng(3).permutation(len(scores.edges))
    shuffled = LinkScores(
        edges=scores.edges[order],
        values={k: np.asarray(v)[order] for k, v in scores.values.items()},
        swap_pairs=scores.swap_pairs,
        segment_sizes=scores.segment_sizes,
    )
    got = review_items(snap, shuffled, SUSPICIOUS, 2.0)
    assert got == expected
    item = got[0]
    assert item.links == ((3, 4), (3, 5))
    # both rules fired: 0.2 diameters apart and log2(400 / 100) = 2
    assert "0.20 × diameter apart" in item.note
    assert "log2 +2.00" in item.note
    # score = 2 rules + the largest ratio (0.75 / 0.2 = 3.75; 2 / 0.8 = 2.5)
    assert item.score == pytest.approx(2 + 0.75 / 0.2)


def test_suspicious_division_without_division_features_is_not_listed():
    """Division features switched off: only the ambiguity rule can fire."""
    ids, times, pos, edges, sizes = _division_scene()
    snap = _snap(ids, times, pos, edges, sizes)
    scores = compute_link_scores(snap, ScoreSettings(divisions=False))
    assert np.isnan(scores.values[DIV_SEP_MIN]).all()
    assert np.isnan(scores.values[DIV_SIZE_SUM]).all()
    items = review_items(snap, scores, SUSPICIOUS, 2.0)
    for item in items:
        assert "ambiguity" in item.note
        assert "apart" not in item.note


def test_missed_division_with_scores_in_another_edge_order():
    """A shrinking link next to a track start, scores in reversed edge order."""
    ids, times, pos, edges, sizes = _background()
    # 1-2-3 shrinks from 100 to 40 at 3 (frame 2); a start 9 appears 3 px from 3
    ids += [1, 2, 3, 9]
    times += [0, 1, 2, 2]
    pos += [(300, 300), (300, 300), (300, 300), (303, 300)]
    edges += [(1, 2), (2, 3)]
    sizes += [100, 100, 40, 50]
    snap = _snap(ids, times, pos, edges, sizes)
    scores = compute_link_scores(snap)
    reverse = slice(None, None, -1)
    reversed_scores = LinkScores(
        edges=scores.edges[reverse],
        values={k: np.asarray(v)[reverse] for k, v in scores.values.items()},
    )
    items = review_items(snap, reversed_scores, MISSED_DIVISION, -0.5)
    assert [i.links for i in items] == [((2, 3),)]
    assert items[0].context_nodes == (9,)
    assert items[0].score == pytest.approx(np.log2(40 / 100))
    assert "9 (t+0, 0.3 × diameter)" in items[0].note
    assert items == review_items(snap, scores, MISSED_DIVISION, -0.5)


def test_segment_size_list_is_empty_when_the_score_is_off():
    ids, times, pos, edges, sizes = _background()
    ids += [1, 2, 3]
    times += [1, 2, 3]
    pos += [(300, 300)] * 3
    edges += [(1, 2), (2, 3)]
    sizes += [10, 10, 10]  # a fragment: log2(10/100) = -3.3
    snap = _snap(ids, times, pos, edges, sizes)
    on = compute_link_scores(snap)
    assert [i.links for i in review_items(snap, on, TRACK_SIZE, 1.5)] == [
        ((1, 2), (2, 3))
    ]
    off = compute_link_scores(snap, ScoreSettings(segment_size=False))
    assert off.segment_sizes is None
    assert segment_size_items(snap, off, 1.5) == []
    assert review_items(snap, off, TRACK_SIZE, 1.5) == []


def test_segment_size_recomputed_for_another_snapshot():
    """Scores of an older snapshot (other segments): the segment sizes are computed
    again for the snapshot listed."""
    ids, times, pos, edges, sizes = _background()
    ids += [1, 2, 3]
    times += [1, 2, 3]
    pos += [(300, 300)] * 3
    sizes += [10, 10, 10]
    old = _snap(ids, times, pos, [*edges, (1, 2)], sizes)
    new = _snap(ids, times, pos, [*edges, (1, 2), (2, 3)], sizes)
    scores_old = compute_link_scores(old)
    items = segment_size_items(new, scores_old, 1.5)
    assert [i.links for i in items] == [((1, 2), (2, 3))]


def test_segment_of_one_dividing_root_is_a_node_item():
    """A root that divides in the next frame is a segment of one node without
    links of its own (its links belong to the daughters' segments): its item is
    a node-level item although the node has links (see the GUI test of its
    status in test_qa2_coverage_gui.py)."""
    ids, times, pos, edges, sizes = _background()
    ids += [90, 91, 92]
    times += [2, 3, 3]
    pos += [(300, 300), (300, 290), (300, 310)]
    edges += [(90, 91), (90, 92)]
    sizes += [1000, 100, 100]
    snap = _snap(ids, times, pos, edges, sizes)
    items = review_items(snap, compute_link_scores(snap), TRACK_SIZE, 1.5)
    assert len(items) == 1
    item = items[0]
    assert (item.node, item.kind, item.links) == (90, SEGMENT_KIND, ())
    assert item.score == pytest.approx(np.log2(10))
    assert item.review_nodes == (90,)
    assert item.units == (("node", 90, SEGMENT_KIND),)


def test_lifecycle_border_in_yx_only():
    """3D: a thin z extent is left out anyway; with border_yx_only a start close
    to the z faces of a thick stack is listed too."""
    ids, times, pos, edges = [], [], [], []
    # four corner tracks over frames 0-9 spanning y, x 0..100 and z 0..100
    for k, (z, y, x) in enumerate(
        [(0, 0, 0), (100, 0, 100), (0, 100, 0), (100, 100, 100)]
    ):
        for t in range(10):
            node = 1000 + 100 * k + t
            ids.append(node)
            times.append(t)
            pos.append((z, y, x))
            if t:
                edges.append((node - 1, node))
    # a start in frame 4 at z = 5 (0.5 D from the z face), centre in y and x
    for t in range(4, 10):
        ids.append(t)
        times.append(t)
        pos.append((5, 50, 50))
        if t > 4:
            edges.append((t - 1, t))
    snap = _snap(ids, times, pos, edges)
    all_axes = review_items(snap, None, LIFECYCLE, 5.0)
    assert all_axes == []
    yx = review_items(
        snap, None, LIFECYCLE, 5.0, settings=ReviewSettings(border_yx_only=True)
    )
    assert [(i.node, i.kind) for i in yx] == [(4, "start")]
    assert yx[0].time_range == (1, 4)
    assert "× diameter from the border" in yx[0].note


def test_still_open_with_codes_and_a_node_that_is_both():
    """A one-node segment is both a start and an end; START/END codes and names
    give the same result."""
    snap = _snap([1, 2, 3], [0, 1, 2], [(0, 0), (0, 0), (0, 0)], [(1, 2)])
    assert still_open(snap, [3, 3], [START, END]).tolist() == [True, True]
    assert still_open(snap, [3, 3], ["start", "end"]).tolist() == [True, True]
    assert still_open(snap, [2, 2], [START, END]).tolist() == [False, True]
    assert still_open(snap, [99], [START]).tolist() == [False]


# ---------------------------------------------------------------- compare


def _one_link(times=(0, 1)) -> TracksSnapshot:
    return _snap([1, 2], list(times), [(0, 0), (0, 1)], [(1, 2)], sizes=[100, 100])


def test_compare_with_an_empty_corrected_version():
    result = compare(_one_link(), _empty(), features=False)
    assert result.nodes["status"].tolist() == [DELETED, DELETED]
    assert result.links["status"].tolist() == [REMOVED]
    assert result.links["endpoint_deleted"].tolist() == [True]
    # nothing is in the (empty) frame range of the corrected version
    assert result.summary()["nodes_deleted"] == 0
    assert result.summary(in_frame_range=False)["nodes_deleted"] == 2


def test_compare_with_an_empty_original():
    try:
        result = compare(_empty(), _one_link(), features=False)
    except CompareError:
        return
    assert result.nodes["status"].tolist() == [ADDED, ADDED]
    assert result.links["status"].tolist() == [ADDED]


def test_compare_node_id_in_another_frame_gets_no_features_on_the_added_rows():
    """A node id in another frame of the corrected version, with features on: the
    removed link keeps its original features, the added link and node get none."""
    with pytest.warns(UserWarning, match="1 node ids are in different frames"):
        result = compare(_one_link(), _one_link(times=(0, 2)))
    nodes = result.nodes[["node_id", "t", "status"]].values.tolist()
    assert nodes == [[1, 0, KEPT], [2, 1, DELETED], [2, 2, ADDED]]
    links = result.links
    assert sorted(links["status"].tolist()) == [ADDED, REMOVED]
    removed = links[links["status"] == REMOVED].iloc[0]
    added = links[links["status"] == ADDED].iloc[0]
    assert removed["endpoint_deleted"]
    assert (removed["t_source"], removed["t_target"]) == (0, 1)
    assert (added["t_source"], added["t_target"]) == (0, 2)
    assert np.isfinite(removed["qc_step"])
    assert np.isnan(added["qc_step"])
    # the added node has no original features
    added_node = result.nodes[result.nodes["status"] == ADDED].iloc[0]
    assert np.isnan(added_node["in_step"])


def test_compare_summary_counts_an_empty_comparison():
    result = compare(_empty(), _empty(), features=False)
    assert isinstance(result, Comparison)
    assert set(result.summary().values()) == {0}


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, False),
        (np.float64("nan"), False),
        (" False ", False),
        ("none", False),
        ("yes", True),
        (np.True_, True),
        (np.False_, False),
        (np.int64(0), False),
    ],
)
def test_flag_values_of_numpy_types_and_padded_text(value, expected):
    assert compare_module._is_set(value) is expected


def test_float32_nan_flag_is_not_set():
    assert compare_module._is_set(np.float32("nan")) is False


def test_reviewed_nodes_of_a_snapshot_is_empty():
    assert reviewed_nodes(_one_link()).tolist() == []


def test_compare_explicit_flags_and_checked_by():
    """reviewed / corrected_flags given as ids: checked_by says which, and a flag
    on a deleted node does not count."""
    original = _snap(
        [1, 2, 3], [0, 1, 2], [(0, 0), (0, 1), (0, 2)], [(1, 2), (2, 3)],
        sizes=[100, 100, 100],
    )  # fmt: skip
    corrected = _snap([1, 2], [0, 1], [(0, 0), (0, 1)], [(1, 2)], sizes=[100, 100])
    result = compare(
        original, corrected, features=False, reviewed=[1, 2, 3], corrected_flags=[2, 3]
    )
    by = dict(zip(result.nodes["node_id"], result.nodes["checked_by"], strict=True))
    assert by == {1: "qc_reviewed", 2: "both", 3: ""}
    checked = dict(zip(result.nodes["node_id"], result.nodes["checked"], strict=True))
    assert checked == {1: True, 2: True, 3: False}
    summary = result.summary(in_frame_range=False)
    assert summary["checked_qc_reviewed"] == 2
    assert summary["checked_corrected"] == 1
    assert summary["checked_links_removed"] == 0


def test_relinked_and_unlinked_division_counts():
    """Removed division links: one daughter relinked to another mother, the other
    left without a parent."""
    # 1 divides into 2 and 3 (frame 1); 4 is a lone node in frame 0
    pos = [(0, 0), (0, -5), (0, 5), (0, 20)]
    original = _snap([1, 2, 3, 4], [0, 1, 1, 0], pos, [(1, 2), (1, 3)], sizes=[100] * 4)
    corrected = _snap([1, 2, 3, 4], [0, 1, 1, 0], pos, [(4, 3)], sizes=[100] * 4)
    result = compare(original, corrected, features=False)
    s = result.summary()
    assert s["relinked"] == 1
    assert s["relinked_division"] == 1
    assert s["unlinked"] == 1
    assert s["unlinked_division"] == 1
    assert s["division_removed"] == 1
    assert s["links_added"] == 1
    lk = result.links.set_index(["source", "target"])
    assert lk.loc[(1, 3), "relinked"]
    assert lk.loc[(1, 2), "unlinked"]
    assert lk.loc[(4, 3), "status"] == ADDED
    assert lk.loc[(1, 3), "kind_original"] == "division"


def test_fragments_merged_need_a_matching_growth():
    """A deleted fragment next to a node that grew by much more than it (beyond the
    tolerance) is not a merged fragment."""
    base_pos = [(0, 0), (0, 5)]
    original = _snap([1, 2], [0, 0], base_pos, sizes=[100, 20])
    grew_ok = _snap([1], [0], [(0, 0)], sizes=[118])
    grew_too_much = _snap([1], [0], [(0, 0)], sizes=[200])
    ok = compare(original, grew_ok, features=False)
    assert ok.nodes.set_index("node_id").loc[2, "fragment_merged"]
    assert ok.nodes.set_index("node_id").loc[2, "merged_into"] == 1
    too_much = compare(original, grew_too_much, features=False)
    assert not too_much.nodes.set_index("node_id").loc[2, "fragment_merged"]


def test_ambiguity_and_size_ratio_keys_join_the_link_table():
    """Every per-link score is joined with its own name; node columns get in_*."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = compare(_one_link(), _one_link())
    for key in (AMBIGUITY, SIZE_RATIO, STEP, TRACK_SIZE, "qc_skip"):
        assert key in result.links.columns
        assert "in_" + key.removeprefix("qc_") in result.nodes.columns


# ---------------------------------------------------------------- more branches


def test_suspicious_divisions_from_scores_without_division_features():
    """Scores lacking the division keys (e.g. made by an older version): those rules
    cannot fire, the ambiguity rule still can (_aligned gives NaN)."""
    ids, times, pos, edges, sizes = _division_scene()
    snap = _snap(ids, times, pos, edges, sizes)
    scores = compute_link_scores(snap)
    only_ambiguity = LinkScores(
        edges=scores.edges,
        values={AMBIGUITY: np.where(snap.n_children[snap.source_rows] >= 2, 4.0, 0)},
    )
    items = review_items(snap, only_ambiguity, SUSPICIOUS, 2.0)
    assert [i.links for i in items] == [((3, 4), (3, 5))]
    assert items[0].note == "link ambiguity 4.00 (above 3)"
    assert items[0].score == pytest.approx(1 + 4.0 / 3.0)


def test_segment_size_without_any_usable_size():
    """Sizes all unknown or 0: qc_track_size and qc_size_vs_segment are NaN, the
    list is empty, nothing raises."""
    ids, times, pos, edges, sizes = _background()
    snap = _snap(ids, times, pos, edges, [0.0] * len(ids))
    scores = compute_link_scores(snap)
    assert np.isnan(scores.values[TRACK_SIZE]).all()
    assert np.isnan(scores.values["qc_size_vs_segment"]).all()
    assert review_items(snap, scores, TRACK_SIZE, 0.0) == []
    snap_nan = _snap(ids, times, pos, edges, [np.nan] * len(ids))
    assert review_items(snap_nan, compute_link_scores(snap_nan), TRACK_SIZE, 0.0) == []


def test_link_status_of_a_merge_with_a_legacy_baseline():
    """qc_parent0 marks a merge node (several parents) but the tracks have no
    qc_parents0 column at all (a baseline from an older version): "unrecorded"
    while it still has several parents, "changed" once it has one."""
    from funtracks.data_model import Tracks
    from funtracks.utils.tracksdata_utils import create_empty_graph

    from napari_track_edit.proofreading import storage

    times = {1: 0, 2: 0, 3: 1, 4: 2}
    graph = create_empty_graph(node_attributes=["pos"], ndim=3)
    graph.bulk_add_nodes(
        nodes=[
            {"t": t, "pos": [float(n), float(n)], "solution": True}
            for n, t in times.items()
        ],
        indices=list(times),
    )
    graph.bulk_add_edges(
        [
            {"source_id": s, "target_id": t, "solution": True}
            for s, t in [(1, 3), (2, 3), (3, 4)]
        ]
    )
    graph._update_metadata(shape=(3, 20, 20))
    tracks = Tracks(graph=graph, ndim=3, time_attr="t")
    storage._add_feature(tracks, storage.PARENT0)
    tracks._set_nodes_attrs(
        [1, 2, 3, 4],
        {
            storage.PARENT0: [
                storage.NO_PARENT,
                storage.NO_PARENT,
                storage.SEVERAL_PARENTS,
                3,
            ]
        },
    )
    assert "qc_parents0" not in tracks.features
    status = storage.link_status(tracks)
    assert status == {
        1: storage.KEPT,
        2: storage.KEPT,
        3: storage.UNRECORDED,
        4: storage.KEPT,
    }
    tracks.graph_solution.remove_edge(2, 3)
    assert storage.link_status(tracks, [3]) == {3: storage.CHANGED}
