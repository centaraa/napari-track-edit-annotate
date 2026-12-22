"""Tests for napari_track_edit.proofreading.review: the review list."""

from __future__ import annotations

import numpy as np
import pytest

from napari_track_edit.proofreading import (
    FEATURES,
    LinkScores,
    ReviewItem,
    TracksSnapshot,
    review_items,
)
from napari_track_edit.proofreading.review import BOTH
from napari_track_edit.proofreading.scores import (
    AMBIGUITY,
    SCORE,
    SIZE_RATIO,
    STEP,
    STEP_Z,
    SWAP,
    SwapPairs,
)

# track 1: nodes 1-6 in frames 0-5; track 2: nodes 11-16 in frames 0-5
NODES = [1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16]
EDGES = [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6)]
EDGES += [(11, 12), (12, 13), (13, 14), (14, 15), (15, 16)]


def _snapshot() -> TracksSnapshot:
    return TracksSnapshot.from_arrays(
        node_ids=NODES,
        times=[0, 1, 2, 3, 4, 5] * 2,
        positions=np.zeros((12, 2)),
        track_ids=[1] * 6 + [2] * 6,
        edges=EDGES,
    )


def _scores(values: dict[tuple[int, int], float], feature: str = SCORE) -> LinkScores:
    """Scores of 0 for every link but the given ones; NaN for the other features."""
    column = np.array([values.get(edge, 0.0) for edge in EDGES])
    all_values = {f: np.full(len(EDGES), np.nan) for f in FEATURES}
    all_values[feature] = column
    return LinkScores(edges=np.array(EDGES), values=all_values)


SCORES = {(2, 3): 5.0, (3, 4): 4.0, (5, 6): 3.5, (12, 13): 10.0}


def test_items_grouped_and_sorted():
    items = review_items(_snapshot(), _scores(SCORES), SCORE, threshold=3.0)

    assert items == [
        ReviewItem(SCORE, 10.0, ((12, 13),), 2, (1, 2)),
        # links 2->3 and 3->4 follow each other: one item, its highest score
        ReviewItem(SCORE, 5.0, ((2, 3), (3, 4)), 1, (1, 3)),
        # 5->6 starts two frames after 3->4: an item of its own
        ReviewItem(SCORE, 3.5, ((5, 6),), 1, (4, 5)),
    ]


def test_item_nodes_and_targets():
    item = review_items(_snapshot(), _scores(SCORES), SCORE, threshold=3.0)[1]
    assert item.links == ((2, 3), (3, 4))
    assert item.nodes == (2, 3, 4)
    assert item.targets == (3, 4)
    assert item.time_range == (1, 3)
    assert item.track_id == 1


def test_threshold():
    snapshot, scores = _snapshot(), _scores(SCORES)
    # at least: a score equal to the threshold is in
    assert [i.score for i in review_items(snapshot, scores, SCORE, 4.0)] == [10, 5]
    # 3->4 alone (4.0) is not picked at 4.5: the item is 2->3 only
    (_, item) = review_items(snapshot, scores, SCORE, 4.5)
    assert item.links == ((2, 3),)
    assert item.time_range == (1, 2)
    assert review_items(snapshot, scores, SCORE, 10.5) == []
    # everything at 0
    items = review_items(snapshot, scores, SCORE, 0.0)
    assert sorted(link for item in items for link in item.links) == sorted(EDGES)
    assert len(items) == 2  # one per track


def test_nan_never_picked():
    scores = _scores({(2, 3): np.nan, (3, 4): 7.0})
    items = review_items(_snapshot(), scores, SCORE, threshold=-1e9)
    assert all((2, 3) not in item.links for item in items)
    # the NaN link leaves a gap: the links before and after it are separate items
    assert [item.links for item in items if item.track_id == 1] == [
        ((3, 4), (4, 5), (5, 6)),
        ((1, 2),),
    ]


def test_max_gap():
    snapshot, scores = _snapshot(), _scores(SCORES)
    items = review_items(snapshot, scores, SCORE, threshold=3.0, max_gap=2)
    track_1 = [item for item in items if item.track_id == 1]
    assert [item.links for item in track_1] == [((2, 3), (3, 4), (5, 6))]
    assert track_1[0].time_range == (1, 5)
    assert track_1[0].nodes == (2, 3, 4, 5, 6)

    items = review_items(snapshot, scores, SCORE, threshold=3.0, max_gap=0)
    assert len(items) == 4


def test_different_tracks_not_grouped():
    # same frames, different tracks
    scores = _scores({(2, 3): 5.0, (12, 13): 6.0})
    items = review_items(_snapshot(), scores, SCORE, threshold=1.0)
    assert [(item.track_id, item.links) for item in items] == [
        (2, ((12, 13),)),
        (1, ((2, 3),)),
    ]


def test_feature_picks_column():
    scores = _scores({(4, 5): 2.0}, feature=STEP_Z)
    assert review_items(_snapshot(), scores, SCORE, threshold=1.0) == []
    (item,) = review_items(_snapshot(), scores, STEP_Z, threshold=1.0)
    assert item.feature == STEP_Z
    assert item.links == ((4, 5),)
    with pytest.raises(KeyError):
        review_items(_snapshot(), LinkScores(edges=np.array(EDGES)), STEP, 1.0)


def test_swap_lists_only_compared_pairs():
    """Regression: listing by qc_swap without swap pairs (swap off, or no
    neighbours) fell back to the qc_swap column, all 0, so a threshold <= 0 listed
    every link."""
    scores = _scores({}, feature=SWAP)  # qc_swap 0 everywhere, no pairs
    assert review_items(_snapshot(), scores, SWAP, threshold=0.0) == []
    assert review_items(_snapshot(), scores, SWAP, threshold=-1000.0) == []


def test_links_in_any_order():
    # scores whose edges are in another order than the snapshot's
    order = [7, 2, 9, 0, 4, 1, 3, 5, 8, 6]
    edges = np.array(EDGES)[order]
    values = np.array([SCORES.get(tuple(e), 0.0) for e in edges.tolist()])
    scores = LinkScores(edges=edges, values={SCORE: values})
    assert review_items(_snapshot(), scores, SCORE, 3.0) == review_items(
        _snapshot(), _scores(SCORES), SCORE, 3.0
    )


def test_division_links_belong_to_daughter_tracks():
    # 1 divides into 2 (track 2) and 3 (track 3)
    snapshot = TracksSnapshot.from_arrays(
        [1, 2, 3, 4, 5],
        [0, 1, 1, 2, 2],
        np.zeros((5, 2)),
        [1, 2, 3, 2, 3],
        [(1, 2), (1, 3), (2, 4), (3, 5)],
    )
    edges = snapshot.edges
    scores = LinkScores(edges=edges, values={SCORE: np.full(len(edges), 5.0)})
    items = review_items(snapshot, scores, SCORE, 1.0)
    assert sorted((item.track_id, item.links) for item in items) == [
        (2, ((1, 2), (2, 4))),
        (3, ((1, 3), (3, 5))),
    ]


def test_empty():
    snapshot = TracksSnapshot.from_arrays([], [], np.zeros((0, 2)), [])
    scores = LinkScores(edges=np.zeros((0, 2), dtype=np.int64), values={SCORE: []})
    assert review_items(snapshot, scores, SCORE, 0.0) == []


def test_item_without_links():
    item = ReviewItem(SCORE, 1.0, (), 1, (0, 0))
    assert item.nodes == ()
    assert item.targets == ()


def _two_tracks(n: int = 10) -> TracksSnapshot:
    """Track 1: nodes 1-10, track 2: nodes 21-30, frames 0-9 (node = frame + 1)."""
    ids = list(range(1, n + 1)) + list(range(21, 21 + n))
    edges = [(i, i + 1) for i in range(1, n)] + [(i, i + 1) for i in range(21, 20 + n)]
    return TracksSnapshot.from_arrays(
        ids, list(range(n)) * 2, np.zeros((2 * n, 2)), [1] * n + [2] * n, edges
    )


def _pairs(rows) -> SwapPairs:
    """SwapPairs from (tracks, frame, end_frame, value, links) rows."""
    return SwapPairs(
        track_ids=np.array([r[0] for r in rows], dtype=np.int64).reshape(-1, 2),
        frames=np.array([r[1] for r in rows], dtype=np.int64),
        end_frames=np.array([r[2] for r in rows], dtype=np.int64),
        values=np.array([r[3] for r in rows], dtype=float),
        links=np.array([r[4] for r in rows], dtype=np.int64).reshape(-1, 2, 2),
    )


def test_swap_items_one_per_encounter_with_both_tracks():
    snapshot = _two_tracks()
    scores = LinkScores(
        edges=snapshot.edges,
        values={SWAP: np.zeros(len(snapshot.edges))},
        swap_pairs=_pairs(
            [
                # tracks 1 and 2 neighbours in frames 4 and 5: one item
                ((1, 2), 4, 5, 2.6, ((5, 6), (25, 26))),
                ((1, 2), 5, 6, 1.5, ((6, 7), (26, 27))),
                # below the threshold
                ((1, 2), 8, 9, 0.4, ((9, 10), (29, 30))),
            ]
        ),
    )

    items = review_items(snapshot, scores, SWAP, 1.0)

    assert len(items) == 1
    item = items[0]
    assert item.score == pytest.approx(2.6)
    assert item.track_ids == (1, 2)
    assert item.time_range == (4, 6)
    assert item.links == ((5, 6), (25, 26), (6, 7), (26, 27))
    assert item.targets == (6, 26, 7, 27)
    # both tracks, 2 frames before to 2 frames after each pair, without repeats
    assert item.nodes == (3, 4, 5, 6, 7, 23, 24, 25, 26, 27, 8, 28)


def test_swap_item_ends_at_the_target_frame():
    """Regression: a swap item's last frame was the pair's frame + 1, also for
    links that skip frames."""
    snapshot = _two_tracks()
    scores = LinkScores(
        edges=snapshot.edges,
        values={SWAP: np.zeros(len(snapshot.edges))},
        swap_pairs=_pairs([((1, 2), 4, 7, 3.0, ((5, 8), (25, 26)))]),
    )
    (item,) = review_items(snapshot, scores, SWAP, 1.0)
    assert item.time_range == (4, 7)
    (event,) = scores.swap_pairs.events(snapshot)
    assert event.frame == 4
    assert event.end_frame == 7


def test_raw_score_lists_skip_division_links():
    """Lists by qc_step and qc_size_ratio leave out division links (a mother's
    link to a daughter); z-score lists and the stored values keep them."""
    snapshot = TracksSnapshot.from_arrays(
        [1, 2, 3, 4, 5],
        [0, 1, 1, 2, 2],
        np.zeros((5, 2)),
        [1, 2, 3, 2, 3],
        [(1, 2), (1, 3), (2, 4), (3, 5)],
    )
    values = np.full(len(snapshot.edges), 5.0)
    scores = LinkScores(
        edges=snapshot.edges,
        values={STEP: values, SIZE_RATIO: values, SCORE: values},
    )
    for feature in (STEP, SIZE_RATIO):
        items = review_items(snapshot, scores, feature, 1.0)
        assert sorted(link for i in items for link in i.links) == [(2, 4), (3, 5)]
    items = review_items(snapshot, scores, SCORE, 1.0)
    assert len([link for i in items for link in i.links]) == 4


def test_size_ratio_listed_by_absolute_value():
    # shrinking to half (-1) and growing by 1.7x (0.8) count alike; 0.3 is below
    scores = _scores({(2, 3): -1.0, (12, 13): 0.8, (4, 5): 0.3}, feature=SIZE_RATIO)
    items = review_items(_snapshot(), scores, SIZE_RATIO, threshold=0.5)
    assert items == [
        # the item's score is the absolute value too (direction "both")
        ReviewItem(SIZE_RATIO, 1.0, ((2, 3),), 1, (1, 2), direction=BOTH),
        ReviewItem(SIZE_RATIO, 0.8, ((12, 13),), 2, (1, 2), direction=BOTH),
    ]
    # at 1.0 only the link that halved (|-1| >= 1)
    assert len(review_items(_snapshot(), scores, SIZE_RATIO, threshold=1.0)) == 1
    # the stored values keep their sign
    assert scores.values[SIZE_RATIO][EDGES.index((2, 3))] == -1.0


def test_other_features_keep_their_sign():
    scores = _scores({(2, 3): -5.0, (12, 13): 4.0}, feature=STEP_Z)
    (item,) = review_items(_snapshot(), scores, STEP_Z, threshold=3.0)
    assert item.links == ((12, 13),)


def test_raw_score_list_with_only_division_links_is_empty():
    """All links at or above the threshold are division links: nothing to list by
    a raw score, while a z-score list keeps them."""
    # node 1 divides into 2 and 3
    snapshot = TracksSnapshot.from_arrays(
        node_ids=[1, 2, 3, 4],
        times=[0, 1, 1, 2],
        positions=np.zeros((4, 2)),
        track_ids=[1, 2, 3, 3],
        edges=[(1, 2), (1, 3), (3, 4)],
    )
    edges = np.array([(1, 2), (1, 3), (3, 4)])
    values = {f: np.array([50.0, 40.0, 1.0]) for f in FEATURES}
    scores = LinkScores(edges=edges, values=values)

    assert review_items(snapshot, scores, STEP, 10.0) == []
    assert review_items(snapshot, scores, SIZE_RATIO, 10.0) == []
    assert len(review_items(snapshot, scores, STEP_Z, 10.0)) == 2


@pytest.mark.parametrize("max_gap", [0, 1, 2])
def test_max_gap_boundaries(max_gap):
    """Links whose frames are exactly max_gap apart are one item, one more apart
    are two; max_gap 0 never groups links of consecutive frames."""
    # links (1, 2) frame 0, (3, 4) frame 2, (4, 5) frame 3
    scores = _scores({(1, 2): 5.0, (3, 4): 5.0, (4, 5): 5.0})
    items = review_items(_snapshot(), scores, SCORE, 1.0, max_gap=max_gap)
    groups = sorted(len(item.links) for item in items)
    expected = {0: [1, 1, 1], 1: [1, 2], 2: [3]}[max_gap]
    assert groups == expected


# ------------------------------------------------------------------ merges


def _merge_snapshot(merged_track: int = 3) -> TracksSnapshot:
    """1 -> 2 (track 1) and 3 -> 4 (track 2) merge into 5 -> 6 (merged_track)."""
    return TracksSnapshot.from_arrays(
        node_ids=[1, 2, 3, 4, 5, 6],
        times=[0, 1, 0, 1, 2, 3],
        positions=np.zeros((6, 2)),
        track_ids=[1, 1, 2, 2, merged_track, merged_track],
        edges=[(1, 2), (2, 5), (3, 4), (4, 5), (5, 6)],
    )


def test_link_into_a_merge_belongs_to_its_source_track():
    snapshot = _merge_snapshot()
    edges = snapshot.edges
    scores = LinkScores(edges=edges, values={SCORE: np.full(len(edges), 5.0)})
    items = review_items(snapshot, scores, SCORE, 1.0)
    assert sorted((item.track_id, item.links) for item in items) == [
        (1, ((1, 2), (2, 5))),
        (2, ((3, 4), (4, 5))),
        (3, ((5, 6),)),
    ]


def test_branches_with_one_track_id_are_not_one_item():
    """funtracks 2.2.1 gives both branches before a merge and the merged node one
    track id: the branches' links of the same frames still make separate items (one
    per segment)."""
    snapshot = _merge_snapshot(merged_track=1)
    snapshot = TracksSnapshot.from_arrays(
        snapshot.node_ids,
        snapshot.times,
        snapshot.positions,
        [1] * 6,
        snapshot.edges,
    )
    edges = snapshot.edges
    values = np.array([5.0, 0.0, 5.0, 0.0, 0.0])  # (1, 2) and (3, 4), frame 0
    scores = LinkScores(edges=edges, values={SCORE: values})
    items = review_items(snapshot, scores, SCORE, 1.0)
    assert sorted(item.links for item in items) == [((1, 2),), ((3, 4),)]
    assert {item.track_id for item in items} == {1}


def test_ambiguity_list_keeps_division_links():
    """qc_ambiguity is about every link: division links are listed (by daughter)."""
    snapshot = TracksSnapshot.from_arrays(
        node_ids=[1, 2, 3, 4],
        times=[0, 1, 1, 2],
        positions=np.zeros((4, 2)),
        track_ids=[1, 2, 3, 3],
        edges=[(1, 2), (1, 3), (3, 4)],
    )
    values = {f: np.array([3.0, 1.0, 0.5]) for f in FEATURES}
    scores = LinkScores(edges=snapshot.edges, values=values)
    items = review_items(snapshot, scores, AMBIGUITY, 2.0)
    assert [(item.track_id, item.links) for item in items] == [(2, ((1, 2),))]
