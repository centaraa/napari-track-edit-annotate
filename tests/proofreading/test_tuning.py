"""Tests for the threshold tuning from corrected movies (proofreading.tuning): a
hand-made original and corrected tracking with one correction of every kind."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from napari_track_edit.proofreading import (
    ReviewItem,
    ScoreSettings,
    TracksSnapshot,
    compute_link_scores,
    review_items,
)
from napari_track_edit.proofreading.compare import Comparison, compare
from napari_track_edit.proofreading.review import LIFECYCLE
from napari_track_edit.proofreading.scores import STEP
from napari_track_edit.proofreading.tuning import (
    DIVISION_KIND,
    LIFECYCLE_KIND,
    LINK_KIND,
    LIST_KINDS,
    MIN_POSITIVES,
    MISSED_KIND,
    SEGMENT_KIND,
    TARGET_NOT_REACHED,
    TUNABLE_LISTS,
    ItemCounts,
    ListCurve,
    Tuner,
    add_to_library,
    count_items,
    load_library,
    safe_name,
    suggest_threshold,
)

# Nodes: id -> (t, y, x). Tracks A 1-6 and B 11-16 (the original swaps them at
# 3 -> 14 / 13 -> 4, node 6 is deleted); C 21 -> 22 -> 23 dividing into 24 / 25
# (the corrected version removes 23 -> 25); D 31 -> 32 -> 33 -> 34 with a start 41
# -> 42 next to it (corrected: 32 -> 41 added, a missed division) and a start 51 ->
# 52 after its end (corrected: 34 -> 51 added); E 61-66 untouched and checked.
NODES = {
    **{1 + t: (t, 0.0, 2.0 * t) for t in range(6)},
    **{11 + t: (t, 20.0, 2.0 * t) for t in range(6)},
    21: (0, 40.0, 0.0),
    22: (1, 40.0, 2.0),
    23: (2, 40.0, 4.0),
    24: (3, 37.0, 6.0),
    25: (3, 43.0, 6.0),
    26: (4, 37.0, 8.0),
    27: (4, 43.0, 8.0),
    31: (0, 60.0, 0.0),
    32: (1, 60.0, 2.0),
    33: (2, 60.0, 4.0),
    34: (3, 60.0, 6.0),
    41: (2, 63.0, 4.0),
    42: (3, 63.0, 6.0),
    51: (4, 60.0, 8.0),
    52: (5, 60.0, 10.0),
    **{61 + t: (t, 80.0, 2.0 * t) for t in range(6)},
}
COMMON = [
    (1, 2),
    (2, 3),
    (14, 15),
    (15, 16),
    (11, 12),
    (12, 13),
    (4, 5),
    (21, 22),
    (22, 23),
    (23, 24),
    (24, 26),
    (25, 27),
    (31, 32),
    (32, 33),
    (33, 34),
    (41, 42),
    (51, 52),
    *[(61 + t, 62 + t) for t in range(5)],
]
ORIGINAL_ONLY = [(3, 14), (13, 4), (5, 6), (23, 25)]
CORRECTED_ONLY = [(3, 4), (13, 14), (32, 41), (34, 51)]
#: Nodes whose incoming link was checked; node-level reviews; legacy flags.
REVIEWED = [2, 62, 63, 64, 65, 66]
NODE_REVIEWED = {"checked_end": [42], "checked_node": [66]}
LEGACY = [26]


def _snapshot(edges, deleted=()) -> TracksSnapshot:
    ids = [i for i in NODES if i not in deleted]
    t, y, x = (np.array([NODES[i][k] for i in ids]) for k in range(3))
    return TracksSnapshot.from_arrays(
        ids,
        t,
        np.column_stack([y, x]),
        track_ids=[i // 10 for i in ids],
        edges=edges,
        has_scale=True,
        default_diameter=10.0,
    )


def _pair(frames=None) -> Comparison:
    original = _snapshot(COMMON + ORIGINAL_ONLY)
    corrected = _snapshot(COMMON + CORRECTED_ONLY, deleted=(6,))
    return compare(
        original,
        corrected,
        reviewed=REVIEWED,
        corrected_flags=LEGACY,
        node_reviewed=NODE_REVIEWED,
        frames=frames,
    )


@pytest.fixture
def library(tmp_path):
    folder = tmp_path / "library"
    add_to_library(_pair(), folder, "movie")
    return load_library(folder)


def _movie(tmp_path, frames=None):
    folder = tmp_path / f"lib_{frames}"
    add_to_library(_pair(frames), folder, "movie")
    return Tuner(load_library(folder)).movies[0]


def _item(*links, context=(), node=None, kind="") -> ReviewItem:
    return ReviewItem(
        feature="test",
        score=1.0,
        links=tuple(links),
        track_id=0,
        time_range=(0, 0),
        context_nodes=tuple(context),
        node=node,
        kind=kind,
    )


# ------------------------------------------------------------------ library


def test_library_round_trip(tmp_path):
    result = _pair(frames=(1, 4))
    folder = tmp_path / "lib"
    path = add_to_library(
        result,
        folder,
        "Pos 7: v1|final",
        original_path="a.geff",
        voxel_size=(1.0, 0.26, 0.26),
        score_settings=ScoreSettings(window=4),
    )
    assert path == folder / safe_name("Pos 7: v1|final")
    assert path.name == "Pos 7_ v1_final"
    library = load_library(folder)
    assert library.warnings == [] and library.names == (path.name,)
    entry = library.entries[0]
    pd.testing.assert_frame_equal(entry.links, result.links)
    pd.testing.assert_frame_equal(entry.nodes, result.nodes)
    for key in ("node_ids", "times", "positions", "track_ids", "edges"):
        np.testing.assert_array_equal(
            getattr(entry.original, key), getattr(result.original, key)
        )
    assert entry.original.default_diameter == 10.0 and entry.original.has_scale
    assert entry.frames == (1, 4)
    meta = entry.meta
    assert meta["name"] == "Pos 7: v1|final" and meta["version"] == 1
    assert meta["window"] == [1, 4] and meta["original"] == "a.geff"
    assert meta["voxel_size"] == [1.0, 0.26, 0.26]
    assert meta["score_settings"]["window"] == 4
    assert meta["summary"] == result.summary()
    assert meta["date"] and meta["plugin_version"]
    # the json is plain JSON
    json.loads((path / "comparison.json").read_text(encoding="utf-8"))


def test_library_errors(tmp_path):
    folder = tmp_path / "lib"
    add_to_library(_pair(), folder, "a")
    with pytest.raises(FileExistsError):
        add_to_library(_pair(), folder, "a")
    add_to_library(_pair(frames=(0, 2)), folder, "a", overwrite=True)
    assert load_library(folder).entries[0].frames == (0, 2)
    # a comparison read back from tables has no original tracking
    bare = Comparison(links=_pair().links, nodes=_pair().nodes)
    with pytest.raises(ValueError, match="original"):
        add_to_library(bare, folder, "b")
    with pytest.raises(ValueError):
        safe_name("  ..  ")
    # path separators and Windows device names are refused
    for name in ("a/b", r"a\b", "NUL", "con.txt", "Com1", "lpt9 "):
        with pytest.raises(ValueError):
            safe_name(name)
    assert safe_name("console") == "console"
    # broken and foreign folders: left out, the broken one with a warning
    (folder / "broken").mkdir()
    (folder / "broken" / "comparison.json").write_text("{}", encoding="utf-8")
    (folder / "other").mkdir()
    library = load_library(folder)
    assert library.names == ("a",)
    assert len(library.warnings) == 1 and "broken" in library.warnings[0]
    with pytest.raises(FileNotFoundError):
        load_library(tmp_path / "missing")


# ------------------------------------------------------------------ hits


def test_tunable_lists_are_the_list_options():
    from napari_track_edit.application_menus.proofreading_session import LIST_KEYS

    assert TUNABLE_LISTS == LIST_KEYS


def test_link_list_hits(tmp_path):
    movie = _movie(tmp_path)
    items = [
        _item((3, 14)),  # relinked: hit, covered
        _item((1, 2)),  # unchanged, target checked: a checked negative
        _item((4, 5)),  # unchanged, not checked
        _item((5, 6)),  # its target was deleted: hit, covered (a removed link)
        _item((31, 32)),  # its target got a division: not a hit for link lists
        _item((32, 33)),  # its source got a division: hit
        _item((13, 4), (4, 5)),  # relinked: hit, covered
    ]
    # positives: the links relinked or cut (3 -> 14, 13 -> 4, 23 -> 25); all
    # removed links also 5 -> 6 (its target was deleted)
    assert count_items(movie, items, LINK_KIND) == ItemCounts(
        items=7,
        hits=4,
        checked_negatives=1,
        covered=2,
        positives=3,
        covered_all=3,
        positives_all=4,
    )


def test_resized_nodes_are_hits_for_size_lists_only(tmp_path):
    """A resegmented or split node next to a link: a hit for the lists about sizes,
    not for the step, swap, ambiguity or combined lists."""
    from napari_track_edit.proofreading.divisions import DIV_SIZE_SUM
    from napari_track_edit.proofreading.review import MISSED_DIVISION, SUSPICIOUS
    from napari_track_edit.proofreading.scores import (
        AMBIGUITY,
        REL_STEP,
        SCORE,
        SIZE_RATIO,
        SIZE_Z,
        SWAP,
        TRACK_SIZE,
    )
    from napari_track_edit.proofreading.tuning import HIT_DEFINITIONS, SIZE_LISTS

    assert {
        SIZE_RATIO,
        SIZE_Z,
        TRACK_SIZE,
        DIV_SIZE_SUM,
        SUSPICIOUS,
        MISSED_DIVISION,
    } == SIZE_LISTS
    movie = _movie(tmp_path)
    row = int(movie.snapshot.rows_of(np.array([62]))[0])
    movie.resized[row] = True  # e.g. resegmented
    items = [_item((61, 62))]
    assert count_items(movie, items, LINK_KIND).hits == 0
    assert count_items(movie, items, LINK_KIND, resized_hits=True).hits == 1
    # by default for the segment-size and missed-division kinds
    assert count_items(movie, items, SEGMENT_KIND).hits == 1
    assert count_items(movie, items, MISSED_KIND).hits == 1
    assert count_items(movie, items, DIVISION_KIND).hits == 0
    # Tuner.counts uses SIZE_LISTS
    tuner = Tuner([])
    tuner.movies = [movie]
    tuner.items = lambda movie, feature, threshold: items
    for feature in (SCORE, STEP, SWAP, AMBIGUITY, REL_STEP):
        assert tuner.counts(movie, feature, 1.0).hits == 0
        assert "resegmented" not in HIT_DEFINITIONS[feature][0]
    for feature in (SIZE_RATIO, SIZE_Z, SUSPICIOUS, DIV_SIZE_SUM):
        assert tuner.counts(movie, feature, 1.0).hits == 1
        assert "resegmented" in HIT_DEFINITIONS[feature][0]
    assert set(HIT_DEFINITIONS) == set(LIST_KINDS)


def test_segment_list_hits(tmp_path):
    movie = _movie(tmp_path)
    items = [
        _item((4, 5), (5, 6)),  # node 6 deleted: hit, covered
        _item(node=6, kind="segment"),  # hit, covered
        _item(node=66, kind="segment"),  # its one-node review: checked negative
        _item((61, 62)),  # target checked: checked negative
    ]
    assert count_items(movie, items, SEGMENT_KIND) == ItemCounts(4, 2, 2, 1, 1)


def test_division_list_hits(tmp_path):
    movie = _movie(tmp_path)
    items = [
        _item((23, 24), (23, 25)),  # the division was removed: hit, covered
        _item((22, 23), context=(23,)),  # a cascade holding it: hit
        _item((61, 62)),  # checked negative
    ]
    assert count_items(movie, items, DIVISION_KIND) == ItemCounts(3, 2, 1, 1, 1)


def test_missed_division_hits(tmp_path):
    movie = _movie(tmp_path)
    items = [
        _item((31, 32)),  # its target got a division: hit, covered
        _item((61, 62), context=(41,)),  # the start nearby got a parent: hit
        _item((62, 63)),  # checked negative
    ]
    assert count_items(movie, items, MISSED_KIND) == ItemCounts(3, 2, 1, 1, 1)


def test_lifecycle_hits(tmp_path):
    movie = _movie(tmp_path)
    items = [
        _item(node=41, kind="start", context=(41,)),  # joined: hit
        _item(node=34, kind="end", context=(34,)),  # extended: hit
        _item(node=42, kind="end"),  # end confirmed: checked negative
        _item(node=26, kind="end"),  # legacy flag: checked negative
        _item(node=33, kind="start"),  # not checked, not changed
    ]
    # positives: the starts 41 and 51 joined, the end 34 extended
    assert count_items(movie, items, LIFECYCLE_KIND) == ItemCounts(5, 2, 2, 2, 3)


def test_no_items(tmp_path):
    movie = _movie(tmp_path)
    assert count_items(movie, [], LINK_KIND) == ItemCounts(0, 0, 0, 0, 3, 0, 4)


# ------------------------------------------------------------------ window


def test_frame_window_labels(tmp_path):
    result = _pair(frames=(0, 2))
    nodes, links = result.nodes, result.links
    assert (nodes["in_window"] == (nodes["t"] <= 2)).all()
    assert (links["in_window"] == (links["t_target"] <= 2)).all()
    # the swap and the cut are in frame 3: outside
    assert result.summary()["relinked"] == 0
    assert result.summary(in_window=False)["relinked"] == 2
    # a division counts by its daughters' frame: node 23 (frame 2) divided into
    # 24 / 25 in frame 3, outside; node 32 (frame 1) got the daughter 41 (frame 2)
    assert result.summary()["division_removed"] == 0
    assert result.summary(in_window=False)["division_removed"] == 1
    assert result.summary()["division_added"] == 1
    assert result.window == (0, 2)

    movie = _movie(tmp_path, frames=(0, 2))
    assert movie.frames == (0, 2)
    items = [
        _item((3, 14)),  # target in frame 3: left out
        _item((1, 2)),
        _item((4, 5)),  # left out
        _item((5, 6)),  # left out
        _item((31, 32)),
        _item((32, 33)),  # hit
        _item((13, 4), (4, 5)),  # left out
    ]
    assert count_items(movie, items, LINK_KIND) == ItemCounts(3, 1, 1, 0, 0)
    # the division of 23 is outside (daughters in frame 3), that of 32 inside
    assert count_items(movie, items, DIVISION_KIND).positives == 0
    assert count_items(movie, items, MISSED_KIND).positives == 1
    # positives: start 41 only (51 and 34 are after frame 2)
    starts = [_item(node=41, kind="start"), _item(node=51, kind="start")]
    assert count_items(movie, starts, LIFECYCLE_KIND) == ItemCounts(1, 1, 0, 1, 1)


def test_tuner_counts_the_lists_items(tmp_path):
    """The counts are those of review_items on the original, in the window."""
    movie = _movie(tmp_path, frames=(0, 2))
    tuner = Tuner([])
    tuner.movies = [movie]
    scores = compute_link_scores(movie.snapshot, ScoreSettings())
    for feature, threshold in ((STEP, 1.0), (LIFECYCLE, 1.0)):
        expected = review_items(
            movie.snapshot, scores, feature, threshold, frames=(0, 2)
        )
        assert tuner.counts(movie, feature, threshold).items == len(expected)


# ------------------------------------------------------------------ curves


def test_curves_and_leave_one_out(tmp_path):
    folder = tmp_path / "lib"
    for name in ("a", "b"):
        add_to_library(_pair(), folder, name)
    tuner = Tuner(load_library(folder), max_items_per_movie=50, n_thresholds=10)
    curve = tuner.curve(STEP, extra_thresholds=[10.0])
    assert curve.movies == ("a", "b") and curve.positives == 6
    assert curve.positives_all == 8
    table = curve.table
    assert list(table.columns) == [
        "threshold",
        "items",
        "items_per_movie",
        "hits",
        "hits_per_movie",
        "checked_negatives",
        "precision",
        "precision_checked",
        "covered",
        "positives",
        "recall",
        "covered_all",
        "positives_all",
        "recall_all",
    ]
    assert (np.diff(table["threshold"]) < 0).all()  # strictest first
    assert curve.row(10.0) is not None and curve.row(123.0) is None
    assert len(curve.per_movie) == 2 * len(table)
    # every list can be counted
    curves = tuner.curves()
    assert set(curves) == set(LIST_KINDS)
    loo = tuner.leave_one_out(STEP, items_per_movie=1)
    assert list(loo["movie"]) == ["a", "b"]
    assert {"threshold", "items", "recall", "recall_all", "precision"} <= set(
        loo.columns
    )
    # other lists have no second recall
    assert tuner.curve(LIFECYCLE).table["recall_all"].isna().all()
    # the main recall (and the recall target) of the link lists: relinked or cut
    table = curve.table
    assert (table["positives"] == 6).all() and (table["positives_all"] == 8).all()
    assert (table["recall"] == table["covered"] / 6).all()


# ------------------------------------------------------------------ suggestions


def _curve(rows, n_movies=3, positives=30, direction="above") -> ListCurve:
    table = pd.DataFrame(
        rows, columns=["threshold", "items_per_movie", "recall", "hits"]
    )
    table["items"] = table["items_per_movie"] * n_movies
    table["hits_per_movie"] = table["hits"] / n_movies
    table["precision"] = table["hits"] / table["items"]
    table["precision_checked"] = math.nan
    return ListCurve(
        feature=STEP,
        direction=direction,
        kind=LINK_KIND,
        table=table,
        per_movie=pd.DataFrame(),
        movies=tuple(f"m{i}" for i in range(n_movies)),
        positives=positives,
    )


ROWS = [  # strictest first
    (9.0, 2.0, 0.1, 1),
    (8.0, 6.0, 0.3, 3),
    (7.0, 9.5, 0.5, 6),
    (6.0, 14.0, 0.7, 9),
    (5.0, 30.0, 0.8, 12),
]


def test_suggest_items_per_movie():
    s = suggest_threshold(_curve(ROWS))
    assert s.target == "items_per_movie" and s.target_value == 10
    assert s.threshold == 7.0 and s.items_per_movie == 9.5 and s.recall == 0.5
    assert s.n_movies == 3 and s.n_positives == 30 and s.warnings == ()
    assert suggest_threshold(_curve(ROWS), items_per_movie=20).threshold == 6.0
    assert s.target_met
    # the strictest lists more than the target: it, with a warning, not met
    s = suggest_threshold(_curve(ROWS), items_per_movie=1)
    assert s.threshold == 9.0 and "strictest" in s.warnings[0]
    assert not s.target_met and s.warnings[0].startswith(TARGET_NOT_REACHED)


def test_suggest_never_loosens_past_the_target():
    """A threshold that lists nothing meets an items target too: never a looser one
    that lists more than the target (QA3 e2e bug 3)."""
    rows = [(3.0, 0.0, 0.0, 0), (0.0, 12.0, 0.5, 3)]
    s = suggest_threshold(_curve(rows), items_per_movie=10)
    assert s.threshold == 3.0 and s.items_per_movie == 0 and s.target_met
    assert "shows nothing at this threshold" in s.warnings[-1]
    # a target the loose one meets: the loose one
    assert suggest_threshold(_curve(rows), items_per_movie=12).threshold == 0.0


def test_suggest_recall():
    s = suggest_threshold(_curve(ROWS), recall=0.6)
    assert s.target == "recall" and s.threshold == 6.0 and s.recall == 0.7
    assert s.target_met
    s = suggest_threshold(_curve(ROWS), recall=0.95)
    assert s.threshold == 5.0 and "not reached" in s.warnings[0]
    assert not s.target_met
    # not reached: the fewest items among the thresholds that catch the most
    rows = [(9.0, 2.0, 0.1, 1), (8.0, 6.0, 0.3, 3), (7.0, 9.5, 0.3, 6)]
    s = suggest_threshold(_curve(rows), recall=0.95)
    assert s.threshold == 8.0 and not s.target_met
    assert s.warnings[0].startswith(TARGET_NOT_REACHED)
    # nothing caught at all: the strictest (fewest items), not met
    rows = [(9.0, 2.0, 0.0, 0), (8.0, 6.0, 0.0, 0)]
    s = suggest_threshold(_curve(rows), recall=0.5)
    assert s.threshold == 9.0 and not s.target_met
    # several meet it: the fewest items (loosening can join items)
    rows = [(9.0, 4.0, 0.6, 1), (8.0, 3.0, 0.7, 3), (7.0, 9.5, 0.9, 6)]
    assert suggest_threshold(_curve(rows), recall=0.6).threshold == 8.0
    # no correction of the list's kind: no suggestion for a recall target
    rows = [(9.0, 2.0, math.nan, 0), (8.0, 6.0, math.nan, 0)]
    s = suggest_threshold(_curve(rows, positives=0), recall=0.5)
    assert s.threshold is None and not s.target_met
    assert suggest_threshold(_curve(rows, positives=0)).threshold == 8.0
    with pytest.raises(ValueError):
        suggest_threshold(_curve(ROWS), items_per_movie=5, recall=0.5)


def test_suggest_warns_on_thin_evidence():
    s = suggest_threshold(_curve(ROWS, n_movies=2, positives=MIN_POSITIVES - 1))
    assert len(s.warnings) == 2
    assert "2 movie(s)" in s.warnings[0] and "correction(s)" in s.warnings[1]
    s = suggest_threshold(_curve([(9.0, 1.0, 0.0, 0)]))
    assert s.warnings == ("no listed item was corrected",)
    s = suggest_threshold(_curve([(9.0, 0.0, 0.0, 0)]))
    assert s.threshold is None and "shows nothing" in s.warnings[-1]


# ------------------------------------------------------------------ library index


def test_library_index_and_remove(tmp_path):
    from napari_track_edit.proofreading.tuning import (
        library_index,
        remove_from_library,
    )

    folder = tmp_path / "lib"
    add_to_library(_pair(frames=(1, 4)), folder, "b", corrected_path="c.geff")
    add_to_library(_pair(), folder, "a")
    (folder / "broken").mkdir()
    (folder / "broken" / "comparison.json").write_text("[]", encoding="utf-8")
    (folder / "other").mkdir()  # not an entry: not listed
    infos = library_index(folder)
    assert [i.name for i in infos] == ["a", "b", "broken"]
    a, b, broken = infos
    assert a.error is None and a.frames is None and a.date
    assert b.frames == (1, 4) and b.corrected == "c.geff"
    assert b.summary["relinked"] == _pair(frames=(1, 4)).summary()["relinked"]
    assert broken.error is not None
    # an entry missing a table cannot be used
    (folder / "a" / "nodes.parquet").unlink()
    assert "nodes.parquet" in library_index(folder)[0].error
    remove_from_library(folder, "b")
    assert not (folder / "b").exists()
    for name in ("other", "missing", "", "..", "../lib"):
        with pytest.raises(ValueError):
            remove_from_library(folder, name)
    assert (folder / "other").is_dir()
    with pytest.raises(FileNotFoundError):
        library_index(tmp_path / "missing")


def test_fingerprints_and_duplicates(tmp_path):
    from napari_track_edit.proofreading.tuning import (
        find_duplicates,
        library_index,
        movie_fingerprint,
    )

    folder = tmp_path / "lib"
    pair = _pair(frames=(1, 4))
    fingerprint = movie_fingerprint(pair.nodes, pair.links)
    assert fingerprint["original"]["nodes"] == len(NODES)
    assert fingerprint["corrected"]["nodes"] == len(NODES) - 1
    assert fingerprint["original"]["links"] == len(COMMON + ORIGINAL_ONLY)
    assert fingerprint["corrected"]["frames"] == [0, 5]
    assert find_duplicates(folder, fingerprint) == []  # no library yet
    add_to_library(pair, folder, "a")
    meta = json.loads((folder / "a" / "comparison.json").read_text("utf-8"))
    assert meta["fingerprint"]["original"]["ids_sha1"]
    # the same movie, another window: the same fingerprint
    again = _pair()
    assert find_duplicates(folder, movie_fingerprint(again.nodes, again.links)) == ["a"]
    assert find_duplicates(folder, fingerprint, exclude="a") == []
    # a re-correction of the same original: the same movie
    snap = _snapshot(COMMON + ORIGINAL_ONLY)
    recorrected = compare(snap, snap)
    fingerprint2 = movie_fingerprint(recorrected.nodes, recorrected.links)
    assert fingerprint2["corrected"] != fingerprint["corrected"]
    assert find_duplicates(folder, fingerprint2) == ["a"]
    # another movie: another original
    snap = _snapshot(COMMON + CORRECTED_ONLY, deleted=(6,))
    other = compare(snap, snap)
    assert find_duplicates(folder, movie_fingerprint(other.nodes, other.links)) == []
    # entries added before fingerprints: made from their tables
    del meta["fingerprint"]
    (folder / "a" / "comparison.json").write_text(json.dumps(meta), "utf-8")
    assert find_duplicates(folder, fingerprint) == ["a"]
    # the library warns about a movie added twice (it counts twice)
    add_to_library(again, folder, "b")
    add_to_library(other, folder, "c")
    library = load_library(folder)
    assert library.names == ("a", "b", "c")
    assert any("a, b: the same movie" in w for w in library.warnings)
    # temporary folders (".adding-...") are not entries
    (folder / ".adding-x-123").mkdir()
    (folder / ".adding-x-123" / "comparison.json").write_text("{}", "utf-8")
    assert load_library(folder).names == ("a", "b", "c")
    assert [i.name for i in library_index(folder)] == ["a", "b", "c"]


def test_failed_add_leaves_nothing(tmp_path, monkeypatch):
    from napari_track_edit.proofreading import tuning

    folder = tmp_path / "lib"
    add_to_library(_pair(), folder, "a")

    def fail(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(tuning, "save_snapshot", fail)
    with pytest.raises(OSError):
        add_to_library(_pair(), folder, "b")
    with pytest.raises(OSError):
        add_to_library(_pair(frames=(0, 2)), folder, "a", overwrite=True)
    assert sorted(p.name for p in folder.iterdir()) == ["a"]
    assert load_library(folder).entries[0].frames is None  # the old entry
    monkeypatch.undo()
    # a folder of that name that is not an entry: never replaced
    (folder / "notes").mkdir()
    (folder / "notes" / "x.txt").write_text("keep", "utf-8")
    with pytest.raises(ValueError, match="not a library entry"):
        add_to_library(_pair(), folder, "notes", overwrite=True)
    assert (folder / "notes" / "x.txt").read_text("utf-8") == "keep"
    # a comparison without a node in its window: refused
    with pytest.raises(ValueError, match="nothing to learn from"):
        add_to_library(_pair(frames=(50, 60)), folder, "empty")
    assert not (folder / "empty").exists()
    # replaced: the new entry, no folder left over
    add_to_library(_pair(frames=(0, 2)), folder, "a", overwrite=True)
    assert sorted(p.name for p in folder.iterdir()) == ["a", "notes"]
    assert load_library(folder).entries[0].frames == (0, 2)


def test_tuner_leaves_out_unusable_entries(tmp_path):
    """An entry without a node in its window (written by hand or by an older
    version) or with a table it cannot use is left out with a warning."""
    folder = tmp_path / "lib"
    for name in ("a", "b", "c"):
        add_to_library(_pair(), folder, name)
    meta_path = folder / "b" / "comparison.json"
    meta = json.loads(meta_path.read_text("utf-8"))
    meta["frames"] = [50, 60]
    meta_path.write_text(json.dumps(meta), "utf-8")
    nodes = pd.read_parquet(folder / "b" / "nodes.parquet")
    nodes["in_window"] = False
    nodes.to_parquet(folder / "b" / "nodes.parquet")
    links = pd.read_parquet(folder / "c" / "links.parquet")
    links["source"] = links["source"].astype(str) + "x"  # cannot be ids
    links.to_parquet(folder / "c" / "links.parquet")
    tuner = Tuner(load_library(folder))
    assert tuner.names == ("a",)
    assert any(w.startswith("b: not used (no node inside") for w in tuner.warnings)
    assert any(w.startswith("c: not used") for w in tuner.warnings)


def test_run_tuning(tmp_path):
    from napari_track_edit.proofreading.scores import ScoringStopped
    from napari_track_edit.proofreading.tuning import run_tuning

    folder = tmp_path / "lib"
    for name in ("a", "b"):
        add_to_library(_pair(), folder, name)
    steps = []
    result = run_tuning(
        folder,
        current={STEP: 10.0, "unknown": 1.0},
        features=[STEP, LIFECYCLE],
        progress=lambda f, text: steps.append((f, text)),
    )
    assert result.movies == ("a", "b") and set(result.curves) == {STEP, LIFECYCLE}
    assert result.current == {STEP: 10.0}
    assert result.curves[STEP].row(10.0) is not None
    fractions = [f for f, _ in steps]
    assert fractions == sorted(fractions) and fractions[-1] == 1.0
    assert any("Scoring movie 2 of 2" in text for _, text in steps)
    s = result.suggestions(items_per_movie=1)
    assert s[STEP].target == "items_per_movie" and s[STEP].target_value == 1
    assert result.suggestions(recall=0.5)[STEP].target == "recall"
    # stopped: at once, and later on
    with pytest.raises(ScoringStopped):
        run_tuning(folder, should_stop=lambda: True)
    calls = []

    def stop_later() -> bool:
        calls.append(1)
        return len(calls) > 5

    with pytest.raises(ScoringStopped):
        run_tuning(folder, should_stop=stop_later)
    # no usable movie
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="No usable movie"):
        run_tuning(tmp_path / "empty")
    with pytest.raises(FileNotFoundError):
        run_tuning(tmp_path / "missing")
