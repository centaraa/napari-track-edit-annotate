"""QA round 2: tests for branches of the proofreading GUI modules that the other test
files leave out.
"""

from __future__ import annotations

import pytest
from funtracks.data_model import Tracks
from funtracks.utils.tracksdata_utils import create_empty_graph

from napari_track_edit.application_menus.proofreading_session import (
    LIST_KEYS,
    SCORE_INFO,
    ScoreInfo,
)
from napari_track_edit.application_menus.proofreading_widget import (
    CHANGED_STATUS,
    DELETED_STATUS,
    LINKED_STATUS,
    ProofreadingWidget,
)
from napari_track_edit.proofreading.review import (
    ABOVE,
    BELOW,
    BOTH,
    END_KIND,
    LIFECYCLE,
    SEGMENT_KIND,
    START_KIND,
    ReviewItem,
    direction_of,
)
from napari_track_edit.proofreading.scores import TRACK_SIZE
from napari_track_edit.proofreading.storage import current_links

# ---------------------------------------------------------------- score info


def test_score_info_direction_matches_the_lists():
    """The direction shown in the GUI (threshold label, histogram) is the one the
    lists use (review.direction_of), for every score."""
    for key, info in SCORE_INFO.items():
        assert info.direction == direction_of(key), key


@pytest.mark.parametrize(
    ("direction", "comparison", "words"),
    [
        (ABOVE, "at least", "High values"),
        (BELOW, "below", "Low values"),
        (BOTH, "|value| at least", "either side"),
    ],
)
def test_score_info_texts(direction, comparison, words):
    info = ScoreInfo("x", "", 1.0, None, "Tip.", direction=direction)
    assert info.comparison == comparison
    assert words in info.direction_text
    assert info.full_tooltip.startswith("Tip. ")
    assert ScoreInfo("x", "", 1.0, None, direction=direction).full_tooltip == (
        info.direction_text
    )


def test_list_keys_are_the_listed_scores():
    assert tuple(k for k, i in SCORE_INFO.items() if i.listed) == LIST_KEYS
    # every score shown only as a histogram has one
    for key, info in SCORE_INFO.items():
        if not info.listed:
            assert info.hist_range is not None, key


# ---------------------------------------------------------------- node items


def _tracks() -> Tracks:
    """Node 1 (frame 0) divides into 2 and 3 (frame 1); 2 goes on to 4 (frame 2);
    lone nodes 7 (frame 1) and 8 (frame 2)."""
    graph = create_empty_graph(node_attributes=["pos"], ndim=3)
    nodes = {1: (0, 50, 50), 2: (1, 45, 50), 3: (1, 55, 50), 4: (2, 45, 50)}
    nodes |= {7: (1, 10, 10), 8: (2, 90, 90)}
    graph.bulk_add_nodes(
        nodes=[
            {"t": t, "pos": [float(y), float(x)], "solution": True}
            for t, y, x in nodes.values()
        ],
        indices=list(nodes),
    )
    graph.bulk_add_edges(
        [
            {"source_id": s, "target_id": t, "solution": True}
            for s, t in [(1, 2), (1, 3), (2, 4)]
        ]
    )
    graph._update_metadata(shape=(3, 100, 100))
    return Tracks(graph=graph, ndim=3, time_attr="t")


def _node_item(node: int, kind: str, degrees: tuple[int, int] = ()) -> ReviewItem:
    """A node-level item; degrees: the node's (parents, children) when listed, as
    review.segment_size_items records them for a "segment" item."""
    feature = TRACK_SIZE if kind == SEGMENT_KIND else LIFECYCLE
    return ReviewItem(
        feature=feature,
        score=1.0,
        links=(),
        track_id=1,
        time_range=(0, 0),
        context_nodes=(node,),
        node=node,
        kind=kind,
        degrees=degrees,
    )


def _state(tracks, items) -> dict:
    return ProofreadingWidget._node_item_state(tracks, items, current_links(tracks))


def test_node_item_states():
    tracks = _tracks()
    items = [
        _node_item(1, START_KIND),  # a root: still open
        _node_item(3, START_KIND),  # has a parent: linked
        _node_item(3, END_KIND),  # no child: open
        _node_item(2, END_KIND),  # has a child: linked
        _node_item(7, SEGMENT_KIND),  # lone node: open
        _node_item(99, START_KIND),  # not in the tracks: deleted
    ]
    assert _state(tracks, items) == {
        (1, START_KIND): "",
        (3, START_KIND): LINKED_STATUS,
        (3, END_KIND): "",
        (2, END_KIND): LINKED_STATUS,
        (7, SEGMENT_KIND): "",
        (99, START_KIND): DELETED_STATUS,
    }


def test_no_node_items_no_state():
    link_item = ReviewItem("qc_step", 1.0, ((1, 2),), 1, (0, 1))
    assert _state(_tracks(), [link_item]) == {}


def test_segment_item_of_a_dividing_root_is_open_when_listed():
    """review.segment_size_items makes a node-level item for node 1 (see
    tests/proofreading/test_qa2_coverage.py::
    test_segment_of_one_dividing_root_is_a_node_item), recording its degrees (no
    parent, two children); nothing has changed since, so it is open. Once its links
    change, it is "link changed"; a deleted node is "node deleted"."""
    item = _node_item(1, SEGMENT_KIND, degrees=(0, 2))
    tracks = _tracks()
    assert _state(tracks, [item]) == {(1, SEGMENT_KIND): ""}
    tracks.graph_solution.remove_edge(1, 3)
    assert _state(tracks, [item]) == {(1, SEGMENT_KIND): CHANGED_STATUS}
    assert _state(tracks, [_node_item(99, SEGMENT_KIND, (0, 0))]) == {
        (99, SEGMENT_KIND): DELETED_STATUS
    }


# ---------------------------------------------------------------- compare dialog


def test_find_geff_needs_exactly_one_geff_inside(tmp_path):
    """A folder with two geffs (e.g. the original and a corrected version next to
    each other) is not taken as either: the user must pick one."""
    from funtracks.import_export import export_to_geff

    from napari_track_edit.application_menus.compare_dialog import find_geff
    from napari_track_edit.proofreading.compare import CompareError

    for name in ("a", "b"):
        export_to_geff(_tracks(), tmp_path / name)
    one = tmp_path / "a" / "tracks.geff"
    assert find_geff(one) == one
    assert find_geff(tmp_path / "a") == one
    (tmp_path / "both").mkdir()
    for name in ("a", "b"):
        (tmp_path / name / "tracks.geff").rename(tmp_path / "both" / f"{name}.geff")
    with pytest.raises(CompareError, match="is not a geff"):
        find_geff(tmp_path / "both")
    with pytest.raises(CompareError, match="is not a geff"):
        find_geff(tmp_path / "missing")


def test_load_original_uses_the_geff_axes_scale(tmp_path):
    """A geff whose space axes declare a scale: funtracks puts the positions in
    world units on import, so the original is not scaled again by the voxel size
    given, and lines up with the corrected tracks in µm."""
    from funtracks.import_export import export_to_geff
    from geff_spec import GeffMetadata

    from napari_track_edit.application_menus.compare_dialog import load_original
    from napari_track_edit.proofreading import TracksSnapshot
    from napari_track_edit.proofreading.compare import compare

    tracks = _tracks()
    export_to_geff(tracks, tmp_path / "original")
    geff = tmp_path / "original" / "tracks.geff"
    metadata = GeffMetadata.read(geff)
    for axis in metadata.axes:
        if axis.type == "space":
            axis.scale = 2.0
    metadata.write(geff)
    corrected = TracksSnapshot.from_tracks(tracks, voxel_size=(2.0, 2.0))
    original = load_original(
        geff,
        corrected,
        voxel_size=(1.0, 1.0),  # ignored: the geff's scale wins
        default_diameter=10.0,
        diameter_per_frame=False,
        diameter_window=2,
    )
    assert original.has_scale
    order_o = original.node_ids.argsort()
    order_c = corrected.node_ids.argsort()
    assert original.positions[order_o].tolist() == (
        corrected.positions[order_c].tolist()
    )
    assert corrected.positions[order_c][0].tolist() == [100.0, 100.0]
    result = compare(original, corrected, features=False)
    assert (result.nodes["moved"] == 0).all()


# ---------------------------------------------------------------- summary dialog


@pytest.fixture
def messages(monkeypatch) -> list[tuple[str, str]]:
    from qtpy.QtWidgets import QMessageBox

    calls: list[tuple[str, str]] = []
    for kind in ("warning", "information"):
        monkeypatch.setattr(
            QMessageBox,
            kind,
            staticmethod(
                lambda parent, title, text, *a, _k=kind, **kw: calls.append((_k, text))
            ),
        )
    return calls


def _summary_dialog(qtbot, tmp_path):
    from napari_track_edit.application_menus.compare_dialog import (
        CompareSummaryDialog,
    )
    from napari_track_edit.proofreading import TracksSnapshot
    from napari_track_edit.proofreading.compare import compare

    snapshot = TracksSnapshot.from_tracks(_tracks(), voxel_size=(1.0, 1.0))
    result = compare(snapshot, snapshot, features=False)
    dialog = CompareSummaryDialog(result, tmp_path / "x.geff", (1.0, 1.0))
    qtbot.addWidget(dialog)
    return dialog


def test_save_table_reports_a_missing_pyarrow(qtbot, tmp_path, monkeypatch, messages):
    from napari_track_edit.proofreading.compare import Comparison

    dialog = _summary_dialog(qtbot, tmp_path)

    def no_pyarrow(self, path):
        raise ImportError("No module named 'pyarrow'")

    monkeypatch.setattr(Comparison, "save", no_pyarrow)
    assert dialog.save_table(tmp_path / "table.parquet") is None
    assert dialog.saved is None
    assert len(messages) == 1 and messages[0][0] == "warning"
    assert "needs pyarrow" in messages[0][1] and "Save as CSV" in messages[0][1]


def test_save_table_reports_an_unwritable_folder(qtbot, tmp_path, messages):
    dialog = _summary_dialog(qtbot, tmp_path)
    assert dialog.save_table(tmp_path / "missing" / "table.csv") is None
    assert dialog.saved is None
    assert len(messages) == 1 and messages[0][0] == "warning"
    assert "Could not save the table" in messages[0][1]


# ---------------------------------------------------------------- review model


def test_review_model_tooltips_and_below_sorting(qtbot):
    from qtpy.QtCore import Qt

    from napari_track_edit.application_menus.proofreading_widget import (
        _FEATURE,
        _SCORE,
        _STATUS,
        ReviewModel,
    )
    from napari_track_edit.proofreading.divisions import DIV_SEP_MIN

    def below(score, links):
        return ReviewItem(DIV_SEP_MIN, score, links, 1, (0, 1), direction=BELOW)

    model = ReviewModel()
    items = [
        below(0.6, ((1, 2), (1, 3))),
        below(0.1, ((4, 5), (4, 6))),
        below(0.3, ((7, 8), (7, 9))),
    ]
    model.set_items(items)
    # "below": the lowest value is the worst, listed first
    assert [i.score for i in model.items] == [0.1, 0.3, 0.6]
    model.sort(_SCORE, Qt.AscendingOrder)
    assert [i.score for i in model.items] == [0.6, 0.3, 0.1]
    tip = model.data(model.index(0, _SCORE), Qt.ToolTipRole)
    assert tip == "2 link(s): 1→2, 1→3"
    assert model.data(model.index(0, _FEATURE), Qt.ToolTipRole) == (
        SCORE_INFO[DIV_SEP_MIN].full_tooltip
    )
    # node-level items: the note, else the node
    with_note = ReviewItem(
        LIFECYCLE, 6.0, (), 1, (2, 5), node=10, kind="start", note="n"
    )
    without = ReviewItem(TRACK_SIZE, 2.0, (), 1, (2, 2), node=11, kind=SEGMENT_KIND)
    model.set_items([with_note, without])
    tips = {
        model.items[r].node: model.data(model.index(r, _SCORE), Qt.ToolTipRole)
        for r in range(2)
    }
    assert tips == {10: "n", 11: "node 11"}
    model.set_status(["", "reviewed"])
    assert model.data(model.index(1, _STATUS)) == "reviewed"
