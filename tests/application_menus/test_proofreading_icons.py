"""Tests for the problem icons of the "Next to fix" panel (Proofreading tab): the
right icons and tooltips for a known scene, the pattern hints, the Details toggle,
and that the panel's buttons still step through the items.

Set NTE_ICON_PNG_DIR to a folder to also save screenshots of example panels there
(see test_save_example_panels), e.g. a synthetic version of a flickering
segmentation (sizes x2.76, x0.37, x2.81 on consecutive links) and of a jump listed
by its relative step (step z 4.9, relative step z 6.4).
"""

from __future__ import annotations

import os
import re
import sys
import types
from pathlib import Path

import pytest
from funtracks.data_model import Tracks
from funtracks.utils.tracksdata_utils import create_empty_graph

from napari_track_edit.application_menus.problem_icons import (
    CAPTION_HEIGHT,
    ICON_SIZE,
)
from napari_track_edit.application_menus.proofreading_session import (
    LIST_KEYS,
    ProofreadingSession,
)
from napari_track_edit.application_menus.proofreading_widget import (
    ProofreadingWidget,
)
from napari_track_edit.data_views.views_coordinator.tracks_viewer import TracksViewer
from napari_track_edit.proofreading.divisions import DIV_SEP_MIN
from napari_track_edit.proofreading.problems import (
    AMBIGUITY_KIND,
    BAD,
    DIV_SEP_KIND,
    END_KIND_ICON,
    NORMAL,
    REL_STEP_KIND,
    SIZE_KIND,
    START_KIND_ICON,
    STEP_KIND,
    SWAP_KIND,
    Problem,
    ProblemRow,
)
from napari_track_edit.proofreading.review import LIFECYCLE
from napari_track_edit.proofreading.scores import SCORE, SIZE_RATIO, STEP_Z, SWAP
from napari_track_edit.proofreading.storage import REVIEWED

KEYS = list(LIST_KEYS)
N_FRAMES = 14
PIXELS = 80.0  # num_pixels of a normal nucleus: about 10 px across
#: The user's example: three links of one track alternate x2.76 / x0.37 / x2.81.
FLICKER = [PIXELS] * 4 + [221.0, 82.0, 230.0] + [PIXELS] * 7

_SESSIONS: list[ProofreadingSession] = []


@pytest.fixture(autouse=True)
def _close_sessions(make_napari_viewer, qtbot):
    yield
    for session in _SESSIONS:
        session.close()
        qtbot.waitUntil(lambda s=session: not s.running, timeout=10000)
    _SESSIONS.clear()


def _scene_tracks() -> tuple[Tracks, dict]:
    """2D tracks (positions in px, voxel size 1), moving +1 px per frame:

    - "flicker": the size jumps x2.76, x0.37, x2.81, x0.35 at frames 4-7, the big
      nodes' centres 5 px further (two nuclei segmented as one);
    - "jump": out 30 px at frame 6 and back;
    - "a", "b": 6 px apart, their links from frame 6 to 7 swapped;
    - "mother": divides at frame 4 into daughters 2 px apart;
    - "end", "start": a track ending at frame 6 and one starting 3 frames later;
    - normal tracks around them.
    """
    graph = create_empty_graph(node_attributes=["pos"], ndim=3)
    nodes, indices, edges, sizes = [], [], [], {}
    named: dict[str, list[int]] = {}

    def track(name, y, frames, xs=None, pixels=None, parent=None) -> list[int]:
        ids = []
        for i, t in enumerate(frames):
            node = len(indices) + 1
            x = xs[i] if xs is not None else 10.0 + t
            nodes.append({"t": t, "pos": [y, float(x)], "solution": True})
            indices.append(node)
            sizes[node] = pixels[i] if pixels is not None else PIXELS
            if ids or parent is not None:
                source = ids[-1] if ids else parent
                edges.append({"source_id": source, "target_id": node, "solution": True})
            ids.append(node)
        named[name] = ids
        return ids

    frames = list(range(N_FRAMES))
    xs = [10.0 + t + (5.0 if t in (4, 6) else 0.0) for t in frames]
    track("flicker", 20.0, frames, xs=xs, pixels=FLICKER)
    xs = [10.0 + t + (30.0 if t == 6 else 0.0) for t in frames]
    track("jump", 60.0, frames, xs=xs)
    a = track("a", 100.0, range(7))
    b = track("b", 106.0, range(7))
    track("a2", 106.0, range(7, N_FRAMES), parent=a[-1])
    track("b2", 100.0, range(7, N_FRAMES), parent=b[-1])
    mother = track("mother", 150.0, range(5))
    track("d1", 151.0, range(5, N_FRAMES), parent=mother[-1], pixels=[40.0] * 9)
    track("d2", 149.0, range(5, N_FRAMES), parent=mother[-1], pixels=[40.0] * 9)
    track("end", 190.0, range(7))
    track("start", 190.0, range(10, N_FRAMES), xs=[22.0, 23.0, 24.0, 25.0])
    for k in range(5):
        track(f"normal{k}", 230.0 + 30 * k, frames)
    graph.bulk_add_nodes(nodes=nodes, indices=indices)
    graph.bulk_add_edges(edges)
    graph._update_metadata(shape=(N_FRAMES, 400, 100))
    tracks = Tracks(graph=graph, ndim=3, time_attr="t")
    tracks.add_feature(
        "num_pixels",
        {
            "feature_type": "node",
            "value_type": "float",
            "num_values": 1,
            "display_name": "num_pixels",
            "default_value": 0.0,
        },
    )
    ids = list(sizes)
    tracks._set_nodes_attrs(ids, {"num_pixels": [sizes[n] for n in ids]})
    return tracks, named


@pytest.fixture
def panel(make_napari_viewer, qtbot):
    """The Proofreading tab after scoring the scene (voxel size 1, diameter 10 px)."""
    tracks, named = _scene_tracks()
    viewer = make_napari_viewer()
    tracks_viewer = TracksViewer.get_instance(viewer)
    tracks_viewer.update_tracks(tracks, name="tracks")
    widget = ProofreadingWidget(viewer)
    _SESSIONS.append(widget.session)
    widget.live.setChecked(False)
    qtbot.addWidget(widget)
    session = widget.session
    for i in range(2):
        session.set_voxel(i, 1.0)
    session.set_option("per_frame", False)
    session.set_option("diameter", 10.0)
    widget.run()
    qtbot.waitUntil(lambda: not widget.running, timeout=10000)
    assert widget.model.rowCount() > 0
    return widget, tracks_viewer, named


def _list_by(widget, key, threshold) -> None:
    widget.review_by.setCurrentIndex(KEYS.index(key))
    widget.threshold.setValue(threshold)
    widget.threshold.editingFinished.emit()


def _select_item_with(widget, node) -> int:
    for row, item in enumerate(widget.model.items):
        if node in item.nodes:
            widget.table.selectRow(row)
            return row
    raise AssertionError(f"no item with node {node}")


def _icons(widget, kind=None):
    return [i for i in widget.icon_labels if kind is None or i.problem.kind == kind]


def test_flicker_item_shows_one_size_icon_per_link_and_the_pattern(panel):
    widget, _, named = panel
    _list_by(widget, SIZE_RATIO, 0.5)
    _select_item_with(widget, named["flicker"][4])
    item = widget.item_at(widget._selected_row())
    links = [row.link for row in widget.problem_rows if row.link is not None]
    assert links == list(item.links)
    sizes = _icons(widget, SIZE_KIND)
    # the size change, then its z-score
    quantities = [i.problem.value_text.split(" · ")[0] for i in sizes]
    assert quantities == ["×2.8", "×0.37", "×2.8", "×0.35"]
    assert all(" · z " in i.problem.value_text for i in sizes)
    assert all(i.problem.primary and i.problem.severity == BAD for i in sizes)
    assert sizes[0].toolTip().startswith("Size: Size jumps to 2.76× the previous")
    assert "merge" in sizes[0].toolTip()
    assert "Size drops to 0.37×" in sizes[1].toolTip()
    # the pattern the text hid
    text = widget.item_label.text()
    assert "<b>Pattern:</b> Size flickers between frames (×2.76, ×0.37, ×2.80" in text
    # the header keeps the item's label, tracks and frames, without the numbers
    assert text.startswith("<b>Size change: ")
    assert "step " not in text


def test_normal_scores_are_hidden_until_details(panel):
    widget, _, named = panel
    _list_by(widget, SIZE_RATIO, 0.5)
    _select_item_with(widget, named["flicker"][4])
    item = widget.item_at(widget._selected_row())
    shown = len(widget.icon_labels)
    every = [p for row in widget.problem_rows for p in row.problems]
    assert shown == sum(p.shown for p in every) < len(every)
    assert not widget.details_label.isVisibleTo(widget)

    widget.details.setChecked(True)
    assert widget.details_label.isVisibleTo(widget)
    assert widget.details_label.text() == "\n".join(
        widget._link_values(link) for link in item.links
    )
    assert "size ×2.76 (log2 +1.47" in widget.details_label.text()
    # every score as an icon, the normal ones grey
    assert len(widget.icon_labels) == len(every)

    widget.details.setChecked(False)
    assert not widget.details_label.isVisibleTo(widget)
    assert len(widget.icon_labels) == shown


def test_largest_z_score_outlines_the_largest_z_score_of_the_link(panel):
    widget, _, named = panel
    _list_by(widget, SCORE, 3.0)
    _select_item_with(widget, named["jump"][6])
    primary = [i.problem.kind for i in widget.icon_labels if i.problem.primary]
    assert primary and set(primary) <= {STEP_KIND, SIZE_KIND, "rel_step"}
    hints = widget.item_label.text()
    assert "Jumps out and back: node" in hints


def test_swap_division_and_lifecycle_items(panel):
    widget, _, named = panel
    _list_by(widget, SWAP, 1.0)
    _select_item_with(widget, named["a"][-1])
    swaps = _icons(widget, SWAP_KIND)
    assert len(swaps) == 2
    assert all(i.problem.primary for i in swaps)
    assert swaps[0].problem.param("a1") > swaps[0].problem.param("b1")  # crossing

    _list_by(widget, DIV_SEP_MIN, 0.75)
    _select_item_with(widget, named["mother"][-1])
    (sep,) = _icons(widget, DIV_SEP_KIND)
    assert sep.problem.primary and sep.problem.value_text == "0.20 d"
    assert widget.problem_rows[0].label == f"Division of {named['mother'][-1]}"

    _list_by(widget, LIFECYCLE, 3.0)
    _select_item_with(widget, named["end"][-1])
    (end,) = _icons(widget, END_KIND_ICON)
    assert end.problem.primary
    assert end.toolTip().startswith("End: track end in mid-movie")
    # a node-level item has no link rows
    assert all(row.link is None for row in widget.problem_rows)
    _select_item_with(widget, named["start"][0])
    assert _icons(widget, START_KIND_ICON)


def test_buttons_still_step_through_the_items(panel, qtbot):
    widget, tracks_viewer, _ = panel
    _list_by(widget, STEP_Z, 3.0)
    assert widget.model.rowCount() >= 2
    widget.table.selectRow(0)
    first = widget.item_at(0)
    links = [r.link for r in widget.problem_rows if r.link is not None]
    assert links == list(first.links)[: len(links)]

    widget.skip_button.click()
    second = widget.item_at(widget._selected_row())
    assert second is not first
    assert [r.link for r in widget.problem_rows if r.link] == list(second.links)[:8]

    widget.previous_button.click()
    assert widget.item_at(widget._selected_row()) is first
    assert [r.link for r in widget.problem_rows if r.link] == list(first.links)[:8]

    widget.show_button.click()
    assert set(first.nodes) <= set(tracks_viewer.selected_nodes.as_list)

    widget.correct_button.click()
    tracks = tracks_viewer.tracks
    assert all(tracks.get_nodes_attr(list(first.targets), REVIEWED))
    assert widget.status_at(widget.model.items.index(first)) == "reviewed"
    now = widget.item_at(widget._selected_row())
    assert now is not first
    assert [r.link for r in widget.problem_rows if r.link] == list(now.links)[:8]


def test_icons_have_captions_values_with_units_and_fit_the_panel(panel):
    """Every icon has its caption above it, the step its length in µm and its
    z-score under it; with Details on, the widest row still fits the panel."""
    widget, _, named = panel
    _list_by(widget, SCORE, 3.0)
    _select_item_with(widget, named["jump"][6])
    widget.details.setChecked(True)
    assert widget.icon_labels
    for icon in widget.icon_labels:
        height = icon.pixmap().height() / icon.pixmap().devicePixelRatio()
        assert height >= CAPTION_HEIGHT + ICON_SIZE  # caption above the picture
        assert icon.toolTip().startswith(icon.problem.caption)
    step = _icons(widget, STEP_KIND)[0].problem
    assert re.match(r"\d+\.\d µm · z \d+\.\d$", step.value_text), step.value_text
    assert widget.problems_box.sizeHint().width() <= 440


def test_legend_button_opens_the_legend(panel, monkeypatch):
    """ "?" next to Details opens the legend (its module is imported only then)."""
    widget, _, _ = panel
    opened = []
    legend = types.ModuleType("problem_legend")
    legend.open_problem_legend = opened.append
    monkeypatch.setitem(
        sys.modules, "napari_track_edit.application_menus.problem_legend", legend
    )
    assert widget.legend_button.text() == "?"
    assert widget.legend_button.toolTip() == "What do the icons mean?"
    widget.legend_button.click()
    assert opened == [widget]


def test_icons_are_not_rebuilt_when_only_the_status_changes(panel):
    """A status refresh (after every edit) keeps the icons: no work for them."""
    widget, _, _ = panel
    widget.table.selectRow(0)
    icons = list(widget.icon_labels)
    assert icons
    widget.refresh_status()
    assert widget.icon_labels == icons
    # a new threshold makes the list (and the icons) again
    _list_by(widget, SCORE, 2.5)
    assert widget.icon_labels is not icons


def test_no_item_no_icons(panel):
    widget, _, _ = panel
    widget.table.clearSelection()
    assert widget.icon_labels == []
    assert widget.problem_rows == []
    assert widget.details_label.text() == ""
    _list_by(widget, SCORE, 1000.0)
    assert widget.icon_labels == []


def test_showing_an_item_is_fast(panel):
    """Building one item's rows of icons (problems, icons from the cache, widgets)
    stays well under the time of a click."""
    import time

    widget, _, _ = panel
    widget.table.selectRow(0)
    rows = widget.model.rowCount()
    start = time.perf_counter()
    for row in range(rows):
        widget.table.selectRow(row)
    per_item = (time.perf_counter() - start) / rows
    assert per_item < 0.05


@pytest.mark.skipif(
    not os.environ.get("NTE_ICON_PNG_DIR"), reason="NTE_ICON_PNG_DIR not set"
)
def test_save_example_panels(panel, qtbot):
    widget, _, named = panel
    folder = Path(os.environ["NTE_ICON_PNG_DIR"])
    folder.mkdir(parents=True, exist_ok=True)
    widget.resize(460, 1000)
    widget.show()
    qtbot.waitExposed(widget)
    box = widget.problems_box.parentWidget()
    examples = [
        ("flicker", SIZE_RATIO, 0.5, named["flicker"][4], False),
        ("flicker_details", SIZE_RATIO, 0.5, named["flicker"][4], True),
        ("largest_z_jump", SCORE, 3.0, named["jump"][6], False),
        ("swap", SWAP, 1.0, named["a"][-1], False),
        ("division", DIV_SEP_MIN, 0.75, named["mother"][-1], False),
        ("track_end", LIFECYCLE, 3.0, named["end"][-1], False),
    ]
    for name, key, threshold, node, details in examples:
        _list_by(widget, key, threshold)
        _select_item_with(widget, node)
        widget.details.setChecked(details)
        qtbot.wait(50)
        assert box.grab().save(str(folder / f"panel_{name}.png"))
    # the user's case (link 9773→9804, listed by its largest z-score 6.35): a jump
    # whose step (z 4.9) is red but did not list it, and whose relative step (z 6.4)
    # did (thick frame); the step now has a thin red frame too
    step = Problem(
        STEP_KIND,
        BAD,
        False,
        "6.2 µm · z 4.9",
        "",
        tuple(
            sorted(
                {
                    "py": 0.3,
                    "px": -1.4,
                    "ty": 2.6,
                    "tx": 5.6,
                    "ny": 2.9,
                    "nx": 7.0,
                }.items()
            )
        ),
    )
    rel = Problem(
        REL_STEP_KIND,
        BAD,
        True,
        "0.92 d/f · z 6.4",
        "",
        (("dx", 0.15), ("dy", 0.0), ("mx", 0.8), ("my", 0.45)),
    )
    normal = [
        Problem(SIZE_KIND, NORMAL, False, "×1.1 · z 0.4", "", (("ratio", 0.12),)),
        Problem(SWAP_KIND, NORMAL, False, "0.21", "", (("value", 0.21),)),
        Problem(AMBIGUITY_KIND, NORMAL, False, "0.35", "", (("value", 0.35),)),
    ]
    row = ProblemRow("9773→9804", "t 41→42", (step, rel, *normal), link=(9773, 9804))
    for name, shown in (
        ("user_case", [step, rel]),
        ("user_case_details", row.problems),
    ):
        widget.table.clearSelection()
        widget.item_label.setText(
            "<b>Largest z-score: 6.35</b><br>Track 412, frames 41–42 (synthetic)"
        )
        widget.problems_layout.addWidget(
            widget._problem_row(row, shown, widget._dark_theme(), 1.0)
        )
        qtbot.wait(50)
        assert box.grab().save(str(folder / f"panel_{name}.png"))
