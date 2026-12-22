"""Tests for the Proofreading settings tab (ProofreadingSettingsWidget): every scoring
setting, one section per score with a histogram of its values and the list threshold.

The settings live in the viewer's ProofreadingSession; changing one scores the links
again in the background once scores exist.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from funtracks.data_model import Tracks
from funtracks.utils.tracksdata_utils import create_empty_graph

from napari_track_edit.application_menus.proofreading_session import (
    DEFAULT_VOXEL_SIZE,
    SCORE_INFO,
    ProofreadingSession,
)
from napari_track_edit.application_menus.proofreading_settings_widget import (
    ProofreadingSettingsWidget,
    ScoreHistogram,
)
from napari_track_edit.application_menus.proofreading_widget import ProofreadingWidget
from napari_track_edit.data_views.views_coordinator.tracks_viewer import TracksViewer
from napari_track_edit.proofreading import ScoreSettings
from napari_track_edit.proofreading.divisions import CASCADE, DIV_SEP_MIN
from napari_track_edit.proofreading.review import (
    LIFECYCLE,
    MISSED_DIVISION,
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

N_FRAMES = 11
JUMP_BACK_XS = [10, 11, 12, 13, 14, 34, 16, 17, 18, 19, 20]
STEP_XS = [10, 11, 12, 13, 14, 45, 46, 47, 48, 49, 50]
STEP_LINK = (16, 17)
N_LINKS = 20


def _tracks_with_jumps(scale=None) -> Tracks:
    """2D tracks: a jump out and back (nodes 1-11) and a 31 px step (nodes 12-22)."""
    graph = create_empty_graph(node_attributes=["pos"], ndim=3)
    nodes, indices, edges = [], [], []
    node_id = 1
    for y, xs in ((20.0, JUMP_BACK_XS), (80.0, STEP_XS)):
        for t, x in enumerate(xs):
            nodes.append({"t": t, "pos": [y, float(x)], "solution": True})
            indices.append(node_id)
            if t > 0:
                edges.append(
                    {"source_id": node_id - 1, "target_id": node_id, "solution": True}
                )
            node_id += 1
    graph.bulk_add_nodes(nodes=nodes, indices=indices)
    graph.bulk_add_edges(edges)
    graph._update_metadata(shape=(N_FRAMES, 100, 100))
    return Tracks(graph=graph, ndim=3, time_attr="t", scale=scale)


def _add_num_pixels(tracks: Tracks, values) -> None:
    """Give every node a num_pixels feature: one value for all, or per frame."""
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
    nodes = [int(n) for n in tracks.graph_solution.node_ids()]
    if callable(values):
        column = [values(tracks.get_time(n)) for n in nodes]
    else:
        column = [values] * len(nodes)
    tracks._set_nodes_attrs(nodes, {"num_pixels": column})


_SESSIONS: list[ProofreadingSession] = []


@pytest.fixture(autouse=True)
def _close_sessions(make_napari_viewer, qtbot):
    """Stop the sessions' background scoring after a test, before its viewers go."""
    yield
    for session in _SESSIONS:
        session.close()
        qtbot.waitUntil(lambda s=session: not s.running, timeout=10000)
    _SESSIONS.clear()


def _make_widget(make_napari_viewer, qtbot, tracks: Tracks | None, viewer=None):
    viewer = viewer or make_napari_viewer()
    tracks_viewer = TracksViewer.get_instance(viewer)
    if tracks is not None:
        tracks_viewer.update_tracks(tracks, name="tracks")
    widget = ProofreadingSettingsWidget(viewer)
    qtbot.addWidget(widget)
    _SESSIONS.append(widget.session)
    widget.session.live = False
    return widget, tracks_viewer


def _pixel_units(widget) -> None:
    """Voxel size 1 and a diameter of 10 px everywhere: distances in pixels."""
    for spin in widget.voxel_spins:
        spin.setValue(1.0)
    widget.per_frame.setChecked(False)
    widget.diameter.setValue(10.0)


@pytest.fixture
def widget_with_tracks(make_napari_viewer, qtbot):
    widget, tracks_viewer = _make_widget(
        make_napari_viewer, qtbot, _tracks_with_jumps()
    )
    _pixel_units(widget)
    return widget, tracks_viewer


def _run(session, qtbot) -> None:
    session.run()
    qtbot.waitUntil(lambda: not session.running, timeout=10000)


@pytest.fixture
def after_run(widget_with_tracks, qtbot):
    widget, tracks_viewer = widget_with_tracks
    _run(widget.session, qtbot)
    return widget, tracks_viewer


def _wait_rescored(qtbot, session, scores) -> None:
    qtbot.waitUntil(
        lambda: session.scores is not scores and not session.running, timeout=10000
    )


def _label(widget, key: str) -> str:
    return widget.histograms[key].label.text()


def _drag_line(histogram: ScoreHistogram, value: float) -> None:
    """Move the threshold line and let go, as a mouse drag does."""
    histogram.line.setValue(value)
    histogram.line.sigPositionChangeFinished.emit(histogram.line)


NO_SIZES = (
    "The tracks have no node sizes (num_pixels or area), so the nucleus diameter "
    "cannot be measured."
)

# ------------------------------------------------------------------ layout


def test_widget_reflects_session_defaults(make_napari_viewer, qtbot):
    widget, _ = _make_widget(make_napari_viewer, qtbot, None)
    s = ScoreSettings()
    assert widget.session is ProofreadingSession.get_instance(widget.viewer)
    assert [spin.value() for spin in widget.voxel_spins] == pytest.approx(
        DEFAULT_VOXEL_SIZE
    )
    assert widget.per_frame.isChecked()
    assert widget.diameter_window.value() == 2
    assert widget.diameter.value() == pytest.approx(10.0)
    assert widget.step_box.isChecked()
    assert widget.window.value() == s.window
    assert widget.min_reference.value() == s.min_reference
    assert widget.step_floor.value() == pytest.approx(s.step_floor)
    assert widget.size_box.isChecked()
    assert widget.size_floor.value() == pytest.approx(s.size_floor)
    assert widget.swap_box.isChecked()
    assert widget.neighbour_dist.value() == pytest.approx(s.neighbour)
    assert widget.swap_floor.value() == pytest.approx(s.swap_floor)
    assert widget.rel_step_box.isChecked()
    assert widget.rel_step_floor.value() == pytest.approx(s.rel_step_floor)
    assert widget.ambiguity_box.isChecked()
    assert widget.drift_radius.value() == pytest.approx(s.drift_radius)
    assert widget.drift_links.value() == s.drift_links
    assert widget.drift_min_links.value() == s.drift_min_links
    assert list(widget.combine_checks) == list(COMBINABLE)
    # every z-score is combined by default, the relative step's too
    assert {k: c.isChecked() for k, c in widget.combine_checks.items()} == {
        STEP_Z: True,
        SIZE_Z: True,
        REL_STEP_Z: True,
    }
    # a histogram for every score with a range; the lists without one have a
    # threshold box instead
    with_range = {k for k, info in SCORE_INFO.items() if info.hist_range}
    assert set(widget.histograms) == with_range
    assert set(widget.threshold_spins) == set(SCORE_INFO) - with_range
    for key, box in widget.threshold_spins.items():
        assert box.value() == pytest.approx(SCORE_INFO[key].threshold)
    for key, histogram in widget.histograms.items():
        assert histogram.key == key
        assert histogram.line.value() == pytest.approx(SCORE_INFO[key].threshold)
        assert histogram.label.text() == (
            f"{SCORE_INFO[key].label}: score the links to see the values."
        )
    assert widget.frame_diameter_label.text() == ""
    assert widget.status.text() == ""


def test_widget_reflects_changed_session(make_napari_viewer, qtbot):
    viewer = make_napari_viewer()
    session = ProofreadingSession.get_instance(viewer)
    _SESSIONS.append(session)
    session.update_settings(
        window=5,
        min_reference=3,
        step_floor=0.2,
        size_floor=0.3,
        step=False,
        size=False,
        swap=False,
        combine=(SIZE_Z,),
        neighbour=2.5,
        swap_floor=0.4,
        rel_step=False,
        ambiguity=False,
        rel_step_floor=0.2,
        drift_radius=4.5,
        drift_links=6,
        drift_min_links=2,
    )
    session.set_option("per_frame", False)
    session.set_option("diameter_window", 4)
    session.set_option("diameter", 12.0)
    session.set_voxel(0, 2.0)
    session.set_threshold(STEP_Z, 5.0)

    widget, _ = _make_widget(make_napari_viewer, qtbot, None, viewer=viewer)

    assert widget.session is session
    assert [spin.value() for spin in widget.voxel_spins] == pytest.approx(
        [2.0, 0.26, 0.26]
    )
    assert not widget.per_frame.isChecked()
    assert widget.diameter_window.value() == 4
    assert widget.diameter.value() == pytest.approx(12.0)
    assert not widget.step_box.isChecked()
    assert widget.window.value() == 5
    assert widget.min_reference.value() == 3
    assert widget.step_floor.value() == pytest.approx(0.2)
    assert not widget.size_box.isChecked()
    assert widget.size_floor.value() == pytest.approx(0.3)
    assert not widget.swap_box.isChecked()
    assert widget.neighbour_dist.value() == pytest.approx(2.5)
    assert widget.swap_floor.value() == pytest.approx(0.4)
    assert not widget.rel_step_box.isChecked()
    assert not widget.ambiguity_box.isChecked()
    assert widget.rel_step_floor.value() == pytest.approx(0.2)
    assert widget.drift_radius.value() == pytest.approx(4.5)
    assert widget.drift_links.value() == 6
    assert widget.drift_min_links.value() == 2
    assert {k: c.isChecked() for k, c in widget.combine_checks.items()} == {
        STEP_Z: False,
        SIZE_Z: True,
        REL_STEP_Z: False,
    }
    assert widget.histograms[STEP_Z].line.value() == pytest.approx(5.0)


# ------------------------------------------------------------------ controls


@pytest.mark.parametrize(
    ("control", "value", "field"),
    [
        ("window", 5, "window"),
        ("min_reference", 4, "min_reference"),
        ("step_floor", 0.2, "step_floor"),
        ("size_floor", 0.3, "size_floor"),
        ("neighbour_dist", 1.2, "neighbour"),
        ("swap_floor", 0.3, "swap_floor"),
        ("rel_step_floor", 0.2, "rel_step_floor"),
        ("drift_radius", 5.0, "drift_radius"),
        ("drift_links", 12, "drift_links"),
        ("drift_min_links", 5, "drift_min_links"),
        ("segment_size_window", 4, "segment_size_window"),
    ],
)
def test_spin_changes_settings(widget_with_tracks, control, value, field):
    widget, _ = widget_with_tracks
    getattr(widget, control).setValue(value)
    assert getattr(widget.session.settings, field) == pytest.approx(value)
    # without scores, nothing to score again
    assert not widget.session.running


@pytest.mark.parametrize(
    ("box", "field"),
    [
        ("step_box", "step"),
        ("size_box", "size"),
        ("swap_box", "swap"),
        ("rel_step_box", "rel_step"),
        ("ambiguity_box", "ambiguity"),
        ("segment_size_box", "segment_size"),
        ("divisions_box", "divisions"),
    ],
)
def test_section_switches_change_settings(widget_with_tracks, box, field):
    widget, _ = widget_with_tracks
    getattr(widget, box).setChecked(False)
    assert getattr(widget.session.settings, field) is False
    getattr(widget, box).setChecked(True)
    assert getattr(widget.session.settings, field) is True


def test_general_controls_change_options(widget_with_tracks):
    widget, _ = widget_with_tracks
    session = widget.session
    widget.per_frame.setChecked(True)
    assert session.per_frame is True
    assert widget.diameter_window.isEnabled()
    widget.per_frame.setChecked(False)
    assert session.per_frame is False
    # the window is only used per frame
    assert not widget.diameter_window.isEnabled()

    widget.diameter_window.setValue(5)
    assert session.diameter_window == 5
    widget.diameter.setValue(14.0)
    assert session.diameter == pytest.approx(14.0)
    widget.voxel_spins[2].setValue(0.5)
    assert session.voxel_size() == pytest.approx((1.0, 0.5))


def test_control_change_scores_again(after_run, qtbot):
    widget, _ = after_run
    session = widget.session
    scores = session.scores
    assert _label(widget, STEP_Z) == (
        f"{SCORE_INFO[STEP_Z].label}: 3 of {N_LINKS} links at or above 3"
    )

    # ten times the floor: only the 31 px step stays at a z of 3 or more
    widget.step_floor.setValue(0.5)
    _wait_rescored(qtbot, session, scores)

    assert session.last_was_live
    assert session.settings.step_floor == pytest.approx(0.5)
    assert _label(widget, STEP_Z) == (
        f"{SCORE_INFO[STEP_Z].label}: 1 of {N_LINKS} links at or above 3"
    )


def test_proofreading_tab_follows_settings(after_run, qtbot):
    widget, _ = after_run
    session = widget.session
    tab = ProofreadingWidget(widget.viewer)
    qtbot.addWidget(tab)
    tab.live.setChecked(False)
    # by the step z-score (the largest z-score now combines the relative step's
    # too, whose floor is a setting of its own)
    tab.review_by.setCurrentIndex(tab.review_by.findData(STEP_Z))
    assert tab.model.rowCount() == 2
    scores = session.scores

    widget.step_floor.setValue(0.5)
    _wait_rescored(qtbot, session, scores)

    assert tab.model.rowCount() == 1
    assert tab.item_at(0).links == (STEP_LINK,)


# ------------------------------------------------------------------ histograms


def test_histograms_after_run(after_run):
    widget, _ = after_run
    # steps of 31, 20 and 18 px stand out (z and length); no sizes; no neighbours;
    # the largest z-score combines the relative step's too, which flags one more
    assert _label(widget, SCORE) == (
        f"{SCORE_INFO[SCORE].label}: 4 of {N_LINKS} links at or above 3"
    )
    assert _label(widget, STEP_Z) == (
        f"{SCORE_INFO[STEP_Z].label}: 3 of {N_LINKS} links at or above 3"
    )
    assert _label(widget, STEP) == (
        f"{SCORE_INFO[STEP].label}: 3 of {N_LINKS} links at or above 10"
    )
    assert _label(widget, SIZE_Z) == (
        f"{SCORE_INFO[SIZE_Z].label}: 0 of 0 links at or above 3"
    )
    assert _label(widget, SIZE_RATIO) == (
        f"{SCORE_INFO[SIZE_RATIO].label}: 0 of 0 links with |value| at or above 0.5"
    )
    assert _label(widget, SWAP) == (
        f"{SCORE_INFO[SWAP].label}: 0 of {N_LINKS} links at or above 1"
    )
    for key in (REL_STEP, AMBIGUITY):
        assert _label(widget, key).startswith(f"{SCORE_INFO[key].label}: ") and _label(
            widget, key
        ).endswith(f" of {N_LINKS} links at or above {SCORE_INFO[key].threshold:g}")
        assert len(widget.histograms[key].values) == N_LINKS
    step = widget.histograms[STEP]
    assert len(step.values) == N_LINKS
    height = step.bin_heights()
    assert len(height) == 60
    assert len(step.bars.opts["x"]) + len(step.bad_bars.opts["x"]) == 60
    # log10(count + 1) per bin: 17 steps of 1 px, one each of 18, 20 and 31 (clipped
    # to the range's end)
    assert np.sum(10 ** np.asarray(height) - 1) == pytest.approx(N_LINKS)
    # the bins at or above the threshold (10 Âµm/frame) are drawn red
    bad = step.suspicious_bins()
    assert len(bad) > 0
    assert np.all(bad >= 10.0)
    assert np.all(np.asarray(step.bars.opts["x"]) < 10.0)
    assert len(widget.histograms[SIZE_Z].bin_heights()) == 0


def test_size_ratio_histogram_marks_both_sides(make_napari_viewer, qtbot):
    # nuclei halve at frame 5: log2 ratio -1 on those links
    tracks = _tracks_with_jumps()
    _add_num_pixels(tracks, lambda t: 100.0 if t < 5 else 50.0)
    widget, _ = _make_widget(make_napari_viewer, qtbot, tracks)
    _pixel_units(widget)
    _run(widget.session, qtbot)
    histogram = widget.histograms[SIZE_RATIO]
    # signed values; |value| at least the threshold is listed, on both sides
    assert histogram.values.min() == pytest.approx(-1.0)
    assert histogram.values.max() == pytest.approx(0.0)
    assert _label(widget, SIZE_RATIO) == (
        f"{SCORE_INFO[SIZE_RATIO].label}: 2 of {N_LINKS} links with |value| at or "
        "above 0.5"
    )
    assert histogram.line.value() == pytest.approx(0.5)
    assert histogram.mirror.value() == pytest.approx(-0.5)
    # the suspicious bins are on both sides, |centre| at least 0.5
    bad = histogram.suspicious_bins()
    assert np.all(np.abs(bad) >= 0.5)
    assert bad.min() < -1.9 and bad.max() > 1.9
    good = np.asarray(histogram.bars.opts["x"])
    assert np.all(np.abs(good) < 0.5)
    # dragging the mirrored line sets |value|
    histogram.mirror.setValue(-0.8)
    histogram.mirror.sigPositionChangeFinished.emit(histogram.mirror)
    assert widget.session.thresholds[SIZE_RATIO] == pytest.approx(0.8)
    assert histogram.line.value() == pytest.approx(0.8)
    assert np.all(np.abs(histogram.suspicious_bins()) >= 0.8)
    assert _label(widget, SIZE_RATIO).startswith(
        f"{SCORE_INFO[SIZE_RATIO].label}: 2 of"
    )


def test_drag_line_sets_threshold(after_run, qtbot):
    widget, _ = after_run
    session = widget.session
    tab = ProofreadingWidget(widget.viewer)
    qtbot.addWidget(tab)
    tab.live.setChecked(False)
    tab.review_by.setCurrentIndex(list(SCORE_INFO).index(STEP_Z))
    assert tab.model.rowCount() == 2
    emitted = []
    session.thresholds_changed.connect(lambda: emitted.append(1))

    _drag_line(widget.histograms[STEP_Z], 30.0)

    assert session.thresholds[STEP_Z] == pytest.approx(30.0)
    assert emitted == [1]
    assert _label(widget, STEP_Z) == (
        f"{SCORE_INFO[STEP_Z].label}: 1 of {N_LINKS} links at or above 30"
    )
    # the Proofreading tab lists by it: its threshold and list follow
    assert tab.threshold.value() == pytest.approx(30.0)
    assert tab.model.rowCount() == 1
    # rounded to two decimals
    _drag_line(widget.histograms[STEP_Z], 5.6789)
    assert session.thresholds[STEP_Z] == pytest.approx(5.68)
    assert tab.threshold.value() == pytest.approx(5.68)
    # another score's line: the tab's list is not about it
    _drag_line(widget.histograms[STEP], 25.0)
    assert session.thresholds[STEP] == pytest.approx(25.0)
    assert tab.threshold.value() == pytest.approx(5.68)
    assert _label(widget, STEP) == (
        f"{SCORE_INFO[STEP].label}: 1 of {N_LINKS} links at or above 25"
    )


def test_threshold_from_proofreading_tab_moves_line(after_run, qtbot):
    widget, _ = after_run
    tab = ProofreadingWidget(widget.viewer)
    qtbot.addWidget(tab)
    tab.live.setChecked(False)
    tab.threshold.setValue(30.0)
    tab.threshold.editingFinished.emit()
    assert widget.histograms[SCORE].line.value() == pytest.approx(30.0)
    assert _label(widget, SCORE).endswith("1 of 20 links at or above 30")
    # set on the session directly
    widget.session.set_threshold(SWAP, 0.0)
    assert widget.histograms[SWAP].line.value() == pytest.approx(0.0)
    assert _label(widget, SWAP).endswith(f"{N_LINKS} of {N_LINKS} links at or above 0")


# ------------------------------------------------------------------ switches


def test_step_switch_gives_nan_columns(after_run, qtbot):
    widget, tracks_viewer = after_run
    session = widget.session
    tracks = tracks_viewer.tracks
    scores = session.scores

    widget.step_box.setChecked(False)
    _wait_rescored(qtbot, session, scores)

    assert np.isnan(session.scores.values[STEP]).all()
    assert np.isnan(session.scores.values[STEP_Z]).all()
    # no sizes: the relative step z-score is all that is left to combine
    np.testing.assert_array_equal(
        session.scores.values[SCORE], session.scores.values[REL_STEP_Z]
    )
    assert math.isnan(tracks.get_edge_attr(STEP_LINK, STEP_Z))
    assert _label(widget, STEP_Z).endswith("0 of 0 links at or above 3")

    scores = session.scores
    widget.step_box.setChecked(True)
    _wait_rescored(qtbot, session, scores)
    assert _label(widget, STEP_Z).endswith(f"3 of {N_LINKS} links at or above 3")


def test_size_switch_gives_nan_columns(make_napari_viewer, qtbot):
    tracks = _tracks_with_jumps()
    _add_num_pixels(tracks, lambda t: 100.0 if t < 5 else 50.0)
    widget, _ = _make_widget(make_napari_viewer, qtbot, tracks)
    _pixel_units(widget)
    session = widget.session
    _run(session, qtbot)
    assert np.isfinite(session.scores.values[SIZE_RATIO]).all()
    scores = session.scores

    widget.size_box.setChecked(False)
    _wait_rescored(qtbot, session, scores)

    assert np.isnan(session.scores.values[SIZE_RATIO]).all()
    assert np.isnan(session.scores.values[SIZE_Z]).all()
    assert math.isnan(tracks.get_edge_attr((5, 6), SIZE_RATIO))
    assert _label(widget, SIZE_RATIO).endswith(
        "0 of 0 links with |value| at or above 0.5"
    )
    # qc_score combines the step and relative step z-scores alone
    np.testing.assert_array_equal(
        session.scores.values[SCORE],
        np.fmax(session.scores.values[STEP_Z], session.scores.values[REL_STEP_Z]),
    )


def test_swap_switch_gives_zeros(after_run, qtbot):
    widget, _ = after_run
    session = widget.session
    scores = session.scores
    widget.swap_box.setChecked(False)
    _wait_rescored(qtbot, session, scores)
    assert np.all(session.scores.values[SWAP] == 0)
    assert len(session.scores.swap_pairs) == 0


def test_combine_checkboxes(after_run, qtbot):
    widget, tracks_viewer = after_run
    session = widget.session
    checks = widget.combine_checks

    scores = session.scores
    # all three combined by default
    assert session.settings.combine == COMBINABLE
    assert all(check.isChecked() for check in checks.values())
    checks[REL_STEP_Z].setChecked(False)
    checks[SIZE_Z].setChecked(False)
    assert session.settings.combine == (STEP_Z,)
    _wait_rescored(qtbot, session, scores)
    np.testing.assert_array_equal(
        session.scores.values[SCORE], session.scores.values[STEP_Z]
    )

    scores = session.scores
    checks[STEP_Z].setChecked(False)
    assert session.settings.combine == ()
    _wait_rescored(qtbot, session, scores)
    assert np.isnan(session.scores.values[SCORE]).all()
    assert math.isnan(tracks_viewer.tracks.get_edge_attr(STEP_LINK, SCORE))
    assert _label(widget, SCORE).endswith("0 of 0 links at or above 3")

    # checked again: in the order of COMBINABLE
    checks[REL_STEP_Z].setChecked(True)
    checks[SIZE_Z].setChecked(True)
    checks[STEP_Z].setChecked(True)
    assert session.settings.combine == COMBINABLE

    scores = session.scores
    checks[STEP_Z].setChecked(False)
    checks[SIZE_Z].setChecked(False)
    assert session.settings.combine == (REL_STEP_Z,)
    _wait_rescored(qtbot, session, scores)
    np.testing.assert_array_equal(
        session.scores.values[SCORE], session.scores.values[REL_STEP_Z]
    )


# ------------------------------------------------------------------ voxel size


def test_voxel_size_2d_without_scale(make_napari_viewer, qtbot):
    widget, _ = _make_widget(make_napari_viewer, qtbot, _tracks_with_jumps())
    z, y, x = widget.voxel_spins
    assert z.isHidden()
    assert not y.isHidden()
    assert not x.isHidden()
    assert all(spin.isEnabled() for spin in widget.voxel_spins)
    assert widget.voxel_label.text() == "Voxel size for scoring (y, x)"
    assert widget.session.voxel_size() == pytest.approx((0.26, 0.26))

    y.setValue(0.5)
    x.setValue(0.25)
    assert widget.session.voxel_size() == pytest.approx((0.5, 0.25))


def test_voxel_size_3d(
    make_napari_viewer, qtbot, solution_tracks_3d_without_segmentation
):
    widget, _ = _make_widget(
        make_napari_viewer, qtbot, solution_tracks_3d_without_segmentation
    )
    assert not any(spin.isHidden() for spin in widget.voxel_spins)
    assert all(spin.isEnabled() for spin in widget.voxel_spins)
    assert widget.voxel_label.text() == "Voxel size for scoring (z, y, x)"
    assert widget.session.voxel_size() == pytest.approx(DEFAULT_VOXEL_SIZE)
    widget.voxel_spins[0].setValue(2.0)
    assert widget.session.voxel_size() == pytest.approx((2.0, 0.26, 0.26))


def test_voxel_size_without_tracks(make_napari_viewer, qtbot):
    widget, _ = _make_widget(make_napari_viewer, qtbot, None)
    assert widget.voxel_label.text() == "Voxel size for scoring (z, y, x)"
    assert not any(spin.isHidden() for spin in widget.voxel_spins)
    assert widget.session.voxel_size() == pytest.approx(DEFAULT_VOXEL_SIZE)


def test_voxel_size_from_scale(make_napari_viewer, qtbot):
    widget, tracks_viewer = _make_widget(
        make_napari_viewer, qtbot, _tracks_with_jumps(scale=[1.0, 2.0, 3.0])
    )
    _, y, x = widget.voxel_spins
    assert not any(spin.isEnabled() for spin in widget.voxel_spins)
    assert (y.value(), x.value()) == pytest.approx((2.0, 3.0))
    assert widget.session.voxel_size() == pytest.approx((2.0, 3.0))
    assert widget.voxel_label.text() == "Voxel size of the tracks (y, x)"
    assert widget.voxel_label.toolTip() == "The voxel size of the tracks."
    # the disabled boxes do not change the entered size
    x.setValue(9.0)
    assert widget.session.user_voxel == pytest.approx(list(DEFAULT_VOXEL_SIZE))

    # tracks without a scale: the boxes can be edited again
    tracks_viewer.update_tracks(_tracks_with_jumps(), name="other")
    assert all(spin.isEnabled() for spin in widget.voxel_spins)
    assert widget.voxel_label.text() == "Voxel size for scoring (y, x)"
    y.setValue(0.5)
    assert widget.session.voxel_size()[0] == pytest.approx(0.5)


@pytest.mark.parametrize("typed", [None, 0.5])
def test_voxel_size_of_user_comes_back_after_scaled_tracks(
    make_napari_viewer, qtbot, typed
):
    widget, tracks_viewer = _make_widget(
        make_napari_viewer, qtbot, _tracks_with_jumps()
    )
    if typed is not None:
        widget.voxel_spins[1].setValue(typed)
    expected = (typed or 0.26, 0.26)

    tracks_viewer.update_tracks(_tracks_with_jumps(scale=[1.0, 2.0, 3.0]), name="s")
    assert widget.session.voxel_size() == pytest.approx((2.0, 3.0))
    tracks_viewer.update_tracks(_tracks_with_jumps(), name="plain")

    assert widget.session.voxel_size() == pytest.approx(expected)
    assert [s.value() for s in widget.voxel_spins[1:]] == pytest.approx(expected)


def test_voxel_size_of_user_comes_back_3d(
    make_napari_viewer, qtbot, graph_3d_without_segmentation
):
    widget, tracks_viewer = _make_widget(
        make_napari_viewer,
        qtbot,
        Tracks(graph=graph_3d_without_segmentation, ndim=4, time_attr="t"),
    )
    widget.voxel_spins[0].setValue(2.0)

    scaled = Tracks(
        graph=graph_3d_without_segmentation.filter().subgraph().detach(),
        ndim=4,
        time_attr="t",
        scale=[1.0, 3.0, 0.5, 0.5],
    )
    tracks_viewer.update_tracks(scaled, name="scaled")
    assert widget.session.voxel_size() == pytest.approx((3.0, 0.5, 0.5))
    assert [spin.value() for spin in widget.voxel_spins] == pytest.approx(
        [3.0, 0.5, 0.5]
    )
    # 2D tracks next: the z box keeps the user's value too
    tracks_viewer.update_tracks(_tracks_with_jumps(), name="plain 2d")
    assert widget.voxel_spins[0].value() == pytest.approx(2.0)
    assert widget.session.voxel_size() == pytest.approx((0.26, 0.26))


# ------------------------------------------------------------------ diameter


def test_diameter_set_from_data(make_napari_viewer, qtbot):
    tracks = _tracks_with_jumps()
    _add_num_pixels(tracks, 100.0)
    widget, _ = _make_widget(make_napari_viewer, qtbot, tracks)
    # set quietly when the tracks are loaded, with the default voxel size: 100 px of
    # 0.26² µm², a circle of that area
    expected = math.sqrt(4 * 100 * 0.26**2 / math.pi)
    assert widget.diameter.value() == pytest.approx(expected, abs=0.01)
    assert widget.status.text() == ""

    # another voxel size: measured again
    for spin in widget.voxel_spins:
        spin.setValue(0.5)
    expected = math.sqrt(4 * 25 / math.pi)  # 100 px of 0.25 µm²
    assert widget.diameter.value() == pytest.approx(expected, abs=0.01)

    widget.diameter.setValue(3.0)
    widget.diameter_button.click()

    assert widget.diameter.value() == pytest.approx(expected, abs=0.01)
    assert widget.status.text() == (
        f"Whole-movie diameter: {expected:.1f} µm; per frame: "
        f"{expected:.1f}–{expected:.1f} µm."
    )


def test_diameter_from_data_without_counts(widget_with_tracks):
    widget, _ = widget_with_tracks
    widget.diameter.setValue(12.0)
    widget.diameter_button.click()
    assert widget.diameter.value() == pytest.approx(12.0)
    assert widget.session.diameter == pytest.approx(12.0)
    assert widget.status.text() == NO_SIZES


def test_diameter_from_data_without_tracks(make_napari_viewer, qtbot):
    widget, _ = _make_widget(make_napari_viewer, qtbot, None)
    widget.diameter.setValue(12.0)
    widget.diameter_button.click()
    assert widget.diameter.value() == pytest.approx(12.0)
    assert widget.status.text() == "Load tracks first."


def test_status_shows_only_diameter_messages(widget_with_tracks):
    widget, _ = widget_with_tracks
    widget.session.message.emit("Scoring stopped.")
    assert widget.status.text() == ""
    # also a message that does not name the diameter (it was filtered by its text)
    widget.session.diameter_message.emit("Measured.")
    assert widget.status.text() == "Measured."


def test_frame_diameter_label(make_napari_viewer, qtbot):
    # 100 px of 0.26² µm² in frames 0-4, 400 px later
    tracks = _tracks_with_jumps()
    _add_num_pixels(tracks, lambda t: 100.0 if t < 5 else 400.0)
    widget, tracks_viewer = _make_widget(make_napari_viewer, qtbot, tracks)
    small = math.sqrt(4 * 100 * 0.26**2 / math.pi)
    large = 2 * small
    time_axis = tracks_viewer.tracks_dims.time_axis
    whole = f"(per frame: {small:.1f}–{large:.1f} µm)"

    widget.viewer.dims.set_current_step(time_axis, 0)
    assert widget.frame_diameter_label.text() == (
        f"Nucleus diameter in frame 0: {small:.1f} µm {whole}"
    )
    widget.viewer.dims.set_current_step(time_axis, 9)
    assert widget.frame_diameter_label.text() == (
        f"Nucleus diameter in frame 9: {large:.1f} µm {whole}"
    )

    widget.per_frame.setChecked(False)
    assert widget.frame_diameter_label.text() == (
        "Frame 9: the whole-movie diameter is used for all frames."
    )


def test_frame_diameter_label_without_sizes(widget_with_tracks):
    widget, _ = widget_with_tracks
    widget.per_frame.setChecked(True)
    assert widget.frame_diameter_label.text() == ""


# ------------------------------------------------------------------ cleanup


def test_cleanup_disconnects(after_run, qtbot):
    widget, tracks_viewer = after_run
    session = widget.session
    label = _label(widget, STEP_Z)

    widget.cleanup()
    widget.cleanup()  # twice is fine

    session.set_threshold(STEP_Z, 30.0)
    assert widget.histograms[STEP_Z].line.value() == pytest.approx(3.0)
    session.diameter_message.emit("diameter message")
    assert widget.status.text() == ""
    session.drop()
    assert _label(widget, STEP_Z) == label
    # the session still uses the controls' values
    widget.window.setValue(6)
    assert session.settings.window == 6


# ------------------------------------------------------------------ boundaries


#: Every numeric control with the range the tab allows (minimum, maximum).
_RANGES = {
    "window": (1, 20),
    "step_floor": (0.001, 10.0),
    "size_floor": (0.001, 10.0),
    "neighbour_dist": (0.01, 100.0),
    "swap_floor": (0.001, 10.0),
    "rel_step_floor": (0.001, 10.0),
    "drift_radius": (0.1, 50.0),
    "drift_links": (1, 50),
    "diameter_window": (0, 50),
    "diameter": (0.01, 10000.0),
    "segment_size_window": (0, 50),
}


def test_control_ranges(widget_with_tracks):
    widget, _ = widget_with_tracks
    for name, (low, high) in _RANGES.items():
        control = getattr(widget, name)
        assert (control.minimum(), control.maximum()) == pytest.approx((low, high))
    for spin in widget.voxel_spins:
        assert (spin.minimum(), spin.maximum()) == pytest.approx((0.001, 1000.0))
    # min_reference: 1 to twice the window
    assert widget.min_reference.minimum() == 1
    assert widget.min_reference.maximum() == 2 * widget.window.value()
    # drift_min_links: 1 to drift_links
    assert widget.drift_min_links.minimum() == 1
    assert widget.drift_min_links.maximum() == widget.drift_links.value()


@pytest.mark.parametrize(
    ("control", "value", "field"),
    [
        ("suspicious_sep", 0.5, "suspicious_sep_min"),
        ("suspicious_size", 1.2, "suspicious_size_sum"),
        ("suspicious_ambiguity", 4.0, "suspicious_ambiguity"),
        ("missed_radius", 2.0, "missed_radius"),
        ("edge_frames", 4, "edge_frames"),
        ("min_border", 2.5, "min_border"),
        ("lifecycle_radius", 2.0, "lifecycle_radius"),
        ("gap_frames", 5, "gap_frames"),
    ],
)
def test_review_controls_change_review_settings(
    widget_with_tracks, control, value, field
):
    """The settings of the lists built from several scores: they change
    ReviewSettings (the list only, no new scoring), and follow the session."""
    widget, _ = widget_with_tracks
    session = widget.session
    emitted = []
    session.review_settings_changed.connect(lambda: emitted.append(1))
    getattr(widget, control).setValue(value)
    assert getattr(session.review_settings, field) == pytest.approx(value)
    assert emitted == [1]
    assert not session.running
    # set on the session: the control follows
    session.update_review_settings(**{field: 2 * value})
    assert getattr(widget, control).value() == pytest.approx(2 * value)


def test_border_axes_check_box(widget_with_tracks):
    widget, _ = widget_with_tracks
    assert not widget.border_yx_only.isChecked()
    widget.border_yx_only.setChecked(True)
    assert widget.session.review_settings.border_yx_only is True
    widget.session.update_review_settings(border_yx_only=False)
    assert not widget.border_yx_only.isChecked()


@pytest.mark.parametrize(
    ("key", "value"),
    [(CASCADE, 3.0), (MISSED_DIVISION, -0.8), (LIFECYCLE, 12.0), (SUSPICIOUS, 3.0)],
)
def test_list_threshold_boxes(widget_with_tracks, qtbot, key, value):
    """Lists without a histogram have a threshold box, in step with the session
    and the Proofreading tab."""
    widget, _ = widget_with_tracks
    session = widget.session
    box = widget.threshold_spins[key]
    assert box.value() == pytest.approx(SCORE_INFO[key].threshold)
    box.setValue(value)
    assert session.thresholds[key] == pytest.approx(value)
    session.set_threshold(key, SCORE_INFO[key].threshold)
    assert box.value() == pytest.approx(SCORE_INFO[key].threshold)
    tab = ProofreadingWidget(widget.viewer)
    qtbot.addWidget(tab)
    tab.review_by.setCurrentIndex(tab.review_by.findData(key))
    box.setValue(value)
    assert tab.threshold.value() == pytest.approx(value)
    assert tab.threshold_label.text() == SCORE_INFO[key].comparison


@pytest.mark.parametrize(
    ("key", "threshold", "bad", "good"),
    [
        (DIV_SEP_MIN, 0.75, [0.1, 0.7], [0.8, 4.9]),  # below
        (STEP, 10.0, [10.5, 29.0], [0.5, 9.5]),  # above
        (TRACK_SIZE, 1.5, [-3.9, -1.6, 1.6, 3.9], [-1.4, 0.0, 1.4]),  # both
    ],
)
def test_histogram_marks_the_suspicious_side(
    widget_with_tracks, key, threshold, bad, good
):
    widget, _ = widget_with_tracks
    histogram = widget.histograms[key]
    assert histogram.direction == SCORE_INFO[key].direction
    low, high = SCORE_INFO[key].hist_range
    centres = np.linspace(low, high, 61)
    histogram._bins = (centres, np.ones(61), centres[1] - centres[0])
    widget.session.set_threshold(key, threshold)
    histogram.update_threshold()  # (the default threshold: no change signal)
    red = histogram.suspicious_bins()
    blue = np.asarray(histogram.bars.opts["x"])
    assert len(red) + len(blue) == 61
    step = (high - low) / 60
    for value in bad:
        assert np.min(np.abs(red - value)) < step
    for value in good:
        assert np.min(np.abs(blue - value)) < step
    assert (histogram.mirror is not None) == (SCORE_INFO[key].direction == "both")


def test_histogram_tooltips_say_the_direction(widget_with_tracks):
    widget, _ = widget_with_tracks
    assert "below the threshold" in widget.histograms[DIV_SEP_MIN].toolTip()
    assert "|value|" in widget.histograms[TRACK_SIZE].toolTip()
    assert "at or above the threshold" in widget.histograms[STEP].toolTip()


def test_compare_button_opens_the_dialog(widget_with_tracks, monkeypatch):
    """The "Compare with originalâ€¦" button calls compare_dialog.open_compare_dialog
    (imported when pressed) with the tab, the viewer and the session."""
    from napari_track_edit.application_menus import compare_dialog

    widget, _ = widget_with_tracks
    calls = []
    monkeypatch.setattr(
        compare_dialog, "open_compare_dialog", lambda *args: calls.append(args)
    )
    widget.compare_button.click()
    assert calls == [(widget, widget.viewer, widget.session)]


def test_fewest_drift_links_at_most_the_links_used(widget_with_tracks):
    """Requiring more links than are used would always fall back to the whole
    frame: lowering the links used lowers the fewest too."""
    widget, _ = widget_with_tracks
    widget.drift_min_links.setValue(6)
    widget.drift_links.setValue(4)
    assert widget.drift_min_links.maximum() == 4
    assert widget.session.settings.drift_min_links == 4
    assert widget.session.settings.drift_links == 4


@pytest.mark.parametrize("end", ["minimum", "maximum"])
def test_scoring_at_the_ends_of_every_range(make_napari_viewer, qtbot, end):
    """Every setting at its smallest or largest value: the session takes it, and
    scoring (full, then live after a change) finishes with values of the right
    shape, NaN only where expected."""
    tracks = _tracks_with_jumps()
    _add_num_pixels(tracks, lambda t: 100.0 + 10 * t)
    widget, _ = _make_widget(make_napari_viewer, qtbot, tracks)
    session = widget.session
    widget.per_frame.setChecked(True)
    for name in _RANGES:
        control = getattr(widget, name)
        control.setValue(getattr(control, end)())
    widget.min_reference.setValue(getattr(widget.min_reference, end)())
    widget.drift_min_links.setValue(getattr(widget.drift_min_links, end)())
    for spin in widget.voxel_spins:
        spin.setValue(getattr(spin, end)())

    settings = session.settings
    pick = 0 if end == "minimum" else 1
    assert settings.window == _RANGES["window"][pick]
    assert settings.min_reference == (1 if pick == 0 else 2 * settings.window)
    assert settings.step_floor == pytest.approx(_RANGES["step_floor"][pick])
    assert settings.size_floor == pytest.approx(_RANGES["size_floor"][pick])
    assert settings.neighbour == pytest.approx(_RANGES["neighbour_dist"][pick])
    assert settings.swap_floor == pytest.approx(_RANGES["swap_floor"][pick])
    assert settings.rel_step_floor == pytest.approx(_RANGES["rel_step_floor"][pick])
    assert settings.drift_radius == pytest.approx(_RANGES["drift_radius"][pick])
    assert settings.drift_links == _RANGES["drift_links"][pick]
    assert settings.drift_min_links == (1 if pick == 0 else settings.drift_links)
    assert session.diameter_window == _RANGES["diameter_window"][pick]
    assert session.voxel_size() == pytest.approx(
        (0.001, 0.001) if pick == 0 else (1000.0, 1000.0)
    )

    _run(session, qtbot)
    scores = session.scores
    assert scores is not None
    n = len(scores.edges)
    assert n == 20
    for values in scores.values.values():
        assert values.shape == (n,)
        assert not np.isinf(values).any()
    assert np.isfinite(scores.values[STEP]).all()
    assert np.isfinite(scores.values[SIZE_RATIO]).all()
    if pick == 1:
        # 40 links compared on each side of tracks of 10 links: the z-scores need
        # 40 neighbours, so none is given
        assert np.isnan(scores.values[STEP_Z]).all()
    else:
        assert np.isfinite(scores.values[STEP_Z]).all()
    for histogram in widget.histograms.values():
        text = histogram.label.text()
        counts = SCORE_INFO[histogram.key].counts  # links, divisions or segments
        assert (
            f" {counts} at or above " in text
            or f" {counts} below " in text
            or (f" {counts} with |value| at or above " in text)
        )

    widget.step_floor.setValue(1.0)
    _wait_rescored(qtbot, session, scores)
    assert session.last_was_live
