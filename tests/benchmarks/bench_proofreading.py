"""Proofreading benchmarks: link scores, review list and the Proofreading widget.

Proofreading is interactive: a person presses Run, steps through the review list and
fixes or confirms each item. It has to stay snappy at scale, so these benchmarks pin
down the parts that sit between a click and its result:

- Run -> review list shown (snapshot on the main thread, scores in a worker thread,
  scores written to the tracks, Table patched or refreshed, list built): within about
  1 s on ``large``. The first run on new tracks also adds the qc_* columns and needs
  one full view refresh, so it is measured separately from a run on tracks that
  already have them.
- Status refresh after an edit (every item's "changed"/"reviewed" status read from
  the graph): well under 100 ms, since it runs after every user edit.
- "Links correct", rebuilding the list (e.g. new threshold) and patching the Table for a
  few nodes: no full refresh, so they must not grow with the table size.

The pure data benchmarks (no GUI) split the run into its steps: the snapshot, the
scores (all, and step/size/swap on their own), the review items, and the storage
helpers that read and write qc_* attributes (parents_of, link_status,
write_link_scores, set_baseline).

All tracks are the synthetic preset with its node ``area`` registered as a feature
(see _tracks), so sizes and per-frame nucleus diameters are scored as on real data.

Setup (building the app, generating tracks, a first run) is never timed. The UI
benchmarks build one app per test (mode="all", so the Table and tree exist) and reuse
it across rounds, like the bulk benchmarks in bench_ui_actions; benchmarks that need
untouched tracks load freshly generated (seeded, so identical) tracks in ``setup``.
Timed UI actions end with ``qtbot.wait(1)`` where the action leaves queued Qt work
(selection, centring, deferred status refresh), so that work is counted too.

Like bench_ui_actions, the UI part needs a real GL context (do not use the
``offscreen`` Qt platform).
"""

from __future__ import annotations

import numpy as np
import pytest
from bench_ui_actions import (
    ROUNDS,  # shared round count (median-gated; see that module)
)
from synthetic_data import generate_synthetic_tracks

from napari_track_edit.proofreading import (
    ScoreSettings,
    TracksSnapshot,
    compute_link_scores,
    review_items,
)
from napari_track_edit.proofreading.scores import (
    SCORE,
    size_scores,
    step_scores,
    swap_scores,
)
from napari_track_edit.proofreading.storage import (
    REVIEWED,
    link_status,
    node_key,
    parents_of,
    set_baseline,
    set_nodes,
    write_link_scores,
)

#: Review threshold of the widget's default ("Largest z-score" at least 3).
THRESHOLD = 3.0
#: Generous: the first run includes a full view refresh, slow under software GL.
RUN_TIMEOUT_MS = 300_000
#: Nodes patched in the Table in test_patch_views.
N_PATCH = 100


def _tracks(params):
    """Synthetic tracks with their ``area`` registered as a feature.

    The synthetic graph stores an ``area`` per node but Tracks does not list it as a
    feature, and without one the snapshot has no sizes: size scores and the nucleus
    diameter per frame (which sets the step floor and the swap radius) would be
    skipped. Real data loaded with a segmentation has the feature.
    """
    tracks = generate_synthetic_tracks(params)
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


@pytest.fixture(scope="module")
def sized_tracks(bench_params):
    """Module-scoped tracks with sizes for READ-ONLY benchmarks (never mutate).

    Not the session ``shared_tracks``: registering the area feature would change
    them for the other benchmark modules.
    """
    return _tracks(bench_params)


def _scores(tracks):
    snapshot = TracksSnapshot.from_tracks(tracks)
    return snapshot, compute_link_scores(snapshot)


# ----------------------------------------------------------------------------------
# Pure data (no GUI)
# ----------------------------------------------------------------------------------


def test_snapshot_from_tracks(benchmark, sized_tracks):
    """Copy the solution graph into arrays (runs on the main thread before a run)."""
    benchmark.pedantic(
        lambda: TracksSnapshot.from_tracks(sized_tracks),
        rounds=ROUNDS,
        iterations=1,
    )


def test_compute_link_scores(benchmark, sized_tracks):
    """All link features for every link (the worker thread's job)."""
    snapshot = TracksSnapshot.from_tracks(sized_tracks)
    benchmark.pedantic(
        lambda: compute_link_scores(snapshot), rounds=ROUNDS, iterations=1
    )


def test_step_scores(benchmark, sized_tracks):
    """qc_step and its robust z-score."""
    snapshot = TracksSnapshot.from_tracks(sized_tracks)
    settings = ScoreSettings()
    benchmark.pedantic(
        lambda: step_scores(snapshot, settings), rounds=ROUNDS, iterations=1
    )


def test_size_scores(benchmark, sized_tracks):
    """qc_size_ratio and its robust z-score."""
    snapshot = TracksSnapshot.from_tracks(sized_tracks)
    settings = ScoreSettings()
    benchmark.pedantic(
        lambda: size_scores(snapshot, settings), rounds=ROUNDS, iterations=1
    )


def test_swap_scores(benchmark, sized_tracks):
    """qc_swap: close track pairs per frame (KD-tree) and their swap fit."""
    snapshot = TracksSnapshot.from_tracks(sized_tracks)
    settings = ScoreSettings()
    benchmark.pedantic(
        lambda: swap_scores(snapshot, settings), rounds=ROUNDS, iterations=1
    )


def test_review_items(benchmark, sized_tracks):
    """Pick and group the high-scoring links (rebuilt on every threshold change)."""
    snapshot, scores = _scores(sized_tracks)
    benchmark.pedantic(
        lambda: review_items(snapshot, scores, SCORE, THRESHOLD),
        rounds=ROUNDS,
        iterations=1,
    )


def test_parents_of(benchmark, sized_tracks):
    """Parent of every node, one bulk query (part of every status refresh)."""
    benchmark.pedantic(lambda: parents_of(sized_tracks), rounds=ROUNDS, iterations=1)


def test_link_status_all_nodes(benchmark, bench_params):
    """Kept/changed/new for every node against the qc_parent0 baseline."""
    tracks = _tracks(bench_params)
    set_baseline(tracks)
    benchmark.pedantic(lambda: link_status(tracks), rounds=ROUNDS, iterations=1)


def test_write_link_scores(benchmark, bench_params):
    """Write all scores as edge attributes and to the links' target nodes.

    Fresh tracks with a baseline every round, as after a first run's set_baseline.
    """
    _, scores = _scores(_tracks(bench_params))

    def setup():
        tracks = _tracks(bench_params)
        set_baseline(tracks)
        return (tracks,), {}

    benchmark.pedantic(
        lambda tracks: write_link_scores(tracks, scores),
        setup=setup,
        rounds=ROUNDS,
        iterations=1,
    )


def test_set_baseline(benchmark, bench_params):
    """First run: add the qc_* features and record every node's parent."""

    def setup():
        return (_tracks(bench_params),), {}

    benchmark.pedantic(
        lambda tracks: set_baseline(tracks), setup=setup, rounds=ROUNDS, iterations=1
    )


# ----------------------------------------------------------------------------------
# Proofreading widget (GUI)
# ----------------------------------------------------------------------------------


def _build_proofreading_app(make_napari_viewer, tracks):
    """Viewer with every widget (Table, tree, Proofreading) and the tracks loaded."""
    from napari_track_edit.application_menus import StartupWidget
    from napari_track_edit.application_menus.proofreading_widget import (
        ProofreadingWidget,
    )
    from napari_track_edit.data_views.views_coordinator.tracks_viewer import (
        TracksViewer,
    )

    viewer = make_napari_viewer()
    StartupWidget(viewer, mode="all")
    tv = TracksViewer.get_instance(viewer)
    tv.tracks_list.add_tracks(tracks, "synthetic")
    widget = viewer.window._qt_window.findChild(ProofreadingWidget)
    assert widget is not None
    # scoring again after each edit would run in the background during the timings
    widget.live.setChecked(False)
    return tv, widget


def _run_and_wait(widget, qtbot):
    widget.run()
    qtbot.waitUntil(lambda: not widget.running, timeout=RUN_TIMEOUT_MS)


def _ran_app(make_napari_viewer, qtbot, bench_params):
    """App on fresh tracks with one finished run (qc_* columns exist)."""
    tv, widget = _build_proofreading_app(make_napari_viewer, _tracks(bench_params))
    _run_and_wait(widget, qtbot)
    assert widget.model.rowCount() > 0, "no review items: nothing to benchmark"
    return tv, widget


def test_run_first(benchmark, make_napari_viewer, qtbot, bench_params):
    """Run -> list shown on tracks without qc_* columns (baseline + full refresh)."""
    tv, widget = _build_proofreading_app(make_napari_viewer, _tracks(bench_params))

    def setup():
        tv.tracks_list.add_tracks(_tracks(bench_params), "synthetic")
        qtbot.wait(1)
        return (), {}

    benchmark.pedantic(
        lambda: _run_and_wait(widget, qtbot),
        setup=setup,
        rounds=ROUNDS,
        iterations=1,
    )
    assert widget.model.rowCount() > 0


def test_run_again(benchmark, make_napari_viewer, qtbot, bench_params):
    """Run -> list shown on tracks scored before (Table patched, no full refresh)."""
    _, widget = _ran_app(make_napari_viewer, qtbot, bench_params)
    benchmark.pedantic(
        lambda: _run_and_wait(widget, qtbot), rounds=ROUNDS, iterations=1
    )
    assert widget.model.rowCount() > 0


def test_update_review_list(benchmark, make_napari_viewer, qtbot, bench_params):
    """Rebuild the list from the stored scores (review-by or threshold changed)."""
    _, widget = _ran_app(make_napari_viewer, qtbot, bench_params)
    benchmark.pedantic(widget.update_review_list, rounds=ROUNDS, iterations=1)


def test_refresh_status_after_edit(benchmark, make_napari_viewer, qtbot, bench_params):
    """Status of every item after a user edit (deleting a listed link).

    Each round undoes the previous round's edit and deletes the same link again, so
    every round refreshes the same state.
    """
    from funtracks.user_actions import UserDeleteEdge

    tv, widget = _ran_app(make_napari_viewer, qtbot, bench_params)
    tracks = tv.tracks
    link = widget.item_at(0).links[0]
    edited = []

    def setup():
        if edited:
            tracks.undo()
        UserDeleteEdge(tracks, link)
        edited.append(link)
        qtbot.wait(1)  # let the edit's own (deferred) status refresh run first
        return (), {}

    benchmark.pedantic(widget.refresh_status, setup=setup, rounds=ROUNDS, iterations=1)
    assert "link changed" in widget.model.status


def test_links_correct_and_next(benchmark, make_napari_viewer, qtbot, bench_params):
    """ "Links correct": mark the item reviewed, patch the Table, select the next item.

    Selecting the next item selects its nodes and centres the view on them. Each
    round starts from the first item selected and not reviewed.
    """
    _, widget = _ran_app(make_napari_viewer, qtbot, bench_params)
    targets = widget.item_at(0).targets

    def setup():
        set_nodes(widget.session.run_tracks, targets, REVIEWED, False)
        widget.refresh_status()
        widget.table.clearSelection()
        widget.table.selectRow(0)
        qtbot.wait(1)
        return (), {}

    def links_correct_and_next():
        widget.links_correct_and_next()
        qtbot.wait(1)

    benchmark.pedantic(links_correct_and_next, setup=setup, rounds=ROUNDS, iterations=1)
    assert widget._selected_row() not in (None, 0)


def test_patch_views(benchmark, make_napari_viewer, qtbot, bench_params):
    """Patch the track table and the Table widget for 100 nodes (no full refresh)."""
    _, widget = _ran_app(make_napari_viewer, qtbot, bench_params)
    nodes = widget.scores.edges[:N_PATCH, 1]
    values = {REVIEWED: True, node_key(SCORE): np.ones(len(nodes))}
    benchmark.pedantic(
        lambda: widget.session.patch_views(nodes, values),
        rounds=ROUNDS,
        iterations=1,
    )


@pytest.mark.parametrize("n_selected", [1, 200, 1000])
def test_mark_buttons_on_selection(
    benchmark, make_napari_viewer, qtbot, bench_params, n_selected
):
    """Check which "Mark the selected nodes" buttons apply after the selection
    changed (runs on every selection change): the selected nodes and their
    neighbours only. 1000 is MARK_CHECK_LIMIT, the largest selection checked."""
    from napari_track_edit.application_menus.proofreading_widget import (
        MARK_CHECK_LIMIT,
    )

    assert n_selected <= MARK_CHECK_LIMIT
    tv, widget = _ran_app(make_napari_viewer, qtbot, bench_params)
    nodes = [int(n) for n in tv.tracks.graph_solution.node_ids()][:n_selected]
    tv.selected_nodes.add_list(nodes, append=False)
    qtbot.wait(1)
    benchmark.pedantic(widget.update_mark_buttons, rounds=ROUNDS, iterations=1)


def test_mark_division(benchmark, make_napari_viewer, qtbot, bench_params):
    """ "Division reviewed" on a selected daughter: plan, write the mother's and the
    daughters' flags, patch the Table, refresh the list's status (toggles on and
    off in turn)."""
    from napari_track_edit.proofreading.marks import DIVISION

    tv, widget = _ran_app(make_napari_viewer, qtbot, bench_params)
    edges = widget.scores.edges
    sources, counts = np.unique(edges[:, 0], return_counts=True)
    mother = int(sources[counts >= 2][0])
    daughter = int(edges[edges[:, 0] == mother, 1][0])
    tv.selected_nodes.add_list([daughter], append=False)
    qtbot.wait(1)

    def mark():
        widget.mark_selection(DIVISION)
        qtbot.wait(1)

    benchmark.pedantic(mark, rounds=ROUNDS, iterations=1)
    assert "division" in widget.status.text()


def test_show_item_panel(benchmark, make_napari_viewer, qtbot, bench_params):
    """The "Next to fix" panel for one item: its problems (one icon per problem, the
    pattern hints) and its text, built again each round (as for a newly selected
    item; the icons come from their cache after the first round)."""
    _, widget = _ran_app(make_napari_viewer, qtbot, bench_params)
    widget.table.selectRow(0)
    qtbot.wait(1)

    def setup():
        widget._problems_key = None  # forget the item shown: build it again
        return (), {}

    benchmark.pedantic(widget._update_current, setup=setup, rounds=ROUNDS, iterations=1)
    assert widget.problem_rows
