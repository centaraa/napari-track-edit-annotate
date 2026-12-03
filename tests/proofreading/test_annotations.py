"""Tests for napari_track_edit.proofreading.annotations: the qc_* node features that
hold proofreading scores and a person's decisions (outcome, note, interesting).
No Qt needed."""

from __future__ import annotations

import pytest
from funtracks.data_model import Tracks
from funtracks.user_actions import (
    UserDeleteEdge,
    UserDeleteNodes,
    UserUpdateNodesAttrs,
)
from funtracks.utils.tracksdata_utils import create_empty_graph

from napari_track_edit.proofreading import Flag
from napari_track_edit.proofreading.annotations import (
    ACCEPTED,
    CORRECTED,
    MAX_NOTE_CHARS,
    MISSED,
    OUTCOMES,
    QC_FEATURES,
    QC_INTERESTING,
    QC_NOTE,
    QC_OUTCOME,
    QC_SCORE,
    AutoLabels,
    accept_flag,
    apply_auto_labels,
    ensure_qc_features,
    existing_nodes,
    flag_outcomes,
    set_interesting,
    write_outcome,
    write_scores,
)

ALL_NODES = list(range(1, 9))


def _tracks() -> Tracks:
    """Two straight 2D tracks of 4 frames each: nodes 1-4 at y=10, 5-8 at y=60."""
    graph = create_empty_graph(node_attributes=["pos"], ndim=3)
    nodes, indices, edges = [], [], []
    node_id = 1
    for y in (10.0, 60.0):
        for t in range(4):
            nodes.append({"t": t, "pos": [y, 10.0 + t], "solution": True})
            indices.append(node_id)
            if t > 0:
                edges.append(
                    {"source_id": node_id - 1, "target_id": node_id, "solution": True}
                )
            node_id += 1
    graph.bulk_add_nodes(nodes=nodes, indices=indices)
    graph.bulk_add_edges(edges)
    graph._update_metadata(shape=(4, 100, 100))
    return Tracks(graph=graph, ndim=3, time_attr="t")


def _flag(
    nodes: tuple[int, ...],
    anchors: tuple[int, ...] = (),
    score: float = 2.0,
    detector: str = "Jump",
) -> Flag:
    return Flag(
        detector=detector,
        score=score,
        reason="",
        nodes=nodes,
        focus_node=nodes[0],
        time_range=(0, 1),
        track_ids=(1,),
        anchor_nodes=anchors,
    )


def _values(tracks: Tracks, key: str, nodes=None) -> dict[int, object]:
    nodes = ALL_NODES if nodes is None else list(nodes)
    return dict(zip(nodes, tracks.get_nodes_attr(nodes, key), strict=True))


def _label(tracks: Tracks, node: int) -> tuple[str, str]:
    return tracks.get_node_attr(node, QC_OUTCOME), tracks.get_node_attr(node, QC_NOTE)


def _n_undo(tracks: Tracks) -> int:
    return len(tracks.action_history.undo_stack)


def _set_in_table(tracks: Tracks, node: int, key: str, value) -> None:
    """Change a value as the Table does: a user action."""
    UserUpdateNodesAttrs(tracks=tracks, nodes=[node], attrs={key: [value]})


def _count_refreshes(tracks: Tracks) -> list:
    refreshes: list = []
    tracks.refresh.connect(lambda *_: refreshes.append(1))
    return refreshes


# ------------------------------------------------------------ ensure_qc_features


def test_ensure_qc_features_adds_defaults():
    tracks = _tracks()
    assert not any(key in tracks.features for key in QC_FEATURES)

    assert ensure_qc_features(tracks) is True

    for key in QC_FEATURES:
        assert key in tracks.features
        assert tracks.features[key]["feature_type"] == "node"
    assert set(_values(tracks, QC_SCORE).values()) == {0.0}
    assert set(_values(tracks, QC_OUTCOME).values()) == {""}
    assert set(_values(tracks, QC_NOTE).values()) == {""}
    assert {bool(v) for v in _values(tracks, QC_INTERESTING).values()} == {False}
    assert _n_undo(tracks) == 0


def test_ensure_qc_features_manual_annotation_only_on_decisions():
    tracks = _tracks()
    ensure_qc_features(tracks)
    for key in (QC_OUTCOME, QC_NOTE, QC_INTERESTING):
        assert tracks.features[key].get("manual_annotation") is True
    # the score is computed, so it is not editable in the Table
    assert not tracks.features[QC_SCORE].get("manual_annotation", False)
    assert tracks.features[QC_INTERESTING]["value_type"] == "bool"
    assert tracks.features[QC_OUTCOME]["value_type"] == "str"
    assert tracks.features[QC_SCORE]["value_type"] == "float"


def test_ensure_qc_features_idempotent():
    tracks = _tracks()
    assert ensure_qc_features(tracks)
    write_outcome(tracks, [2], CORRECTED, note="kept")
    write_scores(tracks, [_flag((2,), score=3.0)])
    features_before = {key: dict(tracks.features[key]) for key in QC_FEATURES}

    assert ensure_qc_features(tracks) is False

    assert {key: dict(tracks.features[key]) for key in QC_FEATURES} == features_before
    assert _label(tracks, 2) == (CORRECTED, "kept")
    assert tracks.get_node_attr(2, QC_SCORE) == pytest.approx(3.0)


def test_ensure_qc_features_keeps_existing_feature():
    # a qc_note column the user made in the Table earlier is left alone
    tracks = _tracks()
    tracks.add_feature(
        QC_NOTE,
        {
            "feature_type": "node",
            "value_type": "str",
            "num_values": 1,
            "display_name": "my note",
            "default_value": "",
            "manual_annotation": True,
        },
    )
    assert ensure_qc_features(tracks) is True  # the other three were added
    assert tracks.features[QC_NOTE]["display_name"] == "my note"
    assert all(key in tracks.features for key in QC_FEATURES)


# ------------------------------------------------------------ existing_nodes


def test_existing_nodes_keeps_order_drops_repeats_and_deleted():
    tracks = _tracks()
    UserDeleteNodes(tracks, [3])
    assert existing_nodes(tracks, [4, 2, 3, 4, 99, 1]) == [4, 2, 1]
    assert existing_nodes(tracks, []) == []
    assert all(type(n) is int for n in existing_nodes(tracks, [2.0, 1]))


# ------------------------------------------------------------ write_outcome


def test_write_outcome_sets_outcome_and_note():
    tracks = _tracks()
    assert write_outcome(tracks, [2, 3], ACCEPTED, note="looked") == [2, 3]
    outcomes = _values(tracks, QC_OUTCOME)
    assert outcomes == {n: ACCEPTED if n in (2, 3) else "" for n in ALL_NODES}
    assert _values(tracks, QC_NOTE, [2, 3]) == {2: "looked", 3: "looked"}
    assert tracks.get_node_attr(1, QC_NOTE) == ""


def test_write_outcome_unknown_outcome():
    tracks = _tracks()
    with pytest.raises(ValueError, match="Unknown outcome"):
        write_outcome(tracks, [1], "wrong")
    assert set(OUTCOMES) == {"", ACCEPTED, CORRECTED, MISSED}


def test_write_outcome_empty_note_keeps_note():
    tracks = _tracks()
    write_outcome(tracks, [1], CORRECTED, note="first")
    write_outcome(tracks, [1], "")
    assert _label(tracks, 1) == ("", "first")


def test_write_outcome_notes_not_duplicated():
    tracks = _tracks()
    for note in ("a", "b", "a", "b"):
        write_outcome(tracks, [1], CORRECTED, note=note)
    assert tracks.get_node_attr(1, QC_NOTE) == "a; b"


def test_write_outcome_note_capped():
    tracks = _tracks()
    write_outcome(tracks, [1], CORRECTED, note="x" * (MAX_NOTE_CHARS + 50))
    note = tracks.get_node_attr(1, QC_NOTE)
    assert len(note) == MAX_NOTE_CHARS
    # a full note stays full: more text is cut off
    write_outcome(tracks, [1], CORRECTED, note="more")
    assert tracks.get_node_attr(1, QC_NOTE) == note

    write_outcome(tracks, [2], CORRECTED, note="y" * (MAX_NOTE_CHARS - 3))
    write_outcome(tracks, [2], CORRECTED, note="abcdef")
    note = tracks.get_node_attr(2, QC_NOTE)
    assert len(note) == MAX_NOTE_CHARS
    assert note.endswith("; a")


@pytest.mark.parametrize("old", [CORRECTED, MISSED])
def test_write_outcome_without_overwrite_keeps_corrected_and_missed(old):
    tracks = _tracks()
    write_outcome(tracks, [1], old, note="edit")
    write_outcome(tracks, [2], ACCEPTED)

    written = write_outcome(tracks, [1, 2, 3], ACCEPTED, note="ok", overwrite=False)

    assert written == [2, 3]
    assert _label(tracks, 1) == (old, "edit")
    assert _values(tracks, QC_OUTCOME, [2, 3]) == {2: ACCEPTED, 3: ACCEPTED}

    # with overwrite (the default) it is replaced
    assert write_outcome(tracks, [1], ACCEPTED) == [1]
    assert tracks.get_node_attr(1, QC_OUTCOME) == ACCEPTED


def test_write_outcome_skips_deleted_nodes():
    tracks = _tracks()
    UserDeleteNodes(tracks, [4])
    assert write_outcome(tracks, [4, 3], CORRECTED) == [3]
    assert write_outcome(tracks, [4], CORRECTED) == []


def test_writes_are_outside_undo_history():
    tracks = _tracks()
    refreshes = _count_refreshes(tracks)

    write_outcome(tracks, [1, 2], CORRECTED, note="a")
    accept_flag(tracks, _flag((3,)))
    set_interesting(tracks, [7], True)
    write_scores(tracks, [_flag((8,), score=1.0)])
    apply_auto_labels(tracks, {6: (MISSED, "moved")}, AutoLabels())

    assert _n_undo(tracks) == 0
    assert not tracks.undo()
    # one refresh per write, so views update
    assert len(refreshes) == 5
    # nothing to write: no refresh
    write_outcome(tracks, [], ACCEPTED)
    set_interesting(tracks, [], True)
    apply_auto_labels(tracks, {}, AutoLabels())
    assert len(refreshes) == 5


def test_undo_after_write_undoes_user_edit():
    tracks = _tracks()
    UserDeleteEdge(tracks, (2, 3))
    assert not tracks.graph_solution.has_edge(2, 3)
    write_outcome(tracks, [2, 3], MISSED, note="removed link 2→3")

    assert tracks.undo()

    assert tracks.graph_solution.has_edge(2, 3)
    # the bookkeeping is not undone by the user's undo
    assert _values(tracks, QC_OUTCOME, [2, 3]) == {2: MISSED, 3: MISSED}


# ------------------------------------------------------------ accept_flag


def test_accept_flag_on_anchor_nodes_only():
    tracks = _tracks()
    flag = _flag((1, 2, 3), anchors=(2,))

    assert accept_flag(tracks, flag) == [2]

    assert _values(tracks, QC_OUTCOME) == {
        n: ACCEPTED if n == 2 else "" for n in ALL_NODES
    }
    assert tracks.get_node_attr(2, QC_NOTE) == ""
    assert flag_outcomes(tracks, [flag]) == [ACCEPTED]


def test_accept_flag_without_anchors_uses_focus_node():
    tracks = _tracks()
    flag = _flag((3, 4))  # no anchor_nodes: the focus node, 3
    assert accept_flag(tracks, flag) == [3]
    assert flag_outcomes(tracks, [flag]) == [ACCEPTED]


@pytest.mark.parametrize("old", [CORRECTED, MISSED])
def test_accept_flag_never_overwrites(old):
    tracks = _tracks()
    flag = _flag((5, 6), anchors=(5, 6))
    write_outcome(tracks, [5], old, note="edit")

    assert accept_flag(tracks, flag) == [6]

    assert _values(tracks, QC_OUTCOME, [5, 6]) == {5: old, 6: ACCEPTED}
    assert tracks.get_node_attr(5, QC_NOTE) == "edit"
    assert flag_outcomes(tracks, [flag]) == [CORRECTED]


# ------------------------------------------------------------ flag_outcomes


def test_flag_outcomes_without_qc_features():
    tracks = _tracks()
    flags = [_flag((1, 2), (2,)), _flag((5, 6))]
    assert flag_outcomes(tracks, flags) == ["", ""]
    # reading does not add the columns
    assert QC_OUTCOME not in tracks.features
    assert flag_outcomes(tracks, []) == []


def test_flag_outcomes_mixed_anchors():
    tracks = _tracks()
    flag = _flag((4, 8), anchors=(4, 8))
    write_outcome(tracks, [4], ACCEPTED)
    # accepted only when all anchors are
    assert flag_outcomes(tracks, [flag]) == [""]
    write_outcome(tracks, [8], ACCEPTED)
    assert flag_outcomes(tracks, [flag]) == [ACCEPTED]
    # corrected when any anchor is corrected or missed
    write_outcome(tracks, [8], MISSED)
    assert flag_outcomes(tracks, [flag]) == [CORRECTED]
    write_outcome(tracks, [4], CORRECTED)
    write_outcome(tracks, [8], "")
    assert flag_outcomes(tracks, [flag]) == [CORRECTED]


@pytest.mark.parametrize(
    ("typed", "expected"),
    [
        (" Accepted ", ACCEPTED),
        ("ACCEPTED", ACCEPTED),
        ("Corrected\n", CORRECTED),
        ("\tmissed", CORRECTED),
        ("maybe", ""),
    ],
)
def test_flag_outcomes_normalise_typed_values(typed, expected):
    tracks = _tracks()
    ensure_qc_features(tracks)
    _set_in_table(tracks, 2, QC_OUTCOME, typed)
    assert flag_outcomes(tracks, [_flag((1, 2), anchors=(2,))]) == [expected]


def test_flag_outcomes_shared_nodes():
    # a node in another flag that is not its anchor does not decide it
    tracks = _tracks()
    first = _flag((1, 2, 3), anchors=(2,))
    second = _flag((2, 3, 4), anchors=(3,))
    write_outcome(tracks, [2], CORRECTED)
    assert flag_outcomes(tracks, [first, second]) == [CORRECTED, ""]

    # shared anchors: deciding one node decides both flags
    pair_a = _flag((5, 6), anchors=(5, 6))
    pair_b = _flag((6, 7), anchors=(6, 7))
    write_outcome(tracks, [6], CORRECTED)
    assert flag_outcomes(tracks, [pair_a, pair_b]) == [CORRECTED, CORRECTED]


def test_flag_outcomes_with_deleted_anchors():
    tracks = _tracks()
    flag = _flag((4, 8), anchors=(4, 8))
    other = _flag((1, 2), anchors=(1,))
    write_outcome(tracks, [4], ACCEPTED)
    assert flag_outcomes(tracks, [flag, other]) == ["", ""]

    # the anchor without an outcome is gone: the one left decides
    UserDeleteNodes(tracks, [8])
    assert flag_outcomes(tracks, [flag, other]) == [ACCEPTED, ""]

    # all anchors deleted: the flag was dealt with by deleting it
    UserDeleteNodes(tracks, [4])
    assert flag_outcomes(tracks, [flag, other]) == [CORRECTED, ""]
    assert accept_flag(tracks, flag) == []


# ------------------------------------------------------------ set_interesting


def test_set_interesting():
    tracks = _tracks()
    UserDeleteNodes(tracks, [8])
    assert set_interesting(tracks, [2, 3, 8], True) == [2, 3]
    nodes = ALL_NODES[:-1]
    values = {n: bool(v) for n, v in _values(tracks, QC_INTERESTING, nodes).items()}
    assert values == {n: n in (2, 3) for n in nodes}

    set_interesting(tracks, [3], False)
    assert not bool(tracks.get_node_attr(3, QC_INTERESTING))
    assert bool(tracks.get_node_attr(2, QC_INTERESTING))
    # independent of the outcome
    assert set(_values(tracks, QC_OUTCOME, nodes).values()) == {""}
    assert _n_undo(tracks) == 1  # only the deletion


# ------------------------------------------------------------ write_scores


def test_write_scores_takes_highest_score():
    tracks = _tracks()
    flags = [_flag((1, 2, 3), score=2.0), _flag((3, 4), score=5.0)]

    changed = write_scores(tracks, flags)

    assert changed == 4
    assert _values(tracks, QC_SCORE) == pytest.approx(
        {1: 2.0, 2: 2.0, 3: 5.0, 4: 5.0, 5: 0.0, 6: 0.0, 7: 0.0, 8: 0.0}
    )
    # the same flags again change nothing and add no action to undo
    assert write_scores(tracks, flags) == 0
    assert _n_undo(tracks) == 0


def test_write_scores_resets_stale_scores():
    tracks = _tracks()
    write_scores(tracks, [_flag((1, 2), score=3.0), _flag((5,), score=1.5)])

    # a later run flags other nodes: 1 and 5 are no longer flagged
    changed = write_scores(tracks, [_flag((2, 6), score=4.0)])

    assert changed == 4  # 1 and 5 back to 0, 2 from 3 to 4, 6 from 0 to 4
    assert _values(tracks, QC_SCORE) == pytest.approx(
        {1: 0.0, 2: 4.0, 3: 0.0, 4: 0.0, 5: 0.0, 6: 4.0, 7: 0.0, 8: 0.0}
    )

    assert write_scores(tracks, []) == 2
    assert set(_values(tracks, QC_SCORE).values()) == {0.0}


def test_write_scores_without_flags_adds_columns():
    tracks = _tracks()
    refreshes = _count_refreshes(tracks)
    assert write_scores(tracks, []) == 0
    assert all(key in tracks.features for key in QC_FEATURES)
    assert _n_undo(tracks) == 0
    assert refreshes == []  # nothing written


def test_write_scores_ignores_deleted_nodes():
    tracks = _tracks()
    UserDeleteNodes(tracks, [4])
    assert write_scores(tracks, [_flag((3, 4), score=2.0)]) == 1
    assert tracks.get_node_attr(3, QC_SCORE) == pytest.approx(2.0)


def test_write_scores_does_not_touch_decisions():
    tracks = _tracks()
    flag = _flag((1, 2), anchors=(2,), score=2.0)
    write_outcome(tracks, [2], CORRECTED, note="Jump")
    set_interesting(tracks, [1], True)
    write_scores(tracks, [flag])
    write_scores(tracks, [])
    assert flag_outcomes(tracks, [flag]) == [CORRECTED]
    assert tracks.get_node_attr(2, QC_NOTE) == "Jump"
    assert bool(tracks.get_node_attr(1, QC_INTERESTING))


# ------------------------------------------------------------ apply_auto_labels


def test_auto_labels_write_and_take_back():
    tracks = _tracks()
    state = AutoLabels()
    desired = {
        2: (CORRECTED, "Jump: removed link 2→3"),
        3: (CORRECTED, "Jump: removed link 2→3"),
        6: (MISSED, "moved"),
    }

    assert apply_auto_labels(tracks, desired, state) == 3

    assert _label(tracks, 2) == (CORRECTED, "Jump: removed link 2→3")
    assert _label(tracks, 6) == (MISSED, "moved")
    assert state.written == desired
    assert state.before == dict.fromkeys(desired, ("", ""))
    assert _n_undo(tracks) == 0

    # the same again: nothing to write
    assert apply_auto_labels(tracks, desired, state) == 0

    # the change to 6 was undone: its label is taken back
    del desired[6]
    assert apply_auto_labels(tracks, desired, state) == 1
    assert _label(tracks, 6) == ("", "")
    assert 6 not in state.written
    assert 6 not in state.before

    # all undone
    assert apply_auto_labels(tracks, {}, state) == 2
    assert set(_values(tracks, QC_OUTCOME).values()) == {""}
    assert state.written == {}
    assert state.before == {}


def test_auto_labels_update_own_value():
    tracks = _tracks()
    state = AutoLabels()
    apply_auto_labels(tracks, {2: (MISSED, "moved")}, state)
    # a flag now covers it, or the note grew
    assert apply_auto_labels(tracks, {2: (CORRECTED, "Jump: moved")}, state) == 1
    assert _label(tracks, 2) == (CORRECTED, "Jump: moved")
    # taking it back restores the value from before the first automatic write
    apply_auto_labels(tracks, {}, state)
    assert _label(tracks, 2) == ("", "")


@pytest.mark.parametrize("outcome", [ACCEPTED, CORRECTED, MISSED])
def test_auto_labels_never_override_a_person(outcome):
    tracks = _tracks()
    write_outcome(tracks, [2], outcome, note="by hand")
    state = AutoLabels()

    assert apply_auto_labels(tracks, {2: (CORRECTED, "Jump: moved")}, state) == 0

    assert _label(tracks, 2) == (outcome, "by hand")
    assert state.written == {}
    assert apply_auto_labels(tracks, {}, state) == 0
    assert _label(tracks, 2) == (outcome, "by hand")


def test_auto_labels_keep_a_note_without_outcome():
    # only the outcome decides whether the node is free; the note is replaced
    tracks = _tracks()
    write_outcome(tracks, [2], "", note="look")
    state = AutoLabels()
    assert apply_auto_labels(tracks, {2: (MISSED, "moved")}, state) == 1
    assert _label(tracks, 2) == (MISSED, "moved")
    # and given back when taken back
    apply_auto_labels(tracks, {}, state)
    assert _label(tracks, 2) == ("", "look")


@pytest.mark.parametrize("change", ["outcome", "note"])
def test_auto_labels_person_changes_value_afterwards(change):
    tracks = _tracks()
    state = AutoLabels()
    apply_auto_labels(tracks, {2: (CORRECTED, "Jump: moved")}, state)

    # the person edits the value in the Table
    if change == "outcome":
        _set_in_table(tracks, 2, QC_OUTCOME, ACCEPTED)
        expected = (ACCEPTED, "Jump: moved")
    else:
        _set_in_table(tracks, 2, QC_NOTE, "my words")
        expected = (CORRECTED, "my words")

    # theirs from now on: neither updated nor taken back
    assert apply_auto_labels(tracks, {2: (MISSED, "other")}, state) == 0
    assert _label(tracks, 2) == expected
    assert state.written == {}
    assert apply_auto_labels(tracks, {}, state) == 0
    assert _label(tracks, 2) == expected


def test_auto_labels_overridable_accepted():
    tracks = _tracks()
    written = accept_flag(tracks, _flag((2,), anchors=(2,)))
    state = AutoLabels(overridable=set(written))

    # a later change to the accepted flag turns it into corrected
    assert apply_auto_labels(tracks, {2: (CORRECTED, "Jump: moved")}, state) == 1
    assert _label(tracks, 2) == (CORRECTED, "Jump: moved")
    assert state.before == {2: (ACCEPTED, "")}

    # undone: accepted again
    assert apply_auto_labels(tracks, {}, state) == 1
    assert _label(tracks, 2) == (ACCEPTED, "")


def test_auto_labels_skip_deleted_nodes_and_cap_note():
    tracks = _tracks()
    state = AutoLabels()
    UserDeleteNodes(tracks, [4])
    long_note = "z" * (MAX_NOTE_CHARS + 20)

    written = apply_auto_labels(
        tracks, {4: (CORRECTED, "deleted node 4"), 3: (CORRECTED, long_note)}, state
    )

    assert written == 1
    assert 4 not in state.written
    assert tracks.get_node_attr(3, QC_NOTE) == long_note[:MAX_NOTE_CHARS]
    # the capped note is what was written, so it is still recognised as automatic
    assert apply_auto_labels(tracks, {}, state) == 1
    assert _label(tracks, 3) == ("", "")


def test_auto_labels_written_node_deleted_later():
    tracks = _tracks()
    state = AutoLabels()
    apply_auto_labels(tracks, {4: (MISSED, "moved")}, state)
    UserDeleteNodes(tracks, [4])
    # nothing left to write to
    assert apply_auto_labels(tracks, {}, state) == 0
    # the node comes back with its label (undo restores its attributes)
    tracks.undo()
    assert apply_auto_labels(tracks, {}, state) == 1
    assert _label(tracks, 4) == ("", "")


def test_auto_labels_one_refresh_per_call():
    tracks = _tracks()
    ensure_qc_features(tracks)
    refreshes = _count_refreshes(tracks)
    state = AutoLabels()

    apply_auto_labels(
        tracks,
        {
            1: (MISSED, "a"),
            2: (MISSED, "a"),
            5: (CORRECTED, "Jump: b"),
            6: (CORRECTED, "Jump: b"),
        },
        state,
    )
    assert len(refreshes) == 1

    # nothing changes: no refresh
    apply_auto_labels(tracks, dict(state.written), state)
    assert len(refreshes) == 1

    # some taken back, one new, one updated: still one refresh
    apply_auto_labels(tracks, {1: (CORRECTED, "Jump: a"), 7: (MISSED, "c")}, state)
    assert len(refreshes) == 2
    assert _values(tracks, QC_OUTCOME) == {
        n: {1: CORRECTED, 7: MISSED}.get(n, "") for n in ALL_NODES
    }


def test_auto_labels_add_qc_features():
    tracks = _tracks()
    assert apply_auto_labels(tracks, {}, AutoLabels()) == 0
    assert all(key in tracks.features for key in QC_FEATURES)


# ------------------------------------------------------------ geff


def test_geff_round_trip(tmp_path):
    # the plugin patches geff's writing of string properties (qc_outcome, qc_note),
    # so import it before writing
    from funtracks.import_export import import_from_geff

    from napari_track_edit.import_export import geff_io

    tracks = _tracks()
    write_scores(tracks, [_flag((1, 2), score=2.5), _flag((6, 7), score=1.25)])
    state = AutoLabels()
    apply_auto_labels(
        tracks,
        {1: (CORRECTED, "Jump: removed link 1→2"), 4: (MISSED, "moved")},
        state,
    )
    write_outcome(tracks, [2], CORRECTED, note="Jump")
    accept_flag(tracks, _flag((6, 7), anchors=(7,)))
    set_interesting(tracks, [5, 7], True)
    _set_in_table(tracks, 5, QC_NOTE, "look again")

    path = tmp_path / "tracks.geff"
    geff_io.write_geff_over(tracks, path)
    loaded = import_from_geff(path)

    for key, (_, _, manual) in QC_FEATURES.items():
        assert key in loaded.features
        assert loaded.features[key].get("manual_annotation", False) == manual
    assert _values(loaded, QC_SCORE) == pytest.approx(_values(tracks, QC_SCORE))
    for key in (QC_OUTCOME, QC_NOTE):
        got = _values(loaded, key)
        assert all(isinstance(v, str) for v in got.values())
        assert got == _values(tracks, key)
    assert {n: bool(v) for n, v in _values(loaded, QC_INTERESTING).items()} == {
        n: n in (5, 7) for n in ALL_NODES
    }
    assert _values(loaded, QC_OUTCOME, [1, 2, 4, 7]) == {
        1: CORRECTED,
        2: CORRECTED,
        4: MISSED,
        7: ACCEPTED,
    }
    assert loaded.get_node_attr(1, QC_NOTE) == "Jump: removed link 1→2"
    assert loaded.get_node_attr(5, QC_NOTE) == "look again"
    flags = [_flag((1, 2), anchors=(2,)), _flag((6, 7), anchors=(7,)), _flag((3,))]
    assert flag_outcomes(loaded, flags) == [CORRECTED, ACCEPTED, ""]
    # the loaded columns are complete: nothing to add
    assert ensure_qc_features(loaded) is False
