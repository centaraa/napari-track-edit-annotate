"""Store proofreading results and decisions as node features (annotation columns).

The columns are ordinary node features, so they show in the Table, are saved in the
geff and come back when it is loaded again:

- ``qc_score`` (float, computed): highest score of the flags a node is part of, 0 for
  nodes nothing flagged. Read-only in the Table; the lineage view can colour by it.
- ``qc_outcome`` (str, annotation): what a person decided:

  - ``""``: not decided.
  - ``"accepted"``: looked at, and it is correct.
  - ``"corrected"``: it was wrong, and the person edited it.
  - ``"missed"``: the person corrected an error that no flag pointed to. These show
    which errors the checks miss.

- ``qc_note`` (str, annotation): the check's name and what was changed, e.g.
  "Jump: removed link 12→13". Editable in the Table.
- ``qc_interesting`` (bool, annotation): biologically interesting, whatever the
  outcome. Can be set on any selection.

``qc_interesting`` is bool but kept out of the Groups list (see groups.py): deleting a
group deletes its column, which would throw away all the marks.

A flag's outcome is stored on its anchor nodes (Flag.anchor_nodes) and, when it was
corrected, on the nodes the edits touched. Flags can share anchors (three tracks close
together give three pair flags), so outcomes are per node:

- A flag is corrected when any of its anchors is corrected or missed, or when all its
  anchors were deleted; accepted when all its anchors are accepted; else undecided.
- Accepting never overwrites "corrected" or "missed" on a node.

"corrected" and "missed" are written automatically from the net changes a person
made (see recording.ChangeTracker and apply_auto_labels), and taken back when the
changes are undone. Values a person set (in the Table or with the widget's buttons) are
never changed by that.

All writes here are direct, outside the undo history: they are bookkeeping, and the
user's next undo should undo their own last edit. They can be changed in the Table.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from funtracks.data_model import Tracks

from napari_track_edit.proofreading.base import Flag

QC_SCORE = "qc_score"
QC_OUTCOME = "qc_outcome"
QC_NOTE = "qc_note"
QC_INTERESTING = "qc_interesting"

ACCEPTED = "accepted"
CORRECTED = "corrected"
MISSED = "missed"
OUTCOMES = ("", ACCEPTED, CORRECTED, MISSED)

#: Notes are capped like the Table's text annotations.
MAX_NOTE_CHARS = 150

# key -> (value_type, default, editable annotation in the Table)
QC_FEATURES: dict[str, tuple[str, float | bool | str, bool]] = {
    QC_SCORE: ("float", 0.0, False),
    QC_OUTCOME: ("str", "", True),
    QC_NOTE: ("str", "", True),
    QC_INTERESTING: ("bool", False, True),
}


def ensure_qc_features(tracks: Tracks) -> bool:
    """Add the qc_* node features that the tracks don't have yet.

    New features start at their default for every node: 0.0, "" or False.

    Returns:
        Whether any feature was added.
    """
    added = False
    for key, (value_type, default, manual) in QC_FEATURES.items():
        if key in tracks.features:
            continue
        feature = {
            "feature_type": "node",
            "value_type": value_type,
            "num_values": 1,
            "display_name": key,
            "default_value": default,
        }
        if manual:
            feature["manual_annotation"] = True
        tracks.add_feature(key, feature)
        added = True
    return added


def existing_nodes(tracks: Tracks, nodes: Iterable[int]) -> list[int]:
    """The nodes that are still in the solution, in order, without repeats."""
    graph = tracks.graph_solution
    seen: set[int] = set()
    result = []
    for node in nodes:
        node = int(node)
        if node not in seen and graph.has_node(node):
            seen.add(node)
            result.append(node)
    return result


def _anchors(flag: Flag) -> tuple[int, ...]:
    return flag.anchor_nodes or (flag.focus_node,)


def flag_outcomes(tracks: Tracks, flags: Sequence[Flag]) -> list[str]:
    """The outcome of each flag ("", "accepted" or "corrected"), from its anchors.

    Reads the graph once for all flags.
    """
    anchors = [existing_nodes(tracks, _anchors(flag)) for flag in flags]
    nodes = sorted({node for group in anchors for node in group})
    values: dict[int, str] = {}
    if QC_OUTCOME in tracks.features and nodes:
        values = dict(zip(nodes, tracks.get_nodes_attr(nodes, QC_OUTCOME), strict=True))
    outcomes = []
    for group in anchors:
        # typed in the Table, so allow "Accepted " and the like
        found = [str(values.get(node) or "").strip().lower() for node in group]
        if not group or any(v in (CORRECTED, MISSED) for v in found):
            # all anchors deleted: the flag was dealt with by deleting it
            outcomes.append(CORRECTED)
        elif all(v == ACCEPTED for v in found):
            outcomes.append(ACCEPTED)
        else:
            outcomes.append("")
    return outcomes


def _add_note(old: str, text: str) -> str:
    if not text or text in old.split("; "):
        return old
    note = f"{old}; {text}" if old else text
    return note[:MAX_NOTE_CHARS]


def _write(tracks: Tracks, attrs_by_node: dict[int, dict[str, object]]) -> None:
    """Write attributes directly, outside the undo history, and refresh once."""
    if not attrs_by_node:
        return
    keys = sorted({key for attrs in attrs_by_node.values() for key in attrs})
    for key in keys:
        nodes = [n for n, attrs in attrs_by_node.items() if key in attrs]
        # private funtracks API: one backend call per key, no undo history entry
        tracks._set_nodes_attrs(nodes, {key: [attrs_by_node[n][key] for n in nodes]})
    tracks.refresh.emit()


def _outcome_attrs(
    tracks: Tracks,
    notes_by_node: dict[int, list[str]],
    outcome: str,
    overwrite: bool,
) -> dict[int, dict[str, object]]:
    """The qc_outcome / qc_note values to write for these nodes (deleted ones left
    out; with overwrite False, corrected or missed nodes left out)."""
    if outcome not in OUTCOMES:
        raise ValueError(f"Unknown outcome {outcome!r}, expected one of {OUTCOMES}")
    ensure_qc_features(tracks)
    nodes = existing_nodes(tracks, notes_by_node)
    if not nodes:
        return {}
    old_outcomes = tracks.get_nodes_attr(nodes, QC_OUTCOME)
    old_notes = tracks.get_nodes_attr(nodes, QC_NOTE)
    attrs: dict[int, dict[str, object]] = {}
    for node, old_outcome, old_note in zip(nodes, old_outcomes, old_notes, strict=True):
        if not overwrite and old_outcome in (CORRECTED, MISSED):
            continue
        note = old_note or ""
        for text in notes_by_node[node]:
            note = _add_note(note, text)
        attrs[node] = {QC_OUTCOME: outcome, QC_NOTE: note}
    return attrs


def write_outcome(
    tracks: Tracks,
    nodes: Iterable[int],
    outcome: str,
    note: str = "",
    overwrite: bool = True,
) -> list[int]:
    """Set qc_outcome on nodes and add a note to their qc_note.

    Args:
        tracks: The tracks to write to.
        nodes: Nodes to write; deleted ones are skipped.
        outcome: One of OUTCOMES.
        note: Text to add to each node's note (kept once, capped at MAX_NOTE_CHARS).
        overwrite: If False, nodes that are already corrected or missed keep that.

    Returns:
        The nodes written to.
    """
    attrs = _outcome_attrs(
        tracks, {int(node): [note] for node in nodes}, outcome, overwrite
    )
    _write(tracks, attrs)
    return list(attrs)


def accept_flag(tracks: Tracks, flag: Flag) -> list[int]:
    """Record that a person looked at a flag and found it correct."""
    return write_outcome(tracks, _anchors(flag), ACCEPTED, overwrite=False)


def set_interesting(tracks: Tracks, nodes: Iterable[int], value: bool) -> list[int]:
    """Mark nodes as biologically interesting (or not)."""
    ensure_qc_features(tracks)
    nodes = existing_nodes(tracks, nodes)
    _write(tracks, {node: {QC_INTERESTING: bool(value)} for node in nodes})
    return nodes


def write_scores(tracks: Tracks, flags: Sequence[Flag]) -> int:
    """Set qc_score to the highest score of the flags each node is part of.

    Nodes that had a score but are no longer flagged go back to 0.

    Returns:
        The number of nodes whose score changed.
    """
    ensure_qc_features(tracks)
    new: dict[int, float] = {}
    for flag in flags:
        for node in flag.nodes:
            new[int(node)] = max(new.get(int(node), 0.0), float(flag.score))

    all_nodes = [int(n) for n in tracks.graph_solution.node_ids()]
    if not all_nodes:
        return 0
    old = dict(zip(all_nodes, tracks.get_nodes_attr(all_nodes, QC_SCORE), strict=True))
    changed = {
        node: new.get(node, 0.0)
        for node in all_nodes
        if float(old[node] or 0.0) != new.get(node, 0.0)
    }
    _write(tracks, {node: {QC_SCORE: score} for node, score in changed.items()})
    return len(changed)


@dataclass
class AutoLabels:
    """Outcomes written automatically, so that they can be updated or taken back.

    Attributes:
        written: (qc_outcome, qc_note) last written per node.
        before: (qc_outcome, qc_note) of the node before the first automatic write.
        overridable: Nodes whose current value may be replaced although it is not
            empty, e.g. "accepted" from Done when the flag is edited later.
    """

    written: dict[int, tuple[str, str]] = field(default_factory=dict)
    before: dict[int, tuple[str, str]] = field(default_factory=dict)
    overridable: set[int] = field(default_factory=set)


def apply_auto_labels(
    tracks: Tracks, desired: dict[int, tuple[str, str]], state: AutoLabels
) -> int:
    """Make the automatic outcomes match ``desired``, in one write.

    - A node in ``desired`` gets that (qc_outcome, qc_note) unless a person has set
      its value: only empty, overridable or earlier automatic values are replaced.
    - A node written automatically before but no longer in ``desired`` (its change
      was undone) gets back its value from before.
    - A node whose value a person changed after the automatic write is left alone
      from then on.

    Returns:
        The number of nodes written.
    """
    ensure_qc_features(tracks)
    nodes = existing_nodes(tracks, set(desired) | set(state.written))
    if not nodes:
        return 0
    current = dict(
        zip(
            nodes,
            zip(
                (str(v or "") for v in tracks.get_nodes_attr(nodes, QC_OUTCOME)),
                (str(v or "") for v in tracks.get_nodes_attr(nodes, QC_NOTE)),
                strict=True,
            ),
            strict=True,
        )
    )
    attrs: dict[int, dict[str, object]] = {}
    for node in nodes:
        value = current[node]
        owned = node in state.written
        if owned and value != state.written[node]:
            # a person changed it: theirs from now on
            state.written.pop(node)
            state.before.pop(node, None)
            continue
        if node in desired:
            want = (desired[node][0], desired[node][1][:MAX_NOTE_CHARS])
            if not owned:
                free = value[0] == "" or node in state.overridable
                if not free:
                    continue
                state.before[node] = value
            if value != want:
                attrs[node] = {QC_OUTCOME: want[0], QC_NOTE: want[1]}
            state.written[node] = want
        elif owned:
            old = state.before.pop(node, ("", ""))
            state.written.pop(node)
            if value != old:
                attrs[node] = {QC_OUTCOME: old[0], QC_NOTE: old[1]}
    _write(tracks, attrs)
    return len(attrs)
