"""Review marks set on the nodes a person selects (any view: the napari layers, the
Lineage View, the Table), the same flags as the review lists' "correct" buttons.

Each kind of mark applies to some of the selected nodes:

- START ("Start reviewed", qc_start_reviewed): nodes without a parent (track
  starts). The flag of the "Track starts and ends" start items.
- END ("End reviewed", qc_end_reviewed): nodes without children (track ends). The
  flag of the "Track starts and ends" end items.
- NODE ("Node reviewed", qc_node_reviewed): every selected node. It says the
  node itself is right (its segmentation and size), whatever its links: the
  flag of the "Segment size" items about one node, and for the comparison
  (checked_node) a reliable negative for the resegmented / split / fragment
  labels.
- DIVISION ("Division reviewed"): a dividing node (two or more children) marks
  its own division; any other node whose parent divides (a daughter) marks its
  mother's division (mothers are counted once). The
  division as a whole, its number of daughters included, is confirmed: the mother
  gets qc_division_reviewed and every daughter qc_reviewed (the mother->daughter
  links), so that the division lists and the link lists count it as reviewed, and
  the comparison (checked_division) as a reliable negative. The mother's flag
  counts only while every current daughter also has qc_reviewed: a daughter added
  or relinked later opens the division again without clearing anything (see
  review.DIVISION_LISTS and compare's checked_division).

A mark toggles like the other selection buttons: when every node it applies to is
marked already (for DIVISION: every mother has qc_division_reviewed and every
daughter qc_reviewed), it is cleared instead. Unmarking a division clears the
mother's qc_division_reviewed and the qc_reviewed of all its daughters, also of a
daughter whose link was marked reviewed on its own before.

Like all qc_* writes, marks are not in the undo history (see storage). No Qt here.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from funtracks.data_model import Tracks

from napari_track_edit.proofreading.storage import (
    DIVISION_REVIEWED,
    END_REVIEWED,
    NODE_REVIEWED,
    REVIEWED,
    START_REVIEWED,
    current_links,
    existing_nodes,
    node_values,
    set_nodes,
)

START = "start"
END = "end"
NODE = "node"
DIVISION = "division"
#: Every kind of mark, in the order of the buttons.
KINDS = (START, END, NODE, DIVISION)

#: The flag each kind sets (DIVISION also sets qc_reviewed on the daughters).
MARK_KEYS = {
    START: START_REVIEWED,
    END: END_REVIEWED,
    NODE: NODE_REVIEWED,
    DIVISION: DIVISION_REVIEWED,
}

#: What is marked, singular and plural, for messages.
NOUNS = {
    START: ("track start", "track starts"),
    END: ("track end", "track ends"),
    NODE: ("node", "nodes"),
    DIVISION: ("division", "divisions"),
}

#: Why a selected node is skipped, for one node and for several.
SKIP_REASONS = {
    START: ("it has a parent", "they have a parent"),
    END: ("it has children", "they have children"),
    NODE: ("", ""),  # every node: none is skipped
    DIVISION: (
        "it is neither a dividing node nor a daughter",
        "they are neither dividing nodes nor daughters",
    ),
}


@dataclass(frozen=True)
class MarkPlan:
    """What one kind of mark would do with a selection.

    Attributes:
        kind: START, END, NODE or DIVISION.
        nodes: Where the flag goes, in the order of the selection, without repeats
            (for DIVISION the mothers).
        daughters: DIVISION: the children of the mothers (qc_reviewed); () else.
        skipped: Selected nodes that exist but the mark does not apply to (for
            DIVISION, a daughter or mother whose division is marked anyway is not
            skipped).
        missing: Selected nodes that no longer exist.
        selected: Selected nodes that exist.
    """

    kind: str
    nodes: tuple[int, ...]
    daughters: tuple[int, ...] = ()
    skipped: int = 0
    missing: int = 0
    selected: int = 0

    @property
    def key(self) -> str:
        return MARK_KEYS[self.kind]

    def __bool__(self) -> bool:
        return bool(self.nodes)


def _neighbours(
    tracks: Tracks, nodes: list[int], links: np.ndarray | None = None
) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    """Parents and children of each node in the solution now.

    Asked of the graph for these nodes only (cheap for a selection); from the list
    of all links when the graph cannot answer (or ``links`` is given).
    """
    if not nodes:
        return {}, {}
    if links is None:
        graph = tracks.graph_solution
        with contextlib.suppress(Exception):
            parents = graph.predecessors(list(nodes))
            children = graph.successors(list(nodes))
            if isinstance(parents, dict) and isinstance(children, dict):
                return (
                    {int(n): [int(p) for p in parents.get(n, [])] for n in nodes},
                    {int(n): [int(c) for c in children.get(n, [])] for n in nodes},
                )
        links = current_links(tracks)
    wanted = np.asarray(nodes, dtype=np.int64)
    parents_of: dict[int, list[int]] = {int(n): [] for n in nodes}
    children_of: dict[int, list[int]] = {int(n): [] for n in nodes}
    into = links[np.isin(links[:, 1], wanted)]
    for source, target in into.tolist():
        parents_of[target].append(source)
    out = links[np.isin(links[:, 0], wanted)]
    for source, target in out.tolist():
        children_of[source].append(target)
    return parents_of, children_of


def plan_all(
    tracks: Tracks, selected: Iterable[int], kinds: Iterable[str] = KINDS
) -> dict[str, MarkPlan]:
    """What each kind of mark would do with the selected nodes (see the module
    docstring). Only the selected nodes and their neighbours are looked at."""
    selected = [int(n) for n in selected]
    unique = list(dict.fromkeys(selected))
    alive = existing_nodes(tracks, unique)
    missing = len(unique) - len(alive)
    kinds = tuple(kinds)
    parents, children = _neighbours(tracks, alive)
    # second hop, for daughters: the parents' children
    children_of_parent: dict[int, list[int]] = {}
    if DIVISION in kinds:
        hop_parents = list(dict.fromkeys(p for n in alive for p in parents[n]))
        _, children_of_parent = _neighbours(tracks, hop_parents)

    def plan(kind: str, nodes: list[int], daughters: tuple[int, ...] = ()) -> MarkPlan:
        return MarkPlan(
            kind=kind,
            nodes=tuple(nodes),
            daughters=daughters,
            skipped=len(alive) - len(applies[kind]),
            missing=missing,
            selected=len(alive),
        )

    applies: dict[str, list[int]] = {}
    plans: dict[str, MarkPlan] = {}
    if START in kinds:
        applies[START] = [n for n in alive if not parents[n]]
        plans[START] = plan(START, applies[START])
    if END in kinds:
        applies[END] = [n for n in alive if not children[n]]
        plans[END] = plan(END, applies[END])
    if NODE in kinds:
        applies[NODE] = list(alive)
        plans[NODE] = plan(NODE, applies[NODE])
    if DIVISION in kinds:
        mothers: dict[int, list[int]] = {}
        applies[DIVISION] = []
        for n in alive:
            found = False
            if len(children[n]) >= 2:  # a dividing node: its own division
                mothers.setdefault(n, sorted(children[n]))
                found = True
            else:  # a daughter: its mother's division
                for p in parents[n]:
                    siblings = children_of_parent.get(p, [])
                    if len(siblings) >= 2:
                        mothers.setdefault(p, sorted(siblings))
                        found = True
            if found:
                applies[DIVISION].append(n)
        daughters = tuple(dict.fromkeys(d for ds in mothers.values() for d in ds))
        plans[DIVISION] = plan(DIVISION, list(mothers), daughters)
    return plans


def plan_marks(tracks: Tracks, selected: Iterable[int], kind: str) -> MarkPlan:
    """What one kind of mark would do with the selected nodes."""
    return plan_all(tracks, selected, (kind,))[kind]


def is_marked(tracks: Tracks, plan: MarkPlan) -> bool:
    """Whether every node the plan applies to is marked already (DIVISION: every
    mother has qc_division_reviewed and every daughter qc_reviewed). False for an
    empty plan."""
    if not plan.nodes:
        return False
    if not all(bool(v) for v in node_values(tracks, list(plan.nodes), plan.key)):
        return False
    if plan.daughters:
        return all(bool(v) for v in node_values(tracks, list(plan.daughters), REVIEWED))
    return True


def apply_marks(tracks: Tracks, plan: MarkPlan, value: bool) -> dict[str, list[int]]:
    """Set (or clear) the plan's flag; for DIVISION also qc_reviewed on the
    daughters. Returns the nodes written per flag."""
    written = {plan.key: set_nodes(tracks, plan.nodes, plan.key, value)}
    if plan.daughters:
        written[REVIEWED] = set_nodes(tracks, plan.daughters, REVIEWED, value)
    return written


def _count(n: int, pair: tuple[str, str]) -> str:
    return f"{n} {pair[0] if n == 1 else pair[1]}"


def skipped_text(plan: MarkPlan) -> str:
    """Why nodes were skipped, e.g. "3 nodes skipped: they have a parent"; "" when
    none were. Selected nodes that no longer exist are named too."""
    parts = []
    if plan.skipped:
        reason = SKIP_REASONS[plan.kind][0 if plan.skipped == 1 else 1]
        parts.append(f"{_count(plan.skipped, ('node', 'nodes'))} skipped: {reason}")
    if plan.missing:
        parts.append(
            f"{_count(plan.missing, ('selected node', 'selected nodes'))} no longer "
            "exist" + ("s" if plan.missing == 1 else "")
        )
    return "; ".join(parts)


def mark_text(plan: MarkPlan, value: bool) -> str:
    """The status line after marking (value True) or unmarking, e.g. "2 track
    starts marked reviewed (qc_start_reviewed); 3 nodes skipped: they have a
    parent."."""
    what = _count(len(plan.nodes), NOUNS[plan.kind])
    verb = "marked reviewed" if value else "unmarked"
    if plan.kind == DIVISION:
        mothers = "its mother" if len(plan.nodes) == 1 else "the mothers"
        daughters = _count(len(plan.daughters), ("daughter", "daughters"))
        on = "on" if value else "cleared on"
        detail = f"qc_division_reviewed {on} {mothers}, qc_reviewed {on} {daughters}"
        text = f"{what} {verb} ({detail})"
    else:
        text = f"{what} {verb} ({plan.key})"
    skipped = skipped_text(plan)
    return f"{text}; {skipped}." if skipped else f"{text}."


def nothing_text(plan: MarkPlan) -> str:
    """The status line when the mark applies to none of the selected nodes."""
    skipped = skipped_text(plan)
    noun = NOUNS[plan.kind][0]
    return f"No {noun} selected; {skipped}." if skipped else f"No {noun} selected."


def confirmed_divisions(
    tracks: Tracks, mothers: Iterable[int], current: np.ndarray | None = None
) -> dict[int, bool]:
    """Whether each division counts as confirmed now: its mother has
    qc_division_reviewed, it still divides (two or more children), and every
    current daughter has qc_reviewed. A daughter added or relinked after the
    division was marked opens it again, without clearing any flag.

    Args:
        tracks: The tracks.
        mothers: The dividing nodes (deleted ones are not confirmed).
        current: current_links(tracks), if already read.
    """
    mothers = existing_nodes(tracks, mothers)
    result = dict.fromkeys(mothers, False)
    if not mothers:
        return result
    flagged = [
        m
        for m, v in zip(
            mothers, node_values(tracks, mothers, DIVISION_REVIEWED), strict=True
        )
        if v
    ]
    if not flagged:
        return result
    links = current_links(tracks) if current is None else current
    out = links[np.isin(links[:, 0], np.asarray(flagged, dtype=np.int64))]
    daughters = sorted(set(out[:, 1].tolist()))
    ok = dict(
        zip(
            daughters,
            (bool(v) for v in node_values(tracks, daughters, REVIEWED)),
            strict=True,
        )
    )
    children: dict[int, list[int]] = {m: [] for m in flagged}
    for source, target in out.tolist():
        children[source].append(target)
    for m in flagged:
        result[m] = len(children[m]) >= 2 and all(ok[d] for d in children[m])
    return result
