"""Describe what forcing a rule-breaking edit changed.

funtracks forces an edit by deleting the edges that conflict with it: every forced
deletion is a ``UserDeleteEdge`` sub-action of the forced user action (UserAddNode,
UserAddEdge and UserConnectNodes only use ``UserDeleteEdge`` for that). The report is
read from those sub-actions and from the tracks as they are after the edit, so it
names what was really done rather than what the error message predicted.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

from funtracks.actions import ActionGroup, AddEdge, AddNode, DeleteEdge
from funtracks.user_actions import UserDeleteEdge

if TYPE_CHECKING:
    from collections.abc import Iterator

    from funtracks.actions import Action
    from funtracks.data_model import Tracks

#: how to undo a forced edit (the tracks viewer's undo key, see keybindings_config)
UNDO_HINT = "Press Z (Undo) to undo it."

#: Forcing a new cell (UserAddNode, also when painted with UserUpdateSegmentation)
#: always deletes division links: its only forceable conflicts are a division of the
#: track before the new cell (both daughter links are deleted) and a division of the
#: parent track after it (the link to the daughter is deleted).
ADDING_A_CELL_DELETES_DIVISION_LINKS = True


@dataclass(frozen=True)
class ForcedEditReport:
    """What a forced edit changed.

    Attributes:
        text: One line for the user, starting with "Forced:".
        deleted_edges: The edges forcing deleted, in the order funtracks deleted them.
        deleted_division_links: The deleted edges whose source cell divided before
            the edit, grouped by source cell and sorted by target.
    """

    text: str
    deleted_edges: tuple[tuple[int, int], ...]
    deleted_division_links: tuple[tuple[int, int], ...]


def _walk(action: Action) -> Iterator[Action]:
    yield action
    if isinstance(action, ActionGroup):
        for sub_action in action.actions:
            yield from _walk(sub_action)


def _edge(edge) -> tuple[int, int]:
    return int(edge[0]), int(edge[1])


def _links(edges: list[tuple[int, int]], division: bool) -> str:
    kind = "division link" if division else "link"
    names = [f"{u} → {v}" for u, v in edges]
    if len(names) == 1:
        return f"the {kind} {names[0]}"
    return f"the {kind}s {', '.join(names[:-1])} and {names[-1]}"


def _track_start(tracks: Tracks, node: int, added: set[int]) -> str | None:
    """Where the track of ``node`` starts now, if that changed: it starts without a
    parent at ``node`` itself or at a cell the edit added."""

    track_id = int(tracks.get_track_id(node))
    node_times = tracks.get_track_node_times(track_id)
    if not node_times:
        return None
    time, first = node_times[0]
    first = int(first)
    if tracks.predecessors(first) or (first != node and first not in added):
        return None
    return f"track {track_id} now starts at cell {first} in frame {int(time)}"


def describe_forced_edit(tracks: Tracks, action: Action) -> ForcedEditReport:
    """Describe the edges that forcing ``action`` deleted, and what became of them.

    Args:
        tracks: The tracks, after ``action`` was applied.
        action: The forced user action (applied already; it may still wait to be
            added to the history).

    Returns:
        ForcedEditReport: the report. If the action deleted no edge by force, its text
            says so in general terms.
    """

    deleted: list[tuple[int, int]] = []
    removed_from: Counter[int] = Counter()
    added_from: Counter[int] = Counter()
    added_nodes: set[int] = set()
    for sub_action in _walk(action):
        if isinstance(sub_action, UserDeleteEdge):
            deleted.extend(
                _edge(basic.edge)
                for basic in sub_action.actions
                if isinstance(basic, DeleteEdge)
            )
        elif isinstance(sub_action, DeleteEdge):
            removed_from[_edge(sub_action.edge)[0]] += 1
        elif isinstance(sub_action, AddEdge):
            added_from[_edge(sub_action.edge)[0]] += 1
        elif isinstance(sub_action, AddNode):
            added_nodes.add(int(sub_action.node))

    if not deleted:
        return ForcedEditReport(
            text=f"Forced a rule-breaking edit. {UNDO_HINT}",
            deleted_edges=(),
            deleted_division_links=(),
        )

    graph = tracks.graph_solution

    def children_before(node: int) -> int:
        """Out-degree of ``node`` before the action: the edges it has now, plus the
        ones the action deleted, minus the ones it added."""

        now = len(tracks.successors(node)) if graph.has_node(node) else 0
        return now + removed_from[node] - added_from[node]

    # group by source cell, in the order funtracks deleted them, the targets sorted
    by_source: dict[int, list[tuple[int, int]]] = {}
    for edge in deleted:
        by_source.setdefault(edge[0], []).append(edge)
    for edges in by_source.values():
        edges.sort()

    parts = []
    division_links: list[tuple[int, int]] = []
    for source, edges in by_source.items():
        division = children_before(source) >= 2
        if division:
            division_links.extend(edges)
        consequences = []
        if division and graph.has_node(source) and len(tracks.successors(source)) < 2:
            consequences.append(f"cell {source} no longer divides")
        for _, target in edges:
            if not graph.has_node(target):
                continue
            parents = tracks.predecessors(target)
            if parents:
                consequences.append(f"cell {target} now follows cell {int(parents[0])}")
            start = _track_start(tracks, target, added_nodes)
            if start is not None:
                consequences.append(start)
        part = _links(edges, division)
        if consequences:
            part += f" ({'; '.join(consequences)})"
        parts.append(part)

    text = f"Forced: deleted {'; '.join(parts)}. {UNDO_HINT}"
    return ForcedEditReport(
        text=text,
        deleted_edges=tuple(deleted),
        deleted_division_links=tuple(division_links),
    )
