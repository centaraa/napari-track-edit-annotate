"""Net changes a person made to the tracks, for recording proofreading outcomes.

Edits arrive as funtracks actions, and undo / redo arrive as more actions (the
inverses). Counting actions would therefore record an edit and its undo as two edits.
ChangeTracker keeps the net change instead:

- links and nodes: +1 when added, -1 when removed; an edit and its undo cancel to 0.
- masks: +1 / -1 per voxel painted / erased; an undone stroke cancels.
- positions and times: the value before the first change, compared with the current
  value when asked.

Track id changes are left out: they follow from link changes and would count the same
correction twice. They still make the flags out of date (see is_structural).

Only changes since the tracker was made are seen, so it should be made when the
proofreading starts.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from funtracks.actions import (
    AddEdge,
    AddNode,
    DeleteEdge,
    DeleteNode,
    UpdateNodeAttrs,
    UpdateNodeSeg,
    UpdateTrackIDs,
)
from funtracks.data_model import Tracks


def structural_keys(tracks: Tracks) -> set[str]:
    """Node attributes whose change changes the tracking (time, position, track id)."""
    features = tracks.features
    position = features.position_key
    keys = {features.time_key, features.tracklet_key}
    keys |= set(position if isinstance(position, list) else [position])
    keys.discard(None)
    return keys


def is_structural(tracks: Tracks, action) -> bool:
    """Whether an action can change what the checks find."""
    if isinstance(action, UpdateNodeAttrs):
        return bool(structural_keys(tracks) & set(action.new_attrs))
    return isinstance(
        action,
        (AddEdge, DeleteEdge, AddNode, DeleteNode, UpdateNodeSeg, UpdateTrackIDs),
    )


def _voxels(mask) -> list[tuple[int, ...]]:
    """Voxel coordinates of a tracksdata Mask, in the full image."""
    array = np.asarray(mask.mask)
    offset = np.asarray(mask.bbox)[: array.ndim]
    return [tuple(int(c) for c in row) for row in np.argwhere(array) + offset]


@dataclass
class ChangeTracker:
    """Net changes to the tracks since it was made, and who they are attributed to.

    Each changed item (link, node, mask, position) is attributed to the flag that was
    open when the item was first changed, or to None.

    Attributes:
        tracks: The tracks whose changes are tracked.
        tolerance: Position changes smaller than this count as no change.
    """

    tracks: Tracks
    tolerance: float = 1e-6
    edges: dict[tuple[int, int], int] = field(default_factory=dict)
    nodes: dict[int, int] = field(default_factory=dict)
    masks: dict[int, Counter] = field(default_factory=dict)
    attrs_before: dict[int, dict[str, object]] = field(default_factory=dict)
    attributed: dict[tuple, int | None] = field(default_factory=dict)

    def apply(self, action, open_flag: int | None = None) -> bool:
        """Take an action into account.

        Args:
            action: A funtracks BasicAction, as sent by Tracks.action_applied.
            open_flag: Index of the flag open while the action was made, if any.

        Returns:
            Whether the action changed something tracked here.
        """
        if isinstance(action, (AddEdge, DeleteEdge)):
            edge = tuple(int(n) for n in action.edge)
            step = 1 if isinstance(action, AddEdge) else -1
            self.edges[edge] = self.edges.get(edge, 0) + step
            self.attributed.setdefault(("edge", edge), open_flag)
            return True
        if isinstance(action, (AddNode, DeleteNode)):
            node = int(action.node)
            step = 1 if isinstance(action, AddNode) else -1
            self.nodes[node] = self.nodes.get(node, 0) + step
            self.attributed.setdefault(("node", node), open_flag)
            return True
        if isinstance(action, UpdateNodeSeg):
            node = int(action.node)
            counts = self.masks.setdefault(node, Counter())
            step = 1 if action.added else -1
            for voxel in _voxels(action.mask):
                counts[voxel] += step
                if counts[voxel] == 0:
                    del counts[voxel]
            self.attributed.setdefault(("mask", node), open_flag)
            return True
        if isinstance(action, UpdateNodeAttrs):
            keys = structural_keys(self.tracks) - {self.tracks.features.tracklet_key}
            changed = keys & set(action.new_attrs)
            if not changed:
                return False
            node = int(action.node)
            before = self.attrs_before.setdefault(node, {})
            for key in changed:
                before.setdefault(key, action.prev_attrs.get(key))
            self.attributed.setdefault(("attrs", node), open_flag)
            return True
        return False

    def _moved(self, node: int) -> bool:
        if not self.tracks.graph_solution.has_node(node):
            return False
        for key, old in self.attrs_before.get(node, {}).items():
            new = self.tracks.get_node_attr(node, key)
            if old is None or new is None:
                if old is not new:
                    return True
                continue
            old_arr = np.asarray(old, dtype=np.float64)
            new_arr = np.asarray(new, dtype=np.float64)
            if old_arr.shape != new_arr.shape or np.any(
                np.abs(old_arr - new_arr) > self.tolerance
            ):
                return True
        return False

    def net_changes(self) -> dict[int, list[tuple[str, int | None]]]:
        """The net changes per node they touch: (description, flag index or None).

        Nodes whose changes all cancelled out are left out.
        """
        changes: dict[int, list[tuple[str, int | None]]] = {}

        def add(node: int, text: str, owner: int | None) -> None:
            entry = changes.setdefault(int(node), [])
            if (text, owner) not in entry:
                entry.append((text, owner))

        for (source, target), count in self.edges.items():
            if count == 0:
                continue
            verb = "added" if count > 0 else "removed"
            owner = self.attributed.get(("edge", (source, target)))
            text = f"{verb} link {source}→{target}"
            add(source, text, owner)
            add(target, text, owner)
        for node, count in self.nodes.items():
            if count != 0:
                verb = "added" if count > 0 else "deleted"
                add(node, f"{verb} node {node}", self.attributed.get(("node", node)))
        for node, counts in self.masks.items():
            if counts and self.nodes.get(node, 0) == 0:
                add(node, "edited mask", self.attributed.get(("mask", node)))
        for node in self.attrs_before:
            if self._moved(node):
                add(node, "moved", self.attributed.get(("attrs", node)))
        return changes
