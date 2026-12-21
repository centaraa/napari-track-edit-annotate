"""Store link scores and review results as features of the tracks (saved in the geff).

Per link (edge attributes, saved with the links that still exist):
    the score arrays of proofreading.scores (qc_step, qc_step_z, ...).

Per node (node attributes, saved with every node):
    - ``qc_in_<feature>``: the scores of the node's original incoming link, the one
      from qc_parent0, for the features in NODE_FEATURES only (those the review
      lists are built from, to see them in the Table). The classifier-only features
      (qc_size_vs_segment, qc_div_children, qc_div_size_asym, qc_div_sep_max,
      qc_div_cycle, qc_skip) are edge attributes only: every node column is written
      on the main thread after each full scoring, so fewer columns keep it fast,
      and training recomputes the features on the original tracking anyway. Only
      nodes with one original parent get them, so the mapping is unambiguous (a
      merge node, with several, gets none: its links keep their scores as edge
      attributes). They are written only from a full scoring and only for a link
      whose source is the node's qc_parent0, whatever the node's link is now: a
      changed link keeps the values of the original link, so that a deleted link's
      scores survive in the geff together with its label, and the links a user made
      (to new nodes, or other parents) never get qc_in_*.
    - ``qc_parent0`` (int): the node's parent when proofreading started: -1 for no
      parent, -2 for nodes added later, -3 for a node that had several parents (a
      merge). Written once, from the first run's snapshot, and kept across
      sessions. link_status compares it with the current parent; the review UI
      does not use it (its status is set-based, see existing_links). The full
      ground truth for training comes from comparing the original tracking with
      the corrected one (proofreading.compare).
    - ``qc_reviewed`` (bool, annotation): a person looked at the node's incoming
      link (link-level review items).
    - ``qc_start_reviewed`` / ``qc_end_reviewed`` (bool, annotation): a person
      confirmed the node as a real track start / end ("Track starts and ends").
    - ``qc_node_reviewed`` (bool, annotation): a person confirmed the node itself,
      its segmentation and size ("Node reviewed" on any selected node; "Node
      correct" on a "Segment size" item of one node).
    - ``qc_division_reviewed`` (bool, annotation, on the dividing node): a person
      confirmed the division as a whole, its number of daughters included
      ("Division reviewed" on a selected mother or daughter, or "Links correct" on
      an item of a division list; both also set qc_reviewed on the daughters). It
      counts only while every current daughter has qc_reviewed.
    - ``qc_interesting`` (bool, annotation): biologically interesting.
    - ``qc_note`` (str, annotation): free text.

The bool columns are kept out of the Groups list (see groups.py): deleting a group
deletes its column. All writes are direct (no undo history entry): they are
bookkeeping, so the user's undo undoes their own edit.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterable, Sequence

import numpy as np
import tracksdata as td
from funtracks.data_model import Tracks

from napari_track_edit.proofreading.divisions import DIV_SEP_MIN, DIV_SIZE_SUM
from napari_track_edit.proofreading.scores import (
    AMBIGUITY,
    FEATURES,
    REL_STEP,
    REL_STEP_Z,
    SCORE,
    SIZE_RATIO,
    SIZE_Z,
    STEP,
    STEP_Z,
    SWAP,
    TRACK_SIZE,
    LinkScores,
)
from napari_track_edit.proofreading.snapshot import TracksSnapshot

PARENT0 = "qc_parent0"
REVIEWED = "qc_reviewed"
#: Node-level reviews, kept apart from qc_reviewed (which is about the node's
#: incoming link): a track start confirmed, a track end confirmed, a one-node
#: segment confirmed ("Track starts and ends" and "Segment size" items).
START_REVIEWED = "qc_start_reviewed"
END_REVIEWED = "qc_end_reviewed"
NODE_REVIEWED = "qc_node_reviewed"
#: A division confirmed as a whole, on its dividing node (the mother).
DIVISION_REVIEWED = "qc_division_reviewed"
INTERESTING = "qc_interesting"
NOTE = "qc_note"

NO_PARENT = -1
NEW_NODE = -2
#: qc_parent0 (and parents_of) of a node with several parents: a merge.
SEVERAL_PARENTS = -3

KEPT = "kept"
CHANGED = "changed"
NEW = "new"
#: link_status of a node that had several parents and still has, when its original
#: parents are not recorded (no qc_parents0, e.g. a baseline from an older version).
UNRECORDED = "unrecorded"


#: Link features that are also written to the links' target nodes (qc_in_*); the
#: others are edge attributes only (see the module docstring).
NODE_FEATURES = (
    STEP,
    STEP_Z,
    SIZE_RATIO,
    SIZE_Z,
    SWAP,
    REL_STEP,
    REL_STEP_Z,
    AMBIGUITY,
    TRACK_SIZE,
    DIV_SIZE_SUM,
    DIV_SEP_MIN,
    SCORE,
)


def node_key(feature: str) -> str:
    """Node attribute holding a link feature of the node's incoming link."""
    return "qc_in_" + feature.removeprefix("qc_")


# key -> (feature_type, value_type, default, editable annotation in the Table)
QC_FEATURES: dict[str, tuple[str, str, object, bool]] = {
    **{f: ("edge", "float", float("nan"), False) for f in FEATURES},
    **{node_key(f): ("node", "float", float("nan"), False) for f in NODE_FEATURES},
    PARENT0: ("node", "int", NEW_NODE, False),
    REVIEWED: ("node", "bool", False, True),
    START_REVIEWED: ("node", "bool", False, True),
    END_REVIEWED: ("node", "bool", False, True),
    NODE_REVIEWED: ("node", "bool", False, True),
    DIVISION_REVIEWED: ("node", "bool", False, True),
    INTERESTING: ("node", "bool", False, True),
    NOTE: ("node", "str", "", True),
}

#: Added by ensure_features. qc_parent0 is left out: only set_baseline adds it, with
#: the parents, so that its presence always means a baseline was recorded.
_ADDED_ON_DEMAND = [key for key in QC_FEATURES if key != PARENT0]


def _add_feature(tracks: Tracks, key: str) -> None:
    feature_type, value_type, default, manual = QC_FEATURES[key]
    feature = {
        "feature_type": feature_type,
        "value_type": value_type,
        "num_values": 1,
        "display_name": key,
        "default_value": default,
    }
    if manual:
        feature["manual_annotation"] = True
    tracks.add_feature(key, feature)


def ensure_features(tracks: Tracks) -> list[str]:
    """Add the qc_* features (except qc_parent0) that the tracks don't have yet.

    Returns:
        The keys that were added.
    """
    added = []
    for key in _ADDED_ON_DEMAND:
        if key not in tracks.features:
            _add_feature(tracks, key)
            added.append(key)
    fix_defaults(tracks)
    return added


def _same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a):
        return math.isnan(b)
    return a == b


def fix_defaults(tracks: Tracks) -> None:
    """Give the qc_* columns their own defaults again (NaN, -2, False, "").

    After a geff is loaded, the graph's default for a column is the one inferred
    from its dtype (-1 for integers, 0.0 for floats), and float features lose their
    default. New nodes and links would then get qc_parent0 = -1 (an original root) or
    a score of 0.0 (a real low score) instead of -2 and NaN. Same idea as the Table's
    _enforce_annotation_defaults; the schema dicts are private, hence the guards.
    """
    graph = tracks.graph_full
    schemas = {}
    with contextlib.suppress(AttributeError, TypeError):
        schemas["node"] = graph._node_attr_schemas()
    with contextlib.suppress(AttributeError, TypeError):
        schemas["edge"] = graph._edge_attr_schemas()
    for key, (feature_type, _value_type, default, _manual) in QC_FEATURES.items():
        if key not in tracks.features:
            continue
        with contextlib.suppress(AttributeError, TypeError, KeyError):
            feature = tracks.features[key]
            if not _same(feature.get("default_value"), default):
                feature["default_value"] = default
        schema = schemas.get(feature_type, {}).get(key)
        if schema is not None and not _same(
            getattr(schema, "default_value", default), default
        ):
            with contextlib.suppress(AttributeError, TypeError, ValueError):
                schema.default_value = default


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


def _links(tracks: Tracks) -> np.ndarray:
    """(E, 2) source and target of every link of the solution."""
    graph = tracks.graph_solution
    if graph.num_edges() == 0:
        return np.zeros((0, 2), dtype=np.int64)
    # edge_list is several times faster than edge_attrs for the same pairs
    return np.asarray(graph.edge_list(), dtype=np.int64).reshape(-1, 2)


def _edge_arrays(tracks: Tracks) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Edge ids, sources and targets of the solution, as arrays."""
    graph = tracks.graph_solution
    if graph.num_edges() == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, empty
    # edge_ids() and edge_list() are much faster than edge_attrs and come in the same
    # order; that is not documented, so check a few pairs and fall back if not
    ids = np.asarray(graph.edge_ids(), dtype=np.int64)
    links = _links(tracks)
    if len(ids) == len(links):
        sample = np.unique(
            np.linspace(0, len(ids) - 1, num=min(8, len(ids)), dtype=int)
        )
        with contextlib.suppress(Exception):
            if all(
                graph.edge_id(int(links[i, 0]), int(links[i, 1])) == ids[i]
                for i in sample
            ):
                return ids, links[:, 0], links[:, 1]
    keys = td.DEFAULT_ATTR_KEYS
    df = graph.edge_attrs(attr_keys=[keys.EDGE_ID, keys.EDGE_SOURCE, keys.EDGE_TARGET])
    return (
        df[keys.EDGE_ID].to_numpy().astype(np.int64),
        df[keys.EDGE_SOURCE].to_numpy().astype(np.int64),
        df[keys.EDGE_TARGET].to_numpy().astype(np.int64),
    )


def parents_of(tracks: Tracks, nodes: Sequence[int] | None = None) -> dict[int, int]:
    """Current parent of nodes in the solution: NO_PARENT for roots,
    SEVERAL_PARENTS for a merge node (never one of its parents picked at random).

    Args:
        tracks: The tracks.
        nodes: Nodes to look up; None for all. Nodes no longer in the solution are
            left out.
    """
    graph = tracks.graph_solution
    all_nodes = np.asarray(graph.node_ids(), dtype=np.int64)
    wanted = all_nodes if nodes is None else np.asarray(list(nodes), dtype=np.int64)
    wanted = wanted[np.isin(wanted, all_nodes)]
    parents = dict.fromkeys(wanted.tolist(), NO_PARENT)
    links = _links(tracks)
    if len(links) and len(wanted):
        hit = np.isin(links[:, 1], wanted)
        targets, sources = links[hit, 1], links[hit, 0]
        unique, counts = np.unique(targets, return_counts=True)
        several = np.isin(targets, unique[counts > 1])
        sources = np.where(several, SEVERAL_PARENTS, sources)
        parents.update(zip(targets.tolist(), sources.tolist(), strict=True))
    return parents


def current_links(tracks: Tracks) -> np.ndarray:
    """(E, 2) source and target of every link of the solution now."""
    return _links(tracks)


def existing_links(
    tracks: Tracks, links: np.ndarray | Sequence, current: np.ndarray | None = None
) -> np.ndarray:
    """Whether each (source, target) link is in the solution now.

    By membership in the current set of links, so that it holds for any number of
    parents and children (unlike comparing with "the" parent of the target).

    Args:
        tracks: The tracks.
        links: The links to look up.
        current: current_links(tracks), if already read.
    """
    links = np.asarray(links, dtype=np.int64).reshape(-1, 2)
    return _pair_index(links, _links(tracks) if current is None else current) >= 0


def snapshot_around(
    tracks: Tracks, nodes: Iterable[int], current: np.ndarray | None = None
) -> TracksSnapshot:
    """The nodes that still exist and every link touching them now, as a snapshot
    without positions: enough for their degrees (e.g. lifecycle.still_open), and far
    cheaper than a full snapshot.

    Args:
        tracks: The tracks.
        nodes: The nodes.
        current: current_links(tracks), if already read.
    """
    alive = np.asarray(existing_nodes(tracks, nodes), dtype=np.int64)
    links = _links(tracks) if current is None else current
    touching = links[np.isin(links[:, 0], alive) | np.isin(links[:, 1], alive)]
    ids = np.unique(np.concatenate([alive, touching.ravel()]))
    n = len(ids)
    return TracksSnapshot.from_arrays(
        ids, np.zeros(n, dtype=np.int64), np.zeros((n, 1)), np.zeros(n), touching
    )


def set_baseline(tracks: Tracks, snapshot: TracksSnapshot | None = None) -> bool:
    """Record every node's parent in qc_parent0, if not done before (-3 for a node
    with several parents: a merge).

    Args:
        tracks: The tracks.
        snapshot: The parents to record: those of the run's snapshot, so that edits
            made while the run was going are not part of the "original". Nodes added
            since get -2; nodes deleted since are skipped. None: the current parents.

    Returns:
        Whether it was written now (False: the tracks already had a baseline).
    """
    if PARENT0 in tracks.features:
        fix_defaults(tracks)
        return False
    _add_feature(tracks, PARENT0)
    fix_defaults(tracks)
    if snapshot is None:
        parents = parents_of(tracks)
    else:
        rows = snapshot.parent_row  # -1 for roots and for merge nodes
        parent_ids = np.where(
            rows >= 0, snapshot.node_ids[np.maximum(rows, 0)], NO_PARENT
        )
        parent_ids[snapshot.n_parents >= 2] = SEVERAL_PARENTS
        alive = np.isin(snapshot.node_ids, np.asarray(tracks.graph_solution.node_ids()))
        parents = dict(
            zip(
                snapshot.node_ids[alive].tolist(),
                parent_ids[alive].tolist(),
                strict=True,
            )
        )
    if parents:
        tracks._set_nodes_attrs(list(parents), {PARENT0: list(parents.values())})
    return True


def link_status(
    tracks: Tracks,
    nodes: Sequence[int] | None = None,
    parents: dict[int, int] | None = None,
) -> dict[int, str]:
    """Whether each node's original incoming link was kept or changed.

    "kept": the node has the same parent as at the baseline (also: still no parent).
    "changed": a different parent, or none any more, or a parent where there was
    none, or several now (a merge) where there was one.
    "new": the node was added after the baseline.
    "unrecorded": the node had several parents (a merge) and still has several;
    which ones is not recorded, so whether they changed is unknown (the full ground
    truth comes from proofreading.compare). Deleted nodes are left out.

    Not used by the review UI, whose status is set-based (existing_links).

    Args:
        tracks: The tracks.
        nodes: Nodes to look at; None for all.
        parents: Current parents (from parents_of), if already looked up.
    """
    if PARENT0 not in tracks.features:
        return {}
    if parents is None:
        parents = parents_of(tracks, nodes)
    if nodes is None:
        nodes = list(parents)
    else:
        nodes = list(dict.fromkeys(int(n) for n in nodes if int(n) in parents))
    if not nodes:
        return {}
    originals = [
        NEW_NODE if v is None else int(v) for v in tracks.get_nodes_attr(nodes, PARENT0)
    ]
    status = {}
    for node, original in zip(nodes, originals, strict=True):
        if original == NEW_NODE:
            status[node] = NEW
        elif original == SEVERAL_PARENTS and parents.get(node) == SEVERAL_PARENTS:
            status[node] = UNRECORDED
        elif parents.get(node, NO_PARENT) == original:
            status[node] = KEPT
        else:
            status[node] = CHANGED
    return status


def _index_in(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """For each value of query, its index in reference, or -1 (no Python loop)."""
    query = np.asarray(query, dtype=np.int64)
    reference = np.asarray(reference, dtype=np.int64)
    result = np.full(len(query), -1, dtype=np.int64)
    if len(query) == 0 or len(reference) == 0:
        return result
    order = np.argsort(reference, kind="stable")
    pos = np.clip(np.searchsorted(reference[order], query), 0, len(order) - 1)
    found = reference[order][pos] == query
    result[found] = order[pos[found]]
    return result


def _pair_index(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """For each (source, target) row of query, its row in reference, or -1.

    The node ids are first replaced by their rank among all ids, so that the
    combined keys cannot overflow, however large the ids are.
    """
    query = np.asarray(query, dtype=np.int64).reshape(-1, 2)
    reference = np.asarray(reference, dtype=np.int64).reshape(-1, 2)
    if len(query) == 0 or len(reference) == 0:
        return np.full(len(query), -1, dtype=np.int64)
    ids, ranks = np.unique(np.concatenate([query, reference]), return_inverse=True)
    ranks = ranks.reshape(-1, 2).astype(np.int64)
    keys = ranks[:, 0] * len(ids) + ranks[:, 1]
    return _index_in(keys[: len(query)], keys[len(query) :])


def _equal_values(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise equality, NaN equal to NaN."""
    return (a == b) | (np.isnan(a) & np.isnan(b))


def write_edge_scores(
    tracks: Tracks, scores: LinkScores, previous: LinkScores | None = None
) -> LinkScores:
    """Write the scores to the links that still exist (edge attributes).

    Args:
        tracks: The tracks to write to.
        scores: The scores.
        previous: What an earlier call returned for these tracks: the values that
            are in the graph already. Links that have the same values there are not
            written again, so that an update after an edit writes only the few
            links whose scores changed. A link deleted and restored since is not in
            it (it did not exist at the earlier call), so it is always written.

    Returns:
        The scores of the links that exist (written now or before): pass it as
        previous to the next call.
    """
    if ensure_features(tracks):
        previous = None  # new columns: nothing is written yet
    if len(scores) == 0:
        return LinkScores(edges=scores.edges[:0].copy(), values={})
    edge_ids, sources, targets = _edge_arrays(tracks)
    rows = _pair_index(scores.edges, np.stack([sources, targets], axis=1))
    found = rows >= 0
    write = found.copy()
    if (
        previous is not None
        and len(previous)
        and set(previous.values) >= set(scores.values)
    ):
        before = _pair_index(scores.edges, previous.edges)
        known = before >= 0
        same = known.copy()
        for key, values in scores.values.items():
            same[known] &= _equal_values(
                np.asarray(values, dtype=np.float64)[known],
                np.asarray(previous.values[key], dtype=np.float64)[before[known]],
            )
        write &= ~same
    if write.any():
        tracks.graph_full.update_edge_attrs(
            attrs={k: v[write].tolist() for k, v in scores.values.items()},
            edge_ids=edge_ids[rows[write]].tolist(),
        )
    return LinkScores(
        edges=scores.edges[found].copy(),
        values={k: v[found] for k, v in scores.values.items()},
    )


def write_node_scores(
    tracks: Tracks, scores: LinkScores
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Write the scores to the links' target nodes (qc_in_*), for original links only
    and for the features in NODE_FEATURES only.

    A node gets the values of a scored link only if the link's source is the node's
    qc_parent0, whatever its current link: a node whose link was changed keeps the
    qc_in_* of its original link (also when the change was made while the scoring
    ran), and nodes added later (qc_parent0 -2) or with several original parents
    (-3, a merge) never get any. Nothing is written without a baseline (qc_parent0).

    Returns:
        The nodes written and their values per node attribute, for a light refresh.
    """
    empty = (np.zeros(0, dtype=np.int64), {})
    if len(scores) == 0 or PARENT0 not in tracks.features:
        return empty
    ensure_features(tracks)
    node_id = td.DEFAULT_ATTR_KEYS.NODE_ID
    df = tracks.graph_solution.node_attrs(attr_keys=[node_id, PARENT0])
    ids = np.asarray(df[node_id].to_numpy(), dtype=np.int64)
    original = df[PARENT0].fill_null(NEW_NODE).to_numpy().astype(np.int64)
    score_sources = scores.edges[:, 0].astype(np.int64)
    score_targets = scores.edges[:, 1].astype(np.int64)
    rows = _index_in(score_targets, ids)
    keep = rows >= 0
    keep[keep] = original[rows[keep]] == score_sources[keep]
    targets = score_targets[keep]
    if len(targets) == 0:
        return empty
    values = {
        node_key(f): v[keep] for f, v in scores.values.items() if f in NODE_FEATURES
    }
    tracks._set_nodes_attrs(
        targets.tolist(), {key: column.tolist() for key, column in values.items()}
    )
    return targets, values


def write_link_scores(
    tracks: Tracks, scores: LinkScores, nodes: bool = True
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Write the scores to the links (edge attributes) and to their target nodes.

    See write_edge_scores and write_node_scores.

    Args:
        tracks: The tracks to write to.
        scores: The scores.
        nodes: Also write the target nodes' qc_in_*. False when scores are updated
            after an edit: qc_in_* then keep the values of the last full scoring.

    Returns:
        The nodes written and their values per node attribute, for a light refresh.
    """
    write_edge_scores(tracks, scores)
    if not nodes:
        return np.zeros(0, dtype=np.int64), {}
    return write_node_scores(tracks, scores)


def set_nodes(tracks: Tracks, nodes: Iterable[int], key: str, value) -> list[int]:
    """Set one qc_* attribute on nodes that still exist. Returns the nodes written."""
    ensure_features(tracks)
    nodes = existing_nodes(tracks, nodes)
    if nodes:
        tracks._set_nodes_attrs(nodes, {key: [value] * len(nodes)})
    return nodes


def node_values(tracks: Tracks, nodes: Sequence[int], key: str) -> list:
    """Values of a qc_* node attribute (its default where the tracks lack it)."""
    if key not in tracks.features:
        return [QC_FEATURES[key][2]] * len(nodes)
    return list(tracks.get_nodes_attr(list(nodes), key))


def is_structural(tracks: Tracks, action) -> bool:
    """Whether a funtracks action changes the tracking (so the scores may be out of
    date): anything but changing node attributes other than time, position and track
    id."""
    from funtracks.actions import UpdateNodeAttrs

    if isinstance(action, UpdateNodeAttrs):
        features = tracks.features
        position = features.position_key
        keys = {features.time_key, features.tracklet_key}
        keys |= set(position if isinstance(position, list) else [position])
        return bool(keys & set(action.new_attrs))
    return True
