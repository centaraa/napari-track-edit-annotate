"""Compare an original tracking (the tracker's output) with its corrected version.

The difference is the ground truth for training: which links and nodes a person kept,
removed or added, and what kind of fix it was. Node ids are stable across versions
(funtracks never reuses an id: deleted nodes stay in graph_full), so nodes are matched
by id and links by their (source, target) pair. Everything is computed with array
operations keyed by node ids and pairs: the result does not depend on the order of
the nodes or edges in either version.

A node id present in both versions but in different frames cannot be the same object;
it is treated as a deleted node of the original and an added node of the corrected
version (two rows with the same node_id), with a warning (on Comparison.warnings and
as a UserWarning). This does not happen with funtracks-made versions.

Labels (columns of Comparison.nodes; ``D`` is the nucleus diameter of the node's
frame in the original, see TracksSnapshot.diameter_at)
---------------------------------------------------------------------------------
- ``status``: "kept" (in both), "deleted" (original only), "added" (corrected only).
- ``in_frame_range``: the frame lies within the corrected version's first and last
  frame. Original nodes outside it were cropped away, not corrected; count only
  rows with in_frame_range when measuring what was corrected.
- ``in_window``: in_frame_range, and the frame lies within the frames to proofread
  (``frames`` of compare: the window that was corrected, both frames included; the
  whole movie when None, then in_window equals in_frame_range). Outside the window
  nothing was meant to be corrected, so neither a change nor its absence says
  anything there. Links (below) use their target's frame.
- ``size_log2``: log2(corrected size / original size) of a kept node.
- ``moved``: distance between the kept node's two positions, in D.
- ``resegmented``: kept node with |size_log2| > ``resegment_log2`` (0.3, about 23 %)
  or moved > ``resegment_move`` (0.25 D).
- ``parent_changed`` / ``children_changed``: kept node whose set of incoming /
  outgoing links differs between the versions.
- ``division_added``: kept node with out-degree < 2 in the original and >= 2 in the
  corrected version (a missed division when the original had one child).
  ``division_removed``: out-degree >= 2 -> < 2 (a false or shifted division).
  ``division_in_window``: a link from the node, in either version, ends inside
  the frames to proofread (its target's frame, as for links): a division counts
  by its daughters' frame, like the division lists of the Proofreading tab, and
  Comparison.summary counts division_added / division_removed with it.
- ``is_start``: kept node without parent in the original, after the original's first
  frame. ``start_joined``: kept node with in-degree 0 -> >= 1.
- ``is_end``: kept node without children in the original, before the original's last
  frame. ``end_extended``: kept node with out-degree 0 -> >= 1.
  These are all starts and ends, whatever their position and segment length: the
  "Track starts and ends" list of the Proofreading tab shows only a subset (not
  within ``edge_frames`` of the first / last frame, segments of at least
  ``min_length`` frames, not near the border; see proofreading.lifecycle).
- ``merge_added``: node of the corrected version with in-degree >= 2 that did not
  have two parents in the original (label only; trackers never make merges).
- ``fragment_merged`` (deleted nodes): an over-segmentation fixed by merging the node
  into a neighbour. The neighbour is the nearest kept node in the same frame that
  grew (corrected size > original size), within ``neighbour`` (1 D) of the deleted
  node (original positions). The neighbour's growth must match the deleted nodes it
  absorbed: growth >= (1 - merge_tolerance) * size of this node and
  growth <= (1 + merge_tolerance) * summed size of all deleted nodes whose nearest
  grown neighbour it is (merge_tolerance 0.5). ``merged_into``: that neighbour (-1).
- ``split`` (kept nodes): the node shrank (size_log2 < ``split_log2``, -0.3) and an
  added node lies within ``neighbour`` (1 D) in the same frame (corrected
  positions). ``split_into``: the nearest such added node (-1). For added nodes,
  ``split_from``: the nearest kept node in the same frame that shrank that much,
  within 1 D (-1).
- ``checked``: the node was checked by a person in the corrected version: its
  ``qc_reviewed`` annotation (set in the Proofreading tab) or its legacy ``corrected``
  flag (set by older versions of the plugin) is set. Only this module reads
  ``corrected``; the proofreading itself ignores it. False for deleted nodes.
  ``checked_by``: "qc_reviewed", "corrected", "both", or "" (not checked).
- ``checked_start`` / ``checked_end`` / ``checked_node``: node-level reviews of the
  corrected version, from its ``qc_start_reviewed`` / ``qc_end_reviewed`` /
  ``qc_node_reviewed`` annotations (a track start or end confirmed in "Track starts
  and ends"; a node whose segmentation and size were confirmed, with "Node
  reviewed" on any node or in "Segment size": a reliable negative for the
  resegmented / split / fragment_merged labels). They are not part of ``checked``,
  which is about the node's incoming link. False for deleted nodes.
- ``checked_division``: the node's division was confirmed as a whole in the
  corrected version: its ``qc_division_reviewed`` is set (on the dividing node:
  "Division reviewed", or "Links correct" on an item of a division list), it still
  has two or more children there, and every one of them is ``checked`` (its
  incoming link reviewed). A daughter added or relinked after the mark, without
  its own review, so leaves the division unconfirmed. For the tuning, an item of a
  division list whose divisions are all checked_division is a reliable negative.
  False for deleted nodes.

Size-based labels need node sizes (num_pixels or area); without them sizes are NaN and
resegmented / fragment_merged / split depend on the positions only (resegmented) or
are False.

Links (Comparison.links): one row per link of either version, with ``status``
"kept" / "removed" / "added". Every removed link is exactly one of:

- ``relinked``: both nodes were kept, and the target has an added incoming link in
  the corrected version, i.e. a parent it did not have in the original (the link
  was replaced by the right one).
- ``unlinked``: both nodes were kept, and the target has no added incoming link: no
  parent at all in the corrected version, or only parents it already had in the
  original (e.g. one link of an original merge removed). The track was cut here.
- ``endpoint_deleted``: the source or the target (or both) was deleted.

``source_relinked``: for removed links with both nodes kept, the source has an added
outgoing link (a child it did not have in the original); an unlinked link with
source_relinked gave its source another child, but left its target without a new
parent. ``kind_original`` / ``kind_corrected``: "continuation" (source out-degree 1
and target in-degree 1), "division" (source out-degree >= 2), "merge" (target
in-degree >= 2), "division+merge", or "" when the link is not in that version;
``source_*`` and ``target_*``: node labels of the link's two nodes; ``checked`` and
``checked_by``: those of the target (a node's annotation is that of its incoming
link). ``in_frame_range``: both nodes in the corrected version's frame range;
``in_window``: that, and the target's frame within the frames to proofread.

Comparison.summary counts only rows in the window by default.

Original-tracking features (compute_link_scores on the original) are joined to the
original links, and to the nodes as ``in_<feature>`` for nodes with exactly one
parent in the original (from the original's links, not from the stored qc_parent0
baseline). Added links and nodes get NaN. Every feature is computed, whatever
ScoreSettings switches off; its other parameters are used. The feature columns are
the same for every comparison (all of scores.FEATURES, NaN for an original without
links); only ``features=False`` leaves them out.

compare raises CompareError when the versions cannot be compared: a different
number of space dimensions, (both non-empty and) no node id in common, or a link
naming a node that is not in its version.

Command line: ``python -m napari_track_edit.proofreading.compare_cli`` (see there).
"""

from __future__ import annotations

import dataclasses
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from napari_track_edit.proofreading import (
    ScoreSettings,
    TracksSnapshot,
    compute_link_scores,
)
from napari_track_edit.proofreading.scores import FEATURES
from napari_track_edit.proofreading.storage import (
    DIVISION_REVIEWED,
    END_REVIEWED,
    NODE_REVIEWED,
    START_REVIEWED,
)

KEPT = "kept"
DELETED = "deleted"
ADDED = "added"
REMOVED = "removed"

#: Annotations read from the corrected version for the ``checked`` columns: the
#: proofreading's review flag, and the legacy flag of older plugin versions.
REVIEWED_KEY = "qc_reviewed"
CORRECTED_KEY = "corrected"
#: Values of ``checked_by``.
CHECKED_BY_REVIEWED = "qc_reviewed"
CHECKED_BY_CORRECTED = "corrected"
CHECKED_BY_BOTH = "both"
#: Node-level review annotations of the corrected version, by node column.
NODE_REVIEW_COLUMNS: dict[str, str] = {
    "checked_start": START_REVIEWED,
    "checked_end": END_REVIEWED,
    "checked_node": NODE_REVIEWED,
    "checked_division": DIVISION_REVIEWED,
}


class CompareError(ValueError):
    """The two versions cannot be compared (the message says why)."""


FrameWindow = tuple[int, int]


def check_frames(frames) -> FrameWindow | None:
    """A frame window as (first, last) ints (None: the whole movie).

    Raises:
        ValueError: Not two whole numbers, or the first after the last.
    """
    if frames is None:
        return None
    values = tuple(frames)
    if len(values) != 2 or any(
        isinstance(v, bool) or not float(v).is_integer() for v in values
    ):
        raise ValueError(f"frames must be two whole numbers (first, last): {frames!r}")
    first, last = (int(v) for v in values)
    if last < first:
        raise ValueError(f"frames: the first ({first}) is after the last ({last})")
    return first, last


@dataclass(frozen=True)
class CompareSettings:
    """Thresholds and tolerances of the labels (see the module docstring).

    Attributes:
        resegment_log2: |log2 size change| above which a kept node is resegmented.
        resegment_move: Shift (in nucleus diameters) above which a kept node is
            resegmented.
        neighbour: Largest distance (in nucleus diameters) between a deleted node and
            the neighbour it was merged into, and between a split node and the added
            node next to it.
        merge_tolerance: Relative tolerance of a merged neighbour's growth against
            the size of the fragments it absorbed.
        split_log2: log2 size change below which a kept node shrank (split).
    """

    resegment_log2: float = 0.3
    resegment_move: float = 0.25
    neighbour: float = 1.0
    merge_tolerance: float = 0.5
    split_log2: float = -0.3


@dataclass
class Comparison:
    """Labels of every link and node of an original and a corrected tracking.

    Attributes:
        links: One row per (source, target) of either version, sorted by them.
        nodes: One row per node of either version, sorted by node_id and t.
        settings: The thresholds used.
        warnings: Problems found while comparing (e.g. node ids in different
            frames), as text for the user.
        frames: The frames to proofread the labels' in_window refers to (both
            included); None: the whole movie.
        original, corrected: The two versions as compared (not saved by save;
            None for a comparison read back from tables).
    """

    links: pd.DataFrame
    nodes: pd.DataFrame
    settings: CompareSettings = field(default_factory=CompareSettings)
    warnings: list[str] = field(default_factory=list)
    frames: FrameWindow | None = None
    original: TracksSnapshot | None = field(default=None, repr=False, compare=False)
    corrected: TracksSnapshot | None = field(default=None, repr=False, compare=False)

    @property
    def window(self) -> FrameWindow | None:
        """The frames the in_window labels cover: the first and last frame of the
        nodes in the window (None if there are none)."""
        t = self.nodes.loc[self._in_window(self.nodes), "t"]
        if len(t) == 0:
            return None
        return int(t.min()), int(t.max())

    @staticmethod
    def _in_window(table: pd.DataFrame) -> pd.Series:
        # tables written before the frame window have no in_window column
        column = "in_window" if "in_window" in table.columns else "in_frame_range"
        return table[column].astype(bool)

    def summary(
        self, in_frame_range: bool = True, in_window: bool | None = None
    ) -> dict[str, int]:
        """Counts of every label.

        Args:
            in_frame_range: Count only nodes (and links with both nodes) within the
                corrected version's frame range, leaving out what was cropped.
            in_window: Count only nodes (links: targets) within the frames to
                proofread (see ``frames``; implies in_frame_range). None: as
                in_frame_range (so in_frame_range=False counts everything).
        """
        if in_window is None:
            in_window = in_frame_range
        n = self.nodes
        lk = self.links
        if in_window:
            n = n[self._in_window(n)]
            lk = lk[self._in_window(lk)]
        elif in_frame_range:
            n = n[n["in_frame_range"]]
            lk = lk[lk["in_frame_range"]]
        # divisions by their daughters' frame (division_in_window; tables written
        # before it: by the node's own)
        div = n
        if in_window and "division_in_window" in self.nodes.columns:
            div = self.nodes[self.nodes["division_in_window"].astype(bool)]
        kept, deleted = n["status"] == KEPT, n["status"] == DELETED
        deleted_tracks = n.loc[deleted, "track_id"].nunique()
        removed = lk["status"] == REMOVED
        relinked, unlinked = lk["relinked"], lk["unlinked"]
        continuation = lk["kind_original"] == "continuation"
        division = lk["kind_original"].str.contains("division")
        return {
            "links_kept": int((lk["status"] == KEPT).sum()),
            "links_removed": int(removed.sum()),
            "links_added": int((lk["status"] == ADDED).sum()),
            "relinked": int(relinked.sum()),
            "relinked_continuation": int((relinked & continuation).sum()),
            "relinked_division": int((relinked & division).sum()),
            "unlinked": int(unlinked.sum()),
            "unlinked_continuation": int((unlinked & continuation).sum()),
            "unlinked_division": int((unlinked & division).sum()),
            "unlinked_source_relinked": int((unlinked & lk["source_relinked"]).sum()),
            "removed_endpoint_deleted": int(lk["endpoint_deleted"].sum()),
            "nodes_kept": int(kept.sum()),
            "nodes_deleted": int(deleted.sum()),
            "deleted_tracklets": int(deleted_tracks),
            "nodes_added": int((n["status"] == ADDED).sum()),
            "resegmented": int(n["resegmented"].sum()),
            "grown": int((n["size_log2"] > self.settings.resegment_log2).sum()),
            "shrunk": int((n["size_log2"] < -self.settings.resegment_log2).sum()),
            "fragments_merged": int(n["fragment_merged"].sum()),
            "split": int(n["split"].sum()),
            "added_split_from": int((n["split_from"] >= 0).sum()),
            "parent_changed": int(n["parent_changed"].sum()),
            "division_added": int(div["division_added"].sum()),
            "division_added_from_1_child": int(
                (div["division_added"] & (div["out_degree_original"] == 1)).sum()
            ),
            "division_removed": int(div["division_removed"].sum()),
            "starts": int(n["is_start"].sum()),
            "starts_joined": int((n["is_start"] & n["start_joined"]).sum()),
            "ends": int(n["is_end"].sum()),
            "ends_extended": int((n["is_end"] & n["end_extended"]).sum()),
            "merges_added": int(n["merge_added"].sum()),
            "checked_nodes": int(n["checked"].sum()),
            "checked_qc_reviewed": int(
                n["checked_by"].isin([CHECKED_BY_REVIEWED, CHECKED_BY_BOTH]).sum()
            ),
            "checked_corrected": int(
                n["checked_by"].isin([CHECKED_BY_CORRECTED, CHECKED_BY_BOTH]).sum()
            ),
            "checked_starts": int(n["checked_start"].sum()),
            "checked_ends": int(n["checked_end"].sum()),
            "checked_one_node_segments": int(n["checked_node"].sum()),
            # tables written before qc_division_reviewed have no such column
            "checked_divisions": (
                int(div["checked_division"].sum())
                if "checked_division" in div.columns
                else 0
            ),
            "checked_links_removed": int((removed & lk["checked"]).sum()),
            "checked_links_added": int(((lk["status"] == ADDED) & lk["checked"]).sum()),
        }

    def save(self, path: Path | str) -> tuple[Path, Path]:
        """Write the link and node tables next to each other.

        ``table.parquet`` gives ``table_links.parquet`` and ``table_nodes.parquet``;
        a ``.csv`` suffix writes CSV instead (parquet needs pyarrow).

        Returns:
            The paths of the link and node tables.
        """
        path = Path(path)
        suffix = path.suffix.lower() or ".parquet"
        if suffix not in (".parquet", ".csv"):
            raise ValueError(f"Unknown table format {suffix!r}: use .parquet or .csv")
        paths = (
            path.with_name(f"{path.stem}_links{suffix}"),
            path.with_name(f"{path.stem}_nodes{suffix}"),
        )
        for table, target in zip((self.links, self.nodes), paths, strict=True):
            if suffix == ".csv":
                table.to_csv(target, index=False)
            else:
                table.to_parquet(target, index=False)
        return paths


# ----------------------------------------------------------------- inputs


def _snapshot(tracks, **kwargs) -> TracksSnapshot:
    if isinstance(tracks, TracksSnapshot):
        return tracks
    return TracksSnapshot.from_tracks(tracks, **kwargs)


def reviewed_nodes(tracks, key: str = REVIEWED_KEY) -> np.ndarray:
    """Ids of the nodes whose ``key`` annotation is set (empty for a snapshot or
    tracks without it). Also used for the legacy ``corrected`` flag and the
    node-level reviews."""
    if isinstance(tracks, TracksSnapshot):
        return np.zeros(0, dtype=np.int64)
    import tracksdata as td

    graph = tracks.graph_solution
    if key not in graph.node_attr_keys():
        return np.zeros(0, dtype=np.int64)
    node_id = td.DEFAULT_ATTR_KEYS.NODE_ID
    df = graph.node_attrs(attr_keys=[node_id, key])
    flags = np.array([_is_set(v) for v in df[key].to_list()], dtype=bool)
    return df[node_id].to_numpy()[flags].astype(np.int64)


def node_reviews(tracks) -> dict[str, np.ndarray]:
    """The node-level reviews of a tracking: ids per column of NODE_REVIEW_COLUMNS
    (all empty for a snapshot)."""
    return {
        column: reviewed_nodes(tracks, key)
        for column, key in NODE_REVIEW_COLUMNS.items()
    }


def _is_set(value) -> bool:
    """A flag's value: None, NaN, 0, "", "false" / "0" / "no" are not set."""
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() not in ("", "0", "false", "no", "none", "nan")
    if isinstance(value, float | np.floating) and np.isnan(value):
        return False
    return bool(value)


def all_features_on(settings: ScoreSettings) -> ScoreSettings:
    """The settings with every on/off switch on (every bool field of
    ScoreSettings, so that features added later are covered too); all other
    parameters are kept."""
    switches = {
        f.name: True
        for f in dataclasses.fields(settings)
        if isinstance(getattr(settings, f.name), bool)
    }
    return dataclasses.replace(settings, **switches)


def original_link_features(
    snapshot: TracksSnapshot, settings: ScoreSettings | None = None
) -> pd.DataFrame:
    """The proofreading features of every link of a tracking, keyed by (source,
    target): one column per LinkScores value.

    This is the only place that calls the scoring code, so that a renamed or added
    feature only needs a change here. Every value with one entry per link is joined,
    whatever its name; anything else in LinkScores.values is left out. Every
    feature is computed, whatever the settings switch off (see all_features_on):
    the parameters (window, floors, radii, ...) are those of settings.

    The columns are the same for every tracking (training tables must line up):
    every key of scores.FEATURES first, in that order (NaN where a feature is not
    computed, e.g. for a tracking without links), then any other per-link value.
    """
    edges = np.zeros((0, 2), dtype=np.int64)
    computed = {}
    if len(snapshot.edges):
        settings = all_features_on(settings or ScoreSettings())
        scores = compute_link_scores(snapshot, settings)
        edges = np.asarray(scores.edges, dtype=np.int64).reshape(-1, 2)
        for key, values in scores.values.items():
            values = np.asarray(values)
            if key in ("source", "target") or values.shape != (len(edges),):
                continue
            computed[key] = values
    columns = {key: computed.get(key, np.full(len(edges), np.nan)) for key in FEATURES}
    columns.update(computed)
    table = pd.DataFrame(columns, index=pd.RangeIndex(len(edges)))
    table.insert(0, "source", edges[:, 0])
    table.insert(1, "target", edges[:, 1])
    return table


# ----------------------------------------------------------------- helpers


def _lookup(reference: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Row of each query id in reference (unique ids), -1 where missing."""
    if len(reference) == 0:
        return np.full(len(query), -1, dtype=np.int64)
    order = np.argsort(reference, kind="stable")
    pos = np.clip(np.searchsorted(reference[order], query), 0, len(reference) - 1)
    rows = order[pos]
    return np.where(reference[rows] == query, rows, -1).astype(np.int64)


def _degrees(
    snapshot: TracksSnapshot, name: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Source rows, target rows (aligned with edges), in- and out-degree per node.

    Raises:
        CompareError: A link names a node that is not in the tracks.
    """
    n = len(snapshot.node_ids)
    edges = snapshot.edges.reshape(-1, 2)
    src = _lookup(snapshot.node_ids, edges[:, 0])
    tgt = _lookup(snapshot.node_ids, edges[:, 1])
    if (src < 0).any() or (tgt < 0).any():
        bad = edges[(src < 0) | (tgt < 0)][0]
        raise CompareError(
            f"The {name} has a link {int(bad[0])} -> {int(bad[1])} to a node that is "
            "not in its tracks."
        )
    in_deg = np.bincount(tgt, minlength=n).astype(np.int64)
    out_deg = np.bincount(src, minlength=n).astype(np.int64)
    return src, tgt, in_deg, out_deg


def _link_kind(out_source: np.ndarray, in_target: np.ndarray) -> np.ndarray:
    division = out_source >= 2
    merge = in_target >= 2
    kind = np.full(len(out_source), "continuation", dtype=object)
    kind[division] = "division"
    kind[merge] = "merge"
    kind[division & merge] = "division+merge"
    return kind


def _diameters(
    original: TracksSnapshot, corrected: TracksSnapshot, times: np.ndarray
) -> np.ndarray:
    """Nucleus diameter of each frame: the original's, else the corrected's."""
    result = original.diameters_at(times)
    known = np.isin(times, np.fromiter(original.frame_diameters, dtype=np.int64))
    if not known.all():
        result[~known] = corrected.diameters_at(times[~known])
    return result


def _nearest_same_frame(
    times_q: np.ndarray,
    pos_q: np.ndarray,
    times_r: np.ndarray,
    pos_r: np.ndarray,
    radius: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest reference row in the same frame within each query's radius.

    One k-d tree over (time * spacing, position): the spacing exceeds every distance
    within a frame, so rows of other frames are never within the radius.

    Returns:
        (rows, distances): -1 and inf where there is none.
    """
    rows = np.full(len(times_q), -1, dtype=np.int64)
    dist = np.full(len(times_q), np.inf)
    if len(times_q) == 0 or len(times_r) == 0:
        return rows, dist
    pos_all = np.concatenate([pos_q, pos_r])
    spacing = 10.0 * (float(np.ptp(pos_all, axis=0).max()) + float(radius.max()) + 1)
    tree = cKDTree(np.column_stack([times_r * spacing, pos_r]))
    d, j = tree.query(
        np.column_stack([times_q * spacing, pos_q]),
        k=1,
        distance_upper_bound=float(radius.max()),
    )
    ok = np.isfinite(d) & (d <= radius)
    rows[ok] = j[ok]
    dist[ok] = d[ok]
    return rows, dist


def _sizes(snapshot: TracksSnapshot) -> np.ndarray:
    if snapshot.sizes is None:
        return np.full(len(snapshot.node_ids), np.nan)
    return np.asarray(snapshot.sizes, dtype=np.float64)


# ----------------------------------------------------------------- compare


def compare(
    original,
    corrected,
    *,
    voxel_size=None,
    positions_in_world: bool = False,
    default_diameter: float = 1.0,
    settings: CompareSettings | None = None,
    score_settings: ScoreSettings | None = None,
    features: bool = True,
    reviewed: np.ndarray | None = None,
    corrected_flags: np.ndarray | None = None,
    node_reviewed: dict[str, np.ndarray] | None = None,
    frames: FrameWindow | None = None,
) -> Comparison:
    """Label every link and node of an original and a corrected tracking.

    Args:
        original: The tracker's output (Tracks or TracksSnapshot).
        corrected: The same tracking after proofreading (Tracks or TracksSnapshot).
        voxel_size, positions_in_world, default_diameter: Passed to
            TracksSnapshot.from_tracks for Tracks inputs (the same for both).
        settings: Label thresholds (see CompareSettings).
        score_settings: Parameters of the original-tracking features (their
            on/off switches are ignored: every feature is computed).
        features: Join the original-tracking features (compute_link_scores).
        reviewed: Ids of the corrected version's reviewed nodes; by default its
            qc_reviewed annotation (none for a snapshot).
        corrected_flags: Ids of the corrected version's nodes with the legacy
            ``corrected`` flag; by default that annotation (none for a snapshot).
        node_reviewed: Ids of the corrected version's nodes per node-level review
            column (keys of NODE_REVIEW_COLUMNS); a missing column is read from
            the corrected version's annotation (none for a snapshot).
        frames: The frames to proofread (first, last; both included) for the
            in_window labels; None: the whole movie. The command line and the
            dialog default to the window stored with the corrected version.

    Returns:
        The link and node tables (see the module docstring for the labels).

    Raises:
        CompareError: The versions differ in their number of space dimensions, or
            share no node id, or a link names a node that is not in its version.
        ValueError: frames is not a frame window (see check_frames).
    """
    settings = settings or CompareSettings()
    frames = check_frames(frames)
    messages: list[str] = []
    kwargs = {
        "voxel_size": voxel_size,
        "positions_in_world": positions_in_world,
        "default_diameter": default_diameter,
    }
    so = _snapshot(original, **kwargs)
    sc = _snapshot(corrected, **kwargs)
    if reviewed is None:
        reviewed = reviewed_nodes(corrected)
    if corrected_flags is None:
        corrected_flags = reviewed_nodes(corrected, CORRECTED_KEY)
    reviewed = np.asarray(reviewed, dtype=np.int64)
    corrected_flags = np.asarray(corrected_flags, dtype=np.int64)
    node_reviewed = dict(node_reviewed or {})
    for column, key in NODE_REVIEW_COLUMNS.items():
        if column not in node_reviewed:
            node_reviewed[column] = reviewed_nodes(corrected, key)

    ids_o, ids_c = so.node_ids, sc.node_ids
    if so.positions.shape[1] != sc.positions.shape[1]:
        raise CompareError(
            f"The original has {so.positions.shape[1]} space dimensions and the "
            f"corrected version {sc.positions.shape[1]}: not the same tracking."
        )
    if len(ids_o) and len(ids_c) and not np.isin(ids_o, ids_c).any():
        raise CompareError(
            "The original and the corrected version have no node id in common: "
            "not versions of the same tracking."
        )
    t_o, t_c = so.times, sc.times
    src_o, tgt_o, in_o, out_o = _degrees(so, "original")
    src_c, tgt_c, in_c, out_c = _degrees(sc, "corrected version")

    # ---- node matching by id (and frame) ----
    match_o = _lookup(ids_c, ids_o)  # corrected row of each original node
    same_frame = np.zeros(len(ids_o), dtype=bool)
    has = match_o >= 0
    same_frame[has] = t_c[match_o[has]] == t_o[has]
    if (has & ~same_frame).any():
        messages.append(
            f"{int((has & ~same_frame).sum())} node ids are in different frames in "
            "the two versions: treated as deleted and added nodes"
        )
        warnings.warn(messages[-1], stacklevel=2)
    match_o = np.where(same_frame, match_o, -1)
    kept_o = match_o >= 0
    match_c = np.full(len(ids_c), -1, dtype=np.int64)
    match_c[match_o[kept_o]] = np.flatnonzero(kept_o)
    added_c = match_c < 0

    # ---- links by (source, target) ----
    pairs_o = pd.DataFrame({"source": so.edges[:, 0], "target": so.edges[:, 1]})
    pairs_c = pd.DataFrame({"source": sc.edges[:, 0], "target": sc.edges[:, 1]})
    pairs_o["row_o"] = np.arange(len(pairs_o))
    pairs_c["row_c"] = np.arange(len(pairs_c))
    links = pairs_o.merge(pairs_c, on=["source", "target"], how="outer")
    row_o = links["row_o"].fillna(-1).to_numpy(np.int64)
    row_c = links["row_c"].fillna(-1).to_numpy(np.int64)
    in_lo, in_lc = row_o >= 0, row_c >= 0
    # an original link whose nodes were deleted and re-added with the same ids in
    # other frames is a different link
    link_kept_o = np.zeros(len(so.edges), dtype=bool)
    both = in_lo & in_lc
    link_kept_o[row_o[both]] = kept_o[src_o[row_o[both]]] & kept_o[tgt_o[row_o[both]]]
    kept_link = np.zeros(len(links), dtype=bool)
    kept_link[in_lo] = link_kept_o[row_o[in_lo]]
    if (both & ~kept_link).any():  # split such pairs into a removed and an added row
        dup = links[both & ~kept_link]
        links.loc[both & ~kept_link, "row_c"] = np.nan
        dup = dup.assign(row_o=np.nan)
        links = pd.concat([links, dup], ignore_index=True)
        row_o = links["row_o"].fillna(-1).to_numpy(np.int64)
        row_c = links["row_c"].fillna(-1).to_numpy(np.int64)
        in_lo, in_lc = row_o >= 0, row_c >= 0
        kept_link = np.zeros(len(links), dtype=bool)
        kept_link[in_lo] = link_kept_o[row_o[in_lo]]

    # per-node link bookkeeping: kept links counted at both nodes
    kept_in = np.bincount(tgt_o[link_kept_o], minlength=len(ids_o))
    kept_out = np.bincount(src_o[link_kept_o], minlength=len(ids_o))

    # ---- node table, original rows then added rows ----
    rows_c = np.where(kept_o, match_o, -1)
    added_rows = np.flatnonzero(added_c)
    n_o = len(ids_o)
    node_id = np.concatenate([ids_o, ids_c[added_rows]])
    times = np.concatenate([t_o, t_c[added_rows]])
    row_on = np.concatenate([np.arange(n_o), np.full(len(added_rows), -1)])
    row_cn = np.concatenate([rows_c, added_rows])
    status = np.where(row_on < 0, ADDED, np.where(row_cn >= 0, KEPT, DELETED))
    is_kept = status == KEPT
    n = len(node_id)

    def per_node(values_o, values_c, fill):
        out = np.full(n, fill, dtype=np.result_type(values_o, values_c, type(fill)))
        has_o, has_c = row_on >= 0, row_cn >= 0
        out[has_o] = values_o[row_on[has_o]]
        only_c = has_c & ~has_o
        out[only_c] = values_c[row_cn[only_c]]
        return out

    def original_only(values, fill):
        out = np.full(n, fill, dtype=np.result_type(values, type(fill)))
        out[row_on >= 0] = values[row_on[row_on >= 0]]
        return out

    def corrected_only(values, fill):
        out = np.full(n, fill, dtype=np.result_type(values, type(fill)))
        out[row_cn >= 0] = values[row_cn[row_cn >= 0]]
        return out

    diam = _diameters(so, sc, times)
    size_o = original_only(_sizes(so), np.nan)
    size_c = corrected_only(_sizes(sc), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        size_log2 = np.where(is_kept, np.log2(size_c / size_o), np.nan)
    ndim = so.positions.shape[1]
    pos_o = np.full((n, ndim), np.nan)
    pos_o[row_on >= 0] = so.positions[row_on[row_on >= 0]]
    pos_c = np.full((n, ndim), np.nan)
    pos_c[row_cn >= 0] = sc.positions[row_cn[row_cn >= 0]]
    moved = np.where(is_kept, np.linalg.norm(pos_c - pos_o, axis=1) / diam, np.nan)
    resegmented = is_kept & (
        (np.abs(np.nan_to_num(size_log2)) > settings.resegment_log2)
        | (np.nan_to_num(moved) > settings.resegment_move)
    )

    in_deg_o = original_only(in_o, -1)
    out_deg_o = original_only(out_o, -1)
    in_deg_c = corrected_only(in_c, -1)
    out_deg_c = corrected_only(out_c, -1)
    kept_in_n = original_only(kept_in, 0)
    kept_out_n = original_only(kept_out, 0)
    parent_changed = is_kept & ~((kept_in_n == in_deg_o) & (in_deg_c == in_deg_o))
    children_changed = is_kept & ~((kept_out_n == out_deg_o) & (out_deg_c == out_deg_o))
    division_added = is_kept & (out_deg_o < 2) & (out_deg_c >= 2)
    division_removed = is_kept & (out_deg_o >= 2) & (out_deg_c < 2)
    t_first = t_o.min() if n_o else 0
    t_last = t_o.max() if n_o else 0
    is_start = is_kept & (in_deg_o == 0) & (times > t_first)
    is_end = is_kept & (out_deg_o == 0) & (times < t_last)
    start_joined = is_kept & (in_deg_o == 0) & (in_deg_c >= 1)
    end_extended = is_kept & (out_deg_o == 0) & (out_deg_c >= 1)
    merge_added = (in_deg_c >= 2) & (in_deg_o < 2)
    if len(t_c):
        in_frame_range = (times >= t_c.min()) & (times <= t_c.max())
    else:
        in_frame_range = np.zeros(n, dtype=bool)
    in_window = in_frame_range.copy()
    if frames is not None:
        in_window &= (times >= frames[0]) & (times <= frames[1])

    # ---- fragments merged: deleted node next to a kept node that grew ----
    radius = settings.neighbour * diam
    deleted = np.flatnonzero(status == DELETED)
    grown = np.flatnonzero(is_kept & (size_c > size_o))
    near, _ = _nearest_same_frame(
        times[deleted], pos_o[deleted], times[grown], pos_o[grown], radius[deleted]
    )
    fragment_merged = np.zeros(n, dtype=bool)
    merged_into = np.full(n, -1, dtype=np.int64)
    has_near = near >= 0
    if has_near.any():
        frag = deleted[has_near]
        into = grown[near[has_near]]
        frag_size = np.nan_to_num(size_o[frag])
        absorbed = np.bincount(into, weights=frag_size, minlength=n)[into]
        growth = size_c[into] - size_o[into]
        tol = settings.merge_tolerance
        ok = (
            (frag_size > 0)
            & (growth >= (1 - tol) * frag_size)
            & (growth <= (1 + tol) * absorbed)
        )
        fragment_merged[frag[ok]] = True
        merged_into[frag[ok]] = node_id[into[ok]]

    # ---- split: kept node shrank and an added node lies next to it ----
    shrunk = np.flatnonzero(is_kept & (size_log2 < settings.split_log2))
    added = np.flatnonzero(status == ADDED)
    near, _ = _nearest_same_frame(
        times[shrunk], pos_c[shrunk], times[added], pos_c[added], radius[shrunk]
    )
    split = np.zeros(n, dtype=bool)
    split_into = np.full(n, -1, dtype=np.int64)
    split[shrunk[near >= 0]] = True
    split_into[shrunk[near >= 0]] = node_id[added[near[near >= 0]]]
    near, _ = _nearest_same_frame(
        times[added], pos_c[added], times[shrunk], pos_c[shrunk], radius[added]
    )
    split_from = np.full(n, -1, dtype=np.int64)
    split_from[added[near >= 0]] = node_id[shrunk[near[near >= 0]]]

    in_corrected = row_cn >= 0
    by_reviewed = np.isin(node_id, reviewed) & in_corrected
    by_corrected = np.isin(node_id, corrected_flags) & in_corrected
    checked = by_reviewed | by_corrected
    checked_by = np.full(n, "", dtype=object)
    checked_by[by_reviewed] = CHECKED_BY_REVIEWED
    checked_by[by_corrected] = CHECKED_BY_CORRECTED
    checked_by[by_reviewed & by_corrected] = CHECKED_BY_BOTH
    node_checks = {
        column: np.isin(node_id, np.asarray(node_reviewed[column], dtype=np.int64))
        & in_corrected
        for column in NODE_REVIEW_COLUMNS
    }
    # a division counts as confirmed only while it divides and all its current
    # daughters are checked (see the module docstring)
    rows_c = np.full(len(ids_c), -1, dtype=np.int64)
    rows_c[match_c >= 0] = match_c[match_c >= 0]
    rows_c[added_rows] = n_o + np.arange(len(added_rows))
    mother_rows, daughter_rows = rows_c[src_c], rows_c[tgt_c]
    unchecked_daughters = np.bincount(
        mother_rows, weights=(~checked[daughter_rows]).astype(np.float64), minlength=n
    )
    node_checks["checked_division"] &= (out_deg_c >= 2) & (unchecked_daughters == 0)

    nodes = pd.DataFrame(
        {
            "node_id": node_id,
            "t": times,
            "status": status,
            "in_frame_range": in_frame_range,
            "in_window": in_window,
            "track_id": per_node(so.track_ids, sc.track_ids, -1),
            **{f"pos_{k}_original": pos_o[:, k] for k in range(ndim)},
            **{f"pos_{k}_corrected": pos_c[:, k] for k in range(ndim)},
            "diameter": diam,
            "size_original": size_o,
            "size_corrected": size_c,
            "size_log2": size_log2,
            "moved": moved,
            "resegmented": resegmented,
            "in_degree_original": in_deg_o,
            "out_degree_original": out_deg_o,
            "in_degree_corrected": in_deg_c,
            "out_degree_corrected": out_deg_c,
            "parent_changed": parent_changed,
            "children_changed": children_changed,
            "division_added": division_added,
            "division_removed": division_removed,
            "is_start": is_start,
            "start_joined": start_joined,
            "is_end": is_end,
            "end_extended": end_extended,
            "merge_added": merge_added,
            "fragment_merged": fragment_merged,
            "merged_into": merged_into,
            "split": split,
            "split_into": split_into,
            "split_from": split_from,
            "checked": checked,
            "checked_by": checked_by,
            **node_checks,
        }
    )

    # ---- link table ----
    link_status = np.where(kept_link, KEPT, np.where(in_lo, REMOVED, ADDED))
    # node-table row of each link's nodes: original rows for original links, the
    # corrected version's rows (kept or added) for added links
    node_row_of_c = np.where(match_c >= 0, match_c, -1)
    node_row_of_c[added_rows] = n_o + np.arange(len(added_rows))
    ls = np.full(len(links), -1, dtype=np.int64)
    lt = np.full(len(links), -1, dtype=np.int64)
    ls[in_lo] = src_o[row_o[in_lo]]
    lt[in_lo] = tgt_o[row_o[in_lo]]
    only_c = ~in_lo
    ls[only_c] = node_row_of_c[src_c[row_c[only_c]]]
    lt[only_c] = node_row_of_c[tgt_c[row_c[only_c]]]

    kind_o = np.full(len(links), "", dtype=object)
    kind_o[in_lo] = _link_kind(out_o[src_o[row_o[in_lo]]], in_o[tgt_o[row_o[in_lo]]])
    kind_c = np.full(len(links), "", dtype=object)
    kind_c[in_lc] = _link_kind(out_c[src_c[row_c[in_lc]]], in_c[tgt_c[row_c[in_lc]]])
    removed = link_status == REMOVED
    both_kept = is_kept[ls] & is_kept[lt]
    # nodes with an added incoming / outgoing link (a parent / child they did not
    # have in the original)
    added_link = link_status == ADDED
    new_parent = np.bincount(lt[added_link], minlength=n) > 0
    new_child = np.bincount(ls[added_link], minlength=n) > 0
    relinkable = removed & both_kept
    link_table = pd.DataFrame(
        {
            "source": links["source"].to_numpy(np.int64),
            "target": links["target"].to_numpy(np.int64),
            "t_source": times[ls],
            "t_target": times[lt],
            "status": link_status,
            "in_frame_range": in_frame_range[ls] & in_frame_range[lt],
            "in_window": in_frame_range[ls] & in_window[lt],
            "relinked": relinkable & new_parent[lt],
            "unlinked": relinkable & ~new_parent[lt],
            "source_relinked": relinkable & new_child[ls],
            "endpoint_deleted": removed & ~both_kept,
            "kind_original": kind_o,
            "kind_corrected": kind_c,
            "source_status": status[ls],
            "target_status": status[lt],
        }
    )
    # a division by its daughters' frame: a link of either version from the node
    # ends inside the window (as the link's in_window)
    link_in_window = in_frame_range[ls] & in_window[lt]
    nodes["division_in_window"] = np.bincount(ls[link_in_window], minlength=n) > 0
    for key in (
        "division_added",
        "division_removed",
        "children_changed",
        "end_extended",
        "resegmented",
    ):
        link_table["source_" + key] = nodes[key].to_numpy()[ls]
    for key in (
        "parent_changed",
        "start_joined",
        "merge_added",
        "resegmented",
        "fragment_merged",
        "split",
    ):
        link_table["target_" + key] = nodes[key].to_numpy()[lt]
    link_table["checked"] = checked[lt]
    link_table["checked_by"] = checked_by[lt]

    if features:  # every feature column, NaN for an original without links
        feats = original_link_features(so, score_settings)
        # a feature named like a label column keeps a "feature_" prefix
        feats.columns = [
            c if i < 2 or c not in link_table.columns else "feature_" + c
            for i, c in enumerate(feats.columns)
        ]
        link_table = link_table.merge(feats, on=["source", "target"], how="left")
        # a link removed and re-added between re-used ids gets no features
        link_table.loc[link_table["status"] == ADDED, feats.columns[2:]] = np.nan
        single = in_o[tgt_o] == 1
        node_feats = feats.loc[single].drop(columns="source")
        names = ["in_" + c.removeprefix("qc_") for c in node_feats.columns[1:]]
        node_feats.columns = ["node_id"] + [
            c if c not in nodes.columns else "in_feature_" + c[3:] for c in names
        ]
        nodes = nodes.merge(node_feats, on="node_id", how="left")
        nodes.loc[nodes["status"] == ADDED, node_feats.columns[1:]] = np.nan

    link_table = link_table.sort_values(
        ["source", "target", "status"], kind="stable"
    ).reset_index(drop=True)
    nodes = nodes.sort_values(["node_id", "t"], kind="stable").reset_index(drop=True)
    return Comparison(
        links=link_table,
        nodes=nodes,
        settings=settings,
        warnings=messages,
        frames=frames,
        original=so,
        corrected=sc,
    )
