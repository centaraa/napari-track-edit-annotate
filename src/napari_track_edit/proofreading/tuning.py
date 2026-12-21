"""List thresholds tuned from corrected movies (stage 1 of the learning loop).

Every corrected movie tells, for each review list, which of the items the list would
have shown were really corrected. A *library* (a folder) holds one comparison per
corrected movie (see proofreading.compare); from it, for every list option of the
Proofreading tab and a range of thresholds, this module counts the items listed per
movie, how many of them were corrected (precision) and how many of the corrections
of the list's kind they contain (recall), and suggests a threshold for a target:
items per movie (default 10) or recall.

The items are made by review.review_items on the ORIGINAL tracking (the tracker's
output, kept in the library), with the given ScoreSettings and ReviewSettings: the
counts are those of the list the user would have seen. No Qt here.

Library
-------
One sub-folder per movie (add_to_library, load_library)::

    <library>/<name>/comparison.json   name, paths, frame window, voxel size,
                                       settings, date, plugin version, label counts
    <library>/<name>/links.parquet     Comparison.links
    <library>/<name>/nodes.parquet     Comparison.nodes
    <library>/<name>/original.npz      the original tracking (TracksSnapshot arrays)

An entry is written into a temporary folder of the library (named ".adding-...")
and renamed when complete; replacing an entry swaps the folders only after the new
one is written, so a failed add leaves the library as it was. Only folders with a
comparison.json are entries: a folder of that name that is not one is never
replaced. Folders whose name starts with "." are not entries. comparison.json holds
a ``fingerprint`` of the two versions (node and link counts, frames, hashes of
the node ids and links, see movie_fingerprint). Entries of the same movie are
those of the same ORIGINAL (a re-correction of the same tracker output is the same
movie): find_duplicates finds them, and load_library warns about them (a movie
added twice counts twice).
Entries whose comparison has no node inside its frames to proofread are refused by
add_to_library and left out of the tuning with a warning; so are entries that
cannot be read.

Frame window
------------
Only the frames to proofread count (the comparison's ``in_window`` labels, see
compare): an item is counted when one of its links' targets (a node-level item: its
node) is in the window, like the lists of the Proofreading tab; corrections (the
positives of recall) only in the window. A division (added or removed) counts by its
daughters' frame, like the division lists: when a link from the dividing node, in
either version, ends inside the window.

Hits and positives, per kind of list
-------------------------------------
"Removed link": relinked, unlinked or with a deleted node (compare's
endpoint_deleted). "Deleted node": a node of the original that the corrected version
does not have. "Resized node": resegmented (size or position changed, see compare)
or split (an added node next to it took part of it). An item is a *hit* when one of
its links was removed or one of its nodes (its links' sources and targets; a
node-level item: its node) was deleted, or as follows. Resized nodes count as hits
only for the lists about sizes (SIZE_LISTS: size change and its z-score, segment
size, daughter sizes vs mother, possible missed divisions): a nucleus resegmented
next to a jumping link says nothing about the link. "Suspicious divisions" counts
them too (one of its rules is about the daughters' sizes). *Positives* are the
corrections of the list's kind in the window; recall ("share of corrections
caught") = positives inside a counted item / all positives.

- Link lists (largest z-score, step and size z-scores, step length, size change,
  swap score, relative step and its z-score, link ambiguity): also a hit when the
  source of one of its links got a division (division_added: a missed division
  explains a shrinking or jumping link). Positives: the removed links whose two
  nodes were kept (relinked or unlinked: the linking errors these lists are for;
  false tracklets that were deleted are the job of the segment-size and track
  start/end lists). A second recall counts every removed link (also those with a
  deleted node, as the hits do), see ListCurve.table's recall_all.
- "Segment size": positives: deleted and resized nodes (fragments, merged nuclei).
- Division lists ("Suspicious divisions", "Daughters too close", "Daughter sizes vs
  mother", "Short division cascades"): also a hit when a division of the item (the
  links' sources; for cascades also its divisions) was removed (division_removed).
  Positives: removed divisions (division_removed), covered by an item that holds
  the division.
- "Possible missed divisions": also a hit when the link's source or target got a
  division (division_added) or a nearby track start of the item got a parent
  (start_joined). Positives: added divisions (division_added), covered when the
  node is the item link's source or target.
- "Track starts and ends": a start whose node got a parent (start_joined), an end
  whose node got a child (end_extended). Positives: all starts joined and ends
  extended in the window (compare's is_start & start_joined, is_end &
  end_extended), also those the list does not show (near the first or last frames,
  the border, short segments): recall says how many of them the list finds.

HIT_DEFINITIONS gives these in words, per list (e.g. for tooltips).

Hits and positives are not the same on purpose. Precision ("is this entry worth
looking at?") counts an item as corrected when anything in it was corrected,
including deleted nodes. Recall ("does the list find the errors it is meant
for?") counts only the corrections of the list's kind: for the link lists the
relinked or cut links, so the main recall, the recall target and the warning about
thin evidence (MIN_POSITIVES) all use them; the deleted false tracklets are the job
of the segment-size and track start/end lists, and appear only in the second recall
(recall_all, every removed link).

Precision is given twice: "all unchanged = correct" (hits / items: every item
without a change counts as correct) and "checked only" (hits / (hits + unchanged
items that were checked)), where an item is checked when every link's target is
checked in the corrected version (qc_reviewed or the legacy corrected flag), or a
node-level item's node has its review (qc_start_reviewed, qc_end_reviewed,
qc_node_reviewed) or the legacy flag, or (division lists: "Suspicious divisions",
"Daughters too close", "Daughter sizes vs mother", "Short division cascades") every
division of the item (review.ReviewItem.divisions) was confirmed as a whole
(compare's checked_division: qc_division_reviewed on the mother, which still divides
and whose daughters are all checked). Checked items
are reliable negatives; unchecked unchanged items may just not have been looked at.

Command line: ``python -m napari_track_edit.proofreading.tuning_cli`` (see there).
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import uuid
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from napari_track_edit.proofreading.compare import (
    ADDED,
    CHECKED_BY_BOTH,
    CHECKED_BY_CORRECTED,
    DELETED,
    REMOVED,
    Comparison,
    check_frames,
)
from napari_track_edit.proofreading.divisions import (
    CASCADE,
    DIV_SEP_MIN,
    DIV_SIZE_SUM,
)
from napari_track_edit.proofreading.review import (
    BELOW,
    BOTH,
    END_KIND,
    LIFECYCLE,
    MISSED_DIVISION,
    START_KIND,
    SUSPICIOUS,
    ReviewItem,
    ReviewSettings,
    direction_of,
    review_items,
)
from napari_track_edit.proofreading.scores import (
    AMBIGUITY,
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
    ProgressCallback,
    ScoreSettings,
    ScoringStopped,
    StopCallback,
    compute_link_scores,
)
from napari_track_edit.proofreading.snapshot import TracksSnapshot
from napari_track_edit.proofreading.user_defaults import DEFAULT_TARGET_ITEMS

#: Version of a library entry's layout (comparison.json "version").
LIBRARY_VERSION = 1
META_FILE = "comparison.json"
LINKS_FILE = "links.parquet"
NODES_FILE = "nodes.parquet"
ORIGINAL_FILE = "original.npz"

#: Kinds of lists (see the module docstring).
LINK_KIND = "link"
SEGMENT_KIND = "segment"
DIVISION_KIND = "division"
MISSED_KIND = "missed_division"
LIFECYCLE_KIND = "lifecycle"

#: Every list option of the Proofreading tab, in its order, and its kind.
LIST_KINDS: dict[str, str] = {
    SCORE: LINK_KIND,
    STEP_Z: LINK_KIND,
    STEP: LINK_KIND,
    SIZE_Z: LINK_KIND,
    SIZE_RATIO: LINK_KIND,
    SWAP: LINK_KIND,
    REL_STEP_Z: LINK_KIND,
    REL_STEP: LINK_KIND,
    AMBIGUITY: LINK_KIND,
    TRACK_SIZE: SEGMENT_KIND,
    LIFECYCLE: LIFECYCLE_KIND,
    SUSPICIOUS: DIVISION_KIND,
    DIV_SEP_MIN: DIVISION_KIND,
    DIV_SIZE_SUM: DIVISION_KIND,
    CASCADE: DIVISION_KIND,
    MISSED_DIVISION: MISSED_KIND,
}
TUNABLE_LISTS: tuple[str, ...] = tuple(LIST_KINDS)

#: The lists about sizes: resized nodes (resegmented or split) count as hits only
#: for them (see the module docstring).
SIZE_LISTS = frozenset(
    {SIZE_RATIO, SIZE_Z, TRACK_SIZE, DIV_SIZE_SUM, SUSPICIOUS, MISSED_DIVISION}
)

_NODE_HIT = "a node deleted"
_SIZE_HIT = "a node deleted, resegmented (size or position changed) or split"
#: Per kind of list: (what else makes a hit, what the positives are).
_KIND_TEXTS: dict[str, tuple[str, str]] = {
    LINK_KIND: (
        "a link's source got a division (a missed division)",
        "links relinked or cut (both nodes kept: the linking errors)",
    ),
    SEGMENT_KIND: ("", "nodes deleted, resegmented or split"),
    DIVISION_KIND: ("the division was removed", "divisions removed"),
    MISSED_KIND: (
        (
            "the link's source or target got a division, or a nearby track start "
            "got a parent"
        ),
        "divisions added",
    ),
    LIFECYCLE_KIND: (
        "the start got a parent or the end got a child",
        (
            "track starts joined and ends extended (all of them, also those the "
            "list does not show)"
        ),
    ),
}


def _hit_definition(feature: str) -> tuple[str, str]:
    kind = LIST_KINDS[feature]
    extra, positives = _KIND_TEXTS[kind]
    nodes = _SIZE_HIT if feature in SIZE_LISTS else _NODE_HIT
    if kind == LIFECYCLE_KIND:
        hit = f"{extra}, or its node was deleted"
    else:
        hit = f"a link of the item removed, {nodes}" + (
            f", or {extra}" if extra else ""
        )
    return hit, positives


#: What counts, per list, in words (e.g. for tooltips): (an item is a hit
#: ("corrected") when ..., the corrections the list should catch).
HIT_DEFINITIONS: dict[str, tuple[str, str]] = {
    feature: _hit_definition(feature) for feature in LIST_KINDS
}
#: The second recall of the link lists ("all removed links"): what it counts.
ALL_REMOVED_DEFINITION = "links removed in any way (relinked, cut, or a node deleted)"

#: Lists whose threshold is a whole number of frames.
FRAME_LISTS = (LIFECYCLE, CASCADE)
#: A loose threshold per list that is not one score per link, for the range of
#: thresholds tried (see Tuner.curve).
PROBE_THRESHOLDS: dict[str, float] = {
    TRACK_SIZE: 0.0,
    LIFECYCLE: 1.0,
    SUSPICIOUS: 0.0,
    DIV_SEP_MIN: math.inf,
    DIV_SIZE_SUM: 0.0,
    CASCADE: 20.0,
    MISSED_DIVISION: 0.0,
}

#: Suggestions based on fewer movies or positives than this come with a warning.
MIN_MOVIES = 3
MIN_POSITIVES = 20
#: Default target of suggest_threshold (the user's default target).
DEFAULT_ITEMS_PER_MOVIE = DEFAULT_TARGET_ITEMS
#: The start of a Suggestion warning when its target cannot be met.
TARGET_NOT_REACHED = "target not reached"

#: Windows device names: not usable as file or folder names (also with an
#: extension), on any system, so that a library can be copied anywhere.
_RESERVED_NAMES = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"{port}{k}" for port in ("com", "lpt") for k in (*"0123456789", *"¹²³")}
)


# ================================================================== library


@dataclass
class LibraryEntry:
    """One corrected movie of a library.

    Attributes:
        name: The entry's name (its folder's name).
        path: The entry's folder.
        meta: The contents of comparison.json.
        links, nodes: The comparison's tables.
        original: The original tracking, as compared.
    """

    name: str
    path: Path
    meta: dict
    links: pd.DataFrame
    nodes: pd.DataFrame
    original: TracksSnapshot

    @property
    def frames(self) -> tuple[int, int] | None:
        """The frames to proofread the labels were made for (None: whole movie;
        also for a malformed value, which load_entry refuses)."""
        try:
            return _meta_frames(self.meta)
        except ValueError:
            return None


def _meta_frames(meta: dict) -> tuple[int, int] | None:
    """The "frames" of a comparison.json (None: whole movie).

    Raises:
        ValueError: Not None and not a frame window (two whole numbers, first <=
            last).
    """
    frames = meta.get("frames")
    if frames is None:
        return None
    try:
        return check_frames(frames)
    except (TypeError, ValueError) as e:
        raise ValueError(f"malformed frames {frames!r} in {META_FILE}") from e


@dataclass
class Library:
    """The entries of a library folder, by name, and what could not be read."""

    folder: Path
    entries: list[LibraryEntry] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(entry.name for entry in self.entries)


def safe_name(name: str) -> str:
    """A folder name made from a movie name: other characters not allowed in file
    names become "_"; leading and trailing spaces and dots go.

    Raises:
        ValueError: The name is empty, holds a path separator (/ or \\), or is a
            Windows device name (CON, NUL, COM1, ...; also with an extension).
    """
    text = str(name)
    if "/" in text or "\\" in text:
        raise ValueError(
            f"Not a usable name for a library entry: {name!r} (no / or \\ please: "
            "it is the name of a folder in the library)"
        )
    cleaned = re.sub(r'[<>:"|?*\x00-\x1f]', "_", text).strip().strip(".").strip()
    if not cleaned:
        raise ValueError(f"Not a usable name for a library entry: {name!r}")
    if cleaned.split(".")[0].strip().lower() in _RESERVED_NAMES:
        raise ValueError(
            f"Not a usable name for a library entry: {name!r} is reserved by "
            "Windows (CON, PRN, AUX, NUL, COM1-9, LPT1-9)"
        )
    return cleaned


def default_entry_name(
    corrected: Path | str | None, original: Path | str | None = None
) -> str:
    """The name a movie gets in a library by default: the corrected geff's name,
    else the original's ("" if neither is known). For funtracks' ``tracks.geff``
    the name of the folder holding it, else the geff's name without suffix."""
    for path in (corrected, original):
        if path is None or str(path) == "":
            continue
        path = Path(path)
        if path.name.lower() == "tracks.geff" and path.parent.name:
            return path.parent.name
        if path.stem:
            return path.stem
    return ""


def movie_fingerprint(nodes: pd.DataFrame, links: pd.DataFrame) -> dict:
    """What identifies a movie's comparison, from its tables: for the original and
    the corrected version the number of nodes and links, the first and last frame
    and hashes of the sorted node ids and of the sorted links (the frame window and
    the settings are not part of it: the same movie compared again is the same
    movie)."""
    status = nodes["status"].astype(str).to_numpy()
    link_status = links["status"].astype(str).to_numpy()
    out = {}
    for version, not_node, not_link in (
        ("original", ADDED, ADDED),
        ("corrected", DELETED, REMOVED),
    ):
        keep = status != not_node
        ids = np.sort(nodes["node_id"].to_numpy(np.int64)[keep])
        times = nodes["t"].to_numpy()[keep]
        has = link_status != not_link
        pairs = np.column_stack(
            [
                links["source"].to_numpy(np.int64)[has],
                links["target"].to_numpy(np.int64)[has],
            ]
        )
        pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
        out[version] = {
            "nodes": len(ids),
            "links": len(pairs),
            "frames": ([int(times.min()), int(times.max())] if len(times) else None),
            "ids_sha1": hashlib.sha1(ids.astype("<i8").tobytes()).hexdigest(),
            "links_sha1": hashlib.sha1(pairs.astype("<i8").tobytes()).hexdigest(),
        }
    return out


def _entry_dirs(folder: Path) -> list[Path]:
    """The sub-folders of a library that may be entries (not hidden or temporary
    ones: their name starts with "."), sorted by name."""
    return sorted(
        (p for p in folder.iterdir() if p.is_dir() and not p.name.startswith(".")),
        key=lambda p: p.name,
    )


def _stored_fingerprint(path: Path, meta: dict | None = None) -> dict | None:
    """An entry's fingerprint: stored in comparison.json, or (entries added before
    fingerprints) made from its tables. None if it cannot be had."""
    try:
        if meta is None:
            with open(path / META_FILE, encoding="utf-8-sig") as f:
                meta = json.load(f)
        stored = meta.get("fingerprint") if isinstance(meta, dict) else None
        if isinstance(stored, dict):
            return stored
        nodes = pd.read_parquet(path / NODES_FILE, columns=["node_id", "t", "status"])
        links = pd.read_parquet(
            path / LINKS_FILE, columns=["source", "target", "status"]
        )
        return _jsonable(movie_fingerprint(nodes, links))
    except Exception:  # noqa: BLE001 - an unreadable entry has none
        return None


def find_duplicates(
    folder: Path | str, fingerprint: dict, exclude: str | None = None
) -> list[str]:
    """The entries of a library that hold the same movie: the same original
    tracking (the "original" part of movie_fingerprint; the corrected version may
    differ, e.g. a re-correction), except ``exclude`` (e.g. the entry about to be
    replaced). A folder that does not exist has none."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    wanted = _original_key(fingerprint)
    return [
        path.name
        for path in _entry_dirs(folder)
        if path.name != exclude
        and (path / META_FILE).is_file()
        and _original_key(_stored_fingerprint(path)) == wanted
    ]


def _original_key(fingerprint: dict | None) -> str | None:
    """The original tracking's part of a fingerprint, as text (None: none)."""
    if not isinstance(fingerprint, dict) or "original" not in fingerprint:
        return None
    return json.dumps(_jsonable(fingerprint["original"]), sort_keys=True)


def _plugin_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("napari-track-edit")
    except PackageNotFoundError:
        return "unknown"


def _jsonable(value):
    """Settings and numpy values as JSON values."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _jsonable(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple | np.ndarray):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def save_snapshot(snapshot: TracksSnapshot, path: Path | str) -> None:
    """Write a snapshot's arrays and parameters to an .npz file."""
    arrays = {
        "node_ids": snapshot.node_ids,
        "times": snapshot.times,
        "positions": snapshot.positions,
        "track_ids": snapshot.track_ids,
        "edges": snapshot.edges.reshape(-1, 2),
        "has_scale": np.array(bool(snapshot.has_scale)),
        "default_diameter": np.array(float(snapshot.default_diameter)),
        "diameter_window": np.array(int(snapshot.diameter_window)),
    }
    if snapshot.diameters is not None:
        arrays["diameters"] = snapshot.diameters
    if snapshot.sizes is not None:
        arrays["sizes"] = snapshot.sizes
    np.savez(path, **arrays)


def load_snapshot(path: Path | str) -> TracksSnapshot:
    """A snapshot written by save_snapshot."""
    with np.load(path, allow_pickle=False) as data:
        return TracksSnapshot.from_arrays(
            data["node_ids"],
            data["times"],
            data["positions"],
            data["track_ids"],
            data["edges"],
            has_scale=bool(data["has_scale"]),
            diameters=data.get("diameters", None),
            sizes=data.get("sizes", None),
            default_diameter=float(data["default_diameter"]),
            diameter_window=int(data["diameter_window"]),
        )


def add_to_library(
    comparison: Comparison,
    folder: Path | str,
    name: str,
    *,
    original: TracksSnapshot | None = None,
    original_path: Path | str | None = None,
    corrected_path: Path | str | None = None,
    voxel_size: Sequence[float] | None = None,
    score_settings: ScoreSettings | None = None,
    review_settings: ReviewSettings | None = None,
    overwrite: bool = False,
    extra: dict | None = None,
) -> Path:
    """Keep a comparison in a library folder (one sub-folder per movie).

    Args:
        comparison: The comparison of the movie's original and corrected tracking.
        folder: The library (created if needed).
        name: The movie's name; its folder is safe_name(name).
        original: The original tracking; by default comparison.original (set by
            compare).
        original_path, corrected_path: Where the two versions came from (for the
            record only).
        voxel_size: The voxel size used (for the record).
        score_settings, review_settings: The settings used when the movie was
            proofread (for the record; tuning uses the settings it is given).
        overwrite: Replace an entry of that name; otherwise it is an error. Only
            an entry (a folder with comparison.json) is ever replaced.
        extra: More values for comparison.json.

    The entry is written into a temporary folder of the library first and renamed
    when complete; an entry it replaces is removed only after that. On any error
    the library is left as it was. Whether the library holds the same movie
    already is not checked here (see find_duplicates).

    Returns:
        The entry's folder.

    Raises:
        ValueError: No original tracking (a comparison read back from tables), an
            unusable name, no node of the comparison inside its frames to
            proofread, or a folder of that name that is not an entry.
        FileExistsError: The entry exists and overwrite is False.
        OSError, ImportError: Writing failed (e.g. no pyarrow for parquet).
    """
    original = original if original is not None else comparison.original
    if original is None:
        raise ValueError(
            "The comparison has no original tracking (pass original=...): the "
            "library needs it to rebuild the lists."
        )
    if comparison.window is None:
        frames = comparison.frames
        where = (
            "in the movie"
            if frames is None
            else f"in the frames to proofread, {frames[0]}–{frames[1]}"
        )
        raise ValueError(
            f"No node of the comparison is {where}: there is nothing to learn from, "
            "so it is not added to the library."
        )
    folder = Path(folder)
    entry_name = safe_name(name)
    target = folder / entry_name
    exists = target.exists() or target.is_symlink()
    if exists and not overwrite:
        raise FileExistsError(
            f"The library {folder} has an entry {entry_name!r} already."
        )
    if exists and not (target.is_dir() and (target / META_FILE).is_file()):
        raise ValueError(
            f"{target} is not a library entry (no {META_FILE}): it is not replaced. "
            "Choose another name or another library folder."
        )
    meta = {
        "version": LIBRARY_VERSION,
        "name": str(name),
        "original": "" if original_path is None else str(original_path),
        "corrected": "" if corrected_path is None else str(corrected_path),
        "frames": None if comparison.frames is None else list(comparison.frames),
        "window": None if comparison.window is None else list(comparison.window),
        "voxel_size": None if voxel_size is None else list(voxel_size),
        "positions_in_physical_units": bool(original.has_scale),
        "default_diameter": float(original.default_diameter),
        "diameter_window": int(original.diameter_window),
        "compare_settings": comparison.settings,
        "score_settings": score_settings,
        "review_settings": review_settings,
        "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "plugin_version": _plugin_version(),
        "summary": comparison.summary(),
        "warnings": list(comparison.warnings),
        "fingerprint": movie_fingerprint(comparison.nodes, comparison.links),
        **(extra or {}),
    }
    folder.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".adding-{entry_name}-", dir=folder))
    try:
        comparison.links.to_parquet(temporary / LINKS_FILE, index=False)
        comparison.nodes.to_parquet(temporary / NODES_FILE, index=False)
        save_snapshot(original, temporary / ORIGINAL_FILE)
        with open(temporary / META_FILE, "w", encoding="utf-8") as f:
            json.dump(_jsonable(meta), f, indent=1, ensure_ascii=False)
        _swap_in(temporary, target, replace=exists)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return target


def _swap_in(new: Path, target: Path, replace: bool) -> None:
    """Rename a complete entry folder to its name; an entry it replaces is moved
    aside first, put back if the rename fails, and removed after it worked."""
    if not replace:
        os.rename(new, target)
        return
    old = target.with_name(f".replaced-{target.name}-{uuid.uuid4().hex[:8]}")
    os.rename(target, old)
    try:
        os.rename(new, target)
    except BaseException:
        os.rename(old, target)
        raise
    shutil.rmtree(old, ignore_errors=True)


def load_entry(path: Path | str) -> LibraryEntry:
    """One entry of a library (its folder).

    Raises:
        ValueError: Not an entry, or one of a newer layout.
        OSError: A file cannot be read.
    """
    path = Path(path)
    meta = _read_meta(path)
    links = pd.read_parquet(path / LINKS_FILE)
    nodes = pd.read_parquet(path / NODES_FILE)
    for table, file, columns in (
        (nodes, NODES_FILE, _NODE_COLUMNS),
        (links, LINKS_FILE, _LINK_COLUMNS),
    ):
        missing = [c for c in columns if c not in table.columns]
        if missing:
            raise ValueError(f"{file} has no column(s) {', '.join(missing)}")
    return LibraryEntry(
        name=path.name,
        path=path,
        meta=meta,
        links=links,
        nodes=nodes,
        original=load_snapshot(path / ORIGINAL_FILE),
    )


_NOTHING_IN_WINDOW = "no node inside its frames to proofread: nothing to learn from"


def _no_node_in_window(summary: dict) -> bool:
    """Whether a comparison's summary (in-window counts) holds no node."""
    counts = [summary.get(key) for key in ("nodes_kept", "nodes_deleted")]
    return all(isinstance(c, int) and c == 0 for c in counts)


#: The columns an entry's tables need at least.
_NODE_COLUMNS = ("node_id", "t", "status")
_LINK_COLUMNS = ("source", "target", "status")


def _read_meta(path: Path) -> dict:
    """An entry's comparison.json, checked (a dict of a known version, frames
    well-formed).

    Raises:
        ValueError: Not a library entry, one of a newer layout, or malformed.
        OSError: It cannot be read.
    """
    with open(path / META_FILE, encoding="utf-8-sig") as f:
        meta = json.load(f)
    if not isinstance(meta, dict):
        raise ValueError(f"{path / META_FILE} is not a library entry")
    version = meta.get("version")
    if not isinstance(version, int) or version > LIBRARY_VERSION:
        raise ValueError(
            f"library entry version {version!r}, this plugin reads up to "
            f"{LIBRARY_VERSION}"
        )
    _meta_frames(meta)
    return meta


def load_library(folder: Path | str) -> Library:
    """Every entry of a library folder, sorted by name (as text). Entries that cannot be
    read are left out, with a warning (Library.warnings); entries of the same movie
    (see movie_fingerprint) are kept, with a warning.

    Raises:
        FileNotFoundError: The folder does not exist.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"No library folder {folder}")
    library = Library(folder)
    for path in _entry_dirs(folder):
        if not (path / META_FILE).is_file():
            continue
        try:
            library.entries.append(load_entry(path))
        except Exception as e:  # noqa: BLE001 - skip, say why
            library.warnings.append(f"{path.name}: not read ({type(e).__name__}: {e})")
    library.warnings.extend(_duplicate_warnings(library.entries))
    return library


def _duplicate_warnings(entries: Sequence[LibraryEntry]) -> list[str]:
    """A warning per group of entries that hold the same movie."""
    groups: dict[str, list[str]] = {}
    for entry in entries:
        stored = entry.meta.get("fingerprint")
        if not isinstance(stored, dict):
            try:
                stored = _jsonable(movie_fingerprint(entry.nodes, entry.links))
            except Exception:  # noqa: BLE001 - no fingerprint, no check
                continue
        key = _original_key(stored)
        if key is not None:
            groups.setdefault(key, []).append(entry.name)
    return [
        f"{', '.join(names)}: the same movie (the same original tracking; it counts "
        f"{len(names)} times: remove all but one)"
        for names in groups.values()
        if len(names) > 1
    ]


@dataclass(frozen=True)
class LibraryInfo:
    """What a library shows of one entry without loading its tables (comparison.json
    only; see library_index).

    Attributes:
        name: The entry's name (its folder's name).
        path: The entry's folder.
        movie: The movie's name as given when added.
        frames: The frames to proofread (None: whole movie).
        date: When it was added (ISO 8601 text, "" if unknown).
        corrected: Where the corrected version came from (as recorded).
        summary: The label counts (see Comparison.summary).
        error: Why the entry cannot be used (None: it can).
    """

    name: str
    path: Path
    movie: str = ""
    frames: tuple[int, int] | None = None
    date: str = ""
    corrected: str = ""
    summary: dict = field(default_factory=dict)
    error: str | None = None


def library_index(folder: Path | str) -> list[LibraryInfo]:
    """The entries of a library folder, sorted by name, read from their
    comparison.json only (fast: for listing them). Sub-folders without one are
    left out; unreadable ones are listed with an error.

    Raises:
        FileNotFoundError: The folder does not exist.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"No library folder {folder}")
    infos = []
    for path in _entry_dirs(folder):
        if not (path / META_FILE).is_file():
            continue
        try:
            meta = _read_meta(path)
            missing = [
                name
                for name in (LINKS_FILE, NODES_FILE, ORIGINAL_FILE)
                if not (path / name).is_file()
            ]
            if missing:
                raise ValueError(f"missing {', '.join(missing)}")
            summary = meta.get("summary")
            if isinstance(summary, dict) and _no_node_in_window(summary):
                raise ValueError(_NOTHING_IN_WINDOW)
            infos.append(
                LibraryInfo(
                    name=path.name,
                    path=path,
                    movie=str(meta.get("name", path.name)),
                    frames=_meta_frames(meta),
                    date=str(meta.get("date", "")),
                    corrected=str(meta.get("corrected", "")),
                    summary=summary if isinstance(summary, dict) else {},
                )
            )
        except Exception as e:  # noqa: BLE001 - list it, say why it is unusable
            infos.append(
                LibraryInfo(name=path.name, path=path, error=f"{type(e).__name__}: {e}")
            )
    return infos


def remove_from_library(folder: Path | str, name: str) -> None:
    """Delete an entry (its folder) from a library.

    Raises:
        ValueError: ``name`` is not an entry of the library (no comparison.json).
    """
    folder = Path(folder)
    target = folder / name
    if (
        not name
        or target.resolve().parent != folder.resolve()
        or not (target / META_FILE).is_file()
    ):
        raise ValueError(f"{name!r} is not a movie of the library {folder}")
    shutil.rmtree(target)


# ================================================================== labels


@dataclass
class _Movie:
    """A library entry ready for counting: its scores and labels aligned with the
    original snapshot's rows and links."""

    name: str
    snapshot: TracksSnapshot
    scores: LinkScores
    frames: tuple[int, int] | None  # the window the labels cover (None: none)
    # per node row
    in_window: np.ndarray
    deleted: np.ndarray
    resized: np.ndarray  # resegmented or split
    division_added: np.ndarray
    division_removed: np.ndarray
    division_window: np.ndarray  # a link from the node ends in the window
    start_joined: np.ndarray
    end_extended: np.ndarray
    checked: np.ndarray  # incoming link checked (qc_reviewed or legacy flag)
    legacy: np.ndarray  # legacy corrected flag
    checked_start: np.ndarray
    checked_end: np.ndarray
    checked_node: np.ndarray
    checked_division: np.ndarray  # the node's division confirmed as a whole
    is_start: np.ndarray
    is_end: np.ndarray
    # per link
    removed: np.ndarray  # relinked, unlinked or endpoint deleted
    relinked: np.ndarray  # relinked or unlinked
    link_in_window: np.ndarray
    edge_keys: np.ndarray = field(repr=False)  # sorted source_row * n + target_row
    edge_order: np.ndarray = field(repr=False)


def _bool(table: pd.DataFrame, column: str, default: bool = False) -> np.ndarray:
    if column not in table.columns:
        return np.full(len(table), default)
    return table[column].fillna(default).to_numpy(bool)


def _prepare(
    entry: LibraryEntry,
    score_settings: ScoreSettings | None,
    should_stop: StopCallback | None = None,
) -> _Movie:
    snap = entry.original
    n = len(snap.node_ids)
    scores = compute_link_scores(
        snap, score_settings or ScoreSettings(), should_stop=should_stop
    )

    # nodes of the original: rows not added (an id re-used in another frame has an
    # "added" row too)
    nodes = entry.nodes[entry.nodes["status"] != ADDED]
    rows = snap.rows_of(nodes["node_id"].to_numpy(np.int64))
    ok = rows >= 0
    rows = rows[ok]
    nodes = nodes[ok]

    def node_label(values: np.ndarray) -> np.ndarray:
        out = np.zeros(n, dtype=bool)
        out[rows] = values
        return out

    window_col = "in_window" if "in_window" in nodes.columns else "in_frame_range"
    checked_by = (
        nodes["checked_by"].astype(str).to_numpy()
        if "checked_by" in nodes.columns
        else np.full(len(nodes), "")
    )
    labels = {
        "in_window": node_label(_bool(nodes, window_col)),
        "deleted": node_label((nodes["status"] == DELETED).to_numpy()),
        "resized": node_label(_bool(nodes, "resegmented") | _bool(nodes, "split")),
        "division_added": node_label(_bool(nodes, "division_added")),
        "division_removed": node_label(_bool(nodes, "division_removed")),
        "start_joined": node_label(_bool(nodes, "start_joined")),
        "end_extended": node_label(_bool(nodes, "end_extended")),
        "checked": node_label(_bool(nodes, "checked")),
        "legacy": node_label(
            np.isin(checked_by, [CHECKED_BY_CORRECTED, CHECKED_BY_BOTH])
        ),
        "checked_start": node_label(_bool(nodes, "checked_start")),
        "checked_end": node_label(_bool(nodes, "checked_end")),
        "checked_node": node_label(_bool(nodes, "checked_node")),
        "checked_division": node_label(_bool(nodes, "checked_division")),
        "is_start": node_label(_bool(nodes, "is_start")),
        "is_end": node_label(_bool(nodes, "is_end")),
    }

    # links of the original, aligned with the snapshot's edges
    keys = snap.source_rows * n + snap.target_rows
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    links = entry.links[entry.links["status"] != ADDED]
    e = len(snap.edges)
    removed = np.zeros(e, dtype=bool)
    relinked = np.zeros(e, dtype=bool)
    link_in_window = np.zeros(e, dtype=bool)
    if len(links) and e:
        src = snap.rows_of(links["source"].to_numpy(np.int64))
        tgt = snap.rows_of(links["target"].to_numpy(np.int64))
        idx = _edge_index(sorted_keys, order, src * n + tgt)
        good = (src >= 0) & (tgt >= 0) & (idx >= 0)
        idx = idx[good]
        removed[idx] = (links["status"] == REMOVED).to_numpy()[good]
        relinked[idx] = (_bool(links, "relinked") | _bool(links, "unlinked"))[good]
        lw = "in_window" if "in_window" in links.columns else "in_frame_range"
        link_in_window[idx] = _bool(links, lw)[good]
    # a division counts by its daughters' frame (as the division lists): a link
    # of either version from the node ends inside the window
    every = entry.links
    lw = "in_window" if "in_window" in every.columns else "in_frame_range"
    sources = snap.rows_of(every["source"].to_numpy(np.int64))
    ends_inside = (sources >= 0) & _bool(every, lw)
    division_window = np.zeros(n, dtype=bool)
    division_window[sources[ends_inside]] = True
    window = labels["in_window"]
    frames = (
        (int(snap.times[window].min()), int(snap.times[window].max()))
        if window.any()
        else None
    )
    return _Movie(
        name=entry.name,
        frames=frames,
        snapshot=snap,
        scores=scores,
        removed=removed,
        relinked=relinked,
        link_in_window=link_in_window,
        division_window=division_window,
        edge_keys=sorted_keys,
        edge_order=order,
        **labels,
    )


def _edge_index(sorted_keys: np.ndarray, order: np.ndarray, keys: np.ndarray):
    """Index into the snapshot's edges of each key (-1 if not a link)."""
    if len(sorted_keys) == 0:
        return np.full(len(keys), -1, dtype=np.int64)
    pos = np.clip(np.searchsorted(sorted_keys, keys), 0, len(sorted_keys) - 1)
    return np.where(sorted_keys[pos] == keys, order[pos], -1).astype(np.int64)


# ================================================================== counting


@dataclass(frozen=True)
class ItemCounts:
    """What one list shows for one movie at one threshold (items in the window)."""

    items: int
    hits: int
    checked_negatives: int
    covered: int
    positives: int
    #: Link lists: every removed link (also those with a deleted node), and how
    #: many of them are covered (the second recall); 0 for other lists.
    covered_all: int = 0
    positives_all: int = 0


def _positives(movie: _Movie, kind: str, all_removed: bool = False) -> np.ndarray:
    """The positives of a kind of list: link indices (LINK_KIND: relinked or
    unlinked links; with ``all_removed`` every removed link), node rows, or
    2 * row + (0 start, 1 end) for LIFECYCLE_KIND."""
    if kind == LINK_KIND:
        links = movie.removed if all_removed else movie.relinked
        return np.flatnonzero(links & movie.link_in_window)
    if kind == SEGMENT_KIND:
        return np.flatnonzero((movie.deleted | movie.resized) & movie.in_window)
    if kind == DIVISION_KIND:
        return np.flatnonzero(movie.division_removed & movie.division_window)
    if kind == MISSED_KIND:
        return np.flatnonzero(movie.division_added & movie.division_window)
    starts = np.flatnonzero(movie.is_start & movie.start_joined & movie.in_window)
    ends = np.flatnonzero(movie.is_end & movie.end_extended & movie.in_window)
    return np.sort(np.concatenate([2 * starts, 2 * ends + 1]))


def count_items(
    movie: _Movie,
    items: Sequence[ReviewItem],
    feature: str,
    in_window: bool = False,
    resized_hits: bool | None = None,
) -> ItemCounts:
    """Count a list's items in the window, its hits, checked negatives and the
    positives it covers (see the module docstring).

    Args:
        movie: The movie.
        items: The list's items on the movie's original tracking.
        feature: The list (a key of LIST_KINDS), or only its kind (LINK_KIND,
            SEGMENT_KIND, ...).
        in_window: The items are those of the frame window already (made with
            review_items' ``frames``, as Tuner does); False: items are counted
            when a link's target (a node-level item: its node) is in the window.
        resized_hits: Resegmented or split nodes make a hit. None: the tuning's
            rule, for the lists about sizes (SIZE_LISTS); given only a kind, for
            the segment-size and missed-division kinds (the kinds that are about
            sizes in every list).
    """
    snap = movie.snapshot
    n = len(snap.node_ids)
    if feature in LIST_KINDS:
        kind = LIST_KINDS[feature]
        default_resized = feature in SIZE_LISTS
    else:
        kind = feature
        default_resized = kind in (SEGMENT_KIND, MISSED_KIND)
    if resized_hits is None:
        resized_hits = default_resized
    positives = _positives(movie, kind)
    all_removed = (
        _positives(movie, kind, all_removed=True)
        if kind == LINK_KIND
        else np.zeros(0, np.int64)
    )
    m = len(items)
    if m == 0:
        return ItemCounts(0, 0, 0, 0, len(positives), 0, len(all_removed))
    n_links = np.fromiter((len(it.links) for it in items), np.int64, m)
    pairs = np.array([p for it in items for p in it.links], dtype=np.int64).reshape(
        -1, 2
    )
    item_of_link = np.repeat(np.arange(m), n_links)
    rows = snap.rows_of(pairs.ravel()).reshape(-1, 2)
    src, tgt = rows[:, 0], rows[:, 1]
    link = _edge_index(movie.edge_keys, movie.edge_order, src * n + tgt)
    node_ids = np.fromiter(
        (it.node if it.is_node_item else -1 for it in items), np.int64, m
    )
    node_rows = snap.rows_of(node_ids)
    node_rows[node_ids < 0] = -1
    has_node = node_rows >= 0
    nr = np.where(has_node, node_rows, 0)
    n_ctx = np.fromiter((len(it.context_nodes) for it in items), np.int64, m)
    ctx = snap.rows_of(
        np.fromiter((c for it in items for c in it.context_nodes), np.int64)
    )
    item_of_ctx = np.repeat(np.arange(m), n_ctx)
    ctx_ok = ctx >= 0
    ctx, item_of_ctx = ctx[ctx_ok], item_of_ctx[ctx_ok]

    def any_per_item(values: np.ndarray, owner: np.ndarray) -> np.ndarray:
        return np.bincount(owner, weights=values.astype(np.float64), minlength=m) > 0

    if in_window:
        in_window = np.ones(m, dtype=bool)
    else:  # a link's target, or the node of a node-level item, in the window
        in_window = any_per_item(movie.in_window[tgt], item_of_link)
        in_window |= has_node & movie.in_window[nr]

    # hits
    changed = movie.deleted | movie.resized if resized_hits else movie.deleted
    removed = np.where(link >= 0, movie.removed[link], False)
    link_hit = removed | changed[src] | changed[tgt]
    node_hit = has_node & changed[nr]
    if kind == LINK_KIND:
        link_hit = link_hit | movie.division_added[src]
    elif kind == DIVISION_KIND:
        link_hit = link_hit | movie.division_removed[src]
        node_hit = node_hit | any_per_item(movie.division_removed[ctx], item_of_ctx)
    elif kind == MISSED_KIND:
        link_hit = link_hit | movie.division_added[src] | movie.division_added[tgt]
        node_hit = node_hit | any_per_item(movie.start_joined[ctx], item_of_ctx)
    elif kind == LIFECYCLE_KIND:
        kinds = np.array([it.kind for it in items], dtype=object)
        node_hit = node_hit | (
            has_node
            & np.where(
                kinds == START_KIND,
                movie.start_joined[nr],
                np.where(kinds == END_KIND, movie.end_extended[nr], False),
            )
        )
    hit = any_per_item(link_hit, item_of_link) | node_hit

    # checked: every link's target checked; a node-level item: its review
    unchecked_links = np.bincount(
        item_of_link, weights=(~movie.checked[tgt]).astype(np.float64), minlength=m
    )
    checked = (n_links > 0) & (unchecked_links == 0)
    if has_node.any():
        kinds = np.array([it.kind for it in items], dtype=object)
        review = np.where(
            kinds == START_KIND,
            movie.checked_start[nr],
            np.where(kinds == END_KIND, movie.checked_end[nr], movie.checked_node[nr]),
        )
        checked |= has_node & (review | movie.legacy[nr])
    if kind == DIVISION_KIND:
        # or every division of the item confirmed as a whole (qc_division_reviewed)
        n_div = np.fromiter((len(it.divisions) for it in items), np.int64, m)
        div_rows = snap.rows_of(
            np.fromiter((d for it in items for d in it.divisions), np.int64)
        )
        item_of_div = np.repeat(np.arange(m), n_div)
        div_checked = (div_rows >= 0) & movie.checked_division[np.maximum(div_rows, 0)]
        unchecked_divisions = np.bincount(
            item_of_div, weights=(~div_checked).astype(np.float64), minlength=m
        )
        checked |= (n_div > 0) & (unchecked_divisions == 0)

    # positives covered by an item in the window
    use_link = in_window[item_of_link]
    use_node = in_window & has_node
    if kind == LINK_KIND:
        found = link[use_link & (link >= 0)]
    elif kind == SEGMENT_KIND:
        found = np.concatenate([src[use_link], tgt[use_link], node_rows[use_node]])
    elif kind == DIVISION_KIND:
        found = np.concatenate([src[use_link], ctx[in_window[item_of_ctx]]])
    elif kind == MISSED_KIND:
        found = np.concatenate([src[use_link], tgt[use_link]])
    else:
        kinds = np.array([it.kind for it in items], dtype=object)
        found = 2 * node_rows[use_node] + (kinds[use_node] == END_KIND)
    covered = int(np.isin(positives, found).sum())
    return ItemCounts(
        items=int(in_window.sum()),
        hits=int((hit & in_window).sum()),
        checked_negatives=int((checked & ~hit & in_window).sum()),
        covered=covered,
        positives=len(positives),
        covered_all=int(np.isin(all_removed, found).sum()),
        positives_all=len(all_removed),
    )


# ================================================================== curves


@dataclass
class ListCurve:
    """Counts of one list over the library, per threshold.

    Attributes:
        feature: The list.
        direction: Its bad side ("above", "below", "both").
        kind: Its kind (LIST_KINDS).
        table: One row per threshold, strictest first: threshold, items,
            items_per_movie, hits, hits_per_movie, checked_negatives, precision
            (hits / items), precision_checked (hits / (hits + checked
            negatives)), covered, positives, recall (covered / positives),
            covered_all, positives_all, recall_all (link lists: every removed
            link, also those with a deleted node; NaN for other lists).
        per_movie: The same counts per movie (columns movie, threshold, items,
            hits, checked_negatives, covered, positives, covered_all,
            positives_all).
        movies: The movies counted.
        positives: All positives of the list's kind, over the movies.
        positives_all: Link lists: every removed link (the second recall's).
    """

    feature: str
    direction: str
    kind: str
    table: pd.DataFrame
    per_movie: pd.DataFrame
    movies: tuple[str, ...]
    positives: int
    positives_all: int = 0

    @property
    def n_movies(self) -> int:
        return len(self.movies)

    def row(self, threshold: float) -> pd.Series | None:
        """The counts at a threshold of the table (None if it is not there)."""
        rows = self.table[np.isclose(self.table["threshold"], threshold)]
        return None if rows.empty else rows.iloc[0]


def _decimals(feature: str) -> int:
    return 0 if feature in FRAME_LISTS else 2


def _round_threshold(value: float, feature: str, direction: str) -> float:
    """The threshold that lists an item of this score, with the threshold boxes'
    decimals: at or below it ("above", "both"), above it ("below": listed below
    the threshold)."""
    scale = 10.0 ** _decimals(feature)
    if direction == BELOW:
        return float(math.floor(value * scale + 1e-9) + 1) / scale
    return float(math.floor(value * scale + 1e-9)) / scale


def _severity(item: ReviewItem) -> float:
    return item.severity


_COUNT_COLUMNS = tuple(f.name for f in dataclasses.fields(ItemCounts))


def _summarise(per_movie: pd.DataFrame, n_movies: int, direction: str) -> pd.DataFrame:
    grouped = per_movie.groupby("threshold", sort=False)[list(_COUNT_COLUMNS)].sum()
    table = grouped.reset_index()
    with np.errstate(divide="ignore", invalid="ignore"):
        table["items_per_movie"] = table["items"] / n_movies
        table["hits_per_movie"] = table["hits"] / n_movies
        table["precision"] = table["hits"] / table["items"]
        table["precision_checked"] = table["hits"] / (
            table["hits"] + table["checked_negatives"]
        )
        table["recall"] = table["covered"] / table["positives"]
        table["recall_all"] = table["covered_all"] / table["positives_all"]
    columns = [
        "threshold",
        "items",
        "items_per_movie",
        "hits",
        "hits_per_movie",
        "checked_negatives",
        "precision",
        "precision_checked",
        "covered",
        "positives",
        "recall",
        "covered_all",
        "positives_all",
        "recall_all",
    ]
    # strictest first
    return (
        table[columns]
        .sort_values("threshold", ascending=direction == BELOW, kind="stable")
        .reset_index(drop=True)
    )


class Tuner:
    """Counts the lists of a library's movies at many thresholds.

    The movies are scored once (compute_link_scores on each original, with
    score_settings), then each list is made with review.review_items at every
    threshold tried (review_settings for the lists built from several scores).

    Args:
        library: A Library or its entries.
        score_settings: The score settings to tune for (default: the defaults).
        review_settings: The settings of the lists built from several scores.
        max_items_per_movie: The loosest threshold tried lists about this many
            items per movie.
        n_thresholds: About this many thresholds per list.
        should_stop: Called now and then (while scoring and counting); True stops
            with ScoringStopped (e.g. the user cancelled).
        progress: Called with the fraction of the movies scored (0-1).

    Entries that cannot be scored or labelled (e.g. a table of an older or
    hand-edited entry) and entries without a node inside their frames to proofread
    are left out, with a warning (Tuner.warnings).
    """

    def __init__(
        self,
        library: Library | Iterable[LibraryEntry],
        score_settings: ScoreSettings | None = None,
        review_settings: ReviewSettings | None = None,
        max_items_per_movie: float = 300.0,
        n_thresholds: int = 40,
        should_stop: StopCallback | None = None,
        progress: ProgressCallback | None = None,
    ):
        entries = library.entries if isinstance(library, Library) else list(library)
        self.score_settings = score_settings or ScoreSettings()
        self.review_settings = review_settings or ReviewSettings()
        self.max_items_per_movie = float(max_items_per_movie)
        self.n_thresholds = int(n_thresholds)
        self.should_stop = should_stop
        self.movies = []
        #: Entries left out, and why.
        self.warnings: list[str] = []
        for i, entry in enumerate(entries):
            if progress is not None:
                progress(i / max(len(entries), 1))
            try:
                movie = _prepare(entry, self.score_settings, should_stop)
            except ScoringStopped:
                raise
            except Exception as e:  # noqa: BLE001 - leave it out, say why
                self.warnings.append(
                    f"{entry.name}: not used ({type(e).__name__}: {e})"
                )
                continue
            if movie.frames is None:
                self.warnings.append(f"{entry.name}: not used ({_NOTHING_IN_WINDOW})")
                continue
            self.movies.append(movie)
        if progress is not None:
            progress(1.0)
        self._counts: dict[tuple[str, str, float], ItemCounts] = {}

    def _check_stop(self) -> None:
        if self.should_stop is not None and self.should_stop():
            raise ScoringStopped

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(movie.name for movie in self.movies)

    def _movies(self, names: Iterable[str] | None) -> list[_Movie]:
        if names is None:
            return self.movies
        wanted = set(names)
        return [movie for movie in self.movies if movie.name in wanted]

    def items(self, movie: _Movie, feature: str, threshold: float) -> list[ReviewItem]:
        """The list's items for a movie inside its frames to proofread (as the
        Proofreading tab makes them)."""
        if movie.frames is None:
            return []  # nothing of the movie is in the window
        return review_items(
            movie.snapshot,
            movie.scores,
            feature,
            float(threshold),
            settings=self.review_settings,
            frames=movie.frames,
        )

    def counts(self, movie: _Movie, feature: str, threshold: float) -> ItemCounts:
        """count_items of a list at a threshold (cached)."""
        key = (movie.name, feature, float(threshold))
        if key not in self._counts:
            self._check_stop()
            self._counts[key] = count_items(
                movie, self.items(movie, feature, threshold), feature, in_window=True
            )
        return self._counts[key]

    def _probe(self, movie: _Movie, feature: str) -> float:
        """A loose threshold: about max_items_per_movie links (or items)."""
        if feature in PROBE_THRESHOLDS:
            return PROBE_THRESHOLDS[feature]
        direction = direction_of(feature)
        if feature == SWAP:
            values = np.asarray(movie.scores.swap_pairs.values, dtype=np.float64)
        else:
            values = np.asarray(movie.scores.values.get(feature, []), dtype=np.float64)
        values = values[np.isfinite(values)]
        if direction == BOTH:
            values = np.abs(values)
        if len(values) == 0:
            return math.inf if direction != BELOW else -math.inf
        severity = -values if direction == BELOW else values
        k = int(min(len(severity), max(1, round(self.max_items_per_movie))))
        cut = float(np.partition(-severity, k - 1)[k - 1]) * -1  # k-th worst
        return -cut if direction == BELOW else cut

    def thresholds(
        self, feature: str, names: Iterable[str] | None = None
    ) -> list[float]:
        """The thresholds tried for a list: from about one item per few movies to
        about max_items_per_movie items per movie, denser at the strict end."""
        movies = self._movies(names)
        direction = direction_of(feature)
        severities = []
        for movie in movies:
            probe = self._probe(movie, feature)
            if not math.isfinite(probe) and feature not in PROBE_THRESHOLDS:
                continue
            severities.extend(_severity(it) for it in self.items(movie, feature, probe))
        if not severities:
            return []
        ranked = np.sort(np.asarray(severities))[::-1]
        ranked = ranked[np.isfinite(ranked)]  # e.g. an infinite ambiguity
        if len(ranked) == 0:
            return []
        rates = np.geomspace(0.25, self.max_items_per_movie, self.n_thresholds)
        ranks = np.unique(
            np.clip(np.round(rates * len(movies)).astype(int), 1, len(ranked))
        )
        values = []
        for r in ranks.tolist():
            s = float(ranked[r - 1])
            value = -s if direction == BELOW else s
            values.append(_round_threshold(value, feature, direction))
        return sorted(set(values), reverse=direction != BELOW)

    def curve(
        self,
        feature: str,
        thresholds: Iterable[float] | None = None,
        names: Iterable[str] | None = None,
        extra_thresholds: Iterable[float] = (),
    ) -> ListCurve:
        """The counts of one list at each threshold, over the movies.

        Args:
            feature: The list (a key of LIST_KINDS).
            thresholds: The thresholds; None: Tuner.thresholds.
            names: The movies to count (default all).
            extra_thresholds: Thresholds to add (e.g. the current one).
        """
        if feature not in LIST_KINDS:
            raise ValueError(f"Not a list that can be tuned: {feature!r}")
        movies = self._movies(names)
        if thresholds is None:
            thresholds = self.thresholds(feature, [m.name for m in movies])
        values = sorted(
            {float(t) for t in (*thresholds, *extra_thresholds) if t is not None}
        )
        records = []
        for movie in movies:
            for t in values:
                c = self.counts(movie, feature, t)
                records.append(
                    {"movie": movie.name, "threshold": t, **dataclasses.asdict(c)}
                )
        per_movie = pd.DataFrame(
            records, columns=["movie", "threshold", *_COUNT_COLUMNS]
        )
        kind = LIST_KINDS[feature]
        positives = sum(len(_positives(movie, kind)) for movie in movies)
        all_removed = (
            sum(len(_positives(movie, kind, all_removed=True)) for movie in movies)
            if kind == LINK_KIND
            else 0
        )
        return ListCurve(
            feature=feature,
            direction=direction_of(feature),
            kind=kind,
            table=_summarise(per_movie, max(len(movies), 1), direction_of(feature)),
            per_movie=per_movie,
            movies=tuple(movie.name for movie in movies),
            positives=positives,
            positives_all=all_removed,
        )

    def curves(
        self,
        features: Iterable[str] | None = None,
        current: dict[str, float] | None = None,
    ) -> dict[str, ListCurve]:
        """curve() of every list (default all of LIST_KINDS), with the current
        thresholds added."""
        current = current or {}
        return {
            f: self.curve(f, extra_thresholds=[current[f]] if f in current else ())
            for f in (features or TUNABLE_LISTS)
        }

    def leave_one_out(
        self,
        feature: str,
        items_per_movie: float | None = None,
        recall: float | None = None,
    ) -> pd.DataFrame:
        """How a threshold tuned on all movies but one does on that one.

        For each movie: the threshold suggested from the other movies' curve (see
        suggest_threshold), what they expected and what the held-out movie gives.

        Returns:
            One row per held-out movie: movie, threshold, expected_items (per movie,
            on the others), items, expected_recall, recall, positives, precision,
            precision_checked, hits.
        """
        rows = []
        for held in self.movies:
            others = [m.name for m in self.movies if m is not held]
            if not others:
                break
            suggestion = suggest_threshold(
                self.curve(feature, names=others),
                items_per_movie=items_per_movie,
                recall=recall,
            )
            row = {
                "movie": held.name,
                "threshold": suggestion.threshold,
                "expected_items": suggestion.items_per_movie,
                "expected_recall": suggestion.recall,
                "expected_precision": suggestion.precision,
            }
            if suggestion.threshold is not None:
                c = self.counts(held, feature, suggestion.threshold)
                row.update(
                    items=c.items,
                    hits=c.hits,
                    positives=c.positives,
                    recall=c.covered / c.positives if c.positives else math.nan,
                    recall_all=(
                        c.covered_all / c.positives_all if c.positives_all else math.nan
                    ),
                    precision=c.hits / c.items if c.items else math.nan,
                    precision_checked=(
                        c.hits / (c.hits + c.checked_negatives)
                        if c.hits + c.checked_negatives
                        else math.nan
                    ),
                )
            rows.append(row)
        return pd.DataFrame(rows)


# ================================================================== suggestions


@dataclass(frozen=True)
class Suggestion:
    """A suggested threshold for a list and what the library expects of it.

    Attributes:
        feature: The list.
        threshold: The threshold (None: the library shows nothing for this list).
        target: "items_per_movie" or "recall".
        target_value: The target asked for.
        items_per_movie, hits_per_movie, recall, recall_all, precision,
            precision_checked: The counts at the threshold (see ListCurve.table).
        n_movies: Movies it is based on.
        n_positives: Positives (corrections of the list's kind) it is based on.
        warnings: Why it may not be reliable, or why the target was not met.
        target_met: Whether the threshold meets the target. When it does not (no
            threshold tried does), it is the nearest one: the strictest for an
            items target, the one with the fewest items among those that catch
            the most for a recall target; such suggestions are for applying one
            by one only (not "Apply all").
    """

    feature: str
    threshold: float | None
    target: str
    target_value: float
    items_per_movie: float = math.nan
    hits_per_movie: float = math.nan
    recall: float = math.nan
    precision: float = math.nan
    precision_checked: float = math.nan
    recall_all: float = math.nan
    n_movies: int = 0
    n_positives: int = 0
    warnings: tuple[str, ...] = ()
    target_met: bool = True


def suggest_threshold(
    curve: ListCurve,
    items_per_movie: float | None = None,
    recall: float | None = None,
) -> Suggestion:
    """The threshold of a list for a target.

    - ``items_per_movie`` (default DEFAULT_ITEMS_PER_MOVIE): the loosest threshold
      whose list shows at most that many items per movie, never more (also when
      only a threshold that lists nothing meets it). If even the strictest
      threshold tried shows more, that one, marked target_met=False.
    - ``recall``: among the thresholds whose list catches at least that share of
      the corrections of its kind (link lists: relinked or cut links), the one
      with the fewest items per movie (the strictest among ties). If none does,
      the one with the fewest items among those that catch the most, marked
      target_met=False.

    No threshold (None) when the list shows nothing in the movies, or for a recall
    target when the movies hold no correction of the list's kind. Suggestions from
    fewer than MIN_MOVIES movies or MIN_POSITIVES positives come with a warning.
    """
    if items_per_movie is not None and recall is not None:
        raise ValueError("Give items_per_movie or recall, not both")
    if recall is None:
        target, value = (
            "items_per_movie",
            float(
                DEFAULT_ITEMS_PER_MOVIE if items_per_movie is None else items_per_movie
            ),
        )
    else:
        target, value = "recall", float(recall)
    warnings = []
    if curve.n_movies < MIN_MOVIES:
        warnings.append(
            f"based on {curve.n_movies} movie(s) only (fewer than {MIN_MOVIES})"
        )
    if curve.positives < MIN_POSITIVES:
        warnings.append(
            f"based on {curve.positives} correction(s) only (fewer than "
            f"{MIN_POSITIVES})"
        )

    def nothing(reason: str) -> Suggestion:
        return Suggestion(
            feature=curve.feature,
            threshold=None,
            target=target,
            target_value=value,
            n_movies=curve.n_movies,
            n_positives=curve.positives,
            warnings=(*warnings, reason),
            target_met=False,
        )

    # strictest first
    table = curve.table
    if table.empty or not (table["items"] > 0).any():
        return nothing("the list shows nothing in these movies")
    target_met = True
    if target == "items_per_movie":
        # the loosest threshold before the items first exceed the target
        # (loosening can join links into fewer items, so the counts need not grow
        # with every step)
        over = np.flatnonzero(table["items_per_movie"].to_numpy() > value + 1e-9)
        if len(over) and over[0] == 0:
            row = table.iloc[0]
            target_met = False
            warnings.append(
                f"{TARGET_NOT_REACHED}: even the strictest threshold tried lists "
                f"{row['items_per_movie']:.1f} items per movie"
            )
        else:
            row = table.iloc[(over[0] if len(over) else len(table)) - 1]
    else:
        caught = table["recall"]
        if not caught.notna().any():
            return nothing(
                "no correction of the list's kind in these movies: the share "
                "caught cannot be measured"
            )
        fits = table[caught >= value - 1e-9]
        if fits.empty:
            best = float(caught.max())
            fits = table[caught >= best - 1e-12]
            target_met = False
        row = fits.loc[fits["items_per_movie"].idxmin()]  # the first: strictest
        if not target_met:
            warnings.append(
                f"{TARGET_NOT_REACHED}: at most {row['recall']:.2f} of the "
                f"corrections caught, not {value:.2f} "
                f"({row['items_per_movie']:.1f} items per movie)"
            )
    if row["items"] == 0:
        warnings.append("the list shows nothing at this threshold")
    elif row["hits"] == 0:
        warnings.append("no listed item was corrected")
    return Suggestion(
        feature=curve.feature,
        threshold=float(row["threshold"]),
        target=target,
        target_value=value,
        items_per_movie=float(row["items_per_movie"]),
        hits_per_movie=float(row["hits_per_movie"]),
        recall=float(row["recall"]),
        precision=float(row["precision"]),
        precision_checked=float(row["precision_checked"]),
        recall_all=float(row.get("recall_all", math.nan)),
        n_movies=curve.n_movies,
        n_positives=curve.positives,
        warnings=tuple(warnings),
        target_met=target_met,
    )


@dataclass
class TuningResult:
    """The curves of every list over a library (run_tuning), from which suggestions
    for any target are made without counting again.

    Attributes:
        folder: The library folder.
        movies: The movies counted.
        curves: ListCurve per list.
        current: The thresholds of the lists when tuned (included in the curves).
        warnings: Entries that could not be read or used, and entries of the
            same movie.
        seconds: How long it took.
    """

    folder: Path | None
    movies: tuple[str, ...]
    curves: dict[str, ListCurve]
    current: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    seconds: float = 0.0

    def suggestions(
        self, items_per_movie: float | None = None, recall: float | None = None
    ) -> dict[str, Suggestion]:
        """suggest_threshold of every list for one target."""
        return {
            key: suggest_threshold(
                curve, items_per_movie=items_per_movie, recall=recall
            )
            for key, curve in self.curves.items()
        }


def run_tuning(
    library: Library | Path | str,
    score_settings: ScoreSettings | None = None,
    review_settings: ReviewSettings | None = None,
    current: dict[str, float] | None = None,
    features: Iterable[str] | None = None,
    should_stop: StopCallback | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> TuningResult:
    """Load a library (unless given loaded), score its movies with the settings
    and count every list (default all of LIST_KINDS) at many thresholds and at the
    current ones. For a background thread: ``should_stop`` stops it (ScoringStopped),
    ``progress`` gets (fraction done, what is being done).

    Raises:
        FileNotFoundError: No such folder.
        ValueError: The library holds no usable movie.
        ScoringStopped: should_stop said so.
    """
    import time

    started = time.perf_counter()

    def report(fraction: float, text: str) -> None:
        if should_stop is not None and should_stop():
            raise ScoringStopped
        if progress is not None:
            progress(fraction, text)

    if not isinstance(library, Library):
        report(0.0, "Reading the library")
        library = load_library(library)
    if not len(library):
        detail = f" ({'; '.join(library.warnings)})" if library.warnings else ""
        raise ValueError(f"No usable movie in the library {library.folder}{detail}")
    n = len(library)
    tuner = Tuner(
        library,
        score_settings,
        review_settings,
        should_stop=should_stop,
        progress=lambda f: report(
            0.05 + 0.35 * f, f"Scoring movie {min(int(f * n) + 1, n)} of {n}"
        ),
    )
    warnings = [*library.warnings, *tuner.warnings]
    if not tuner.movies:
        raise ValueError(
            f"No usable movie in the library {library.folder} ({'; '.join(warnings)})"
        )
    current = {k: float(v) for k, v in (current or {}).items() if k in LIST_KINDS}
    features = [f for f in (features or TUNABLE_LISTS) if f in LIST_KINDS]
    curves = {}
    for i, feature in enumerate(features):
        report(
            0.4 + 0.6 * i / len(features), f"Counting list {i + 1} of {len(features)}"
        )
        curves[feature] = tuner.curve(
            feature, extra_thresholds=[current[feature]] if feature in current else ()
        )
    report(1.0, "Done")
    return TuningResult(
        folder=library.folder,
        movies=tuner.names,
        curves=curves,
        current=current,
        warnings=warnings,
        seconds=time.perf_counter() - started,
    )


__all__ = [
    "HIT_DEFINITIONS",
    "LIST_KINDS",
    "SIZE_LISTS",
    "TUNABLE_LISTS",
    "ItemCounts",
    "Library",
    "LibraryEntry",
    "LibraryInfo",
    "ListCurve",
    "Suggestion",
    "Tuner",
    "TuningResult",
    "add_to_library",
    "count_items",
    "default_entry_name",
    "find_duplicates",
    "library_index",
    "load_library",
    "movie_fingerprint",
    "remove_from_library",
    "run_tuning",
    "suggest_threshold",
]
