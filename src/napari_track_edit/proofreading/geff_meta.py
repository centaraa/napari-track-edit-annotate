"""Proofreading data kept in a geff's metadata: the frame window of a movie.

The frames to proofread (e.g. 30-650, the part of the movie that has to be
corrected perfectly) belong to the movie, so they are kept in the geff itself, in
its metadata's free-form ``extra`` dict, which other geff readers ignore::

    extra["napari_track_edit"]["proofreading"] = {"frames": [first, last],
                                                  "version": 1}

Both frames are included. Everything else in ``extra`` (e.g. funtracks' own
``extra["funtracks"]``) is left as it is. A geff without the entry, or with an
invalid one, means the whole movie.

In memory the window rides along with the Tracks object (get_frame_window /
set_frame_window), like the geff axes scale in proofreading.snapshot: it is read
when tracks are loaded from a geff and written when they are saved or exported
(TracksList). No Qt here, so the comparison (proofreading.compare) can use it too.

The geff a Tracks object was last loaded from or saved to rides along the same way
(get_geff_path / set_geff_path), so that a comparison added to a library of corrected
movies can record where the corrected version is kept. Once the tracks are edited
(any funtracks action, e.g. a cut link or "Links correct"), that geff no longer holds
them: get_geff_path then gives None until they are saved again.
"""

from __future__ import annotations

import contextlib
import logging
import weakref
from collections.abc import Mapping
from numbers import Integral, Real
from pathlib import Path

logger = logging.getLogger(__name__)

#: The keys of the entry: extra[NAMESPACE][SECTION].
NAMESPACE = "napari_track_edit"
SECTION = "proofreading"
#: Version of the entry's layout.
VERSION = 1
#: Where funtracks' export_to_geff puts the geff inside the folder it writes.
EXPORT_SUBFOLDER = "tracks.geff"

FrameWindow = tuple[int, int]

#: The frame window of each Tracks object (see set_frame_window).
_WINDOWS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
#: The geff each Tracks object was last loaded from or saved to (see set_geff_path).
_PATHS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
#: The Tracks objects edited since set_geff_path (their geff is out of date).
_EDITED: weakref.WeakSet = weakref.WeakSet()


def parse_frame_window(value) -> FrameWindow | None:
    """A frame window from a stored value: two whole, non-negative numbers, the
    first not after the second; anything else gives None (the whole movie)."""
    if isinstance(value, (str, bytes)) or not hasattr(value, "__len__"):
        return None
    if len(value) != 2:
        return None
    frames = []
    for v in value:
        if isinstance(v, bool) or not isinstance(v, Real):
            return None
        if not isinstance(v, Integral) and not float(v).is_integer():
            return None
        frames.append(int(v))
    first, last = frames
    if first < 0 or last < first:
        return None
    return first, last


def _geff_metadata(source) -> Mapping | None:
    """The geff metadata (a mapping with "extra") of a path, a zarr attrs mapping,
    a geff metadata mapping or a GeffMetadata object; None if there is none."""
    if source is None:
        return None
    if isinstance(source, (str, Path)):
        return _read_geff_attrs(Path(source))
    extra = getattr(source, "extra", None)  # a GeffMetadata object
    if extra is not None and not isinstance(source, Mapping):
        return {"extra": extra}
    if isinstance(source, Mapping):
        if "geff" in source and isinstance(source["geff"], Mapping):
            return source["geff"]  # the root attrs of a geff store
        return source
    return None


def _read_geff_attrs(path: Path) -> Mapping | None:
    """The "geff" attrs of a geff store, or of the geff inside a folder written by
    funtracks' export_to_geff; None if there are none or the store cannot be read.
    Read only: never writes to the store."""
    import zarr

    for candidate in (path, path / EXPORT_SUBFOLDER):
        if not candidate.is_dir():
            continue
        try:
            attrs = zarr.open_group(str(candidate), mode="r").attrs.asdict()
        except Exception:  # noqa: BLE001 - not a zarr group: try the next
            continue
        geff = attrs.get("geff")
        if isinstance(geff, Mapping):
            return geff
    return None


def read_frame_window(source) -> FrameWindow | None:
    """The frames to proofread kept in a geff, or None (the whole movie).

    Never raises: a missing store, missing entry or invalid value gives None.

    Args:
        source: A geff store (path), a folder written by funtracks'
            export_to_geff (its tracks.geff is read), the root attrs of a geff
            store, the geff metadata as a mapping, or a geff_spec GeffMetadata.

    Returns:
        (first, last), both included, or None.
    """
    try:
        metadata = _geff_metadata(source)
        if metadata is None:
            return None
        extra = metadata.get("extra")
        if not isinstance(extra, Mapping):
            return None
        ours = extra.get(NAMESPACE)
        if not isinstance(ours, Mapping):
            return None
        entry = ours.get(SECTION)
        if not isinstance(entry, Mapping):
            return None
        return parse_frame_window(entry.get("frames"))
    except Exception:  # noqa: BLE001 - whatever is stored, never break a load
        logger.debug("Could not read the frame window of %s", source, exc_info=True)
        return None


def with_frame_window(extra: Mapping | None, frames: FrameWindow | None) -> dict:
    """A copy of a geff metadata's ``extra`` dict with the frame window set (None:
    removed); every other entry is kept."""
    extra = dict(extra or {})
    ours = extra.get(NAMESPACE)
    ours = dict(ours) if isinstance(ours, Mapping) else {}
    frames = parse_frame_window(frames) if frames is not None else None
    if frames is None:
        ours.pop(SECTION, None)
    else:
        ours[SECTION] = {"frames": [int(frames[0]), int(frames[1])], "version": VERSION}
    if ours:
        extra[NAMESPACE] = ours
    else:
        extra.pop(NAMESPACE, None)
    return extra


def write_frame_window(geff_path: str | Path, frames: FrameWindow | None) -> None:
    """Write the frame window into a geff store's metadata (None: remove it).

    Only ``extra[NAMESPACE][SECTION]`` changes; the rest of the metadata (e.g.
    funtracks' ``extra["funtracks"]``) is kept. Nothing is written when the store
    has no geff metadata, or when there is nothing to remove.

    Args:
        geff_path: The geff store (the directory holding nodes/edges and the geff
            metadata), or a folder written by export_to_geff (its tracks.geff).
    """
    import zarr

    path = Path(geff_path)
    if not (path / "nodes").exists() and (path / EXPORT_SUBFOLDER).is_dir():
        path = path / EXPORT_SUBFOLDER
    root = zarr.open_group(str(path), mode="r+")
    geff = root.attrs.get("geff")
    if not isinstance(geff, Mapping):
        return
    old_extra = geff.get("extra")
    new_extra = with_frame_window(
        old_extra if isinstance(old_extra, Mapping) else {}, frames
    )
    if new_extra == (old_extra or {}):
        return
    geff = dict(geff)
    geff["extra"] = new_extra
    root.attrs["geff"] = geff


def get_frame_window(tracks) -> FrameWindow | None:
    """The frame window of a Tracks object, or None (the whole movie)."""
    if tracks is None:
        return None
    try:
        return _WINDOWS.get(tracks)
    except TypeError:  # not weak-referenceable
        return None


def set_frame_window(tracks, frames: FrameWindow | None) -> None:
    """Set the frame window of a Tracks object (None: the whole movie). Kept for as
    long as the object exists; saved with the tracks (write_frame_window)."""
    if tracks is None:
        return
    frames = parse_frame_window(frames) if frames is not None else None
    with contextlib.suppress(TypeError):
        if frames is None:
            _WINDOWS.pop(tracks, None)
        else:
            _WINDOWS[tracks] = frames


def get_geff_path(tracks, *, edited: bool = False) -> Path | None:
    """The geff the Tracks object was last loaded from or saved to.

    Args:
        tracks: A Tracks object (or None).
        edited: Give the geff also when the tracks were edited since they were
            loaded from or saved to it (it then no longer holds them).

    Returns:
        The geff, or None: not known (e.g. tracks made in napari or read from a
        database), or the tracks were edited since (unless ``edited``).
    """
    if tracks is None:
        return None
    try:
        path = _PATHS.get(tracks)
        if path is not None and not edited and tracks in _EDITED:
            return None
        return path
    except TypeError:  # not weak-referenceable
        return None


def is_edited(tracks) -> bool:
    """Whether the tracks were edited since they were loaded from or saved to their
    geff (see set_geff_path); False when no geff is known."""
    try:
        return tracks is not None and tracks in _EDITED
    except TypeError:  # not weak-referenceable
        return False


def _on_action_applied(action) -> None:
    """Any action on tracks with a known geff makes that geff out of date."""
    tracks = getattr(action, "tracks", None)
    with contextlib.suppress(TypeError):
        if tracks is not None and tracks in _PATHS:
            _EDITED.add(tracks)


def set_geff_path(tracks, path: str | Path | None) -> None:
    """Remember the geff the Tracks object was loaded from or saved to (None:
    forget it). The tracks count as unedited from now on; their next edit (any
    funtracks action) makes get_geff_path give None until the next save."""
    if tracks is None:
        return
    with contextlib.suppress(TypeError):
        _EDITED.discard(tracks)
        if path is None:
            _PATHS.pop(tracks, None)
            return
        _PATHS[tracks] = Path(path)
        signal = getattr(tracks, "action_applied", None)
        if signal is not None:
            # one module-level listener per Tracks object (unique); it holds no
            # reference to the tracks
            with contextlib.suppress(Exception):
                signal.connect(_on_action_applied, unique=True)
