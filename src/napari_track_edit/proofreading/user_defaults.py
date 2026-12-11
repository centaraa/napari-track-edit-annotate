"""The user's proofreading defaults: settings kept between sessions.

The score settings, the list thresholds, the settings of the lists built from several
scores (ReviewSettings), the voxel size and the diameter options are saved as JSON in
the user config dir (platformdirs, app name "napari-track-edit", like the sample data
in example_data), in SETTINGS_FILE. A new ProofreadingSession reads them; every change
is saved shortly after (debounced, see ProofreadingSession).

The file is versioned (SCHEMA_VERSION). Reading never fails: a missing file gives the
defaults, unknown keys are ignored, missing or invalid values keep their defaults
(a number is invalid outside the range of its box in the settings tab, see
score_info.SCORE_SETTING_RANGES), and a file that cannot be read gives the defaults
with a message for the user. A file saved with a byte order mark is read too.

Saving replaces the file in one step (a unique temporary file in the same folder,
then os.replace), so that a crash or a second save at the same time never leaves
half a file. Several sessions (napari windows) share the file: each saves only the
values it changed (update_user_defaults reads the file, changes those values and
writes it back, under a lock), so the last change of each value wins.

The frame window to proofread is not a default: it belongs to the movie and is kept
in its geff (see proofreading.geff_meta).

The library of corrected movies the list thresholds are tuned from (see
proofreading.tuning) is kept under LIBRARY_KEY (a folder; "" for none), the tuning
target under TARGET_KEY: {"kind": "items_per_movie" or "recall",
"items_per_movie": N, "recall": share 0-1} (both values kept, the kind says which
is used).

settings_from_defaults turns the stored values into settings (used by the session
and by the tuning command line); no Qt here.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import json
import logging
import math
import os
import tempfile
import threading
import time
from dataclasses import dataclass, field
from numbers import Integral, Real
from pathlib import Path

from platformdirs import PlatformDirs

from napari_track_edit.proofreading.review import ReviewSettings
from napari_track_edit.proofreading.score_info import (
    DEFAULT_VOXEL_SIZE,
    DIAMETER_WINDOW_RANGE,
    REVIEW_SETTING_RANGES,
    SCORE_INFO,
    SCORE_SETTING_RANGES,
    VOXEL_RANGE,
    default_thresholds,
)
from napari_track_edit.proofreading.scores import COMBINABLE, ScoreSettings

logger = logging.getLogger(__name__)

#: The application name of the platformdirs locations (see example_data).
APP_NAME = "napari-track-edit"
#: The file in config_dir().
SETTINGS_FILE = "proofreading_settings.json"
#: Version of the file's layout. Files without a version, or of an older one, are
#: read key by key like the current one; a newer one too, with a message.
SCHEMA_VERSION = 1
#: The key of the library folder of corrected movies (see proofreading.tuning).
LIBRARY_KEY = "tuning_library"
#: The key of the tuning target (see TuningTarget).
TARGET_KEY = "tuning_target"
#: The kinds of tuning target and their defaults (see proofreading.tuning).
ITEMS_TARGET, RECALL_TARGET = "items_per_movie", "recall"
DEFAULT_TARGET_ITEMS = 10.0
DEFAULT_TARGET_RECALL = 0.6
#: Allowed ranges of the two target values.
TARGET_ITEMS_RANGE = (0.5, 1000.0)
TARGET_RECALL_RANGE = (0.01, 1.0)


def config_dir() -> Path:
    """The platformdirs user config dir of the application (not created here).
    Tests redirect it (see tests/conftest.py)."""
    return Path(PlatformDirs(APP_NAME).user_config_dir)


def settings_path() -> Path:
    """The file the defaults are kept in."""
    return config_dir() / SETTINGS_FILE


#: The allowed ranges of the numbers of each settings dataclass (see score_info).
_RANGES = {ScoreSettings: SCORE_SETTING_RANGES, ReviewSettings: REVIEW_SETTING_RANGES}


def _in_range(value, bounds: tuple[float, float] | None) -> bool:
    """Whether a number lies in (minimum, maximum), both included (None: not
    negative: every number setting is a count, distance, ratio or floor)."""
    if bounds is None:
        return value >= 0
    return bounds[0] <= value <= bounds[1]


def _valid(value, default, bounds: tuple[float, float] | None = None) -> bool:
    """Whether a stored value can replace a default of this type (numbers: finite
    and within ``bounds``, else not negative)."""
    if isinstance(default, bool):
        return isinstance(value, bool)
    if isinstance(default, Integral):
        return (
            isinstance(value, Integral)
            and not isinstance(value, bool)
            and _in_range(value, bounds)
        )
    if isinstance(default, Real):
        return (
            isinstance(value, Real)
            and not isinstance(value, bool)
            and math.isfinite(value)
            and _in_range(value, bounds)
        )
    if isinstance(default, tuple):
        return isinstance(value, (list, tuple)) and all(
            isinstance(v, str) for v in value
        )
    if isinstance(default, str):
        return isinstance(value, str)
    return False


def dataclass_from_dict(cls, data, base=None, ranges=None):
    """A frozen dataclass from stored values: fields missing from ``data``, with a
    value of the wrong type or a number outside its range keep those of ``base``
    (default: cls()); unknown keys are ignored.

    Args:
        ranges: (minimum, maximum) of number fields; None: those of the settings
            tab for ScoreSettings and ReviewSettings (score_info), else numbers
            only must not be negative.

    Returns:
        (instance, names of the fields whose stored value was invalid)
    """
    base = cls() if base is None else base
    ranges = _RANGES.get(cls, {}) if ranges is None else ranges
    if not isinstance(data, dict):
        return base, []
    changes, invalid = {}, []
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue
        value, default = data[f.name], getattr(base, f.name)
        if not _valid(value, default, ranges.get(f.name)):
            invalid.append(f.name)
            continue
        if isinstance(default, tuple):
            value = tuple(value)
        elif isinstance(default, float):
            value = float(value)
        changes[f.name] = value
    try:
        return dataclasses.replace(base, **changes), invalid
    except (TypeError, ValueError):
        return base, [*invalid, *changes]


def dataclass_to_dict(instance) -> dict:
    """The fields of a dataclass as JSON values (tuples as lists)."""
    return {
        f.name: list(v) if isinstance(v := getattr(instance, f.name), tuple) else v
        for f in dataclasses.fields(instance)
    }


def read_user_defaults(path: Path | None = None) -> tuple[dict, str | None]:
    """The stored defaults, as the file holds them (not checked further than being
    a JSON object), and a message for the user if the file could not be used.

    Args:
        path: The file; None: settings_path().

    Returns:
        (data, message): data is {} when there is no file or it cannot be read.
    """
    path = settings_path() if path is None else Path(path)
    try:
        # utf-8-sig: also a file saved "with BOM" (e.g. by Windows Notepad)
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return {}, None
    except OSError as e:
        return (
            {},
            f"Could not read the saved proofreading settings ({e}); using the defaults.",
        )
    try:
        data = json.loads(text)
    except ValueError:
        return {}, (
            f"The saved proofreading settings in {path} are damaged; using the "
            "defaults. They are saved again when a setting changes."
        )
    if not isinstance(data, dict):
        return {}, (
            f"The saved proofreading settings in {path} are not in the expected "
            "format; using the defaults."
        )
    version = data.get("version")
    if (
        isinstance(version, int)
        and not isinstance(version, bool)
        and version > SCHEMA_VERSION
    ):
        return data, (
            "The saved proofreading settings come from a newer version of the "
            "plugin; settings it does not know are ignored."
        )
    return data, None


#: Serialises the read-change-write of update_user_defaults within this process
#: (several napari windows); between processes, every write is still whole.
_LOCK = threading.RLock()
#: os.replace can fail on Windows while another process replaces or reads the
#: file: try this many times, this long (s) apart.
_REPLACE_TRIES, _REPLACE_WAIT = 20, 0.025


def _replace(tmp: Path, path: Path) -> None:
    for attempt in range(_REPLACE_TRIES):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == _REPLACE_TRIES - 1:
                raise
            time.sleep(_REPLACE_WAIT)


def write_user_defaults(data: dict, path: Path | None = None) -> bool:
    """Save the defaults (with SCHEMA_VERSION), replacing the whole file in one
    step: written to a unique temporary file next to it first, so that a crash or
    another save at the same time never leaves half a file. Never raises.

    Returns:
        Whether the file was written.
    """
    path = settings_path() if path is None else Path(path)
    data = {
        "version": SCHEMA_VERSION,
        **{k: v for k, v in data.items() if k != "version"},
    }
    tmp = None
    try:
        text = json.dumps(data, indent=1, sort_keys=True)
        with _LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(
                prefix=path.name + ".", suffix=".tmp", dir=path.parent
            )
            tmp = Path(name)
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                file.write(text)
            _replace(tmp, path)
            tmp = None
    except (OSError, TypeError, ValueError) as e:
        logger.warning("Could not save the proofreading settings to %s: %s", path, e)
        return False
    finally:
        if tmp is not None:
            with contextlib.suppress(OSError):
                tmp.unlink()
    return True


def flatten(data: dict, prefix: tuple = ()) -> dict[tuple, object]:
    """The values of nested dicts by their key paths, e.g. {("thresholds",
    "qc_step"): 10.0}; lists and other values are leaves."""
    out: dict[tuple, object] = {}
    for key, value in data.items():
        if isinstance(value, dict) and value:
            out.update(flatten(value, (*prefix, key)))
        else:
            out[(*prefix, key)] = value
    return out


def update_user_defaults(data: dict, changed=None, path: Path | None = None) -> bool:
    """Save only some values of the defaults: read the file, set the values of
    ``data`` at the key paths ``changed`` (see flatten), keep everything else (e.g.
    what another napari window saved) and write the file back, under a lock.

    Args:
        data: All the settings of the session (defaults_dict).
        changed: The key paths to save; None: all of ``data`` (the file is
            replaced, e.g. after Reset or when it could not be read).
        path: The file; None: settings_path().

    Returns:
        Whether the file was written. Never raises.
    """
    path = settings_path() if path is None else Path(path)
    with _LOCK:
        stored, message = read_user_defaults(path)
        if changed is None or not stored:
            # nothing (usable) saved yet: write all of it
            merged = copy.deepcopy(data)
            if changed is None:
                # keep what this version does not know (e.g. a newer plugin's keys)
                for key, value in stored.items():
                    merged.setdefault(key, value)
        else:
            merged = copy.deepcopy(stored)
            values = flatten(data)
            for key_path in changed:
                if key_path not in values:
                    continue
                node = merged
                for key in key_path[:-1]:
                    if not isinstance(node.get(key), dict):
                        node[key] = {}
                    node = node[key]
                node[key_path[-1]] = copy.deepcopy(values[key_path])
        return write_user_defaults(merged, path)


@dataclass(frozen=True)
class TuningTarget:
    """The target of the threshold tuning: ``kind`` is ITEMS_TARGET (at most
    ``items_per_movie`` items per movie) or RECALL_TARGET (at least ``recall``, a
    share 0-1, of the corrections caught); both values are kept."""

    kind: str = ITEMS_TARGET
    items_per_movie: float = DEFAULT_TARGET_ITEMS
    recall: float = DEFAULT_TARGET_RECALL

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "items_per_movie": float(self.items_per_movie),
            "recall": float(self.recall),
        }

    def keywords(self) -> dict[str, float]:
        """The target as suggest_threshold's keyword argument."""
        if self.kind == RECALL_TARGET:
            return {"recall": float(self.recall)}
        return {"items_per_movie": float(self.items_per_movie)}


def target_from_dict(data) -> tuple[TuningTarget, bool]:
    """A tuning target from stored values: missing or invalid parts keep their
    defaults. Returns (target, whether something stored was invalid)."""
    if not isinstance(data, dict):
        return TuningTarget(), data is not None
    target, invalid = TuningTarget(), False
    kind = data.get("kind", ITEMS_TARGET)
    if kind in (ITEMS_TARGET, RECALL_TARGET):
        target = TuningTarget(kind=kind)
    else:
        invalid = True
    values = {}
    for name, (low, high) in (
        ("items_per_movie", TARGET_ITEMS_RANGE),
        ("recall", TARGET_RECALL_RANGE),
    ):
        if name not in data:
            continue
        value = data[name]
        if _number(value) and low <= value <= high:
            values[name] = float(value)
        else:
            invalid = True
    return dataclasses.replace(target, **values), invalid


@dataclass
class SavedSettings:
    """The settings kept in the user's defaults (see settings_from_defaults).

    Attributes:
        score_settings, review_settings: The scoring and list settings.
        thresholds: The list threshold of every key of SCORE_INFO.
        voxel_size: The voxel size entered last (z, y, x; µm).
        per_frame, diameter_window: The diameter options.
        live: Score again after each edit.
        library: The library folder of corrected movies ("" for none).
        target: The tuning target.
        invalid: The names of the stored values that were invalid (back to their
            defaults).
    """

    score_settings: ScoreSettings = field(default_factory=ScoreSettings)
    review_settings: ReviewSettings = field(default_factory=ReviewSettings)
    thresholds: dict[str, float] = field(default_factory=default_thresholds)
    voxel_size: list[float] = field(default_factory=lambda: list(DEFAULT_VOXEL_SIZE))
    per_frame: bool = True
    diameter_window: int = 2
    live: bool = True
    library: str = ""
    target: TuningTarget = field(default_factory=TuningTarget)
    invalid: list[str] = field(default_factory=list)


def _number(value) -> bool:
    return (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def settings_from_defaults(data) -> SavedSettings:
    """The settings of stored defaults: missing or invalid values keep the built-in
    defaults (named in SavedSettings.invalid), unknown keys are ignored; a score
    setting that does not fit the others (e.g. min_reference above twice the window)
    puts all score settings back to their defaults. Never raises."""
    data = data if isinstance(data, dict) else {}
    out = SavedSettings()
    invalid = out.invalid
    settings, bad = dataclass_from_dict(ScoreSettings, data.get("score_settings"))
    invalid += bad
    combine = tuple(k for k in settings.combine if k in COMBINABLE)
    if (
        combine != settings.combine
        or settings.window < 1
        or settings.min_reference > 2 * settings.window
        or settings.drift_min_links > settings.drift_links
    ):
        invalid.append("score_settings")
        settings = ScoreSettings()
    out.score_settings = settings
    out.review_settings, bad = dataclass_from_dict(
        ReviewSettings, data.get("review_settings")
    )
    invalid += bad
    thresholds = data.get("thresholds")
    for key, value in (thresholds if isinstance(thresholds, dict) else {}).items():
        if key not in SCORE_INFO:
            continue
        if _number(value):
            out.thresholds[key] = SCORE_INFO[key].clamp(value)
        else:
            invalid.append(f"thresholds.{key}")
    voxel = data.get("voxel_size", DEFAULT_VOXEL_SIZE)
    if (
        isinstance(voxel, (list, tuple))
        and len(voxel) == len(DEFAULT_VOXEL_SIZE)
        and all(_number(v) and _in_range(v, VOXEL_RANGE) for v in voxel)
    ):
        out.voxel_size = [float(v) for v in voxel]
    else:
        invalid.append("voxel_size")
    for name, valid in (
        ("per_frame", lambda v: isinstance(v, bool)),
        ("live", lambda v: isinstance(v, bool)),
        (
            "diameter_window",
            lambda v: (
                isinstance(v, int)
                and not isinstance(v, bool)
                and _in_range(v, DIAMETER_WINDOW_RANGE)
            ),
        ),
        (LIBRARY_KEY, lambda v: isinstance(v, str)),
    ):
        if name not in data:
            continue
        value = data[name]
        if valid(value):
            setattr(out, "library" if name == LIBRARY_KEY else name, value)
        else:
            invalid.append(name)
    if TARGET_KEY in data:
        out.target, bad = target_from_dict(data[TARGET_KEY])
        if bad:
            invalid.append(TARGET_KEY)
    return out


def load_saved_settings(path: Path | None = None) -> tuple[SavedSettings, str | None]:
    """The user's saved settings (settings_from_defaults of read_user_defaults) and
    a message for the user if the file, or some values, could not be used."""
    data, message = read_user_defaults(path)
    saved = settings_from_defaults(data)
    if saved.invalid and message is None:
        message = (
            "Some saved proofreading settings were invalid and are back to their "
            f"defaults: {', '.join(saved.invalid)}."
        )
    return saved, message
