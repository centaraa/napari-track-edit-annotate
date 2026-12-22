"""List thresholds from corrected movies, from the command line.

    python -m napari_track_edit.proofreading.tuning_cli add original.geff \\
        corrected.geff --library DIR [--name NAME] [--voxel Z Y X]
        [--default-diameter D] [--frames FIRST LAST | --whole-movie] [--overwrite]
        [--replace | --allow-duplicate] [--builtin-settings | --settings FILE]
    python -m napari_track_edit.proofreading.tuning_cli suggest --library DIR
        [--items-per-movie N | --recall R] [--lists KEY ...] [--leave-one-out]
        [--out suggestions.csv] [--curves curves.csv] [--no-current]
        [--builtin-settings | --settings FILE]
    python -m napari_track_edit.proofreading.tuning_cli show --library DIR

add: compares the two geffs (as compare_cli does; the frames to proofread default
to the window stored in the corrected geff) and keeps the comparison in the library
folder, under --name (default: the corrected geff's name, for funtracks'
tracks.geff its folder's name; the same default as "Add to library..." in the
Compare with original dialog). The entry records the score and list settings (see
Settings below). A comparison without a node inside its frames to proofread is not
added. If the library holds the same movie already under another name (the same
original tracking, e.g. an earlier correction of it), add refuses (exit code 2):
--replace adds it and removes the older entry, --allow-duplicate adds it anyway
(it then counts twice in the tuning). The geffs are only read.

suggest: for every list (or --lists), the threshold for the target (default 10
items per movie; or --recall, the share of the corrections caught), with the items
per movie, recall (the corrections of the list's kind; for the link lists the
relinked or cut links, with recall_all: every removed link, also those with a
deleted node) and precision the library expects,
next to those of the current threshold (unless --no-current), and warnings when the
evidence is thin. --leave-one-out also tunes on all movies but one and shows what
the held-out movie gives. --curves writes every threshold tried. See
napari_track_edit.proofreading.tuning for what counts.

Settings: the movies are scored and listed with your saved proofreading settings
(the user defaults the Proofreading settings tab keeps, see
proofreading.user_defaults), and "current" is your saved threshold of each list;
--builtin-settings uses the built-in defaults instead, --settings FILE the settings
saved in FILE (a copy of proofreading_settings.json). add records them in the
entry.

Targets: --items-per-movie N (N > 0, items each list shows per movie) or --recall R
(a share, 0 < R <= 1, e.g. 0.6 for 60 % of the corrections caught). A suggestion
that cannot meet its target says "target not reached" (target_met False).

show: the library's movies and their label counts (entries that cannot be read are
listed as warnings).

Units: --voxel in µm; --default-diameter in the positions' units (µm when the
geff's axes declare a scale or --voxel is given, else pixels); thresholds in the
units of their list (see the Proofreading tab).

Exit code 2 when the library or a geff cannot be read, the geffs cannot be
compared, or the entry cannot be written.
"""

from __future__ import annotations

import argparse
import math
import time
import warnings
from pathlib import Path

import pandas as pd

from napari_track_edit.proofreading.compare_cli import (
    add_frame_arguments,
    describe_frames,
    frame_window,
    utf8_output,
)
from napari_track_edit.proofreading.score_info import DEFAULT_DIAMETER
from napari_track_edit.proofreading.tuning import (
    DEFAULT_ITEMS_PER_MOVIE,
    LIST_KINDS,
    TUNABLE_LISTS,
    Tuner,
    add_to_library,
    default_entry_name,
    find_duplicates,
    load_library,
    movie_fingerprint,
    remove_from_library,
    safe_name,
    suggest_threshold,
)
from napari_track_edit.proofreading.user_defaults import (
    SavedSettings,
    load_saved_settings,
    settings_path,
)

PROG = "python -m napari_track_edit.proofreading.tuning_cli"


def load_settings(
    builtin: bool = False, path: Path | None = None
) -> tuple[SavedSettings, str]:
    """The settings to tune with and where they come from: the user's saved
    proofreading settings (default), the built-in ones, or those saved in a file.
    Never raises: a file that cannot be used gives the built-in settings."""
    if builtin:
        return SavedSettings(), "built-in defaults"
    saved, message = load_saved_settings(path)
    source = f"saved in {path if path is not None else settings_path()}"
    if message:
        source += f" ({message})"
    return saved, source


def _positive(text: str) -> float:
    value = float(text)
    if not value > 0 or value == float("inf"):
        raise argparse.ArgumentTypeError(f"must be a number above 0, not {text}")
    return value


def _share(text: str) -> float:
    value = float(text)
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError(
            f"must be a share between 0 and 1 (0.6 for 60 %), not {text}"
        )
    return value


def _settings_arguments(parser: argparse.ArgumentParser, verb: str) -> None:
    """--builtin-settings or --settings FILE."""
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--builtin-settings",
        action="store_true",
        help=f"{verb} with the built-in settings, not your saved ones",
    )
    source.add_argument(
        "--settings",
        type=Path,
        default=None,
        metavar="FILE",
        help=f"{verb} with the settings saved in FILE (JSON, as the Proofreading "
        "settings tab saves them)",
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=PROG, description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    add = sub.add_parser("add", help="compare two geffs and add them to a library")
    add.add_argument("original", type=Path, help="the tracker's output (.geff)")
    add.add_argument("corrected", type=Path, help="the corrected version (.geff)")
    add.add_argument("--library", type=Path, required=True, help="library folder")
    add.add_argument(
        "--name",
        default=None,
        help="the movie's name in the library (default: the corrected geff's name, "
        "for tracks.geff its folder's)",
    )
    add.add_argument(
        "--voxel",
        type=float,
        nargs="+",
        default=None,
        metavar="SIZE",
        help="voxel size z y x (or y x), in µm",
    )
    add.add_argument(
        "--default-diameter",
        type=_positive,
        default=DEFAULT_DIAMETER,
        metavar="D",
        help="nucleus diameter where the node sizes give none, in the positions' "
        "units (µm when the geff declares a scale or --voxel is given; default "
        f"{DEFAULT_DIAMETER:g}, as in the app)",
    )
    duplicate = add.add_mutually_exclusive_group()
    duplicate.add_argument(
        "--replace",
        action="store_true",
        help="the library holds the same movie (same original) under another name: "
        "replace that older entry",
    )
    duplicate.add_argument(
        "--allow-duplicate",
        action="store_true",
        help="add it even if the library holds the same movie (it counts twice)",
    )
    add.add_argument(
        "--overwrite",
        action="store_true",
        help="replace the library entry of that name (never a folder that is no entry)",
    )
    add_frame_arguments(add)
    _settings_arguments(add, "record (and compute the features)")

    suggest = sub.add_parser("suggest", help="suggest list thresholds")
    suggest.add_argument("--library", type=Path, required=True, help="library folder")
    target = suggest.add_mutually_exclusive_group()
    target.add_argument(
        "--items-per-movie",
        type=_positive,
        default=None,
        metavar="N",
        help=f"target: at most N items per movie in each list (default "
        f"{DEFAULT_ITEMS_PER_MOVIE:g})",
    )
    target.add_argument(
        "--recall",
        type=_share,
        default=None,
        metavar="R",
        help="target: catch at least this share of the corrections of each list's "
        "kind (0 < R <= 1, e.g. 0.6 for 60 %%)",
    )
    suggest.add_argument(
        "--lists", nargs="+", default=None, metavar="KEY", help="list keys (qc_...)"
    )
    suggest.add_argument(
        "--leave-one-out",
        action="store_true",
        help="also tune on all movies but one and count on the one left out",
    )
    suggest.add_argument(
        "--out", type=Path, default=None, help="write the suggestions (.csv)"
    )
    suggest.add_argument(
        "--curves",
        type=Path,
        default=None,
        help="write the counts at every threshold tried (.csv)",
    )
    suggest.add_argument(
        "--no-current",
        action="store_true",
        help="do not show the current thresholds",
    )
    _settings_arguments(suggest, "score and list")

    show = sub.add_parser("show", help="the library's movies")
    show.add_argument("--library", type=Path, required=True, help="library folder")
    return parser


def _add(args, parser) -> int:
    from funtracks.import_export import import_from_geff

    import napari_track_edit  # noqa: F401 - patches funtracks' Tracks first
    from napari_track_edit.proofreading.compare import (
        CompareError,
        check_frames,
        compare,
    )
    from napari_track_edit.proofreading.snapshot import geff_axes_scale

    try:
        frames, source = frame_window(args.corrected, args.frames, args.whole_movie)
        frames = check_frames(frames)
        name = safe_name(args.name or default_entry_name(args.corrected, args.original))
    except ValueError as e:
        parser.error(str(e))
    target = args.library / name
    if target.exists() and not args.overwrite:
        print(f"error: the library has an entry {name!r} already (--overwrite)")
        return 2
    saved, settings_source = load_settings(args.builtin_settings, args.settings)
    t0 = time.perf_counter()
    try:
        axes = geff_axes_scale(args.original)
        voxel = args.voxel if args.voxel is not None else axes
        world = axes is not None
        original = import_from_geff(args.original)
        corrected = import_from_geff(args.corrected)
    except Exception as e:  # noqa: BLE001 - any failure: the geffs cannot be read
        print(f"error: cannot read the geffs: {type(e).__name__}: {e}")
        return 2
    try:
        with warnings.catch_warnings():  # printed below from result.warnings
            warnings.filterwarnings("ignore", ".*node ids are in different frames")
            result = compare(
                original,
                corrected,
                voxel_size=voxel,
                positions_in_world=world,
                default_diameter=args.default_diameter,
                score_settings=saved.score_settings,
                frames=frames,
            )
    except (CompareError, ValueError) as e:
        print(f"error: {e}")
        return 2
    duplicates = find_duplicates(
        args.library, movie_fingerprint(result.nodes, result.links), exclude=name
    )
    if duplicates and not (args.replace or args.allow_duplicate):
        print(
            f"error: the library holds this movie already (the same original) as "
            f"{', '.join(map(repr, duplicates))}: not added (--replace replaces the "
            "older entry, --allow-duplicate adds it anyway; it then counts twice)"
        )
        return 2
    try:
        path = add_to_library(
            result,
            args.library,
            name,
            original_path=args.original,
            corrected_path=args.corrected,
            voxel_size=voxel,
            score_settings=saved.score_settings,
            review_settings=saved.review_settings,
            overwrite=args.overwrite,
            extra={"settings_source": settings_source},
        )
    except (OSError, ImportError, ValueError) as e:
        print(f"error: not added: {e}")
        return 2
    print(f"compared in {time.perf_counter() - t0:.1f} s")
    print(f"frames to proofread: {describe_frames(frames)} ({source})")
    print(f"settings recorded: {settings_source}")
    for text in result.warnings:
        print(f"warning: {text}")
    if duplicates and args.replace:
        for older in duplicates:  # only once the new entry is written
            try:
                remove_from_library(args.library, older)
                print(f"replaced the older entry {older!r}")
            except (OSError, ValueError) as e:
                print(f"error: could not remove the older entry {older!r}: {e}")
                return 2
    elif duplicates:
        print(
            f"warning: the library holds the same movie already as "
            f"{', '.join(map(repr, duplicates))}: it counts twice in the tuning"
        )
    print(f"added {name!r}: {path}")
    return 0


def _show(args) -> int:
    library = load_library(args.library)
    for text in library.warnings:
        print(f"warning: {text}")
    rows = []
    for entry in library.entries:
        summary = entry.meta.get("summary", {})
        window = entry.meta.get("window")
        rows.append(
            {
                "movie": entry.name,
                "frames": describe_frames(entry.frames),
                "window": _span(window),
                "relinked": summary.get("relinked"),
                "unlinked": summary.get("unlinked"),
                "nodes_deleted": summary.get("nodes_deleted"),
                "resegmented": summary.get("resegmented"),
                "division_added": summary.get("division_added"),
                "division_removed": summary.get("division_removed"),
                "checked_nodes": summary.get("checked_nodes"),
                "date": entry.meta.get("date", ""),
            }
        )
    print(f"{len(library)} movie(s) in {library.folder}")
    if rows:
        print(pd.DataFrame(rows).to_string(index=False))
    return 0


def _span(window) -> str:
    """A stored frame range as text ("" if none or malformed)."""
    try:
        first, last = (int(v) for v in window)
    except (TypeError, ValueError):
        return ""
    return f"{first}–{last}"


def _fmt(value, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return f"{value:.{digits}f}"


def _suggest(args, parser) -> int:
    lists = args.lists or list(TUNABLE_LISTS)
    unknown = [key for key in lists if key not in LIST_KINDS]
    if unknown:
        parser.error(f"unknown list(s) {unknown}; known: {', '.join(TUNABLE_LISTS)}")
    library = load_library(args.library)
    for text in library.warnings:
        print(f"warning: {text}")
    if not len(library):
        print(f"error: no movies in {args.library}")
        return 2
    saved, settings_source = load_settings(args.builtin_settings, args.settings)
    current = {} if args.no_current else dict(saved.thresholds)
    t0 = time.perf_counter()
    tuner = Tuner(library, saved.score_settings, saved.review_settings)
    for text in tuner.warnings:
        print(f"warning: {text}")
    if not tuner.movies:
        print(f"error: no usable movie in {args.library}")
        return 2
    curves = tuner.curves(lists, current=current)
    rows, all_curves = [], []
    for key, curve in curves.items():
        s = suggest_threshold(
            curve, items_per_movie=args.items_per_movie, recall=args.recall
        )
        row = {
            "list": key,
            "positives": curve.positives,
            "suggested": s.threshold,
            "target_met": s.target_met,
            "items_per_movie": s.items_per_movie,
            "recall": s.recall,
            "recall_all": s.recall_all,
            "precision": s.precision,
            "precision_checked": s.precision_checked,
        }
        if key in current:
            at = curve.row(current[key])
            row.update(
                current=current[key],
                current_items_per_movie=at["items_per_movie"],
                current_recall=at["recall"],
                current_recall_all=at["recall_all"],
                current_precision=at["precision"],
            )
        row["warnings"] = "; ".join(s.warnings)
        rows.append(row)
        all_curves.append(curve.table.assign(list=key))
    elapsed = time.perf_counter() - t0
    table = pd.DataFrame(rows)
    target = (
        f"recall {args.recall:g}"
        if args.recall is not None
        else f"{args.items_per_movie or DEFAULT_ITEMS_PER_MOVIE:g} items per movie"
    )
    print(
        f"{len(tuner.movies)} movie(s): {', '.join(tuner.names)}; target {target}; "
        f"{elapsed:.1f} s"
    )
    print(f"settings: {settings_source}")
    shown = table.drop(columns="warnings")
    print(shown.to_string(index=False, float_format=_fmt))
    for row in rows:
        if row["warnings"]:
            print(f"  {row['list']}: {row['warnings']}")
    if args.leave_one_out:
        print("\nLeave one movie out (tuned on the others, counted on it):")
        for key in lists:
            loo = tuner.leave_one_out(
                key, items_per_movie=args.items_per_movie, recall=args.recall
            )
            if loo.empty:
                continue
            print(key)
            print(loo.to_string(index=False, float_format=_fmt))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out, index=False)
        print(f"suggestions: {args.out}")
    if args.curves is not None:
        args.curves.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(all_curves, ignore_index=True).to_csv(args.curves, index=False)
        print(f"curves: {args.curves}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run a command (argv without the program name); returns the exit code."""
    utf8_output()
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "add":
            return _add(args, parser)
        if args.command == "show":
            return _show(args)
        return _suggest(args, parser)
    except (OSError, ValueError) as e:  # e.g. no such library, no usable movie
        print(f"error: {e}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
