"""Compare an original tracking with its corrected version and save the labels.

    python -m napari_track_edit.proofreading.compare_cli original.geff corrected.geff
        --out table.parquet [--voxel Z Y X] [--no-features] [--default-diameter D]
        [--frames FIRST LAST | --whole-movie]

Writes table_links.parquet and table_nodes.parquet (or .csv) and prints the label
counts (see napari_track_edit.proofreading.compare): among them the removed links
that were relinked (the target got a new parent) or unlinked (it did not), and the
nodes checked in the corrected version (qc_reviewed or the legacy corrected flag,
and the node-level reviews). The geffs are only read. Exit code 2 if the two cannot
be read or compared.

Positions: if the original geff's axes declare a scale, funtracks puts the positions
in world units on import; that scale is then also the voxel size for the node sizes,
unless --voxel is given. Otherwise --voxel (z y x, or y x) scales pixel positions and
sizes. --default-diameter is the nucleus diameter (in those units) where the node
sizes do not give one.

Frame window: the counts (and the tables' in_window column) cover only the frames
to proofread: --frames FIRST LAST (both included), by default the window stored in
the corrected geff's metadata (see proofreading.geff_meta), else the whole movie;
--whole-movie ignores a stored window.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
import warnings
from pathlib import Path

import napari_track_edit  # noqa: F401 - patches funtracks' Tracks first
from napari_track_edit.proofreading.compare import (
    CompareError,
    check_frames,
    compare,
)
from napari_track_edit.proofreading.geff_meta import read_frame_window
from napari_track_edit.proofreading.score_info import DEFAULT_DIAMETER
from napari_track_edit.proofreading.snapshot import geff_axes_scale


def utf8_output() -> None:
    """Write stdout and stderr as UTF-8 (unencodable characters replaced).

    The output holds non-ASCII text (µm, the en dash of "frames 3–7"). When it is
    piped or redirected on Windows, Python writes it in the locale's code page
    (e.g. cp1252), which a reader expecting UTF-8 cannot decode; a code page
    without those characters would even fail to print them. Streams that are
    UTF-8 already (a Windows console, PYTHONUTF8=1, most Linux and macOS
    setups) are left alone.
    """
    for stream in (sys.stdout, sys.stderr):
        encoding = getattr(stream, "encoding", None) or ""
        if encoding.lower().replace("-", "").replace("_", "") == "utf8":
            continue
        with contextlib.suppress(AttributeError, ValueError, io.UnsupportedOperation):
            stream.reconfigure(encoding="utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    """Run the comparison (argv without the program name); returns the exit code."""
    from funtracks.import_export import import_from_geff

    utf8_output()

    parser = argparse.ArgumentParser(
        prog="python -m napari_track_edit.proofreading.compare_cli",
        description=__doc__.splitlines()[0],
    )
    parser.add_argument("original", type=Path, help="the tracker's output (.geff)")
    parser.add_argument("corrected", type=Path, help="the corrected version (.geff)")
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="table path: .parquet or .csv (gives <name>_links and <name>_nodes)",
    )
    parser.add_argument(
        "--voxel",
        type=float,
        nargs="+",
        default=None,
        metavar="SIZE",
        help="voxel size z y x (or y x), in µm",
    )
    parser.add_argument(
        "--default-diameter",
        type=float,
        default=DEFAULT_DIAMETER,
        metavar="D",
        help="nucleus diameter where the node sizes give none, in the positions' "
        "units (µm when the geff declares a scale or --voxel is given; default "
        f"{DEFAULT_DIAMETER:g}, as in the app)",
    )
    parser.add_argument(
        "--no-features",
        action="store_true",
        help="leave out the original-tracking features (faster)",
    )
    add_frame_arguments(parser)
    args = parser.parse_args(argv)
    if args.out.suffix.lower() not in ("", ".parquet", ".csv"):
        parser.error("--out must end in .parquet or .csv")
    frames, source = frame_window(args.corrected, args.frames, args.whole_movie)
    try:
        frames = check_frames(frames)
    except ValueError as e:
        parser.error(str(e))

    axes = geff_axes_scale(args.original)
    if geff_axes_scale(args.corrected) != axes:
        print("warning: the two geffs declare different axes scales")
    voxel = args.voxel if args.voxel is not None else axes
    world = axes is not None

    t0 = time.perf_counter()
    try:
        original = import_from_geff(args.original)
        corrected = import_from_geff(args.corrected)
    except Exception as e:  # noqa: BLE001 - any failure: the geffs cannot be read
        print(f"error: cannot read the geffs: {type(e).__name__}: {e}")
        return 2
    t1 = time.perf_counter()
    try:
        with warnings.catch_warnings():  # printed below from result.warnings
            warnings.filterwarnings("ignore", ".*node ids are in different frames")
            result = compare(
                original,
                corrected,
                voxel_size=voxel,
                positions_in_world=world,
                default_diameter=args.default_diameter,
                features=not args.no_features,
                frames=frames,
            )
    except (CompareError, ValueError) as e:  # ValueError: wrong number of --voxel
        print(f"error: {e}")
        return 2
    t2 = time.perf_counter()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    paths = result.save(args.out)
    print(f"loaded in {t1 - t0:.1f} s, compared in {t2 - t1:.1f} s")
    voxel_text = "none" if voxel is None else " x ".join(f"{v:g}" for v in voxel)
    print(f"voxel size (µm): {voxel_text}; positions already in µm: {world}")
    print(f"frames to proofread: {describe_frames(frames)} ({source})")
    for text in result.warnings:
        print(f"warning: {text}")
    print("links:", paths[0], "nodes:", paths[1])
    print(json.dumps(result.summary(), indent=1))
    return 0


def add_frame_arguments(parser: argparse.ArgumentParser) -> None:
    """--frames FIRST LAST and --whole-movie (one or the other)."""
    window = parser.add_mutually_exclusive_group()
    window.add_argument(
        "--frames",
        type=int,
        nargs=2,
        default=None,
        metavar=("FIRST", "LAST"),
        help="frames to proofread (both included); default: the window stored in "
        "the corrected geff, else the whole movie",
    )
    window.add_argument(
        "--whole-movie",
        action="store_true",
        help="all frames, whatever window the corrected geff stores",
    )


def frame_window(
    corrected: Path, frames: list[int] | None, whole_movie: bool
) -> tuple[tuple[int, int] | None, str]:
    """The frames to proofread and where they come from: those given, none
    (--whole-movie), or the window stored in the corrected geff (else none)."""
    if frames is not None:
        return (frames[0], frames[1]), "given"
    if whole_movie:
        return None, "--whole-movie"
    stored = read_frame_window(corrected)
    if stored is None:
        return None, "none stored in the corrected geff"
    return stored, "stored in the corrected geff"


def describe_frames(frames: tuple[int, int] | None) -> str:
    """'frames 30–650' (en dash) or 'whole movie'."""
    return "whole movie" if frames is None else f"frames {frames[0]}–{frames[1]}"


if __name__ == "__main__":
    raise SystemExit(main())
