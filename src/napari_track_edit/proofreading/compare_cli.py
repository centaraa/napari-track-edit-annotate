"""Compare an original tracking with its corrected version and save the labels.

    python -m napari_track_edit.proofreading.compare_cli original.geff corrected.geff
        --out table.parquet [--voxel Z Y X] [--no-features] [--default-diameter D]

Writes table_links.parquet and table_nodes.parquet (or .csv) and prints the label
counts (see napari_track_edit.proofreading.compare): among them the removed links
that were relinked (the target got a new parent) or unlinked (it did not), and the
nodes checked in the corrected version (qc_reviewed or the legacy corrected flag,
and the node-level reviews). The geffs are only read. Exit code 2 if the two cannot
be compared.

Positions: if the original geff's axes declare a scale, funtracks puts the positions
in world units on import; that scale is then also the voxel size for the node sizes,
unless --voxel is given. Otherwise --voxel (z y x, or y x) scales pixel positions and
sizes. --default-diameter is the nucleus diameter (in those units) where the node
sizes do not give one.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import napari_track_edit  # noqa: F401 - patches funtracks' Tracks first
from napari_track_edit.proofreading.compare import CompareError, compare
from napari_track_edit.proofreading.snapshot import geff_axes_scale


def main(argv: list[str] | None = None) -> int:
    """Run the comparison (argv without the program name); returns the exit code."""
    from funtracks.import_export import import_from_geff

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
    parser.add_argument("--default-diameter", type=float, default=1.0, metavar="D")
    parser.add_argument(
        "--no-features",
        action="store_true",
        help="leave out the original-tracking features (faster)",
    )
    args = parser.parse_args(argv)
    if args.out.suffix.lower() not in ("", ".parquet", ".csv"):
        parser.error("--out must end in .parquet or .csv")

    axes = geff_axes_scale(args.original)
    if geff_axes_scale(args.corrected) != axes:
        print("warning: the two geffs declare different axes scales")
    voxel = args.voxel if args.voxel is not None else axes
    world = axes is not None

    t0 = time.perf_counter()
    original = import_from_geff(args.original)
    corrected = import_from_geff(args.corrected)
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
            )
    except (CompareError, ValueError) as e:  # ValueError: wrong number of --voxel
        print(f"error: {e}")
        return 2
    t2 = time.perf_counter()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    paths = result.save(args.out)
    print(f"loaded in {t1 - t0:.1f} s, compared in {t2 - t1:.1f} s")
    print(f"voxel size {voxel}, positions already in world units: {world}")
    for text in result.warnings:
        print(f"warning: {text}")
    print("links:", paths[0], "nodes:", paths[1])
    print(json.dumps(result.summary(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
