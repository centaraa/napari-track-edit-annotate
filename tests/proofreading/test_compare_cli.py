"""Tests for the compare command line (napari_track_edit.proofreading.compare_cli):
two small geffs written to tmp_path."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from funtracks.data_model import Tracks
from funtracks.import_export import export_to_geff
from funtracks.user_actions import UserAddEdge, UserDeleteEdge
from funtracks.utils.tracksdata_utils import create_empty_graph

from napari_track_edit.proofreading.compare import ADDED
from napari_track_edit.proofreading.compare_cli import main

N_FRAMES = 4


def _legacy_encoding_env() -> dict[str, str]:
    """The environment of a Windows runner, whose pipes use the code page cp1252
    (not UTF-8), on every platform: the CLI's own output encoding is then tested."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONUTF8"}
    env["PYTHONIOENCODING"] = "cp1252"
    return env


def _tracks(first_ids=(1, 11)) -> Tracks:
    """Straight tracks (2D + time), one per first id: ids first .. first + 3."""
    graph = create_empty_graph(node_attributes=["pos"], ndim=3)
    nodes, indices, edges = [], [], []
    for k, first in enumerate(first_ids):
        for t in range(N_FRAMES):
            nodes.append(
                {"t": t, "pos": [20.0 + 30 * k, 10.0 + 5 * t], "solution": True}
            )
            indices.append(first + t)
            if t:
                edges.append(
                    {
                        "source_id": first + t - 1,
                        "target_id": first + t,
                        "solution": True,
                    }
                )
    graph.bulk_add_nodes(nodes=nodes, indices=indices)
    graph.bulk_add_edges(edges)
    graph._update_metadata(shape=(N_FRAMES, 100, 100))
    return Tracks(graph=graph, ndim=3, time_attr="t")


def _geffs(tmp_path: Path, corrected: Tracks, original: Tracks | None = None):
    export_to_geff(original or _tracks(), tmp_path / "original")
    export_to_geff(corrected, tmp_path / "corrected")
    return (
        str(tmp_path / "original" / "tracks.geff"),
        str(tmp_path / "corrected" / "tracks.geff"),
    )


def _summary(out: str) -> dict:
    return json.loads(out[out.index("{") :])


@pytest.mark.parametrize("suffix", [".parquet", ".csv"])
def test_cli_writes_the_tables(tmp_path, capsys, suffix):
    corrected = _tracks()
    UserDeleteEdge(corrected, (12, 13))
    UserAddEdge(corrected, (2, 13))
    original, corrected_path = _geffs(tmp_path, corrected)
    out = tmp_path / "out" / f"table{suffix}"  # the folder is made
    code = main([original, corrected_path, "--out", str(out), "--voxel", "2", "2"])
    assert code == 0
    read = pd.read_csv if suffix == ".csv" else pd.read_parquet
    links = read(out.parent / f"table_links{suffix}")
    nodes = read(out.parent / f"table_nodes{suffix}")
    added = links[links["status"] == ADDED]
    assert added[["source", "target"]].values.tolist() == [[2, 13]]
    assert len(nodes) == 2 * N_FRAMES
    assert {"checked_start", "checked_end", "checked_node"} <= set(nodes.columns)
    text = capsys.readouterr().out
    summary = _summary(text)
    assert (summary["relinked"], summary["links_added"]) == (1, 1)
    assert "voxel size (µm): 2 x 2" in text


def test_cli_no_features(tmp_path):
    original, corrected = _geffs(tmp_path, _tracks())
    out = tmp_path / "t.parquet"
    assert main([original, corrected, "--out", str(out), "--no-features"]) == 0
    links = pd.read_parquet(tmp_path / "t_links.parquet")
    assert "qc_step" not in links.columns


def test_cli_cannot_compare(tmp_path, capsys):
    """No node id in common: exit code 2 with the reason, nothing written."""
    original, corrected = _geffs(tmp_path, _tracks((101, 111)))
    out = tmp_path / "t.parquet"
    assert main([original, corrected, "--out", str(out)]) == 2
    assert "error: " in capsys.readouterr().out
    assert not (tmp_path / "t_links.parquet").exists()


def test_cli_wrong_voxel_size(tmp_path, capsys):
    original, corrected = _geffs(tmp_path, _tracks())
    out = str(tmp_path / "t.parquet")
    assert main([original, corrected, "--out", out, "--voxel", "1", "2", "3"]) == 2
    assert "voxel_size needs 2 values" in capsys.readouterr().out


def test_cli_rejects_another_table_format(tmp_path, capsys):
    original, corrected = _geffs(tmp_path, _tracks())
    with pytest.raises(SystemExit) as error:
        main([original, corrected, "--out", str(tmp_path / "t.xlsx")])
    assert error.value.code == 2
    assert ".parquet or .csv" in capsys.readouterr().err


def test_cli_prints_the_warnings(tmp_path, capsys):
    """Node ids in other frames are reported once, as "warning: ..."."""
    # ids 12-14: frames 1-3 in the original, 0-2 in the "corrected" version
    paths = _geffs(tmp_path, _tracks((1, 12)))
    assert main([*paths, "--out", str(tmp_path / "t.csv"), "--no-features"]) == 0
    captured = capsys.readouterr()
    assert captured.out.count("warning: 3 node ids are in different frames") == 1
    assert "UserWarning" not in captured.err


def test_python_dash_m(tmp_path):
    """Runs as python -m napari_track_edit.proofreading.compare_cli."""
    original, corrected = _geffs(tmp_path, _tracks())
    out = tmp_path / "t.csv"
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "napari_track_edit.proofreading.compare_cli",
            original,
            corrected,
            "--out",
            str(out),
            "--no-features",
        ],
        capture_output=True,
        env=_legacy_encoding_env(),
        timeout=300,
        check=False,
    )
    assert run.returncode == 0, run.stderr.decode("utf-8", errors="replace")
    # strict: the CLI must write UTF-8 whatever the locale (see utf8_output)
    stdout = run.stdout.decode("utf-8")
    assert _summary(stdout)["links_kept"] == 2 * (N_FRAMES - 1)
    assert (tmp_path / "t_links.csv").exists()


# ------------------------------------------------------------------ frame window


def _cut_at_2(tmp_path):
    """The corrected version cuts 1 -> 2 and 13 -> 14: one link removed in frame 1,
    one in frame 3."""
    corrected = _tracks()
    UserDeleteEdge(corrected, (1, 2))
    UserDeleteEdge(corrected, (13, 14))
    return _geffs(tmp_path, corrected)


def test_cli_frames(tmp_path, capsys):
    original, corrected = _cut_at_2(tmp_path)
    out = str(tmp_path / "t.csv")
    args = [original, corrected, "--out", out, "--no-features"]
    assert main([*args, "--frames", "2", "3"]) == 0
    text = capsys.readouterr().out
    assert _summary(text)["unlinked"] == 1  # 13 -> 14 only
    assert "frames to proofread: frames 2–3 (given)" in text
    nodes = pd.read_csv(tmp_path / "t_nodes.csv")
    assert (nodes["in_window"] == nodes["t"].between(2, 3)).all()
    assert main(args) == 0
    text = capsys.readouterr().out
    assert _summary(text)["unlinked"] == 2
    assert "whole movie (none stored in the corrected geff)" in text


def test_cli_frames_stored_in_the_corrected_geff(tmp_path, capsys):
    from napari_track_edit.proofreading.geff_meta import write_frame_window

    original, corrected = _cut_at_2(tmp_path)
    write_frame_window(corrected, (0, 1))
    write_frame_window(original, (2, 3))  # the original's is not used
    args = [original, corrected, "--out", str(tmp_path / "t.csv"), "--no-features"]
    assert main(args) == 0
    text = capsys.readouterr().out
    assert _summary(text)["unlinked"] == 1  # 1 -> 2
    assert "frames 0–1 (stored in the corrected geff)" in text
    assert main([*args, "--whole-movie"]) == 0
    assert _summary(capsys.readouterr().out)["unlinked"] == 2
    assert main([*args, "--frames", "3", "3"]) == 0
    assert _summary(capsys.readouterr().out)["unlinked"] == 1


def test_cli_bad_frames(tmp_path, capsys):
    original, corrected = _geffs(tmp_path, _tracks())
    out = str(tmp_path / "t.csv")
    for extra in (["--frames", "4", "2"], ["--frames", "1", "2", "--whole-movie"]):
        with pytest.raises(SystemExit) as error:
            main([original, corrected, "--out", out, *extra])
        assert error.value.code == 2
    assert "after the last" in capsys.readouterr().err
