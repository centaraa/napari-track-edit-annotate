"""Tests for the tuning command line (proofreading.tuning_cli): small geffs written
to tmp_path, a library made from them."""

from __future__ import annotations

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

from napari_track_edit.proofreading.geff_meta import write_frame_window
from napari_track_edit.proofreading.tuning import load_library
from napari_track_edit.proofreading.tuning_cli import main

N_FRAMES = 6


def _legacy_encoding_env() -> dict[str, str]:
    """The environment of a Windows runner, whose pipes use the code page cp1252
    (not UTF-8), on every platform: the CLI's own output encoding is then tested."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONUTF8"}
    env["PYTHONIOENCODING"] = "cp1252"
    return env


def _tracks() -> Tracks:
    """Three straight tracks (2D + time): ids 1-6, 11-16, 21-26."""
    graph = create_empty_graph(node_attributes=["pos"], ndim=3)
    nodes, indices, edges = [], [], []
    for k, first in enumerate((1, 11, 21)):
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


def _movie(folder: Path) -> tuple[str, str]:
    """The original and a corrected version (12 -> 13 replaced by 2 -> 13, 22 ->
    23 cut) as geffs in folder."""
    corrected = _tracks()
    UserDeleteEdge(corrected, (12, 13))
    UserAddEdge(corrected, (2, 13))
    UserDeleteEdge(corrected, (22, 23))
    export_to_geff(_tracks(), folder / "original")
    export_to_geff(corrected, folder / "corrected")
    return (
        str(folder / "original" / "tracks.geff"),
        str(folder / "corrected" / "tracks.geff"),
    )


@pytest.fixture
def library(tmp_path) -> Path:
    folder = tmp_path / "library"
    for name in ("a", "b"):
        original, corrected = _movie(tmp_path / name)
        args = ["add", original, corrected, "--library", str(folder)]
        # the same movie twice (same original): allowed explicitly
        code = main([*args, "--name", name, "--allow-duplicate"])
        assert code == 0
    return folder


def test_add_and_show(library, tmp_path, capsys):
    loaded = load_library(library)
    assert loaded.names == ("a", "b")
    entry = loaded.entries[0]
    assert entry.meta["original"].endswith("tracks.geff")
    assert entry.frames is None
    assert entry.meta["summary"]["relinked"] == 1
    assert entry.meta["summary"]["unlinked"] == 1
    capsys.readouterr()
    assert main(["show", "--library", str(library)]) == 0
    text = capsys.readouterr().out
    assert "2 movie(s)" in text and "whole movie" in text


def test_add_names_and_frames(tmp_path, capsys):
    original, corrected = _movie(tmp_path / "m")
    write_frame_window(corrected, (3, 5))
    folder = tmp_path / "lib"
    args = ["add", original, corrected, "--library", str(folder)]
    assert main([*args, "--name", "Pos 7: final"]) == 0
    out = capsys.readouterr().out
    assert "frames 3–5 (stored in the corrected geff)" in out
    assert "settings recorded: saved in" in out
    entry = load_library(folder).entries[0]
    assert entry.name == "Pos 7_ final" and entry.frames == (3, 5)
    # the settings used are recorded
    assert entry.meta["score_settings"]["window"] > 0
    assert "missed_radius" in entry.meta["review_settings"]
    # 12 -> 13 and 22 -> 23 end in frame 2: outside
    assert entry.meta["summary"]["unlinked"] == entry.meta["summary"]["relinked"] == 0
    # the name exists: an error, unless --overwrite
    assert main([*args, "--name", "Pos 7: final"]) == 2
    assert "already" in capsys.readouterr().out
    assert main([*args, "--name", "Pos 7: final", "--overwrite", "--whole-movie"]) == 0
    assert load_library(folder).entries[0].frames is None
    # the default name: the corrected geff's folder; the same movie (the same
    # original) under another name: refused, unless --allow-duplicate or --replace
    capsys.readouterr()
    assert main(args) == 2
    out = capsys.readouterr().out
    assert "holds this movie already (the same original) as 'Pos 7_ final'" in out
    assert load_library(folder).names == ("Pos 7_ final",)
    assert main([*args, "--allow-duplicate"]) == 0
    assert "the same movie already as 'Pos 7_ final'" in capsys.readouterr().out
    assert load_library(folder).names == ("Pos 7_ final", "corrected")
    assert main([*args, "--name", "new", "--replace"]) == 0
    assert "replaced the older entry" in capsys.readouterr().out
    assert load_library(folder).names == ("new",)
    with pytest.raises(SystemExit):
        main([*args, "--replace", "--allow-duplicate"])
    # the default diameter is the app's
    from napari_track_edit.proofreading.score_info import DEFAULT_DIAMETER

    entry = load_library(folder).entries[0]
    assert entry.original.default_diameter == DEFAULT_DIAMETER
    # a name with a path separator or a Windows device name: refused
    for name in ("a/b", "NUL"):
        with pytest.raises(SystemExit) as error:
            main([*args, "--name", name])
        assert error.value.code == 2
    # a window without nodes: not added
    assert main([*args, "--name", "x", "--frames", "50", "60", "--replace"]) == 2
    assert "nothing to learn from" in capsys.readouterr().out
    # a geff that cannot be read: exit code 2
    bad = ["add", original, str(tmp_path / "nope.geff"), "--library", str(folder)]
    assert main([*bad, "--name", "y"]) == 2
    assert "error" in capsys.readouterr().out


def test_suggest(library, tmp_path, capsys):
    out, curves = tmp_path / "s.csv", tmp_path / "c.csv"
    args = ["suggest", "--library", str(library), "--lists", "qc_step", "qc_lifecycle"]
    code = main([*args, "--no-current", "--out", str(out), "--curves", str(curves)])
    assert code == 0
    text = capsys.readouterr().out
    assert "2 movie(s): a, b; target 10 items per movie" in text
    assert "based on 2 movie(s) only" in text
    table = pd.read_csv(out)
    assert list(table["list"]) == ["qc_step", "qc_lifecycle"]
    assert "current" not in table.columns
    assert "qc_step" in set(pd.read_csv(curves)["list"])
    # with the current defaults, by recall, leaving one movie out
    assert main([*args, "--recall", "0.5", "--leave-one-out"]) == 0
    text = capsys.readouterr().out
    assert "target recall 0.5" in text and "Leave one movie out" in text
    assert "current_items_per_movie" in text


def test_suggest_errors(tmp_path, capsys):
    assert main(["suggest", "--library", str(tmp_path / "missing")]) == 2
    (tmp_path / "empty").mkdir()
    assert main(["suggest", "--library", str(tmp_path / "empty")]) == 2
    assert "no movies" in capsys.readouterr().out
    with pytest.raises(SystemExit) as error:
        main(["suggest", "--library", str(tmp_path / "empty"), "--lists", "nope"])
    assert error.value.code == 2
    with pytest.raises(SystemExit):
        main(["suggest", "--library", "x", "--recall", "0.5", "--items-per-movie", "3"])
    # targets out of range: refused (60 instead of 0.6, 0 items)
    for target in (["--recall", "60"], ["--recall", "0"], ["--items-per-movie", "0"]):
        with pytest.raises(SystemExit) as error:
            main(["suggest", "--library", "x", *target])
        assert error.value.code == 2


def test_python_dash_m(library):
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "napari_track_edit.proofreading.tuning_cli",
            "show",
            "--library",
            str(library),
        ],
        capture_output=True,
        env=_legacy_encoding_env(),
        timeout=300,
        check=False,
    )
    assert run.returncode == 0, run.stderr.decode("utf-8", errors="replace")
    # strict: the CLI must write UTF-8 whatever the locale (see utf8_output)
    stdout = run.stdout.decode("utf-8")
    assert "2 movie(s)" in stdout


def test_suggest_reads_the_saved_settings(library, tmp_path, capsys):
    """The current thresholds and the settings are the user's saved ones, unless
    --builtin-settings or --settings FILE."""
    from napari_track_edit.proofreading.tuning_cli import load_settings
    from napari_track_edit.proofreading.user_defaults import (
        settings_path,
        write_user_defaults,
    )

    write_user_defaults(
        {"thresholds": {"qc_step": 7.5}, "score_settings": {"window": 4}}
    )
    saved, source = load_settings()
    assert saved.thresholds["qc_step"] == 7.5 and saved.score_settings.window == 4
    assert str(settings_path()) in source
    out = tmp_path / "s.csv"
    args = ["suggest", "--library", str(library), "--lists", "qc_step"]
    assert main([*args, "--out", str(out)]) == 0
    assert "settings: saved in" in capsys.readouterr().out
    assert pd.read_csv(out)["current"].tolist() == [7.5]
    assert main([*args, "--out", str(out), "--builtin-settings"]) == 0
    assert "settings: built-in defaults" in capsys.readouterr().out
    assert pd.read_csv(out)["current"].tolist() == [10.0]
    other = tmp_path / "other.json"
    write_user_defaults({"thresholds": {"qc_step": 3.0}}, other)
    assert main([*args, "--out", str(out), "--settings", str(other)]) == 0
    assert pd.read_csv(out)["current"].tolist() == [3.0]
    # a damaged file: the built-in settings, with a message
    other.write_text("{nope", encoding="utf-8")
    assert main([*args, "--out", str(out), "--settings", str(other)]) == 0
    assert "damaged" in capsys.readouterr().out
    assert pd.read_csv(out)["current"].tolist() == [10.0]
    table = pd.read_csv(out)
    assert {"recall", "recall_all", "current_recall_all"} <= set(table)
