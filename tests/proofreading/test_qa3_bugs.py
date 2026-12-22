"""QA round 3: reproduced bugs of the settings persistence, the library of corrected
movies and the threshold tuning (no Qt). Each test describes the expected behaviour
and is marked xfail(strict=True) until the bug is fixed."""

from __future__ import annotations

import contextlib
import json
import sys
import threading

import numpy as np
import pandas as pd
import pytest
from test_tuning import COMMON, ORIGINAL_ONLY, _pair, _snapshot

from napari_track_edit.proofreading import tuning, tuning_cli, user_defaults
from napari_track_edit.proofreading.scores import STEP, STEP_Z, compute_link_scores
from napari_track_edit.proofreading.tuning import (
    Tuner,
    add_to_library,
    load_library,
    run_tuning,
)

# ------------------------------------------------------------------ library


def test_overwrite_never_deletes_a_folder_that_is_not_an_entry(tmp_path):
    library = tmp_path / "library"
    precious = library / "data" / "precious.txt"
    precious.parent.mkdir(parents=True)
    precious.write_text("not a library entry")
    with pytest.raises((FileExistsError, ValueError)):
        add_to_library(_pair(), library, "data", overwrite=True)
    assert precious.read_text() == "not a library entry"


def test_failed_overwrite_keeps_the_old_entry(tmp_path, monkeypatch):
    library = tmp_path / "library"
    add_to_library(_pair(), library, "movie")

    def disk_full(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(tuning, "save_snapshot", disk_full)
    with pytest.raises(OSError, match="disk full"):
        add_to_library(_pair(), library, "movie", overwrite=True)
    assert load_library(library).names == ("movie",)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows device names")
def test_windows_device_name_is_refused_or_usable(tmp_path):
    library = tmp_path / "library"
    try:
        path = add_to_library(_pair(), library, "nul")
    except ValueError:
        return  # refused as an unusable name: fine
    assert load_library(library).names == (path.name,)


# ------------------------------------------------------------------ tuning


def test_entry_with_nothing_in_its_window_does_not_dilute_items_per_movie(tmp_path):
    alone, mixed = tmp_path / "alone", tmp_path / "mixed"
    add_to_library(_pair(), alone, "a")
    add_to_library(_pair(), mixed, "a")
    empty = _pair(frames=(100, 200))
    assert empty.window is None  # nothing of the movie is in the window
    with contextlib.suppress(ValueError):  # refusing such an entry is a fix too
        add_to_library(empty, mixed, "empty")
    expected = Tuner(load_library(alone)).curve(STEP, thresholds=[0.5]).table
    got = Tuner(load_library(mixed)).curve(STEP, thresholds=[0.5]).table
    assert got["items_per_movie"].tolist() == expected["items_per_movie"].tolist()


def test_one_broken_entry_does_not_stop_the_tuning(tmp_path):
    library = tmp_path / "library"
    for name in ("a", "b", "c"):
        add_to_library(_pair(), library, name)
    nodes = pd.read_parquet(library / "c" / "nodes.parquet")
    nodes.drop(columns=["status"]).to_parquet(library / "c" / "nodes.parquet")
    result = run_tuning(library, features=[STEP])
    assert result.movies == ("a", "b")
    assert any("c" in text for text in result.warnings)


def test_cli_show_survives_a_malformed_entry(tmp_path, capsys):
    library = tmp_path / "library"
    add_to_library(_pair(), library, "a")
    meta_path = library / "a" / "comparison.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["frames"] = [30]
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    assert tuning_cli.main(["show", "--library", str(library)]) in (0, 2)


# ------------------------------------------------------------------ settings file


@pytest.mark.parametrize(
    "stored", [{"window": 10**30}, {"step_floor": 0.0}], ids=["window", "step_floor"]
)
def test_out_of_range_saved_settings_are_rejected(stored):
    saved = user_defaults.settings_from_defaults({"score_settings": stored})
    snapshot = _snapshot(COMMON + ORIGINAL_ONLY)
    scores = compute_link_scores(snapshot, saved.score_settings)
    assert not np.isinf(np.asarray(scores.values[STEP_Z], float)).any()
    assert saved.invalid


def test_simultaneous_saves_all_succeed(tmp_path):
    path = tmp_path / "proofreading_settings.json"
    failed: list = []

    def save(i: int) -> None:
        for k in range(30):
            if not user_defaults.write_user_defaults({"i": i, "k": k}, path):
                failed.append((i, k))

    threads = [threading.Thread(target=save, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert failed == []
    assert user_defaults.read_user_defaults(path)[1] is None


def test_settings_file_with_bom_is_read(tmp_path):
    path = tmp_path / "proofreading_settings.json"
    path.write_text(json.dumps({"version": 1, "live": False}), encoding="utf-8-sig")
    data, message = user_defaults.read_user_defaults(path)
    assert message is None
    assert data["live"] is False
