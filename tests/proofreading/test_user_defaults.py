"""The user's proofreading defaults file (proofreading.user_defaults), without Qt.

The session side (which settings are saved, loading on start, reset) is tested in
tests/application_menus/test_proofreading_defaults.py.
"""

from __future__ import annotations

import json
from pathlib import Path

from platformdirs import PlatformDirs

from napari_track_edit.proofreading import user_defaults
from napari_track_edit.proofreading.review import ReviewSettings
from napari_track_edit.proofreading.scores import STEP_Z, ScoreSettings
from napari_track_edit.proofreading.user_defaults import (
    SCHEMA_VERSION,
    dataclass_from_dict,
    dataclass_to_dict,
    read_user_defaults,
    settings_path,
    write_user_defaults,
)


def test_config_dir_is_redirected_in_tests(user_config_dir):
    """The autouse fixture in tests/conftest.py keeps tests off the real config."""
    real = Path(PlatformDirs(user_defaults.APP_NAME).user_config_dir)
    assert settings_path().parent == user_config_dir
    assert real not in settings_path().parents
    assert settings_path().parent != real


def test_round_trip(user_config_dir):
    data = {"thresholds": {"qc_score": 4.5}, "per_frame": False}
    assert write_user_defaults(data)
    stored = json.loads(settings_path().read_text(encoding="utf-8"))
    assert stored["version"] == SCHEMA_VERSION
    read, message = read_user_defaults()
    assert message is None
    assert read == {**data, "version": SCHEMA_VERSION}
    assert not list(user_config_dir.glob("*.tmp"))  # replaced in one step


def test_missing_file_gives_nothing_and_no_message():
    assert read_user_defaults() == ({}, None)


def test_corrupt_file(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text("{not json", encoding="utf-8")
    data, message = read_user_defaults(path)
    assert data == {}
    assert "damaged" in message


def test_not_an_object(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text("[1, 2]", encoding="utf-8")
    data, message = read_user_defaults(path)
    assert data == {}
    assert "format" in message


def test_old_and_new_versions(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"version": 0, "live": False}), encoding="utf-8")
    assert read_user_defaults(path) == ({"version": 0, "live": False}, None)
    path.write_text(json.dumps({"live": False}), encoding="utf-8")  # no version
    assert read_user_defaults(path) == ({"live": False}, None)
    path.write_text(json.dumps({"version": 99, "live": False}), encoding="utf-8")
    data, message = read_user_defaults(path)
    assert data["live"] is False
    assert "newer version" in message


def test_write_failure_does_not_raise(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    # the "directory" is a file: cannot be created
    assert not write_user_defaults({"live": True}, blocker / "sub" / "s.json")


def test_dataclass_round_trip():
    settings = ScoreSettings(window=5, step_floor=0.2, combine=(STEP_Z,), swap=False)
    stored = json.loads(json.dumps(dataclass_to_dict(settings)))
    assert dataclass_from_dict(ScoreSettings, stored) == (settings, [])


def test_dataclass_unknown_missing_and_invalid_values():
    data = {
        "window": 4,  # valid
        "min_reference": "3",  # wrong type
        "step_floor": float("nan"),  # not finite
        "size_floor": -1.0,  # negative
        "step": 1,  # not a bool
        "swap": False,  # valid
        "combine": [1, 2],  # not names
        "no_such_setting": 7,  # unknown: ignored
    }
    settings, invalid = dataclass_from_dict(ScoreSettings, data)
    default = ScoreSettings()
    assert settings.window == 4
    assert settings.swap is False
    assert settings.min_reference == default.min_reference
    assert settings.step_floor == default.step_floor
    assert settings.size_floor == default.size_floor
    assert settings.step is True
    assert settings.combine == default.combine
    assert sorted(invalid) == sorted(
        ["min_reference", "step_floor", "size_floor", "step", "combine"]
    )
    # ints are taken for floats
    review, invalid = dataclass_from_dict(ReviewSettings, {"missed_radius": 2})
    assert review.missed_radius == 2.0 and isinstance(review.missed_radius, float)
    assert invalid == []
    # not a mapping: the defaults
    assert dataclass_from_dict(ReviewSettings, [1]) == (ReviewSettings(), [])


def test_tuning_library_and_target():
    from napari_track_edit.proofreading.user_defaults import (
        TuningTarget,
        settings_from_defaults,
    )

    saved = settings_from_defaults({})
    assert saved.library == "" and saved.target == TuningTarget()
    assert saved.target.keywords() == {"items_per_movie": 10.0}
    saved = settings_from_defaults(
        {
            "tuning_library": "C:/lib",
            "tuning_target": {"kind": "recall", "items_per_movie": 5, "recall": 0.7},
        }
    )
    assert saved.library == "C:/lib" and saved.invalid == []
    assert saved.target == TuningTarget("recall", 5.0, 0.7)
    assert saved.target.keywords() == {"recall": 0.7}
    assert settings_from_defaults({"tuning_target": saved.target.as_dict()}).target == (
        saved.target
    )
    # invalid parts keep their defaults
    for bad in (
        {"kind": "nope"},
        {"recall": 1.5},
        {"items_per_movie": 0},
        {"items_per_movie": True},
        "recall",
    ):
        saved = settings_from_defaults({"tuning_target": bad, "tuning_library": 3})
        assert "tuning_target" in saved.invalid and "tuning_library" in saved.invalid
        assert saved.library == ""
    saved = settings_from_defaults({"tuning_target": {"kind": "recall", "recall": 2}})
    assert saved.target == TuningTarget("recall", 10.0, 0.6)


def test_values_outside_the_settings_tab_ranges_are_invalid():
    from napari_track_edit.proofreading.score_info import SCORE_SETTING_RANGES
    from napari_track_edit.proofreading.user_defaults import settings_from_defaults

    saved = settings_from_defaults(
        {
            "score_settings": {"window": 21, "step_floor": 0.0, "drift_links": 50},
            "review_settings": {"gap_frames": 0, "min_border": 100.0},
            "voxel_size": [1.0, 0.0001, 0.26],
            "diameter_window": 51,
        }
    )
    assert saved.score_settings.window == ScoreSettings().window
    assert saved.score_settings.step_floor == ScoreSettings().step_floor
    assert saved.score_settings.drift_links == 50  # the maximum is allowed
    assert saved.review_settings.gap_frames == ReviewSettings().gap_frames
    assert saved.review_settings.min_border == 100.0
    assert sorted(saved.invalid) == sorted(
        ["window", "step_floor", "gap_frames", "voxel_size", "diameter_window"]
    )
    assert SCORE_SETTING_RANGES["window"] == (1, 20)


def test_update_saves_only_the_changed_values(tmp_path):
    from napari_track_edit.proofreading.user_defaults import (
        flatten,
        update_user_defaults,
    )

    path = tmp_path / "s.json"
    assert flatten({"a": {"b": 1, "c": [1, 2]}, "d": {}}) == {
        ("a", "b"): 1,
        ("a", "c"): [1, 2],
        ("d",): {},
    }
    # nothing saved yet: all of it
    assert update_user_defaults({"t": {"x": 1, "y": 2}, "live": True}, [], path)
    assert read_user_defaults(path)[0] == {
        "version": 1,
        "t": {"x": 1, "y": 2},
        "live": True,
    }
    # another window saved y and a key this version does not know
    write_user_defaults({"t": {"x": 1, "y": 5}, "live": True, "future": 1}, path)
    assert update_user_defaults(
        {"t": {"x": 3, "y": 2}, "live": False}, [("t", "x")], path
    )
    assert read_user_defaults(path)[0] == {
        "version": 1,
        "t": {"x": 3, "y": 5},
        "live": True,
        "future": 1,
    }
    # everything (Reset): all values, unknown keys kept
    assert update_user_defaults({"t": {"x": 0, "y": 0}, "live": True}, None, path)
    assert read_user_defaults(path)[0] == {
        "version": 1,
        "t": {"x": 0, "y": 0},
        "live": True,
        "future": 1,
    }
    # a damaged file is replaced whole
    path.write_text("{broken", encoding="utf-8")
    assert update_user_defaults({"live": False, "t": {"x": 1}}, [("live",)], path)
    assert read_user_defaults(path)[0] == {"version": 1, "live": False, "t": {"x": 1}}
    assert not list(tmp_path.glob("*.tmp"))  # no temporary file left behind
