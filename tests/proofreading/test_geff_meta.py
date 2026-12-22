"""The frame window kept in a geff's metadata (proofreading.geff_meta)."""

from __future__ import annotations

import json

import pytest
import zarr
from funtracks.import_export import export_to_geff, import_from_geff
from geff_spec import GeffMetadata

from napari_track_edit.import_export.geff_io import write_geff_over
from napari_track_edit.proofreading.geff_meta import (
    NAMESPACE,
    SECTION,
    get_frame_window,
    parse_frame_window,
    read_frame_window,
    set_frame_window,
    with_frame_window,
    write_frame_window,
)


def _extra(path):
    return dict(zarr.open_group(str(path), mode="r").attrs["geff"]["extra"])


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ([30, 650], (30, 650)),
        ((0, 0), (0, 0)),
        ([3.0, 7.0], (3, 7)),
        ([5, 4], None),
        ([-1, 4], None),
        ([1.5, 4], None),
        ([True, 4], None),
        (["1", "4"], None),
        ("14", None),
        ([1], None),
        ([1, 2, 3], None),
        (None, None),
        (7, None),
        ({"a": 1, "b": 2}, None),
    ],
)
def test_parse(value, expected):
    assert parse_frame_window(value) == expected


def test_read_from_metadata_mappings_and_objects():
    entry = {NAMESPACE: {SECTION: {"frames": [2, 9], "version": 1}}}
    assert read_frame_window({"extra": entry}) == (2, 9)
    assert read_frame_window({"geff": {"extra": entry}}) == (2, 9)
    assert read_frame_window({"extra": {}}) is None
    assert read_frame_window({"extra": {NAMESPACE: "x"}}) is None
    assert read_frame_window({"extra": {NAMESPACE: {SECTION: {"frames": "a"}}}}) is None
    assert read_frame_window(None) is None
    assert read_frame_window(42) is None

    class Meta:
        extra = entry

    assert read_frame_window(Meta()) == (2, 9)


def test_with_frame_window_keeps_other_entries():
    extra = {"funtracks": {"version": "x"}, NAMESPACE: {"other": 1}}
    new = with_frame_window(extra, (1, 5))
    assert new["funtracks"] == {"version": "x"}
    assert new[NAMESPACE] == {"other": 1, SECTION: {"frames": [1, 5], "version": 1}}
    assert extra[NAMESPACE] == {"other": 1}  # not changed in place
    removed = with_frame_window(new, None)
    assert removed[NAMESPACE] == {"other": 1}
    assert NAMESPACE not in with_frame_window({NAMESPACE: {SECTION: {}}}, None)


def test_geff_round_trip(solution_tracks_2d, tmp_path):
    path = tmp_path / "tracks.geff"
    write_geff_over(solution_tracks_2d, path)
    funtracks_extra = _extra(path)["funtracks"]
    assert read_frame_window(path) is None

    write_frame_window(path, (1, 3))
    assert read_frame_window(path) == (1, 3)
    assert read_frame_window(str(path)) == (1, 3)
    extra = _extra(path)
    assert extra["funtracks"] == funtracks_extra
    assert extra[NAMESPACE][SECTION] == {"frames": [1, 3], "version": 1}
    # still valid geff metadata that funtracks and geff read
    assert read_frame_window(GeffMetadata.read(path)) == (1, 3)
    tracks = import_from_geff(path)
    assert len(tracks.graph_solution.node_ids()) == len(
        solution_tracks_2d.graph_solution.node_ids()
    )

    write_frame_window(path, None)
    assert read_frame_window(path) is None
    assert NAMESPACE not in _extra(path)
    assert _extra(path)["funtracks"] == funtracks_extra


def test_export_folder(solution_tracks_2d, tmp_path):
    """export_to_geff writes the geff into tracks.geff inside the chosen folder."""
    folder = tmp_path / "export.zarr"
    export_to_geff(solution_tracks_2d, folder, overwrite=True)
    write_frame_window(folder, (0, 2))
    assert read_frame_window(folder) == (0, 2)
    assert read_frame_window(folder / "tracks.geff") == (0, 2)


def test_missing_and_broken_stores(tmp_path):
    assert read_frame_window(tmp_path / "nothing") is None
    assert read_frame_window(tmp_path) is None  # a folder, not a zarr group
    bad = tmp_path / "bad.geff"
    bad.mkdir()
    (bad / ".zattrs").write_text("{not json")
    (bad / ".zgroup").write_text(json.dumps({"zarr_format": 2}))
    assert read_frame_window(bad) is None


def test_invalid_window_in_store_is_whole_movie(solution_tracks_2d, tmp_path):
    path = tmp_path / "tracks.geff"
    write_geff_over(solution_tracks_2d, path)
    root = zarr.open_group(str(path), mode="r+")
    geff = dict(root.attrs["geff"])
    geff["extra"] = {**geff["extra"], NAMESPACE: {SECTION: {"frames": [9, 2]}}}
    root.attrs["geff"] = geff
    assert read_frame_window(path) is None


def test_tracks_window(solution_tracks_2d):
    tracks = solution_tracks_2d
    assert get_frame_window(tracks) is None
    set_frame_window(tracks, (1, 4))
    assert get_frame_window(tracks) == (1, 4)
    set_frame_window(tracks, [5, 2])  # invalid: the whole movie
    assert get_frame_window(tracks) is None
    set_frame_window(tracks, (2, 3))
    set_frame_window(tracks, None)
    assert get_frame_window(tracks) is None
    assert get_frame_window(None) is None
    set_frame_window(None, (1, 2))  # nothing to set it on


def test_geff_path_rides_with_the_tracks(tmp_path):
    from napari_track_edit.proofreading.geff_meta import get_geff_path, set_geff_path

    class Tracks:  # any weak-referenceable object
        pass

    tracks = Tracks()
    assert get_geff_path(tracks) is None and get_geff_path(None) is None
    set_geff_path(tracks, str(tmp_path / "a.geff"))
    assert get_geff_path(tracks) == tmp_path / "a.geff"
    set_geff_path(tracks, None)
    assert get_geff_path(tracks) is None
    set_geff_path(None, tmp_path)  # ignored
    set_geff_path(1, tmp_path)  # not weak-referenceable: ignored
    assert get_geff_path(1) is None


def test_geff_path_is_none_once_the_tracks_are_edited(tmp_path):
    """The geff no longer holds tracks edited since they were loaded or saved: a
    library of corrected movies then records them as unsaved (get_geff_path None)."""
    from psygnal import Signal

    from napari_track_edit.proofreading.geff_meta import (
        get_geff_path,
        is_edited,
        set_geff_path,
    )

    class Tracks:
        action_applied = Signal(object)

    class Action:
        def __init__(self, tracks):
            self.tracks = tracks

    tracks, other = Tracks(), Tracks()
    Tracks().action_applied.emit(Action(tracks))  # no geff known: nothing happens
    set_geff_path(tracks, tmp_path / "a.geff")
    set_geff_path(tracks, tmp_path / "a.geff")  # listened to once
    assert len(tracks.action_applied) == 1
    assert not is_edited(tracks)
    other.action_applied.emit(Action(other))  # other tracks: no geff, ignored
    assert not is_edited(other)
    tracks.action_applied.emit(Action(tracks))
    assert is_edited(tracks)
    assert get_geff_path(tracks) is None
    assert get_geff_path(tracks, edited=True) == tmp_path / "a.geff"
    set_geff_path(tracks, tmp_path / "b.geff")  # saved again
    assert get_geff_path(tracks) == tmp_path / "b.geff"
    assert not is_edited(tracks)
