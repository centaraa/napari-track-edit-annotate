"""String node properties written to and read back from geff.

geff infers ``varlength`` from an object dtype and then reads
``values[0].dtype``, which fails for Python strings. ``geff_io`` patches
``geff``'s ``create_props_metadata`` so such columns are stored as fixed width
unicode. The patch reaches into a private geff module, so these tests also fail
loudly if a geff upgrade moves or changes it.
"""

import geff
import numpy as np
import pytest
from funtracks.import_export import import_from_geff
from geff.core_io import _base_write as geff_base_write

from napari_track_edit.import_export import geff_io
from napari_track_edit.import_export.geff_io import write_geff_over

LONG_TEXT = "x" * 150
NON_ASCII = "Zellteilung \u00e4\u00f6\u00fc \u03bc\u03b1 \u7ec6\u80de"


def _add_str_feature(tracks, key: str, values: list[str]) -> None:
    tracks.add_feature(
        key,
        {
            "feature_type": "node",
            "value_type": "str",
            "num_values": 1,
            "display_name": key,
            "default_value": "",
        },
    )
    nodes = sorted(int(n) for n in tracks.graph_solution.node_ids())
    assert len(nodes) == len(values)
    tracks._set_nodes_attr(nodes, key, values)


def _read_strings(path, key: str) -> dict[int, str]:
    graph, _ = geff.read(path, backend="networkx")
    return {int(n): data[key] for n, data in graph.nodes(data=True)}


def test_str_writer_is_installed_in_geff():
    """geff must call the str safe wrapper, not its own function."""
    assert (
        geff_base_write.create_props_metadata is geff_io._create_props_metadata_str_safe
    )


def test_str_property_is_written_as_str_dtype(solution_tracks_2d, tmp_path):
    _add_str_feature(solution_tracks_2d, "comment", list("abcdef"))
    path = tmp_path / "tracks.geff"

    write_geff_over(solution_tracks_2d, path)

    _, metadata = geff.read(path, backend="networkx")
    prop = metadata.node_props_metadata["comment"]
    assert prop.dtype == "str"
    assert not prop.varlength


def test_str_values_round_trip_including_empty_and_non_ascii(
    solution_tracks_2d, tmp_path
):
    values = ["", "plain", NON_ASCII, LONG_TEXT, "", "z"]
    _add_str_feature(solution_tracks_2d, "comment", values)
    path = tmp_path / "tracks.geff"

    write_geff_over(solution_tracks_2d, path)

    expected = dict(zip(range(1, 7), values, strict=True))
    assert _read_strings(path, "comment") == expected


def test_all_empty_str_column_round_trips(solution_tracks_2d, tmp_path):
    """The width is at least 1, so a column of only empty strings still writes."""
    _add_str_feature(solution_tracks_2d, "comment", [""] * 6)
    path = tmp_path / "tracks.geff"

    write_geff_over(solution_tracks_2d, path)

    assert set(_read_strings(path, "comment").values()) == {""}
    _, metadata = geff.read(path, backend="networkx")
    assert metadata.node_props_metadata["comment"].dtype == "str"


def test_str_feature_survives_a_full_tracks_reload(solution_tracks_2d, tmp_path):
    """Written by write_geff_over, loaded with the importer the app uses."""
    values = ["", "plain", NON_ASCII, LONG_TEXT, "", "z"]
    _add_str_feature(solution_tracks_2d, "comment", values)
    path = tmp_path / "tracks.geff"

    write_geff_over(solution_tracks_2d, path)
    loaded = import_from_geff(path)

    assert loaded.features["comment"]["value_type"] == "str"
    stored = {
        int(n): loaded.graph_solution.nodes[int(n)]["comment"]
        for n in loaded.graph_solution.node_ids()
    }
    assert stored == dict(zip(range(1, 7), values, strict=True))


def test_overwriting_an_existing_geff_keeps_new_str_values(
    solution_tracks_2d, tmp_path
):
    """Saving twice (the usual workflow) replaces the strings rather than failing."""
    _add_str_feature(solution_tracks_2d, "comment", ["a"] * 6)
    path = tmp_path / "tracks.geff"
    write_geff_over(solution_tracks_2d, path)

    solution_tracks_2d._set_nodes_attr(
        list(range(1, 7)), "comment", ["", "b", NON_ASCII, "d", "e", "f"]
    )
    write_geff_over(solution_tracks_2d, path)

    assert _read_strings(path, "comment")[3] == NON_ASCII
    assert _read_strings(path, "comment")[1] == ""


@pytest.mark.parametrize(
    "values",
    [np.array(["a", "bcd"], dtype=object), np.array(["", ""], dtype=object)],
)
def test_wrapper_casts_object_str_arrays_to_fixed_width_unicode(values):
    seen = {}

    def fake_original(identifier, prop_data, *args, **kwargs):
        seen["values"] = prop_data["values"]
        return "metadata"

    prop_data = {"values": values, "missing": None}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(geff_io, "_orig_create_props_metadata", fake_original)
        result = geff_io._create_props_metadata_str_safe("comment", prop_data)

    assert result == "metadata"
    assert seen["values"].dtype.kind == "U"
    assert seen["values"].tolist() == values.tolist()


def test_wrapper_leaves_other_arrays_untouched():
    seen = {}

    def fake_original(identifier, prop_data, *args, **kwargs):
        seen["values"] = prop_data["values"]

    numeric = np.array([1.0, 2.0])
    mixed = np.array(["a", 1], dtype=object)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(geff_io, "_orig_create_props_metadata", fake_original)
        for values in (numeric, mixed):
            geff_io._create_props_metadata_str_safe("p", {"values": values})
            assert seen["values"] is values
