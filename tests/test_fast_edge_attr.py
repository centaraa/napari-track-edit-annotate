"""The fast edge attribute reader gives the same values as funtracks' own."""

from __future__ import annotations

import math

import pytest
from funtracks.data_model import Tracks
from funtracks.user_actions import UserAddEdge, UserDeleteEdge
from funtracks.utils.tracksdata_utils import create_empty_graph

from napari_track_edit import _fast_edge_attr


def _tracks() -> Tracks:
    graph = create_empty_graph(node_attributes=["pos"], ndim=3)
    graph.bulk_add_nodes(
        nodes=[{"t": t, "pos": [float(t), 0.0], "solution": True} for t in range(6)],
        indices=list(range(1, 7)),
    )
    graph.bulk_add_edges(
        [{"source_id": n, "target_id": n + 1, "solution": True} for n in range(1, 6)]
    )
    return Tracks(graph=graph, ndim=3, time_attr="t")


def _same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a):
        return math.isnan(b)
    return a == b


def test_patch_is_installed():
    assert Tracks.get_edge_attr is _fast_edge_attr._fast_get_edge_attr


def test_same_values_as_original():
    tracks = _tracks()
    for key, default in (("qc_a", float("nan")), ("qc_b", 2.5)):
        tracks.add_feature(
            key,
            {
                "feature_type": "edge",
                "value_type": "float",
                "num_values": 1,
                "display_name": key,
                "default_value": default,
            },
        )
    graph = tracks.graph_full
    graph.update_edge_attrs(attrs={"qc_a": [7.0]}, edge_ids=[graph.edge_id(2, 3)])
    # also after an edge was deleted and added back
    UserDeleteEdge(tracks, (4, 5))
    UserAddEdge(tracks, (4, 5))

    for edge in [(n, n + 1) for n in range(1, 6)]:
        for key in ("solution", "qc_a", "qc_b", "unknown_key"):
            fast = tracks.get_edge_attr(edge, key)
            original = _fast_edge_attr._original_get_edge_attr(tracks, edge, key)
            assert _same(fast, original), (edge, key, fast, original)
    assert tracks.get_edge_attr((2, 3), "qc_a") == 7.0
    assert tracks.get_edge_attr((3, 4), "qc_b") == 2.5


def test_falls_back_without_rustworkx(monkeypatch):
    tracks = _tracks()
    calls = []

    def original(self, edge, attr):
        calls.append((edge, attr))
        return "original"

    monkeypatch.setattr(_fast_edge_attr, "_original_get_edge_attr", original)
    monkeypatch.setattr(type(tracks.graph_full), "rx_graph", None, raising=False)
    assert tracks.get_edge_attr((1, 2), "solution") == "original"
    assert calls == [((1, 2), "solution")]


@pytest.mark.parametrize("broken", ["edge_id", "data"])
def test_falls_back_on_surprises(monkeypatch, broken):
    tracks = _tracks()
    monkeypatch.setattr(
        _fast_edge_attr, "_original_get_edge_attr", lambda *_args: "original"
    )
    graph = tracks.graph_full
    if broken == "edge_id":
        monkeypatch.setattr(graph, "edge_id", lambda *_args: 1 / 0)
    else:
        monkeypatch.setattr(
            graph.rx_graph.__class__,
            "get_edge_data_by_index",
            lambda *_args: {"edge_id": -99},
            raising=False,
        )
    assert tracks.get_edge_attr((1, 2), "solution") == "original"


def test_apply_is_idempotent():
    _fast_edge_attr.apply()
    _fast_edge_attr.apply()
    assert Tracks.get_edge_attr is _fast_edge_attr._fast_get_edge_attr
