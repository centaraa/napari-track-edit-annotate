"""Read one edge attribute without scanning all edges (performance patch).

funtracks' ``Tracks.get_edge_attr`` reads ``graph_full.edges[edge_id][attr]``. On
tracksdata's rustworkx graph that builds the attributes of every edge to return one
value: about 140 ms on a graph with 60 000 edges. ``DeleteEdge`` calls it once per edge
feature for every link it deletes, so each deleted link costs that many times over.

For a rustworkx-backed graph the value is read here from the edge's own data instead.
Attributes added after the edge was made are not in that data; they take the column's
default, as tracksdata does. Anything unexpected (another backend, an id that does not
match, no schema) falls back to the original method, so results never change.

Applied once, on import (see napari_track_edit/__init__.py), like the geff string patch
in import_export/geff_io.py.
"""

from __future__ import annotations

import tracksdata as td
from funtracks.data_model import Tracks

_original_get_edge_attr = Tracks.get_edge_attr
_MISSING = object()


def _fast_get_edge_attr(self: Tracks, edge, attr: str):
    graph = self.graph_full
    rx_graph = getattr(graph, "rx_graph", None)
    if rx_graph is not None:
        try:
            edge_id = graph.edge_id(edge[0], edge[1])
            data = rx_graph.get_edge_data_by_index(edge_id)
            if (
                isinstance(data, dict)
                and data.get(td.DEFAULT_ATTR_KEYS.EDGE_ID, edge_id) == edge_id
            ):
                value = data.get(attr, _MISSING)
                if value is not _MISSING:
                    return value
                schema = graph._edge_attr_schemas().get(attr)
                if schema is not None:
                    return schema.default_value
        except Exception:  # noqa: BLE001 - any surprise: use the original method
            pass
    return _original_get_edge_attr(self, edge, attr)


def apply() -> None:
    """Install the fast reader on funtracks' Tracks (idempotent)."""
    if Tracks.get_edge_attr is not _fast_get_edge_attr:
        Tracks.get_edge_attr = _fast_get_edge_attr
