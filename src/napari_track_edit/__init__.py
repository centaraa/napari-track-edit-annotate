import logging

from ._wgpu_setup import configure_wgpu_backend

# must run before fastplotlib/pygfx create a wgpu instance
configure_wgpu_backend()

# fastplotlib looks up ambiguous colormap names (e.g. 'coolwarm') on import, which makes
# cmap log a harmless warning
logging.getLogger("cmap").setLevel(logging.ERROR)

from ._fast_edge_attr import apply as _apply_fast_edge_attr  # noqa: E402

# reading one edge attribute no longer scans all edges (makes deleting links fast)
_apply_fast_edge_attr()

from .application_menus.main_app import StartupWidget  # noqa: E402, F401
