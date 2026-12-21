from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from typing import Optional

import napari
import pandas as pd
from funtracks.actions import Action, AddNode, BasicAction, DeleteNode
from funtracks.data_model import Tracks
from funtracks.exceptions import InvalidActionError
from funtracks.user_actions import (
    UserConnectNodes,
    UserDeleteNodes,
    UserDisconnectNodes,
    UserMergeNodes,
    UserSetDivision,
    UserSwapPredecessors,
    get_track_id_options,
)
from funtracks.user_actions._connect_utils import connection_pairs, find_conflicts
from napari.utils.notifications import show_info, show_warning
from psygnal import Signal
from qtpy.QtWidgets import QMessageBox

from napari_track_edit.data_views.colormap import (
    SAME_AS_NODES,
    ConstantColorSource,
    EdgeColormap,
    NodeColormap,
    NodeFeatureKey,
    edge_color_feature_available,
    make_edge_color_source,
    make_node_color_source,
    node_color_feature_available,
)
from napari_track_edit.data_views.dims_utils import TracksDims
from napari_track_edit.data_views.keybindings_config import (
    KEYMAP,
    bind_keymap,
)
from napari_track_edit.data_views.node_type import NodeType
from napari_track_edit.data_views.views.layers.tracks_layer_group import (
    TracksLayerGroup,
)
from napari_track_edit.data_views.views.tree_view.tree_widget_utils import (
    extract_lineage_tree,
    extract_sorted_tracks,
)
from napari_track_edit.data_views.views_coordinator.force_report import (
    UNDO_HINT,
    ForcedEditReport,
    describe_forced_edit,
)
from napari_track_edit.data_views.views_coordinator.groups import (
    CollectionWidget,
)
from napari_track_edit.data_views.views_coordinator.node_selection_history import (
    NodeSelectionHistory,
)
from napari_track_edit.data_views.views_coordinator.tracks_list import TracksList
from napari_track_edit.data_views.views_coordinator.user_dialogs import (
    ask_connect_mode,
    confirm_force_operation,
    select_merge_track_id,
)

BASE_TEXT = (
    "Click : select node\n"
    "Shift + Click : add to selection\n"
    "Ctrl (/CMD) + Click : center node\n"
    "Alt (/Option) + Click : pick tracklet ID\n"
    "[Q] : toggle display\n"
    "\n"
    "Current display mode : "
)

#: shown when forcing without asking is switched on
FORCE_ON_TEXT = (
    "Forcing rule-breaking edits without asking: conflicting links are deleted "
    "without a question, and every forced edit is reported. 'Stop forcing' in the "
    "Editing widget switches it off."
)
#: shown when forcing without asking is switched off
FORCE_OFF_TEXT = (
    "Stopped forcing: rule-breaking edits ask again before they are forced."
)
#: added to the force question when forcing is on, but not for division links
FORCE_ASKS_FOR_DIVISIONS_TEXT = (
    "Forcing without asking is on, but not for edits that delete a division link, so "
    "this one asks. 'Yes, always' also forces those without asking from now on."
)


class TracksViewer:
    """Purposes of the TracksViewer:

    - Emit signals that all widgets should use to update selection or update
      the currently displayed Tracks object
    - Storing the currently displayed tracks
    - Store shared rendering information like colormaps (or symbol maps)
    """

    tracks_updated = Signal(Optional[bool])  # noqa: UP007 UP045
    update_track_id = Signal()
    mode_updated = Signal()
    colormap_updated = Signal()
    center_node = Signal(int)  # emitted when any component wants to center on a node
    node_selection_updated = Signal(bool)
    #: emitted with the new force state whenever forcing without asking is switched
    #: on or off, or starts or stops covering division links (see set_force)
    force_changed = Signal(bool)
    #: emitted with a ForcedEditReport after every forced edit
    forced_edit_reported = Signal(object)

    @classmethod
    def get_instance(cls, viewer=None):
        if not hasattr(cls, "_instance") or (
            viewer is not None and cls._instance.viewer is not viewer
        ):
            if viewer is None:
                raise ValueError("Make a viewer first please!")
            # The outgoing instance is about to become unreachable, but psygnal
            # connections keep it subscribed to its tracks object. Unsubscribe it,
            # or a tracks object shown in successive viewers ends up notifying
            # every TracksViewer ever built (see _disconnect_tracks).
            if hasattr(cls, "_instance"):
                cls._instance._disconnect_tracks()
            cls._instance = TracksViewer(viewer)
        return cls._instance

    def __init__(
        self,
        viewer: napari.Viewer,
    ):
        self.viewer = viewer
        self.viewer.mouse_double_click_callbacks.clear()  # no double click to zoom
        self.tree_widget_present = False
        self.table_widget_present = False

        def _clear_if_current():
            self._disconnect_tracks()
            if hasattr(TracksViewer, "_instance") and TracksViewer._instance is self:
                del TracksViewer._instance

        # A ViewerModel (no Qt window) is enough for everything else here.
        qt_window = getattr(getattr(viewer, "window", None), "_qt_window", None)
        if qt_window is not None:
            qt_window.destroyed.connect(_clear_if_current)
        self.node_colormap = NodeColormap()
        self.node_color_feature_key: NodeFeatureKey | None = None
        # edges in the lineage view; SAME_AS_NODES: drawn like their nodes
        self.edge_colormap = EdgeColormap()
        self.edge_color_feature_key: str | None = SAME_AS_NODES
        # the color source made for each feature, used again when the feature
        # is picked again, so that it keeps its colormap and shuffled colors
        self._node_color_sources: dict = {}
        self._edge_color_sources: dict = {}

        self.symbolmap: dict[NodeType, str] = {
            NodeType.END: "x",
            NodeType.CONTINUE: "disc",
            NodeType.SPLIT: "triangle_up",
        }
        self.mode = "all"
        self.tracks: Tracks | None = None
        self.visible: list | str = []
        self.tracking_layers = TracksLayerGroup(self.viewer, self.tracks, "", self)
        self.center_node.connect(self.tracking_layers.center_view)
        self.selected_nodes = NodeSelectionHistory()
        self.selected_nodes.selection_updated.connect(self.update_selection)

        self.track_df = pd.DataFrame()  # initialize empty dataframe
        self.axis_order: list[int] = []

        self.tracks_list = TracksList()
        self.tracks_list.view_tracks.connect(self.update_tracks)
        self.tracks_list.tracks_cleared.connect(self.clear_tracks)
        self.tracks_list.request_node_colormap.connect(
            self.set_node_colormap_to_trackslist
        )
        self.selected_track = None
        self.track_id_color = [0, 0, 0, 0]
        # Forcing without asking ("Yes, always"). Only set_force changes it, and it is
        # never saved: every session starts asking.
        self._force = False
        self._force_division_links = False
        self.last_forced_edit: ForcedEditReport | None = None
        # True while an interaction in the napari canvas (a click or a paint event) is
        # being processed, so that centering requests know where they came from (see
        # viewer_interaction and TracksLayerGroup.center_view)
        self.interacting_with_canvas = False

        self.collection_widget = None

        self.set_keybinds()
        self.viewer.text_overlay.visible = True
        self.viewer.text_overlay.font_size = 8

        self.viewer.dims.events.ndisplay.connect(self.update_selection)

    @property
    def force(self) -> bool:
        """Whether rule-breaking edits are forced without asking ("Yes, always").

        Setting it calls :meth:`set_force`.
        """

        return self._force

    @force.setter
    def force(self, on: bool) -> None:
        self.set_force(on)

    @property
    def force_division_links(self) -> bool:
        """Whether forcing without asking also covers edits that delete a division
        link. Only ever True while :attr:`force` is."""

        return self._force_division_links

    def set_force(self, on: bool, division_links: bool | None = None) -> None:
        """Switch forcing rule-breaking edits without asking on or off.

        The one place that changes it: emits :attr:`force_changed` and shows a
        notification when forcing is switched on or off.

        Args:
            on: Whether to force without asking.
            division_links: Whether that also covers edits that delete a division
                link. None keeps the current choice. Switching forcing off clears it,
                so switching it on again starts without it.
        """

        on = bool(on)
        if division_links is None:
            division_links = self._force_division_links
        division_links = bool(division_links) and on
        if (on, division_links) == (self._force, self._force_division_links):
            return
        was_on = self._force
        self._force = on
        self._force_division_links = division_links
        self.force_changed.emit(on)
        if on and not was_on:
            show_info(FORCE_ON_TEXT)
        elif was_on and not on:
            show_info(FORCE_OFF_TEXT)

    def forces_without_asking(self, deletes_division_link: bool) -> bool:
        """Whether a forceable conflict is forced without asking the user.

        Args:
            deletes_division_link: Whether forcing it deletes a division link (pass
                True when unsure).
        """

        return self._force and (self._force_division_links or not deletes_division_link)

    def decide_force(
        self,
        message: str,
        confirm: Callable[..., tuple[bool, bool]],
        deletes_division_link: bool,
    ) -> bool:
        """Decide whether to force an edit that funtracks rejected as forceable.

        Forces without asking in force mode (see :meth:`forces_without_asking`), and
        asks otherwise. "Yes, always" switches force mode on; when the question was
        about deleting a division link, force mode covers those too from then on.

        Args:
            message: The explanation for the question.
            confirm: confirm_force_operation (or a stand-in), called as
                ``confirm(message=...)`` and returning (force now, always).
            deletes_division_link: Whether forcing deletes a division link (pass True
                when unsure).

        Returns:
            bool: whether to force the edit. Report it with :meth:`report_forced_edit`.
        """

        if self.forces_without_asking(deletes_division_link):
            return True
        if self._force:
            message = f"{message}\n\n{FORCE_ASKS_FOR_DIVISIONS_TEXT}"
        force_now, always = confirm(message=message)
        if always:
            self.set_force(True, division_links=True if deletes_division_link else None)
        return bool(force_now)

    def force_edit(
        self,
        message: str,
        confirm: Callable[..., tuple[bool, bool]],
        deletes_division_link: bool,
        apply: Callable[[], Action],
    ) -> Action | None:
        """Force an edit that funtracks rejected as forceable, if the user wants that
        (see :meth:`decide_force`), and report what forcing changed.

        Every place that forces an edit goes through here, so that force mode is
        applied the same way everywhere and no forced edit goes unreported.

        Args:
            message: The explanation for the question.
            confirm: confirm_force_operation (or a stand-in).
            deletes_division_link: Whether forcing deletes a division link (pass True
                when unsure).
            apply: Performs the edit with force=True and returns the user action.
                InvalidActionError it raises is passed on.

        Returns:
            The forced action, or None if it was not forced.
        """

        asked = not self.forces_without_asking(deletes_division_link)
        if not self.decide_force(message, confirm, deletes_division_link):
            return None
        action = apply()
        self.report_forced_edit(action, asked=asked)
        return action

    def report_forced_edit(self, action: Action, asked: bool) -> ForcedEditReport:
        """Tell the user what a forced edit changed, with a napari notification and
        :attr:`forced_edit_reported` (shown in the Editing widget).

        Every forced edit goes through here, asked or not. One that deleted a division
        link without asking shows a warning rather than an info.

        Args:
            action: The forced user action, applied already.
            asked: Whether the user was asked about this edit.
        """

        try:
            report = describe_forced_edit(action.tracks, action)
            warn = bool(report.deleted_division_links)
        except Exception:  # noqa: BLE001 - the edit is done, it must still be reported
            report = ForcedEditReport(
                text=f"Forced a rule-breaking edit. {UNDO_HINT}",
                deleted_edges=(),
                deleted_division_links=(),
            )
            warn = True  # it may have deleted a division link
        self.last_forced_edit = report
        self.forced_edit_reported.emit(report)
        text = report.text
        if not asked:
            text += " Forced without asking: 'Stop forcing' in the Editing widget."
        if warn and not asked:
            show_warning(text)
        else:
            show_info(text)
        return report

    @property
    def tracks_dims(self) -> TracksDims:
        """How the tracks' axes sit compared to the viewer's world axes.

        Raises:
            RuntimeError: If no tracks are loaded.
        """

        if self.tracks is None:
            raise RuntimeError("No tracks are loaded, so they have no dimensions")
        return TracksDims(self.viewer.dims.ndim, self.tracks.ndim)

    def set_axis_labels(self) -> None:
        """Name the viewer's sliders after the axes the tracks use."""

        if self.tracks is None:
            return

        dims = self.tracks_dims
        labels = list(self.viewer.dims.axis_labels)
        # any 'extra' dims just keep the name they had already
        labels[dims.ndim_offset :] = ["t", *self.tracks.axis_names]
        self.viewer.dims.axis_labels = labels

    def get_collection_widget(self) -> CollectionWidget:
        """Return a reference to the groups widget"""
        if self.collection_widget is None or getattr(
            self.collection_widget, "_is_deleted", False
        ):
            self.collection_widget = CollectionWidget(self)
            if self.tracks is not None:
                self.collection_widget.retrieve_existing_groups()

            # track destruction
            self.collection_widget.destroyed.connect(
                lambda: self._on_collection_widget_destroyed()
            )

        return self.collection_widget

    def _on_collection_widget_destroyed(self):
        self.collection_widget = None

    def set_node_colormap_to_trackslist(self):
        """Set the current colormap on the TracksList, so that it can be exported."""
        self.tracks_list.node_colormap = self.node_colormap

    def set_node_color_feature(
        self, feature_key: NodeFeatureKey | None, refresh: bool = True
    ) -> None:
        """Color every view by the given node feature and trigger refresh so that the
        update is immediately visible.

        Args:
            feature_key: A node feature key, or None for one flat color.
            refresh: Set False while tracks are being swapped in, where the
                caller rebuilds the views itself anyway.
        """

        # Fall back before committing anything: a feature the graph has no
        # column for raises in the colormap, and self.node_color_feature_key would
        # otherwise already hold the bad key, so every later _refresh raises too.
        if self.tracks is not None and not node_color_feature_available(
            self.tracks, feature_key
        ):
            feature_key = self.tracks.features.tracklet_key

        self.node_color_feature_key = feature_key
        source = self._node_color_sources.get(feature_key) or make_node_color_source(
            self.tracks, feature_key
        )
        self._node_color_sources[feature_key] = source
        self.node_colormap.set_feature(feature_key, source)
        if refresh and self.tracks is not None:
            self._refresh()
        self.colormap_updated.emit()

    def set_edge_color_feature(
        self, feature_key: str | None, refresh: bool = True
    ) -> None:
        """Color the lineage view's edges by the given edge feature, one flat
        color (None), or like their nodes (SAME_AS_NODES).

        Only the tree draws edges on their own: the napari Tracks layer can only
        blend between its vertices' colors, so it keeps following the node
        colors.

        Args:
            feature_key: An edge feature key, None, or SAME_AS_NODES.
            refresh: Set False while tracks are being swapped in, where the
                caller rebuilds the views itself anyway.
        """
        if self.tracks is not None and not edge_color_feature_available(
            self.tracks, feature_key
        ):
            feature_key = SAME_AS_NODES

        self.edge_color_feature_key = feature_key
        source = self._edge_color_sources.get(feature_key) or make_edge_color_source(
            self.tracks, feature_key
        )
        self._edge_color_sources[feature_key] = source
        self.edge_colormap.set_feature(feature_key, source)
        # TODO: only the lineage view shows edge colors, but _refresh also
        # recolors every node and refreshes the napari layers. Same in
        # set_edge_colormap_choice.
        if refresh and self.tracks is not None:
            self._refresh()
        self.colormap_updated.emit()

    def set_node_colormap_choice(self, name: str) -> None:
        """Switch the node colors to the named colormap (a gradient or a
        palette, see `ColorSource.choices`) and refresh every view."""
        self.node_colormap.color_source.choice = name
        if self.tracks is not None:
            self._refresh()
        self.colormap_updated.emit()

    def set_edge_colormap_choice(self, name: str) -> None:
        """Switch the lineage view's edge colors to the named colormap."""
        self.edge_colormap.color_source.choice = name
        if self.tracks is not None:
            self._refresh()
        self.colormap_updated.emit()

    def _validate_node_color_feature(self) -> None:
        """Fall back to track ids if the feature being colored by is gone."""

        if self.tracks is None or self.node_color_feature_key is None:
            return
        if not node_color_feature_available(self.tracks, self.node_color_feature_key):
            self.set_node_color_feature(
                self.tracks.features.tracklet_key, refresh=False
            )

    def _validate_edge_color_feature(self) -> None:
        """Fall back to node colors if the edge feature being colored by is gone."""

        if self.tracks is None:
            return
        if not edge_color_feature_available(self.tracks, self.edge_color_feature_key):
            self.set_edge_color_feature(SAME_AS_NODES, refresh=False)

    def set_keybinds(self):
        bind_keymap(self.viewer, KEYMAP, self)

    def request_new_track(self, event=None) -> None:
        """Request a new track id (with new segmentation label if a seg layer is present)

        Takes an (unused) event argument so it can be bound as a napari keybinding.
        """

        if self.tracks is None:
            return
        if self.tracking_layers.seg_layer is not None:
            self.tracking_layers.seg_layer.new_label()
        else:
            self.set_new_track_id()

    def set_new_track_id(self) -> None:
        """Set a new track id (if needed), update the color, and emit signal. Only updates
        the track id if the tracks.max_track_id value is used already."""

        self.selected_track = self.tracks.max_track_id  # to check if available
        if (
            self.selected_track in self.tracks.track_id_to_node
            or self.selected_track == 0
        ):
            self.selected_track = self.tracks.get_next_track_id()
        self.set_track_id_color(self.selected_track)
        self.update_track_id.emit()

    def track_id_colors(self):
        """Something with `.map(track_id)` that gives each tracklet id its
        color, for the merge dialog's tracklet buttons: the node colors while
        they color by tracklet id, otherwise one flat grey - the node colors
        would read the ids as values of another feature."""
        if self.node_colormap.colors_by_track_id:
            return self.node_colormap
        return ConstantColorSource()

    def set_track_id_color(self, track_id: int) -> None:
        """Update self.track_id_color with the rgba color of the given track_id.

        Shows the tracklet ID color when the colormap feature is set to tracklet ID,
        transparent otherwise to avoid confusion.
        """

        self.track_id_color = (
            self.node_colormap.map(track_id)
            if track_id is not None and self.node_colormap.colors_by_track_id
            else [0, 0, 0, 0]
        )

    def update_track_df(
        self, initialization: bool | None = False, refresh_view: bool | None = False
    ) -> None:
        """Create or update the pandas dataframe used by the TreeWidget and TableWidget.

        The track_df should be updated when:

        - a tree or table widget is being initialized (initialization=True) and no
          tree or table widget exists yet
        - a normal update event happens (initialization = False) AND a tree widget
          and/or table widget exists on menu_manager

        Args:
            initialization (bool | None = False): whether or not this is called by a tree
                or table widget that is initializing.
            refresh_view (bool | None = False): whether or not we should not pass on the
                previous axis_order. Should be False if we want to use the previous axis
                order (current tracks got updated). Should be True if we have a new tracks
                object and should therefore recompute the axis_order.
        """

        if self.tracks is None:
            return

        if not initialization and (
            self.tree_widget_present is False and self.table_widget_present is False
        ):
            # no need to update if there are no tracks or there is no widget that needs
            # the dataframe
            return

        if initialization and (self.tree_widget_present or self.table_widget_present):
            # no need to call for update, since we already should have it for the existing
            # table or tree widget
            return

        # in the case menu_manager was never initialized, we cannot directly check if
        # widgets exist, so we always update the track_df if self.tracks is not None.

        self.track_df, self.axis_order = extract_sorted_tracks(
            self.tracks,
            self.node_colormap,
            None if refresh_view else self.axis_order,
            edge_colormap=self.edge_colormap,
        )

    def _refresh(self, node: str | None = None, refresh_view: bool = False) -> None:
        """Call refresh function on napari layers and the submit signal that tracks are
        updated. Restore the selected_nodes, if possible
        """

        if self.collection_widget is not None:
            self.collection_widget._refresh()

        if len(self.selected_nodes) > 0 and any(
            not self.tracks.graph_solution.has_node(node)
            for node in self.selected_nodes
        ):
            self.selected_nodes.reset()

        self._validate_node_color_feature()
        self.node_colormap.set_tracks(self.tracks)
        self._validate_edge_color_feature()
        self.edge_colormap.set_tracks(self.tracks)
        self.tracking_layers._refresh()

        self.update_track_df(initialization=False, refresh_view=refresh_view)

        self.tracks_updated.emit(refresh_view)

        # if a new node was added, we would like to select this one now (call this after
        # emitting the signal, because if the node is a new node, we have to update the
        # table in the tree widget first, or it won't be present)
        if node is not None:
            self.selected_nodes.add(node)

        # restore selection and/or highlighting in all napari Views (napari Views do not
        # know about their selection ('all' vs 'lineage'), but TracksViewer does)
        self.update_selection(update_counts=True)

    def _disconnect_tracks(self) -> None:
        """Stop listening to the currently displayed tracks object.

        The connections below live on the Tracks object, not on this TracksViewer,
        so they outlive both the viewer and the singleton reference unless they are
        explicitly removed. Because one Tracks object can be handed to more than one
        viewer over a session, leaving them in place means an edit notifies every
        TracksViewer that ever displayed those tracks.
        """
        tracks = getattr(self, "tracks", None)
        if tracks is not None:
            tracks.refresh.disconnect(self._refresh)
            tracks.action_applied.disconnect(self._on_action_applied)

    def update_tracks(self, tracks: Tracks, name: str) -> None:
        """Stop viewing a previous set of tracks and replace it with a new one.
        Will create new segmentation and tracks layers and add them to the viewer.

        Args:
            tracks (funtracks.data_model.Tracks): The tracks to visualize in napari.
            name (str): The name of the tracks to display in the layer names
        """
        # clear rather than reset: the selection history belongs to the outgoing
        # tracks, and restoring one of its node ids against a different graph is
        # meaningless. This drops deleted_items with it.
        self.selected_nodes.clear()

        self._disconnect_tracks()

        # A loaded geff loses the defaults of the proofreading columns (qc_*): restore
        # them before the user adds nodes or links, whether or not a proofreading tab
        # is open. Cheap: only the column schemas are touched.
        from napari_track_edit.proofreading.storage import fix_defaults

        fix_defaults(tracks)

        self.tracks = tracks
        # Forget outgoing tracks first, because they might have a different value bound
        # to tracklet_key
        self.node_colormap.set_tracks(None)
        # color sources made for the outgoing tracks' features: another
        # dataset's feature of the same name may need another one (e.g. more
        # categories than tab10 has colors)
        self._node_color_sources.clear()
        self._edge_color_sources.clear()
        self.set_node_color_feature(tracks.features.tracklet_key, refresh=False)
        self.node_colormap.set_tracks(tracks)
        self.set_edge_color_feature(SAME_AS_NODES, refresh=False)
        self.edge_colormap.set_tracks(tracks)
        self.selected_nodes.deleted_items.clear()  # Reset deleted nodes when switching tracks

        # listen to refresh signals from the tracks
        self.tracks.refresh.connect(self._refresh)
        # connect to action_applied signal to track deleted nodes
        self.tracks.action_applied.connect(self._on_action_applied)

        # deactivate the input labels layer
        for layer in self.viewer.layers:
            if isinstance(layer, (napari.layers.Labels | napari.layers.Points)):
                layer.visible = False

        # retrieve existing groups
        if self.collection_widget is not None:
            self.collection_widget.retrieve_existing_groups()

        self.set_display_mode("all")
        self.tracking_layers.set_tracks(tracks, name)
        self.set_axis_labels()  # the layers are in, so the viewer's dims have settled
        self.selected_nodes.reset()

        # ensure a valid track is selected from the start
        self.request_new_track()

        self.update_track_df(initialization=False, refresh_view=True)

        # emit the update signal
        self.tracks_updated.emit(True)

        # Update visualization widget
        self.mode_updated.emit()

    def clear_tracks(self) -> None:
        """Stop displaying any tracks at all: the mirror of update_tracks.

        Called when the last entry leaves the results list. Without it the napari
        layers, the tree plot and the table keep rendering a tracks object that the
        application no longer holds.

        Input layers that update_tracks hid stay hidden: the user may have hidden
        them themselves, and we do not record which ones were ours.
        """

        self._disconnect_tracks()
        self.tracks = None
        # update_track_df cannot produce this: it returns early without tracks, so
        # the dataframe of the tracks that just went away would survive
        self.track_df = pd.DataFrame()
        self.axis_order = []

        # the mirror of what update_tracks does on the way in: without this the
        # colormap keeps the outgoing tracks and a color per node alive, and
        # node_color_feature_key keeps naming a feature of tracks that are gone
        self.node_colormap.set_tracks(None)
        self.node_color_feature_key = None
        self._node_color_sources.clear()
        self._edge_color_sources.clear()
        self.edge_colormap.set_tracks(None)
        self.edge_colormap.set_feature(SAME_AS_NODES)
        self.edge_color_feature_key = SAME_AS_NODES

        # remove the layers before clearing the selection: clearing emits
        # selection_updated, and the update_selection that follows would otherwise
        # recolour layers that are about to be thrown away
        self.tracking_layers.set_tracks(None, "")
        self.selected_nodes.clear()

        self.set_display_mode("all")
        if self.collection_widget is not None:
            self.collection_widget.retrieve_existing_groups()

        # reset_view=True is required: the TreeWidget only returns to "all" mode and
        # drops its lineage dataframe when this argument is truthy
        self.tracks_updated.emit(True)
        self.mode_updated.emit()

    def toggle_display_mode(self, event=None) -> None:
        """Toggle the display mode between available options.

        Skips 'group' mode when no groups exist, alternating only between
        'all' and 'lineage' in that case.
        """

        has_groups = (
            self.collection_widget is not None
            and self.collection_widget.collection_list.count() > 0
        )

        if self.mode == "lineage":
            self.set_display_mode("group" if has_groups else "all")
        elif self.mode == "group":
            self.set_display_mode("all")
        else:
            self.set_display_mode("lineage")
        self.mode_updated.emit()

    def set_display_mode(self, mode: str) -> None:
        """Update the display mode and call to update colormaps for points, labels, and tracks"""

        if mode == "lineage":
            self.mode = "lineage"
            self.viewer.text_overlay.text = BASE_TEXT + "Lineage"
        elif mode == "group":
            self.mode = "group"
            self.viewer.text_overlay.text = BASE_TEXT + "Group"
        else:
            self.mode = "all"
            self.viewer.text_overlay.text = BASE_TEXT + "All"

        self.filter_visible_nodes()
        self.tracking_layers.update_visible(self.visible)

    def filter_visible_nodes(self) -> list[int] | str:
        """Construct a list of node_ids that should be displayed according to the display
        mode: 'all', 'lineage', or 'group'). Note that whether a node is truly
        displayed also depends on whether it is in the current selection (not computed
        here). Additionally, if the mode is 'lineage' and the selection is cleared we
        keep the previous list of nodes visible to not have an entirely empty viewer.
        """

        if self.tracks is None or self.tracks.graph_solution is None:
            self.visible = []
            return
        if self.mode == "lineage":
            # if no nodes are selected, check which nodes were previously visible and
            # filter those
            if len(self.selected_nodes) == 0 and self.visible is not None:
                prev_visible = [
                    node
                    for node in self.visible
                    if self.tracks.graph_solution.has_node(node)
                ]
                self.visible = []
                for node_id in prev_visible:
                    self.visible += extract_lineage_tree(
                        self.tracks.graph_solution, node_id
                    )
                    if set(prev_visible).issubset(self.visible):
                        break
            else:
                self.visible = []
                for node in self.selected_nodes:
                    self.visible += extract_lineage_tree(
                        self.tracks.graph_solution, node
                    )
        elif self.mode == "group":
            if (
                self.collection_widget is not None
                and self.collection_widget.selected_collection is not None
            ):
                self.visible = list(
                    self.collection_widget.selected_collection.collection
                )
            else:
                self.visible = []
        else:
            self.visible = "all"

    @contextmanager
    def viewer_interaction(self):
        """Mark everything that happens inside this block as originating from the
        napari canvas, to suppress node centering when the seg or points layer is not in
        pan_zoom mode.
        """

        previous = self.interacting_with_canvas
        self.interacting_with_canvas = True
        try:
            yield
        finally:
            self.interacting_with_canvas = previous

    def center_on_node(self, node: int) -> None:
        """Request all views to center on the given node.

        Emits the center_node signal which is listened to by the tracking layers
        and tree view to synchronize centering.

        Args:
            node: The node ID to center on.
        """
        self.center_node.emit(node)

    def select_track_id_from_node(self, node: int) -> None:
        """Adopt the tracklet id of the given node as the current track id, without
        selecting or centering on that node.

        This is similar to the pipette behavior on the labels layer, but now available
        on all views, and not bound to the current time point. With a segmentation
        present, the pick goes through the labels layer's ``selected_label``, so
        ``_ensure_valid_label`` decides the label value that should be painted with
        that is consistent with the picked tracklet id.

        Args:
            node: The node ID whose tracklet id should become the current one.
        """

        node = int(node)
        if self.tracks is None or not self.tracks.graph_solution.has_node(node):
            return

        seg_layer = self.tracking_layers.seg_layer
        if seg_layer is not None:
            if seg_layer.selected_label == node:
                seg_layer._ensure_valid_label()
            else:
                seg_layer.selected_label = node
        else:
            # no segmentation to paint in: only the track id itself is meaningful
            self.selected_track = int(self.tracks.get_track_id(node))
            self.set_track_id_color(self.selected_track)
            self.update_track_id.emit()

    def _on_action_applied(self, action: BasicAction) -> None:
        """Handle action_applied signal from tracks.

        Updates the deleted_items set to track which nodes have been deleted,
        and clears nodes that were added back (via undo or re-addition).

        Args:
            action: The action that was applied (from funtracks)
        """

        if isinstance(action, DeleteNode):
            self.selected_nodes.deleted_items.add(action.node)
        elif isinstance(action, AddNode):
            self.selected_nodes.deleted_items.discard(action.node)

    def update_selection(
        self, set_view: bool = True, update_counts: bool = False
    ) -> None:
        """Sets the view and triggers visualization updates in other components"""

        if set_view and len(self.selected_nodes) == 1:
            self.center_on_node(self.selected_nodes[0])

        self.filter_visible_nodes()
        self.tracking_layers.update_visible(self.visible)

        if self.tracks is not None and len(self.selected_nodes) > 0:
            self.selected_track = self.tracks.get_track_id(self.selected_nodes[-1])

        self.set_track_id_color(self.selected_track)
        self.update_track_id.emit()
        self.node_selection_updated.emit(update_counts)

    def delete_node(self, event=None):
        """Calls the UserAction to delete currently selected nodes"""

        if self.tracks is None:
            return
        UserDeleteNodes(
            self.tracks, nodes=[int(n) for n in self.selected_nodes.as_list]
        )

    def swap_nodes(self, event=None):
        """Calls the UserAction to swap the predecessors of the two currently
        selected nodes
        """

        if len(self.selected_nodes) == 2:
            node1 = self.selected_nodes[0]
            node2 = self.selected_nodes[1]

            UserSwapPredecessors(self.tracks, nodes=(int(node1), int(node2)))

    def set_division(self, event=None):
        """Calls the UserAction to make or break a division between the three
        currently selected nodes
        """

        if self.tracks is None:
            return
        nodes = [int(node) for node in self.selected_nodes.as_list]
        try:
            UserSetDivision(self.tracks, tuple(nodes))
        except InvalidActionError as e:
            QMessageBox.warning(None, "Cannot set division", str(e))

    def merge_horizontally(self, event=None):
        """Merge every set of selected nodes that shares a time point into one node.

        The user picks which of the tracklet ids in a set the merged node should keep.
        Sets that offer the same tracklet ids are asked about only once. Cancelling any
        of the dialogs cancels the whole merge.
        """

        if self.tracks is None:
            return
        nodes = [int(node) for node in self.selected_nodes.as_list]
        try:
            options = get_track_id_options(self.tracks, nodes)
            track_id_per_time = self._ask_merge_track_ids(
                options, self.track_id_colors()
            )
            if track_id_per_time is None:
                return  # the user cancelled, so merge nothing at all
            UserMergeNodes(self.tracks, nodes, track_ids=track_id_per_time)
        except InvalidActionError as e:
            QMessageBox.warning(None, "Cannot merge nodes", str(e))

    @staticmethod
    def _ask_merge_track_ids(
        options: dict[int, list[int]], node_colormap
    ) -> dict[int, int] | None:
        """Ask the user which tracklet id to keep in each set of nodes to merge.

        Args:
            options: A mapping from time point to the tracklet ids to choose from.
            node_colormap: The node colormap used to color the tracklet id
                options.

        Returns:
            A mapping from time point to the chosen tracklet id, or None if the user
            cancelled any of the dialogs.
        """

        # Time points offering the same tracklet ids can be answered in one dialog
        times_per_option: dict[tuple[int, ...], list[int]] = {}
        for time, track_ids in options.items():
            times_per_option.setdefault(tuple(track_ids), []).append(time)

        track_id_per_time: dict[int, int] = {}
        for track_ids, times in times_per_option.items():
            track_id = select_merge_track_id(list(track_ids), times, node_colormap)
            if track_id is None:
                return None
            for time in times:
                track_id_per_time[time] = track_id
        return track_id_per_time

    def connect_nodes(self, event=None, linear: bool | None = None):
        """Connect the currently selected nodes into a single track.

        The nodes are sorted by time and connected pairwise, leaving the pairs that
        are connected already alone. See :meth:`disconnect_nodes` for the inverse.

        Args:
            event: Unused, present so this can be used as a keybinding callback.
            linear: If True, existing outgoing edges of the selected nodes are broken
                so that the result is one linear track. If False, they are kept and
                divisions are created instead. If None (the default), the user is
                asked which of the two they want, but only when the choice makes a
                difference for this selection.
        """

        if self.tracks is None:
            return
        if len(self.selected_nodes) < 2:
            return

        nodes = [int(node) for node in self.selected_nodes.as_list]

        if linear is None:
            if UserConnectNodes.has_division_choice(self.tracks, nodes):
                linear = ask_connect_mode()
                if linear is None:  # cancelled
                    return
            else:
                linear = False

        try:
            # never force right away, even in force mode: a forced edit is reported
            UserConnectNodes(self.tracks, nodes, linear=linear)
        except InvalidActionError as e:
            if not e.forceable:
                show_warning(f"Cannot connect nodes: {e}")
                return
            self.force_edit(
                str(e),
                confirm_force_operation,
                self._connect_deletes_division_link(nodes, linear),
                lambda: UserConnectNodes(self.tracks, nodes, linear=linear, force=True),
            )

    def _connect_deletes_division_link(self, nodes: list[int], linear: bool) -> bool:
        """Whether forcing the connection of ``nodes`` deletes a division link, i.e.
        whether a conflicting edge that UserConnectNodes deletes starts at a cell that
        divides. True when that cannot be worked out."""

        try:
            pairs = connection_pairs(self.tracks, nodes)
            conflicts = find_conflicts(self.tracks, pairs, linear=linear)
            return any(len(self.tracks.successors(u)) >= 2 for u, _ in conflicts)
        except Exception:  # noqa: BLE001 - unsure: treat it as a division link
            return True

    def connect_nodes_with_divisions(self, event=None):
        """Connect the selected nodes, keeping existing outgoing edges as divisions."""

        self.connect_nodes(linear=False)

    def connect_nodes_linearly(self, event=None):
        """Connect the selected nodes into one linear track, breaking the existing
        outgoing edges of the nodes that get a new child."""

        self.connect_nodes(linear=True)

    def disconnect_nodes(self, event=None):
        """Break every existing edge in the currently selected nodes,
        including skip edges."""

        if self.tracks is None:
            return
        if len(self.selected_nodes) < 2:
            return

        nodes = [int(node) for node in self.selected_nodes.as_list]
        try:
            UserDisconnectNodes(self.tracks, nodes)
        except InvalidActionError as e:
            show_warning(f"Cannot disconnect nodes: {e}")

    def undo(self, event=None):
        if self.tracks is None:
            return
        # prevent jumping to the selected node, so that the view stays stable.
        with self.center_node.blocked():
            self.tracks.undo()

    def redo(self, event=None):
        if self.tracks is None:
            return
        with self.center_node.blocked():
            self.tracks.redo()

    def deselect(self, event=None):
        self.selected_nodes.reset()

    def restore_selection(self, event=None):
        self.selected_nodes.restore()

    def select_node_set_from_history(self, previous: bool):
        """Move forwards or backwards through selection history."""
        self.selected_nodes.select_node_set_from_history(previous=previous)

    def select_next(self, event=None):
        """Select next node set from history"""
        self.select_node_set_from_history(previous=False)

    def select_previous(self, event=None):
        """Select previous node set from history"""
        self.select_node_set_from_history(previous=True)
