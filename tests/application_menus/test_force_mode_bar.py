"""The force mode bar in the Editing & Selection widget: a checkbox to force
rule-breaking edits without asking, a warning bar with 'Stop forcing' while it is on,
and the report of the last forced edit."""

import pytest
from qtpy.QtCore import Qt

from napari_track_edit.application_menus.editing_selection_menu import (
    EditingSelectionWidget,
)
from napari_track_edit.application_menus.force_mode_bar import FORCE_BAR_TEXT
from napari_track_edit.data_views.views_coordinator import tracks_viewer as tv_module
from napari_track_edit.data_views.views_coordinator.tracks_viewer import TracksViewer


@pytest.fixture
def widget(make_napari_viewer, solution_tracks_2d, qtbot, monkeypatch):
    monkeypatch.setattr(tv_module, "show_info", lambda *a, **k: None)
    monkeypatch.setattr(tv_module, "show_warning", lambda *a, **k: None)
    viewer = make_napari_viewer()
    tracks_viewer = TracksViewer.get_instance(viewer)
    tracks_viewer.update_tracks(tracks=solution_tracks_2d, name="test")
    widget = EditingSelectionWidget(viewer)
    qtbot.addWidget(widget)
    widget.show()
    return widget


def test_bar_shows_force_mode_and_stop_switches_it_off(widget, qtbot):
    bar = widget.force_bar
    tracks_viewer = widget.tracks_viewer

    # off by default: no warning bar
    assert not tracks_viewer.force
    assert not bar.force_checkbox.isChecked()
    assert not bar.warning_bar.isVisible()
    assert "division links" in bar.force_checkbox.toolTip()

    # switched on elsewhere (e.g. "Yes, always" in the force question)
    tracks_viewer.set_force(True)
    assert bar.warning_bar.isVisible()
    assert bar.warning_label.text() == FORCE_BAR_TEXT
    assert bar.force_checkbox.isChecked()
    assert not bar.division_checkbox.isChecked()

    qtbot.mouseClick(bar.stop_button, Qt.MouseButton.LeftButton)
    assert not tracks_viewer.force
    assert not bar.warning_bar.isVisible()
    assert not bar.force_checkbox.isChecked()


def test_checkboxes_switch_force_mode_deliberately(widget, qtbot):
    bar = widget.force_bar
    tracks_viewer = widget.tracks_viewer

    bar.force_checkbox.click()
    assert tracks_viewer.force
    assert not tracks_viewer.force_division_links
    assert bar.warning_bar.isVisible()

    bar.division_checkbox.click()
    assert tracks_viewer.force_division_links

    bar.force_checkbox.click()
    assert not tracks_viewer.force
    assert not tracks_viewer.force_division_links
    assert not bar.division_checkbox.isChecked()
    assert not bar.warning_bar.isVisible()


def test_bar_shows_the_last_forced_edit(widget, monkeypatch, click_node):
    bar = widget.force_bar
    tracks_viewer = widget.tracks_viewer
    assert not bar.report_label.isVisible()

    # a relink, forced without asking (see test_force_mode.py)
    tracks_viewer.set_force(True)
    monkeypatch.setattr(tv_module, "confirm_force_operation", lambda message: None)
    tracks_viewer.selected_nodes.reset()
    click_node(tracks_viewer, 2)
    click_node(tracks_viewer, 4, append=True)
    tracks_viewer.connect_nodes()

    assert bar.report_label.isVisible()
    assert bar.report_label.text() == (
        "Forced: deleted the link 3 → 4 (cell 4 now follows cell 2). Press Z (Undo) "
        "to undo it."
    )
