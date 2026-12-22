from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from qtpy.QtCore import QEvent, QPointF, Qt
from qtpy.QtGui import QMouseEvent
from qtpy.QtWidgets import (
    QApplication,
    QLineEdit,
    QSpinBox,
    QStyleOptionViewItem,
    QWidget,
)

from napari_track_edit.data_views.views.table.custom_table_widget import (
    MAX_COMMENT_CHARS,
    AnnotationDelegate,
    ColoredTableWidget,
    TrackTableModel,
    is_checked,
    parse_bool,
)
from napari_track_edit.data_views.views_coordinator.tracks_viewer import TracksViewer


@pytest.fixture(autouse=True)
def clear_viewer_layers(viewer):
    """Clear viewer layers between tests."""
    yield
    viewer.layers.clear()


@pytest.fixture
def setup_tracks_viewer(viewer, solution_tracks_2d):
    """Create a TracksViewer with tracks loaded."""
    tracks_viewer = TracksViewer.get_instance(viewer)
    tracks_viewer.update_tracks(tracks=solution_tracks_2d, name="test")

    return viewer, tracks_viewer


@pytest.fixture
def colored_table_widget(qtbot, setup_tracks_viewer):
    viewer, tracks_viewer = setup_tracks_viewer

    # Build dataframe from tracks
    nodes = tracks_viewer.tracks.graph_solution.node_ids()

    df = pd.DataFrame(
        {
            "ID": nodes,
            "value": list(range(len(nodes))),
        }
    )

    tracks_viewer.track_df = df

    widget = ColoredTableWidget(viewer)
    qtbot.addWidget(widget)

    return widget, tracks_viewer


def test_table_population(colored_table_widget):
    widget, _ = colored_table_widget

    table = widget._table_widget

    assert table.model().rowCount() > 0
    assert table.model().columnCount() >= 1


def test_table_selection_updates_tracksviewer(colored_table_widget, qtbot):
    widget, tracks_viewer = colored_table_widget
    table = widget._table_widget

    first_row_node = widget._table["ID"][0]

    with qtbot.waitSignal(tracks_viewer.selected_nodes.selection_updated, timeout=1000):
        table.selectRow(0)

    assert first_row_node in tracks_viewer.selected_nodes.as_list


def test_tracksviewer_selection_updates_table(colored_table_widget, qtbot):
    widget, tracks_viewer = colored_table_widget
    table = widget._table_widget

    # Select first two nodes in viewer
    nodes = widget._table["ID"][:2].tolist()
    tracks_viewer.selected_nodes.add_list(nodes, append=False)

    qtbot.wait(50)

    selected_rows = sorted({index.row() for index in table.selectedIndexes()})

    assert selected_rows == [0, 1]


def test_no_infinite_selection_loop(colored_table_widget, qtbot):
    widget, tracks_viewer = colored_table_widget
    table = widget._table_widget

    spy_count = {"calls": 0}

    def spy():
        spy_count["calls"] += 1

    tracks_viewer.selected_nodes.selection_updated.connect(spy)

    table.selectRow(0)
    qtbot.wait(50)

    assert spy_count["calls"] == 1


def test_center_from_table_triggers_viewer(colored_table_widget, qtbot):
    widget, tracks_viewer = colored_table_widget
    table = widget._table_widget

    index = table.model().index(0, 0)

    with qtbot.waitSignal(tracks_viewer.center_node, timeout=1000):
        widget.center_node(index)


def test_pick_track_id_from_table(colored_table_widget, qtbot):
    """pick_track_id adopts the row's tracklet id without selecting the node."""
    widget, tracks_viewer = colored_table_widget
    table = widget._table_widget

    # find the row holding node 6: it is the only node of track 5 and sits at t=4
    row = next(
        i for i in range(table.model().rowCount()) if widget._table["ID"][i] == 6
    )
    index = table.model().index(row, 0)

    tracks_viewer.selected_nodes.reset()
    widget.pick_track_id(index)

    assert tracks_viewer.selected_track == tracks_viewer.tracks.get_track_id(6)
    assert len(tracks_viewer.selected_nodes) == 0


def test_alt_click_routes_to_pick_track_id(colored_table_widget, qtbot):
    """ALT/OPTION + click on a row picks its tracklet id instead of selecting it."""
    widget, tracks_viewer = colored_table_widget
    table = widget._table_widget

    index = table.model().index(0, 0)
    pos = QPointF(table.visualRect(index).center())
    event = QMouseEvent(
        QEvent.MouseButtonPress,
        pos,
        Qt.LeftButton,
        Qt.LeftButton,
        Qt.AltModifier,
    )

    with (
        patch.object(widget, "pick_track_id") as pick_mock,
        patch.object(widget, "center_node") as center_mock,
    ):
        table.mousePressEvent(event)
        assert pick_mock.call_count == 1
        center_mock.assert_not_called()

    # the selection is left untouched by the pick
    assert len(table.selectionModel().selectedRows()) == 0


def test_center_from_tracksviewer_scrolls_table(colored_table_widget, qtbot):
    widget, _ = colored_table_widget
    table = widget._table_widget

    # Force small viewport so only 2 rows fit
    row_height = 30
    table.setFixedHeight(row_height * 2)
    for i in range(table.model().rowCount()):
        table.setRowHeight(i, row_height)

    widget.show()
    qtbot.wait(50)
    qtbot.waitExposed(widget)  # Ensure widget is rendered
    qtbot.wait(50)

    table.verticalScrollBar().setValue(0)
    qtbot.wait(50)

    node = widget._table["ID"][5]
    target_row_index = widget._find_row(ID=node)

    # Scroll to node and check that it is visible
    widget.scroll_to_node(node)
    qtbot.wait(50)

    QApplication.processEvents()
    row_rect = table.visualRect(table.model().index(target_row_index, 0))
    viewport_rect = table.viewport().rect()

    assert row_rect.intersects(viewport_rect), (
        "The target row should be visible after scroll"
    )

    assert widget._syncing is False


def test_sort_preserves_functionality(colored_table_widget, qtbot):
    widget, tracks_viewer = colored_table_widget

    widget._sort_table(0)
    qtbot.wait(50)

    # Try selecting again after sort
    widget._table_widget.selectRow(0)
    qtbot.wait(50)

    assert len(tracks_viewer.selected_nodes.as_list) >= 1


def test_table_widget_keybinds(colored_table_widget, qtbot):
    """Test all keyboard shortcuts in the table widget.

    The table widget supports keybinds that are delegated to tracks_viewer:
    - D / Delete: delete_node
    - C: connect_nodes_with_divisions
    - Shift+C: connect_nodes_linearly
    - S: swap_nodes
    - Z: undo
    - R: redo
    - Escape: deselect
    - E: restore_selection
    """
    from unittest.mock import MagicMock

    widget, tracks_viewer = colored_table_widget
    table_widget = widget._table_widget

    # Set focus to the table widget so it receives key events
    table_widget.setFocus()

    # Mock all tracks_viewer methods to verify they're called
    delete_mock = MagicMock()
    tracks_viewer.delete_node = delete_mock

    connect_divisions_mock = MagicMock()
    tracks_viewer.connect_nodes_with_divisions = connect_divisions_mock

    connect_linear_mock = MagicMock()
    tracks_viewer.connect_nodes_linearly = connect_linear_mock

    swap_mock = MagicMock()
    tracks_viewer.swap_nodes = swap_mock

    undo_mock = MagicMock()
    tracks_viewer.undo = undo_mock

    redo_mock = MagicMock()
    tracks_viewer.redo = redo_mock

    deselect_mock = MagicMock()
    tracks_viewer.deselect = deselect_mock

    restore_mock = MagicMock()
    tracks_viewer.restore_selection = restore_mock

    # Test D key calls delete_node
    qtbot.keyPress(table_widget, Qt.Key_D)
    delete_mock.assert_called_once()

    # Test Delete key also calls delete_node
    delete_mock.reset_mock()
    qtbot.keyPress(table_widget, Qt.Key_Delete)
    delete_mock.assert_called_once()

    # Test C key calls connect_nodes_with_divisions
    qtbot.keyPress(table_widget, Qt.Key_C)
    connect_divisions_mock.assert_called_once()
    connect_linear_mock.assert_not_called()

    # Test Shift+C key calls connect_nodes_linearly instead
    qtbot.keyPress(table_widget, Qt.Key_C, modifier=Qt.ShiftModifier)
    connect_linear_mock.assert_called_once()
    connect_divisions_mock.assert_called_once()  # still only the one call

    # Test S key calls swap_nodes
    qtbot.keyPress(table_widget, Qt.Key_S)
    swap_mock.assert_called_once()

    # Test Z key calls undo
    qtbot.keyPress(table_widget, Qt.Key_Z)
    undo_mock.assert_called_once()

    # Test R key calls redo
    qtbot.keyPress(table_widget, Qt.Key_R)
    redo_mock.assert_called_once()

    # Test Escape key calls deselect
    qtbot.keyPress(table_widget, Qt.Key_Escape)
    deselect_mock.assert_called_once()

    # Test E key calls restore_selection
    qtbot.keyPress(table_widget, Qt.Key_E)
    restore_mock.assert_called_once()


# ---------------------------------------------------------------------------
# Manual annotation columns
#
# The tests above are upstream's and only prove that the widget builds,
# populates, selects and sorts. The tests below cover this fork's own feature:
# annotating nodes directly in the table. Without them, an upstream merge can
# silently break annotations while the suite stays green.
# ---------------------------------------------------------------------------

BOOL_SPEC = {"key": "checked", "value_type": "bool"}
INT_SPEC = {"key": "score", "value_type": "int"}
STR_SPEC = {"key": "comment", "value_type": "str"}


def _column_index(model, name: str) -> int:
    """Return the index of the column displayed under the given header."""
    for col in range(model.columnCount()):
        if model.headerData(col, Qt.Horizontal) == name:
            return col
    raise AssertionError(f"column {name!r} not found")


def _graph(tracks):
    """Return the tracks graph, preferring the non-deprecated accessor."""
    if hasattr(tracks, "graph_solution"):
        return tracks.graph_solution
    return tracks.graph


@pytest.fixture
def annotation_model():
    """A model holding one bool, one int and one str manual annotation column."""
    model = TrackTableModel()
    model.set_table(
        {
            "ID": np.array([1, 2, 3]),
            "value": np.array([10.0, 20.0, 30.0]),
            "Checked": np.array([False, True, False]),
            "Score": np.array([0, 5, 7]),
            "Comment": np.array(["first", "second", "third"]),
        },
        None,
        {"Checked": BOOL_SPEC, "Score": INT_SPEC, "Comment": STR_SPEC},
    )
    return model


def test_check_state_helpers_are_binding_agnostic():
    """Check states are compared as ints, so all Qt bindings behave alike."""
    assert is_checked(Qt.Checked)
    assert not is_checked(Qt.Unchecked)
    assert not is_checked(Qt.PartiallyChecked)
    assert is_checked(2)
    assert not is_checked(0)
    assert not is_checked(None)


def test_parse_bool_accepts_stored_representations():
    """Stored feature values may be bools, numpy bools, ints or text."""
    assert parse_bool(True) is True
    assert parse_bool(np.bool_(True)) is True
    assert parse_bool(False) is False
    assert parse_bool(None) is False
    assert parse_bool(0) is False
    assert parse_bool(3) is True
    assert parse_bool("true") is True
    assert parse_bool("nonsense") is False


def test_only_annotation_columns_are_editable(annotation_model):
    model = annotation_model
    bool_index = model.index(0, _column_index(model, "Checked"))
    int_index = model.index(0, _column_index(model, "Score"))
    plain_index = model.index(0, _column_index(model, "value"))

    assert bool(model.flags(bool_index) & Qt.ItemIsUserCheckable)
    assert not bool(model.flags(bool_index) & Qt.ItemIsEditable)

    assert bool(model.flags(int_index) & Qt.ItemIsEditable)
    assert not bool(model.flags(int_index) & Qt.ItemIsUserCheckable)

    assert not bool(model.flags(plain_index) & Qt.ItemIsEditable)
    assert not bool(model.flags(plain_index) & Qt.ItemIsUserCheckable)


def test_bool_column_shows_check_box_without_text(annotation_model):
    model = annotation_model
    col = _column_index(model, "Checked")
    unchecked = model.index(0, col)
    checked = model.index(1, col)

    # the check box carries the value, so no redundant text is displayed
    assert model.data(unchecked, Qt.DisplayRole) == ""
    assert not is_checked(model.data(unchecked, Qt.CheckStateRole))
    assert is_checked(model.data(checked, Qt.CheckStateRole))


def test_toggling_check_box_updates_model_and_announces_edit(annotation_model, qtbot):
    model = annotation_model
    index = model.index(0, _column_index(model, "Checked"))

    with qtbot.waitSignal(model.annotation_edited, timeout=1000) as blocker:
        assert model.setData(index, Qt.Checked, Qt.CheckStateRole) is True

    assert blocker.args == [1, "checked", True]
    assert is_checked(model.data(index, Qt.CheckStateRole))

    # and back again
    assert model.setData(index, Qt.Unchecked, Qt.CheckStateRole) is True
    assert not is_checked(model.data(index, Qt.CheckStateRole))


def test_editing_int_column_updates_model_and_announces_edit(annotation_model, qtbot):
    model = annotation_model
    index = model.index(0, _column_index(model, "Score"))

    with qtbot.waitSignal(model.annotation_edited, timeout=1000) as blocker:
        assert model.setData(index, 42, Qt.EditRole) is True

    assert blocker.args == [1, "score", 42]
    assert model.data(index, Qt.EditRole) == 42
    assert model.data(index, Qt.DisplayRole) == "42"


def test_invalid_and_read_only_edits_are_rejected(annotation_model):
    model = annotation_model
    bool_index = model.index(0, _column_index(model, "Checked"))
    int_index = model.index(0, _column_index(model, "Score"))
    plain_index = model.index(0, _column_index(model, "value"))

    # garbage never reaches the tracks
    assert model.setData(int_index, "not a number", Qt.EditRole) is False

    # each column type only accepts its own role
    assert model.setData(bool_index, 1, Qt.EditRole) is False
    assert model.setData(int_index, Qt.Checked, Qt.CheckStateRole) is False

    # regular columns stay read only
    assert model.setData(plain_index, 1, Qt.EditRole) is False
    assert model.data(plain_index, Qt.DisplayRole) == "10"


def test_edit_works_on_read_only_numpy_column(annotation_model):
    """track_df can hand out read-only views, so edits must copy on write."""
    model = TrackTableModel()
    stored = np.array([False, False])
    stored.flags.writeable = False
    model.set_table(
        {"ID": np.array([7, 8]), "Checked": stored},
        None,
        {"Checked": BOOL_SPEC},
    )
    index = model.index(1, _column_index(model, "Checked"))

    assert model.setData(index, Qt.Checked, Qt.CheckStateRole) is True
    assert is_checked(model.data(index, Qt.CheckStateRole))
    assert not stored[1]  # the original read-only array is untouched


def test_int_column_uses_spin_box_editor(annotation_model, qtbot):
    """Integer annotations are edited with a spin box, bools are not."""
    parent = QWidget()
    qtbot.addWidget(parent)
    delegate = AnnotationDelegate(parent)
    option = QStyleOptionViewItem()

    int_index = annotation_model.index(0, _column_index(annotation_model, "Score"))
    bool_index = annotation_model.index(0, _column_index(annotation_model, "Checked"))

    editor = delegate.createEditor(parent, option, int_index)
    assert isinstance(editor, QSpinBox)

    delegate.setEditorData(editor, int_index)
    assert editor.value() == 0

    editor.setValue(13)
    delegate.setModelData(editor, annotation_model, int_index)
    assert annotation_model.data(int_index, Qt.EditRole) == 13

    assert not isinstance(delegate.createEditor(parent, option, bool_index), QSpinBox)


@pytest.mark.parametrize(
    ("value_type", "default_value", "edited_value"),
    [("bool", False, True), ("int", 0, 42), ("str", "", "needs review")],
)
def test_annotation_column_round_trips_to_tracks(
    colored_table_widget, value_type, default_value, edited_value
):
    """Creating a column and editing a cell must persist on the tracks."""
    widget, tracks_viewer = colored_table_widget
    tracks = tracks_viewer.tracks
    name = f"manual_{value_type}"

    widget._create_manual_annotation_column(name, value_type, default_value)

    assert name in tracks.features
    assert widget._is_manual_annotation_column(name)

    model = widget._table_widget.model()
    index = model.index(0, _column_index(model, name))
    node_id = model.node_id(0)
    assert node_id is not None

    if value_type == "bool":
        assert model.setData(index, Qt.Checked, Qt.CheckStateRole) is True
    else:
        assert model.setData(index, edited_value, Qt.EditRole) is True

    stored = _graph(tracks).nodes[int(node_id)][name]
    if value_type == "bool":
        assert parse_bool(stored) is True
    elif value_type == "int":
        assert int(stored) == edited_value
    else:
        assert stored == edited_value

    # the edit must not leave the widget stuck in its syncing guard
    assert widget._syncing is False


def test_str_annotation_column_is_editable_text(annotation_model):
    """A str annotation is a free text cell: editable, no check box, shown as is."""
    model = annotation_model
    index = model.index(1, _column_index(model, "Comment"))

    assert bool(model.flags(index) & Qt.ItemIsEditable)
    assert not bool(model.flags(index) & Qt.ItemIsUserCheckable)
    assert model.data(index, Qt.DisplayRole) == "second"
    assert model.data(index, Qt.EditRole) == "second"
    # a comment does not always fit the cell, so it is also served as a tooltip
    assert model.data(index, Qt.ToolTipRole) == "second"
    # text columns only accept text edits, not check state changes
    assert model.setData(index, Qt.Checked, Qt.CheckStateRole) is False


def test_str_annotation_edit_updates_model_and_announces_edit(annotation_model, qtbot):
    model = annotation_model
    index = model.index(0, _column_index(model, "Comment"))

    with qtbot.waitSignal(model.annotation_edited, timeout=1000) as blocker:
        assert model.setData(index, "Zellteilung \u00e4\u00f6\u00fc", Qt.EditRole)

    assert blocker.args == [1, "comment", "Zellteilung \u00e4\u00f6\u00fc"]
    assert model.data(index, Qt.DisplayRole) == "Zellteilung \u00e4\u00f6\u00fc"

    # clearing the comment is an edit too
    assert model.setData(index, "", Qt.EditRole) is True
    assert model.data(index, Qt.DisplayRole) == ""


def test_str_annotation_longer_than_fixed_width_column_is_not_truncated(
    annotation_model,
):
    """The numpy column may be '<U6'; an edit must not be cut to that width."""
    model = annotation_model
    index = model.index(0, _column_index(model, "Comment"))
    text = "a much longer comment than the column was created with"

    assert model.setData(index, text, Qt.EditRole) is True
    assert model.data(index, Qt.EditRole) == text


def test_str_annotation_is_capped_at_max_comment_chars(annotation_model, qtbot):
    """Exactly 150 characters are kept, anything beyond is dropped."""
    assert MAX_COMMENT_CHARS == 150
    model = annotation_model
    index = model.index(2, _column_index(model, "Comment"))

    at_limit = "a" * MAX_COMMENT_CHARS
    assert model.setData(index, at_limit, Qt.EditRole) is True
    assert model.data(index, Qt.EditRole) == at_limit

    over_limit = "b" * (MAX_COMMENT_CHARS + 25)
    with qtbot.waitSignal(model.annotation_edited, timeout=1000) as blocker:
        assert model.setData(index, over_limit, Qt.EditRole) is True
    assert blocker.args == [3, "comment", "b" * MAX_COMMENT_CHARS]
    assert model.data(index, Qt.EditRole) == "b" * MAX_COMMENT_CHARS


def test_plain_column_rejects_text_edit(annotation_model):
    """Text edits only reach manual str columns; plain columns stay read only."""
    model = annotation_model
    plain_index = model.index(0, _column_index(model, "value"))
    assert model.setData(plain_index, "text", Qt.EditRole) is False


def test_str_column_uses_line_edit_limited_to_max_comment_chars(
    annotation_model, qtbot
):
    """Text annotations are edited in a line edit that stops at the cap."""
    parent = QWidget()
    qtbot.addWidget(parent)
    delegate = AnnotationDelegate(parent)
    option = QStyleOptionViewItem()
    index = annotation_model.index(1, _column_index(annotation_model, "Comment"))

    editor = delegate.createEditor(parent, option, index)
    assert isinstance(editor, QLineEdit)
    assert editor.maxLength() == MAX_COMMENT_CHARS

    delegate.setEditorData(editor, index)
    assert editor.text() == "second"

    editor.setText("edited")
    delegate.setModelData(editor, annotation_model, index)
    assert annotation_model.data(index, Qt.EditRole) == "edited"

    # typing past the cap is cut by the editor itself
    editor.clear()
    editor.insert("c" * (MAX_COMMENT_CHARS + 10))
    assert len(editor.text()) == MAX_COMMENT_CHARS

    # the other column types keep their own editors
    int_index = annotation_model.index(0, _column_index(annotation_model, "Score"))
    assert not isinstance(delegate.createEditor(parent, option, int_index), QLineEdit)


def test_str_annotation_column_keeps_default_and_cap_on_graph(colored_table_widget):
    """A str column created with a default stores it on every node, and an
    over long edit is capped before it reaches the graph."""
    widget, tracks_viewer = colored_table_widget
    tracks = tracks_viewer.tracks
    widget._create_manual_annotation_column("note", "str", "todo")

    graph = _graph(tracks)
    assert all(graph.nodes[int(n)]["note"] == "todo" for n in graph.node_ids())

    model = widget._table_widget.model()
    index = model.index(0, _column_index(model, "note"))
    node_id = int(model.node_id(0))
    assert model.setData(index, "d" * (MAX_COMMENT_CHARS + 1), Qt.EditRole) is True
    assert graph.nodes[node_id]["note"] == "d" * MAX_COMMENT_CHARS


def test_pipeline_text_feature_is_shown_read_only(colored_table_widget):
    """A str feature that is no manual annotation (e.g. membrane QC) is listed."""
    widget, tracks_viewer = colored_table_widget
    tracks = tracks_viewer.tracks
    nodes = [int(n) for n in tracks.graph.node_ids()]
    tracks.add_feature(
        "membrane_qc",
        {
            "feature_type": "node",
            "value_type": "str",
            "num_values": 1,
            "display_name": "Membrane QC",
            "default_value": "",
        },
    )
    tracks._set_nodes_attr(nodes, "membrane_qc", ["dividing"] * len(nodes))
    tracks_viewer.update_track_df(initialization=False, refresh_view=False)

    widget.update_data()

    model = widget._table_widget.model()
    col = _column_index(model, "Membrane QC")
    index = model.index(0, col)
    assert model.data(index, Qt.DisplayRole) == "dividing"
    assert not model.flags(index) & Qt.ItemIsEditable


# ------------------------------------------------------------ update_values


@pytest.fixture
def values_table(colored_table_widget):
    """The Table with known columns: a float, an int, a bool and a text column."""
    widget, _ = colored_table_widget
    df = pd.DataFrame(
        {
            "node_id": [1, 2, 3, 4],
            "score": [0.5, 1.5, 2.5, 3.5],
            "count": [1, 2, 3, 4],
            "flag": [False, False, True, False],
            "note": ["a", "bb", "", "c"],
        }
    )
    widget.set_data(df)
    return widget


def _display(widget, node: int, column: str):
    model = widget._model
    col = _column_index(model, column)
    return model.data(model.index(widget._id_to_row[node], col), Qt.DisplayRole)


def test_update_values_changes_cells(values_table, qtbot):
    widget = values_table
    model = widget._model
    col = _column_index(model, "score")

    with qtbot.waitSignal(model.dataChanged) as blocker:
        assert widget.update_values("score", [3, 2], [7.25, 9.0]) is True

    assert widget._table["score"].tolist() == [0.5, 9.0, 7.25, 3.5]
    assert _display(widget, 3, "score") == model._format(7.25)
    assert _display(widget, 2, "score") == "9"
    # one signal for the rows changed, in that column only
    top_left, bottom_right = blocker.args[:2]
    assert (top_left.row(), top_left.column()) == (1, col)
    assert (bottom_right.row(), bottom_right.column()) == (2, col)
    # the other columns are untouched
    assert widget._table["count"].tolist() == [1, 2, 3, 4]


def test_update_values_keeps_dtype(values_table):
    widget = values_table
    assert widget.update_values("count", np.array([1]), np.array([10.0]))
    assert widget._table["count"].dtype.kind == "i"
    assert widget._table["count"].tolist() == [10, 2, 3, 4]
    assert widget.update_values("flag", [1, 3], [True, False])
    assert widget._table["flag"].tolist() == [True, False, False, False]
    assert widget._table["flag"].dtype == bool
    assert _display(widget, 1, "flag") == widget._model._format(True)


def test_update_values_unknown_column(values_table, qtbot):
    widget = values_table
    with qtbot.assertNotEmitted(widget._model.dataChanged):
        assert widget.update_values("no such column", [1], [1.0]) is False


def test_update_values_skips_nodes_not_in_table(values_table, qtbot):
    widget = values_table
    with qtbot.assertNotEmitted(widget._model.dataChanged):
        assert widget.update_values("score", [99, 100], [1.0, 2.0]) is True
        assert widget.update_values("score", [], []) is True
    assert widget.update_values("score", [99, 4], [1.0, 2.0]) is True
    assert widget._table["score"].tolist() == [0.5, 1.5, 2.5, 2.0]


@pytest.mark.parametrize("dtype", ["U", "S"])
def test_update_values_does_not_truncate_strings(values_table, dtype):
    widget = values_table
    # a fixed width string column (2 characters)
    widget._table["note"] = np.array(["a", "bb", "", "c"], dtype=dtype)
    long_note = "a much longer note than before"

    assert widget.update_values("note", [2], [long_note])

    assert widget._table["note"][1] == long_note
    assert _display(widget, 2, "note") == long_note
    # the model sees the same column
    assert widget._model._table["note"] is widget._table["note"]


def test_update_values_read_only_column(values_table):
    widget = values_table
    widget._table["score"].flags.writeable = False
    assert widget.update_values("score", [1], [4.0])
    assert widget._table["score"][0] == 4.0
    assert widget._model._table["score"] is widget._table["score"]
