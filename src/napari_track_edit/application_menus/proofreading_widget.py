"""The Proofreading tab: the next link to look at, and the review actions.

Scoring and settings are in the shared ProofreadingSession (the Proofreading settings
tab changes them). This tab lists the links whose chosen score is at least a
threshold, grouped per track (per pair of tracks for swaps), and shows one item at a
time: the next one to fix. The full list can be shown too.

The item to fix is shown as small pictures, one per problem and one row per link
(application_menus.problem_icons draws them, proofreading.problems finds the problems):
what is wrong is seen at a glance, e.g. a size that flickers up and down over three
links, which a line of numbers per link hides. Each icon has a caption above it and
the real quantity (with its z-score) under it; notable and bad icons have a thin
frame in their colour, the score that put the item on the list a thick one; scores
in their normal range are left out. "?" opens the legend of the icons
(application_menus.problem_legend). "Details" shows every
number of every link as text (to read exactly and copy) and the normal scores' icons
too. The icons of an item are built once when it is shown, not on every status
refresh (see _show_problems).

For an item: fix it with the normal editing tools (its status becomes "link changed"
when one of its links no longer exists in the graph, so undo and redo need no
bookkeeping), or press "Links correct" when it is right (qc_reviewed), or skip it.
A "Possible missed divisions" item whose source got a second child is "division
added". Node-level items (a track start or end, a segment of one node) have no
links: a start or end is "linked" once the start got a parent or the end a child
(see lifecycle.still_open), a segment of one node "link changed" once its node's
number of parents or children differs from when it was listed; "node deleted" when
the node is gone. "Node correct" marks the start (qc_start_reviewed), the end
(qc_end_reviewed) or the node (qc_node_reviewed) reviewed, never the incoming link.

An item of a division list ("Suspicious divisions", "Daughters too close",
"Daughter sizes vs mother", "Short division cascades") is also "reviewed" when all
its divisions are confirmed as a whole (qc_division_reviewed on the mother, and every
current daughter still qc_reviewed); "Links correct" on such an item sets the
mother's flag too (see review.DIVISION_LISTS).

"Mark the selected nodes" sets the same flags on nodes selected in any view (the
napari layers, the Lineage View, the Table), each only on the nodes it applies to
(proofreading.marks): "Incoming link reviewed" (qc_reviewed), "Biologically
interesting" (qc_interesting), "Start reviewed" (nodes without a parent), "End
reviewed" (nodes without children), "Node reviewed" (any node: its segmentation
and size are right) and "Division reviewed" (a dividing node, or a daughter: its
mother's division; the mother gets qc_division_reviewed and every daughter
qc_reviewed; it counts while all current daughters stay reviewed). Each toggles: when
all its nodes are marked already it unmarks them. The four node-level buttons are
greyed out, with the reason in their tooltip, while they apply to none of the
selected nodes ("Node reviewed" only when nothing is selected) (checked shortly after each change of the selection or the tracks,
for the selected nodes and their neighbours only).

Only the frames to proofread are listed (set in the Proofreading settings tab, shown
here; see review.review_items for which items count as inside).
"""

from __future__ import annotations

import contextlib
import html

import napari
import numpy as np
from qtpy.QtCore import QAbstractTableModel, QEvent, QModelIndex, Qt, QTimer
from qtpy.QtGui import QPalette
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QTableView,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from napari_track_edit.application_menus.problem_icons import (
    CAPTION_HEIGHT,
    ProblemIcon,
    problem_pixmap,
)
from napari_track_edit.application_menus.proofreading_session import (
    LIST_KEYS,
    SCORE_INFO,
    ProofreadingSession,
)
from napari_track_edit.proofreading import ReviewItem, review_items
from napari_track_edit.proofreading.divisions import (
    DIV_SEP_MAX,
    DIV_SEP_MIN,
    DIV_SIZE_SUM,
    SKIP,
)
from napari_track_edit.proofreading.lifecycle import still_open
from napari_track_edit.proofreading.marks import (
    DIVISION,
    END,
    KINDS,
    NODE,
    START,
    MarkPlan,
    apply_marks,
    confirmed_divisions,
    is_marked,
    mark_text,
    nothing_text,
    plan_all,
    plan_marks,
)
from napari_track_edit.proofreading.problems import ProblemContext, ProblemRow
from napari_track_edit.proofreading.review import (
    END_KIND,
    MISSED_DIVISION,
    REVIEW_KEYS,
    START_KIND,
)
from napari_track_edit.proofreading.scores import (
    AMBIGUITY,
    REL_STEP,
    REL_STEP_Z,
    SIZE_RATIO,
    SIZE_Z,
    STEP,
    STEP_Z,
    SWAP,
    TRACK_SIZE,
)
from napari_track_edit.proofreading.storage import (
    DIVISION_REVIEWED,
    INTERESTING,
    REVIEWED,
    current_links,
    ensure_features,
    existing_links,
    existing_nodes,
    node_values,
    set_nodes,
    snapshot_around,
)

COLUMNS = ["Score", "Score type", "Frames", "Track(s)", "Status"]
_SCORE, _FEATURE, _FRAMES, _TRACK, _STATUS = range(len(COLUMNS))

#: Status shown for an item: a link of it was changed, all its links reviewed, or "".
CHANGED_STATUS = "link changed"
REVIEWED_STATUS = "reviewed"
#: Status of a node-level item whose start got a parent or end a child, and of one
#: whose node was deleted. A segment of one node whose links changed: CHANGED_STATUS.
LINKED_STATUS = "linked"
DELETED_STATUS = "node deleted"
#: Status of a "Possible missed divisions" item whose source has two or more
#: children now (the missed division was added).
DIVISION_ADDED_STATUS = "division added"

#: Labels of the "correct" button for link items and for node-level items.
LINKS_CORRECT = "Links correct ✓ — next"
NODE_CORRECT = "Node correct ✓ — next"

#: Links of an item shown with their values in the panel, at most.
PANEL_LINKS = 8

#: Width of a row's label (the link and its frames) in the panel, in pixels.
ROW_LABEL_WIDTH = 96

#: Wait this long (ms) after the last change of the threshold box before listing.
THRESHOLD_DELAY = 300

#: What the selection buttons mark, for the status line.
MARK_NAMES = {
    REVIEWED: "reviewed (qc_reviewed)",
    INTERESTING: "biologically interesting (qc_interesting)",
}

#: The node-level mark buttons: label and tooltip per kind (proofreading.marks).
MARK_BUTTONS: dict[str, tuple[str, str]] = {
    START: (
        "Start reviewed",
        (
            "Confirm the selected track starts (nodes without a parent) as real starts "
            "(qc_start_reviewed), as 'Node correct' does for a start of 'Track starts "
            "and ends'; or unmark them if all are marked already. Selected nodes with a "
            "parent are skipped."
        ),
    ),
    END: (
        "End reviewed",
        (
            "Confirm the selected track ends (nodes without children) as real ends "
            "(qc_end_reviewed), as 'Node correct' does for an end of 'Track starts and "
            "ends'; or unmark them if all are marked already. Selected nodes with "
            "children are skipped."
        ),
    ),
    NODE: (
        "Node reviewed",
        (
            "Confirm the selected nodes themselves: their segmentation and size are "
            "right (qc_node_reviewed), whatever their links; or unmark them if all are "
            "marked already. 'Node correct' sets it for a 'Segment size' item of one "
            "node, and the comparison counts these nodes as not resegmented, split or "
            "merged (a reliable negative)."
        ),
    ),
    DIVISION: (
        "Division reviewed",
        (
            "Confirm the selected divisions as a whole (the mother and all its "
            "daughters, also their number): select the dividing node or a daughter (a "
            "daughter that divides itself stands for its own division). Sets "
            "qc_division_reviewed on the mother and qc_reviewed on every daughter (the "
            "mother→daughter links), so the division lists and the link lists count it "
            "as reviewed and the comparison and tuning as a reliable negative. The "
            "mark counts only while every current daughter has qc_reviewed: a daughter "
            "added or relinked later opens the division again. If all selected "
            "divisions are marked already, unmarks both, also a daughter's qc_reviewed "
            "set before on its own."
        ),
    ),
}

#: Why a node-level mark button is greyed out, per kind: none of the selected nodes
#: is one of these.
MARK_TARGETS = {
    START: "a track start (a node without a parent)",
    END: "a track end (a node without children)",
    NODE: "a node",  # never: it applies to every selected node
    DIVISION: "a dividing node or a daughter",
}

#: Selections larger than this are not checked when they change (the buttons stay
#: enabled; pressing one checks which nodes it applies to).
MARK_CHECK_LIMIT = 1000

NO_TRACKS_TIP = "Load tracks first."
NOTHING_SELECTED_TIP = (
    "Select nodes first: click them in the napari layers, the Lineage View or the "
    "Table."
)

#: The panel's text when nothing is listed.
NOTHING_LISTED = (
    "Nothing at or above this threshold. Lower it, or list by another score."
)


class ReviewModel(QAbstractTableModel):
    """The review items as a lazy table: only the shown rows are drawn."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.items: list[ReviewItem] = []
        self.status: list[str] = []
        #: The tooltip of a score key (the widget gives the session's, which follows
        #: the settings).
        self.tooltip_of = lambda key: SCORE_INFO[key].full_tooltip

    def set_items(self, items: list[ReviewItem]) -> None:  # noqa: D102
        self.beginResetModel()
        self.items = list(items)
        self.status = [""] * len(self.items)
        self._apply_sort()
        self.endResetModel()

    _sort_column = _SCORE
    _sort_order = Qt.DescendingOrder

    def _key(self, row: int):
        item = self.items[row]
        column = self._sort_column
        if column == _SCORE:
            return item.severity  # worst first when descending, also for "below"
        if column == _FEATURE:
            return item.feature
        if column == _FRAMES:
            return item.time_range
        if column == _TRACK:
            return item.track_id
        return self.status[row]

    def _apply_sort(self) -> list[int]:
        """Sort the rows; returns the old row of each new row."""
        order = sorted(
            range(len(self.items)),
            key=self._key,
            reverse=self._sort_order == Qt.DescendingOrder,
        )
        self.items = [self.items[i] for i in order]
        self.status = [self.status[i] for i in order]
        return order

    def sort(self, column: int, order=Qt.AscendingOrder) -> None:
        """Sort the rows (called by the view when a header is clicked).

        The selection follows its item to the item's new row (persistent indexes).
        """
        self.layoutAboutToBeChanged.emit()
        self._sort_column, self._sort_order = column, order
        old_rows = self._apply_sort()
        new_row = {old: new for new, old in enumerate(old_rows)}
        persistent = self.persistentIndexList()
        self.changePersistentIndexList(
            persistent,
            [
                self.index(new_row[index.row()], index.column())
                if index.isValid() and index.row() in new_row
                else QModelIndex()
                for index in persistent
            ],
        )
        self.layoutChanged.emit()

    def set_status(self, status: list[str]) -> None:
        changed = [
            i
            for i, (a, b) in enumerate(zip(self.status, status, strict=True))
            if a != b
        ]
        self.status = list(status)
        if changed:
            self.dataChanged.emit(
                self.index(min(changed), _STATUS), self.index(max(changed), _STATUS)
            )

    def rowCount(self, parent=QModelIndex()) -> int:  # noqa: B008
        return 0 if parent.isValid() else len(self.items)

    def columnCount(self, parent=QModelIndex()) -> int:  # noqa: B008
        return 0 if parent.isValid() else len(COLUMNS)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal:
            return COLUMNS[section]
        return None

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        item = self.items[index.row()]
        column = index.column()
        if role == Qt.DisplayRole:
            if column == _SCORE:
                return f"{item.score:.2f}"
            if column == _FEATURE:
                info = SCORE_INFO.get(item.feature)
                return info.label if info else item.feature
            if column == _FRAMES:
                t0, t1 = item.time_range
                return f"{t0}–{t1}"
            if column == _TRACK:
                return " & ".join(str(t) for t in item.track_ids)
            if column == _STATUS:
                return self.status[index.row()]
        if role == Qt.ToolTipRole:
            if column == _FEATURE and item.feature in SCORE_INFO:
                return self.tooltip_of(item.feature)
            if not item.links:
                return item.note or f"node {item.node}"
            links = f"{len(item.links)} link(s): " + ", ".join(
                f"{s}→{t}" for s, t in item.links
            )
            # the reason first, where the list gives one
            return f"{item.note}\n{links}" if item.note else links
        return None


class ProofreadingWidget(QWidget):
    """List the links to look at and step through them, one at a time."""

    def __init__(self, viewer: napari.Viewer):
        super().__init__()
        self.viewer = viewer
        self.session = ProofreadingSession.get_instance(viewer)
        self.tracks_viewer = self.session.tracks_viewer

        self._status_pending = False
        self._closed = False  # set by cleanup: the dock is going
        self._row_at_press: int | None = None
        self._quiet_selection = False  # True while the list re-selects an item
        #: The undo position (_history_position) at which each item (by its units)
        #: was first listed since the list was last built from scratch. A done item
        #: listed after an edit that has been undone since is not kept (see
        #: update_review_list): e.g. the ends an unrelated deleted link made, which
        #: its undo closed again.
        self._listed_at: dict[tuple, int] = {}
        self._threshold_timer = QTimer(self)
        self._threshold_timer.setSingleShot(True)
        self._threshold_timer.setInterval(THRESHOLD_DELAY)
        self._threshold_timer.timeout.connect(self._on_threshold_edited)

        layout = QVBoxLayout()
        layout.addWidget(self._make_scoring())
        layout.addWidget(self._make_current())
        layout.addWidget(self._make_list())
        # the mark buttons follow the selection and the tracks (after a change
        # settles: once per burst, see _schedule_mark_update)
        self._marks_pending = False
        layout.addWidget(self._make_selection_box())
        self.setLayout(layout)

        session = self.session
        session.progress.connect(self._on_progress)
        session.message.connect(self.status.setText)
        session.running_changed.connect(self._on_running_changed)
        session.scores_changed.connect(self._on_scores_changed)
        session.thresholds_changed.connect(self._sync_threshold)
        session.review_settings_changed.connect(self._on_review_settings_changed)
        session.settings_changed.connect(self._update_tooltips)
        session.frame_window_changed.connect(self._on_frame_window_changed)
        session.defaults_applied.connect(self._on_defaults_applied)
        # (also checks the mark buttons: one psygnal connection per signal)
        self.tracks_viewer.tracks_updated.connect(self._on_tracks_updated)
        self.tracks_viewer.node_selection_updated.connect(self._schedule_mark_update)
        self.update_mark_buttons()
        # a tab opened again shows the session's state
        self._on_running_changed(session.running)
        self._update_window_label()
        if session.scores is not None:
            self._on_scores_changed(False)
        self._update_current()

    # ---------------------------------------------------------------- layout

    def _make_scoring(self) -> QWidget:
        box = QGroupBox("Scoring")
        layout = QVBoxLayout()

        pick_row = QHBoxLayout()
        self.review_by = QComboBox()
        for key in LIST_KEYS:
            self.review_by.addItem(SCORE_INFO[key].label, key)
        self._update_tooltips()
        self.review_by.setToolTip(
            "The score to list the links by. All scores are computed for every link; "
            "the Proofreading settings tab shows their distributions."
        )
        self.review_by.currentIndexChanged.connect(self._on_review_by_changed)
        self.threshold_label = QLabel("at least")
        self.threshold = QDoubleSpinBox()
        self._set_threshold_box(self.session.thresholds[self.review_by.currentData()])
        self.threshold.setToolTip(
            "List the links whose chosen score is on its suspicious side of this: at "
            "least it, below it, or |value| at least it (see the score's tooltip)."
        )
        # list shortly after the value changes, at once when editing is finished
        self.threshold.valueChanged.connect(self._threshold_timer.start)
        self.threshold.editingFinished.connect(self._on_threshold_edited)
        pick_row.addWidget(QLabel("List by"))
        pick_row.addWidget(self.review_by, stretch=1)
        pick_row.addWidget(self.threshold_label)
        pick_row.addWidget(self.threshold)
        layout.addLayout(pick_row)
        self.window_label = QLabel("")
        self.window_label.setToolTip(
            "Only items in these frames are listed (an item with a link whose target "
            "frame is inside; a start, end or segment of one node by its node's "
            "frame). Set them in the Proofreading settings tab; they are saved with "
            "the tracks."
        )
        layout.addWidget(self.window_label)

        buttons = QHBoxLayout()
        self.run_button = QPushButton("Score all links")
        self.run_button.setToolTip(
            "Score every link and store the scores: as edge attributes, and on the "
            "links' target nodes (qc_in_*), only for each node's original link "
            "(qc_parent0): links you have changed or added keep the values of the "
            "original link, or none. The first time, every node's parent is recorded "
            "(qc_parent0)."
        )
        self.run_button.clicked.connect(lambda: self.session.run())
        self.stop_button = QPushButton("Stop")
        self.stop_button.setToolTip(
            "Stop the scoring. Scores from an earlier scoring of these tracks are kept."
        )
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.session.stop)
        buttons.addWidget(self.run_button)
        buttons.addWidget(self.stop_button)
        layout.addLayout(buttons)

        self.live = QCheckBox("Update the scores after each edit")
        self.live.setChecked(self.session.live)
        self.live.setToolTip(
            "After you change the tracks (also undo and redo), score all links again "
            "in the background: correcting a link changes the scores of the links it "
            "is compared with. The list and the links' edge attributes are updated; "
            "the nodes' qc_in_* keep the values of the last 'Score all links'."
        )
        self.live.toggled.connect(self._on_live_toggled)
        layout.addWidget(self.live)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        box.setLayout(layout)
        return box

    def _make_current(self) -> QWidget:
        box = QGroupBox("Next to fix")
        layout = QVBoxLayout()
        self.position_label = QLabel("Score the links to start.")
        self.position_label.setWordWrap(True)
        layout.addWidget(self.position_label)
        self.item_label = QLabel("")
        self.item_label.setWordWrap(True)
        self.item_label.setTextFormat(Qt.RichText)
        layout.addWidget(self.item_label)

        # one row of problem icons per link (and one for the item as a whole)
        self.problems_box = QWidget()
        self.problems_layout = QVBoxLayout()
        self.problems_layout.setContentsMargins(0, 0, 0, 0)
        self.problems_layout.setSpacing(2)
        self.problems_box.setLayout(self.problems_layout)
        layout.addWidget(self.problems_box)
        #: The rows shown for the selected item (with all their problems) and the
        #: icons shown (ProblemIcon), for the panel and its tests.
        self.problem_rows: list[ProblemRow] = []
        self.icon_labels: list[ProblemIcon] = []
        self._problems_key = None
        self._context_key = None
        self._context: ProblemContext | None = None
        self._hints: list[str] = []

        self.details = QCheckBox("Details")
        self.details.setToolTip(
            "Show every score of the item's links as text (exact numbers, can be "
            "selected and copied), and also the icons of the scores in their normal "
            "range (grey)."
        )
        self.details.toggled.connect(self._on_details_toggled)
        details_row = QHBoxLayout()
        details_row.addWidget(self.details)
        self.legend_button = QToolButton()
        self.legend_button.setText("?")
        self.legend_button.setToolTip("What do the icons mean?")
        self.legend_button.setAccessibleName("What do the icons mean?")
        self.legend_button.clicked.connect(self.open_legend)
        details_row.addWidget(self.legend_button)
        details_row.addStretch(1)
        layout.addLayout(details_row)
        self.details_label = QLabel("")
        self.details_label.setWordWrap(True)
        self.details_label.setTextFormat(Qt.PlainText)
        self.details_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.details_label.setVisible(False)
        layout.addWidget(self.details_label)

        row = QHBoxLayout()
        self.previous_button = QPushButton("◀ Previous")
        self.previous_button.setToolTip("Go to the previous open item.")
        self.previous_button.clicked.connect(lambda: self.go_to_next(forward=False))
        self.show_button = QPushButton("Show")
        self.show_button.setToolTip(
            "Select the item's nodes and centre the view on it."
        )
        self.show_button.clicked.connect(self.show_current)
        self.skip_button = QPushButton("Skip ▶")
        self.skip_button.setToolTip(
            "Go to the next open item without marking this one."
        )
        self.skip_button.clicked.connect(lambda: self.go_to_next(forward=True))
        row.addWidget(self.previous_button)
        row.addWidget(self.show_button)
        row.addWidget(self.skip_button)
        layout.addLayout(row)
        self.correct_button = QPushButton(LINKS_CORRECT)
        self.correct_button.setToolTip(
            "The item's links are correct: mark them reviewed (qc_reviewed) and go to "
            "the next open item. Links you changed count as wrong on their own. For "
            "a track start or end, or a segment of one node: the node is correct "
            "(qc_start_reviewed, qc_end_reviewed or qc_node_reviewed)."
        )
        self.correct_button.clicked.connect(self.links_correct_and_next)
        layout.addWidget(self.correct_button)
        box.setLayout(layout)
        return box

    def _make_list(self) -> QWidget:
        box = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        self.show_list = QCheckBox("Show the full list")
        self.show_list.setChecked(False)
        layout.addWidget(self.show_list)

        self.model = ReviewModel(self)
        self.model.tooltip_of = self.session.score_tooltip
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(_SCORE, Qt.DescendingOrder)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.selectionModel().selectionChanged.connect(self._on_row_selected)
        # sorting moves the selected item to another row: show where it is now
        self.model.layoutChanged.connect(self._update_current)
        self.table.clicked.connect(self._on_row_clicked)
        self.table.viewport().installEventFilter(self)
        self.table.setVisible(False)
        self.show_list.toggled.connect(self.table.setVisible)
        layout.addWidget(self.table)
        box.setLayout(layout)
        return box

    def _make_selection_box(self) -> QWidget:
        box = QGroupBox("Mark the selected nodes")
        grid = QGridLayout()
        grid.setHorizontalSpacing(4)
        grid.setVerticalSpacing(2)
        self.reviewed_button = QPushButton("Incoming link reviewed")
        self.reviewed_button.setToolTip(
            "Mark the incoming links of the selected nodes as reviewed (qc_reviewed), "
            "or unmark them if all are marked already."
        )
        self.reviewed_button.clicked.connect(lambda: self.toggle_selection(REVIEWED))
        self.interesting_button = QPushButton("Biologically interesting")
        self.interesting_button.setToolTip(
            "Mark the selected nodes as biologically interesting (qc_interesting), "
            "or unmark them if all are marked already."
        )
        self.interesting_button.clicked.connect(
            lambda: self.toggle_selection(INTERESTING)
        )
        grid.addWidget(self.reviewed_button, 0, 0)
        grid.addWidget(self.interesting_button, 0, 1)
        #: The node-level mark buttons, per kind (START, END, NODE, DIVISION).
        self.mark_buttons: dict[str, QPushButton] = {}
        for i, kind in enumerate(KINDS):
            label, tooltip = MARK_BUTTONS[kind]
            button = QPushButton(label)
            button.setToolTip(tooltip)
            button.clicked.connect(lambda _=False, k=kind: self.mark_selection(k))
            self.mark_buttons[kind] = button
            grid.addWidget(button, 1 + i // 2, i % 2)
        self.start_reviewed_button = self.mark_buttons[START]
        self.end_reviewed_button = self.mark_buttons[END]
        self.node_reviewed_button = self.mark_buttons[NODE]
        self.division_reviewed_button = self.mark_buttons[DIVISION]
        box.setLayout(grid)
        return box

    # ---------------------------------------------------------------- session

    @property
    def scores(self):
        return self.session.scores

    @property
    def snapshot(self):
        return self.session.snapshot

    @property
    def running(self) -> bool:
        return self.session.running

    def run(self, live: bool = False) -> None:
        """Score the links (see ProofreadingSession.run)."""
        self.session.run(live=live)

    def stop(self) -> None:
        self.session.stop()

    def _on_progress(self, fraction: float) -> None:
        self.progress_bar.setValue(round(100 * fraction))

    def _on_running_changed(self, running: bool) -> None:
        self.run_button.setEnabled(not running)
        self.stop_button.setEnabled(running)

    def _on_scores_changed(self, live: bool) -> None:
        self.update_review_list(keep_progress=live)
        if self._selected_row() is None:
            # show the first open item, without moving the view; also after a live
            # update in which the item shown dropped below the threshold
            self._select_quietly(self._next_open_row(-1, forward=True))
        self._update_current()

    def _update_tooltips(self) -> None:
        """The "List by" tooltips, with the current settings (e.g. the segment-size
        window)."""
        for i in range(self.review_by.count()):
            key = self.review_by.itemData(i)
            self.review_by.setItemData(
                i, self.session.score_tooltip(key), Qt.ToolTipRole
            )

    def _set_threshold_box(self, value: float) -> None:
        """Show a threshold without listing again (no valueChanged), with the unit,
        the comparison, the range, step and decimals of the chosen score (the same
        as in the Proofreading settings tab: ScoreInfo.threshold_spec)."""
        info = SCORE_INFO[self.review_by.currentData()]
        unit = info.unit
        low, high, step, decimals = info.threshold_spec
        self.threshold_label.setText(info.comparison)
        self.threshold_label.setToolTip(info.direction_text)
        self.threshold.blockSignals(True)
        try:
            self.threshold.setDecimals(decimals)
            self.threshold.setRange(low, high)
            self.threshold.setSingleStep(step)
            self.threshold.setSuffix(f" {unit}" if unit and unit != "z" else "")
            self.threshold.setValue(value)
        finally:
            self.threshold.blockSignals(False)

    def _sync_threshold(self) -> None:
        """The threshold changed in the session (e.g. a histogram line was dragged)."""
        value = self.session.thresholds[self.review_by.currentData()]
        if self.threshold.value() != value:
            self._threshold_timer.stop()
            self._set_threshold_box(value)
            self.update_review_list(keep_progress=True)
            self._update_current()

    def _on_review_by_changed(self) -> None:
        self._threshold_timer.stop()
        self._set_threshold_box(self.session.thresholds[self.review_by.currentData()])
        self.update_review_list()
        if self._selected_row() is None:
            self._select_quietly(self._next_open_row(-1, forward=True))
        self._update_current()

    def _on_threshold_edited(self) -> None:
        """List by the threshold in the box (shortly after it changed, or when
        editing is finished)."""
        self._threshold_timer.stop()
        key = self.review_by.currentData()
        before = self.session.thresholds[key]
        # the session tells the settings tab; _sync_threshold then finds the box
        # already showing the value
        self.session.set_threshold(key, self.threshold.value())
        if self.session.thresholds[key] == before:
            return  # unchanged: the list is up to date
        self.update_review_list(keep_progress=True)
        self._update_current()

    def _on_review_settings_changed(self) -> None:
        """A setting of the lists built from several scores changed: list again."""
        self.update_review_list(keep_progress=True)
        self._update_current()

    # ---------------------------------------------------------------- list

    def update_review_list(self, keep_progress: bool = False) -> None:
        """Rebuild the list from the scores (no new scoring needed).

        Args:
            keep_progress: Keep the items already reviewed or changed (so that what
                is done stays visible), and keep the selected item selected without
                moving the view.
        """
        snapshot, scores = self.session.snapshot, self.session.scores
        if snapshot is None or scores is None:
            self.model.set_items([])
            self._update_current()
            return
        key = self.review_by.currentData()
        items = review_items(
            snapshot,
            scores,
            key,
            self.threshold.value(),
            direction=SCORE_INFO[key].direction,
            settings=self.session.review_settings,
            frames=self.session.frame_window,
        )
        selected_links: set = set()
        position = self._history_position()
        if not keep_progress:
            self._listed_at.clear()
        else:
            row = self._selected_row()
            if row is not None:
                selected_links = set(self.model.items[row].units)
            # done items stay, unless the edits made since they were first listed
            # have been undone: then they are not "done" by the user, the undo took
            # away what they were about (reviewed ones always stay)
            done = [
                item
                for item, status in zip(
                    self.model.items, self.model.status, strict=True
                )
                if status
                and (
                    status == REVIEWED_STATUS
                    or self._listed_at.get(item.units, position) <= position
                )
            ]
            # a done item stays; a new item only about links (or the node) of a done
            # item is left out, so that the done item keeps showing its status
            done_links = {unit for item in done for unit in item.units}
            items = [item for item in items if not set(item.units) <= done_links]
            listed = {unit for item in items for unit in item.units}
            items += [item for item in done if not listed & set(item.units)]
        for item in items:
            self._listed_at.setdefault(item.units, position)
        self.model.set_items(items)
        self.refresh_status()
        if selected_links:
            for row, item in enumerate(self.model.items):
                if selected_links & set(item.units):
                    self._select_quietly(row)
                    break
        if self._selected_row() is None:
            # always show the next thing to fix, without moving the view: also when
            # the item shown is no longer listed (threshold, live update)
            self._select_quietly(self._next_open_row(-1, forward=True))

    def _history_position(self) -> int:
        """How many edits of the scored tracks are applied now (funtracks' undo
        pointer: an undo lowers it, a redo or a new edit raises it)."""
        tracks = self.session.run_tracks
        history = getattr(tracks, "action_history", None)
        return int(getattr(history, "_undo_pointer", -1))

    def refresh_status(self) -> None:
        """Status of each item from the graph: "link changed" if one of its links no
        longer exists, "division added" for a "Possible missed divisions" item whose
        source has two or more children now, "reviewed" if all are reviewed, else "".

        A link exists if it is in the current set of links (whatever else links to
        its nodes, e.g. a second parent at a merge). Only the items' target nodes are
        looked up, so this stays fast on big graphs. A node-level item (no links) is
        "node deleted" when its node is gone, "linked" when its start got a parent
        or its end a child (lifecycle.still_open), "link changed" for a segment of
        one node whose degrees changed since it was listed, "reviewed" when its
        start, end or node is (ReviewItem.review_key). An item of a division list
        is "reviewed" also when all its divisions are confirmed: the mother has
        qc_division_reviewed and every current daughter qc_reviewed
        (ReviewItem.divisions, marks.confirmed_divisions).
        """
        self._status_pending = False
        tracks = self.session.run_tracks
        items = self.model.items
        if tracks is None or not items:
            self._update_current()
            return
        # the items' own links, not the targets' original parents: after a
        # re-scoring an item can be about a link the user made
        current = current_links(tracks)
        links = list(dict.fromkeys(link for item in items for link in item.links))
        exists = dict(
            zip(links, existing_links(tracks, links, current).tolist(), strict=True)
        )
        # an item with a missing link is "link changed" anyway; the targets of the
        # existing links exist
        targets = sorted({t for link, ok in exists.items() if ok for t in link[1:]})
        reviewed = {
            REVIEWED: dict(
                zip(targets, node_values(tracks, targets, REVIEWED), strict=True)
            )
        }
        node_state = self._node_item_state(tracks, items, current)
        for kind, key in REVIEW_KEYS.items():
            nodes = sorted(
                {n for (n, k), state in node_state.items() if k == kind and not state}
            )
            reviewed[key] = dict(
                zip(nodes, node_values(tracks, nodes, key), strict=True)
            )
        divided = self._divided_sources(items, current)
        # the mothers of the division-list items whose links all exist: an item
        # is reviewed when all its divisions are confirmed (the mother's flag and
        # every current daughter reviewed, see marks.confirmed_divisions)
        mothers = sorted(
            {
                d
                for item in items
                if item.divisions and all(exists[link] for link in item.links)
                for d in item.divisions
            }
        )
        confirmed = confirmed_divisions(tracks, mothers, current) if mothers else {}
        result = []
        for item in items:
            marks = reviewed[item.review_key]
            if item.is_node_item:
                state = node_state[item.node, item.kind]
                if state:
                    result.append(state)
                elif marks.get(item.node):
                    result.append(REVIEWED_STATUS)
                else:
                    result.append("")
            elif not all(exists[link] for link in item.links):
                result.append(CHANGED_STATUS)
            elif item.feature == MISSED_DIVISION and item.links[0][0] in divided:
                result.append(DIVISION_ADDED_STATUS)
            elif all(marks.get(t) for t in item.targets) or (
                item.divisions and all(confirmed.get(d) for d in item.divisions)
            ):
                result.append(REVIEWED_STATUS)
            else:
                result.append("")
        self.model.set_status(result)
        self._update_current()

    @staticmethod
    def _divided_sources(items, current: np.ndarray) -> set[int]:
        """The sources of the "Possible missed divisions" items that have two or
        more children now."""
        sources = {
            item.links[0][0] for item in items if item.feature == MISSED_DIVISION
        }
        if not sources or len(current) == 0:
            return set()
        hit = current[np.isin(current[:, 0], list(sources)), 0]
        ids, counts = np.unique(hit, return_counts=True)
        return set(ids[counts >= 2].tolist())

    @staticmethod
    def _node_item_state(tracks, items, current) -> dict[tuple[int, str], str]:
        """(node, kind) -> DELETED_STATUS, LINKED_STATUS, CHANGED_STATUS or "" (still
        open) for the node-level items, from the links touching their nodes now."""
        degrees: dict[tuple[int, str], tuple[int, ...]] = {}
        for item in items:
            if item.is_node_item:
                degrees.setdefault((item.node, item.kind), item.degrees)
        if not degrees:
            return {}
        keys = list(degrees)
        nodes = [node for node, _ in keys]
        around = snapshot_around(tracks, nodes, current)
        alive = set(around.node_ids.tolist())
        is_start = still_open(around, nodes, ["start"] * len(nodes))
        is_end = still_open(around, nodes, ["end"] * len(nodes))
        # -1 for deleted nodes (then not used; the snapshot may have no rows at all)
        rows = around.rows_of(nodes)
        found = rows >= 0
        n_parents = np.zeros(len(rows), dtype=np.int64)
        n_children = np.zeros(len(rows), dtype=np.int64)
        n_parents[found] = around.n_parents[rows[found]]
        n_children[found] = around.n_children[rows[found]]
        n_parents, n_children = n_parents.tolist(), n_children.tolist()
        state = {}
        for i, ((node, kind), start, end) in enumerate(
            zip(keys, is_start, is_end, strict=True)
        ):
            if node not in alive:
                state[node, kind] = DELETED_STATUS
            elif kind == START_KIND:
                # open while the start has no parent
                state[node, kind] = "" if start else LINKED_STATUS
            elif kind == END_KIND:
                # open while the end has no child
                state[node, kind] = "" if end else LINKED_STATUS
            else:
                # a segment of one node (its size is the issue): open while its
                # links are as when it was listed (none, if that is not known)
                listed = tuple(degrees[node, kind]) or (0, 0)
                now = (n_parents[i], n_children[i])
                state[node, kind] = "" if now == listed else CHANGED_STATUS
        return state

    def _selected_row(self) -> int | None:
        rows = self.table.selectionModel().selectedRows()
        return rows[0].row() if rows else None

    def item_at(self, row: int) -> ReviewItem:
        """The item shown in a row (rows are kept sorted by the model)."""
        return self.model.items[row]

    def status_at(self, row: int) -> str:
        return self.model.status[row]

    def _select_quietly(self, row: int | None) -> None:
        """Select a row without showing it (the view does not move)."""
        if row is None:
            return
        self._quiet_selection = True
        try:
            self.table.selectRow(row)
        finally:
            self._quiet_selection = False
        self._update_current()

    def _on_row_selected(self, *_args) -> None:
        self._update_current()
        if self._quiet_selection:
            return
        row = self._selected_row()
        if row is not None:
            self.show_item(self.model.items[row])

    def eventFilter(self, obj, event) -> bool:
        """Remember which row was selected when the mouse is pressed on the list."""
        if event.type() == QEvent.MouseButtonPress and obj is self.table.viewport():
            self._row_at_press = self._selected_row()
        return super().eventFilter(obj, event)

    def _on_row_clicked(self, index) -> None:
        # a click that changed the selection was shown by _on_row_selected already;
        # a click on the row that was selected before shows it again
        if index.row() == self._row_at_press:
            self.show_item(self.model.items[index.row()])

    def show_item(self, item: ReviewItem) -> None:
        """Select the item's nodes that still exist and centre the view on it."""
        tracks = self.tracks_viewer.tracks
        if tracks is None or tracks is not self.session.run_tracks:
            return
        nodes = existing_nodes(tracks, item.nodes)
        if not nodes:
            self.status.setText("The nodes of this item have been deleted.")
            return
        self.tracks_viewer.selected_nodes.add_list(nodes, append=False)
        focus = next((t for t in item.targets if t in nodes), nodes[0])
        self.tracks_viewer.center_on_node(focus)

    def show_current(self) -> None:
        """Show the item in the 'Next to fix' panel (or the first open one)."""
        row = self._selected_row()
        if row is None:
            self.go_to_next(forward=True)
        else:
            self.show_item(self.model.items[row])

    def _next_open_row(self, current: int, forward: bool) -> int | None:
        n = self.model.rowCount()
        step = 1 if forward else -1
        for k in range(1, n + 1):
            row = (current + step * k) % n
            if not self.status_at(row):
                return row
        return None

    def go_to_next(self, forward: bool = True) -> None:
        """Select and show the next (or previous) open item, wrapping around."""
        n = self.model.rowCount()
        if n == 0:
            return
        current = self._selected_row()
        if current is None:
            current = -1 if forward else n
        row = self._next_open_row(current, forward)
        if row is None:
            self.status.setText("All items are reviewed or have a changed link.")
            self._update_current()
            return
        if row == self._selected_row():
            self.show_item(self.model.items[row])
        else:
            self.table.selectRow(row)

    def links_correct_and_next(self) -> None:
        """Mark the selected item's links (or, for a node-level item, its start, end
        or node) as reviewed and go to the next item. For an item of a division
        list, its divisions are confirmed as a whole too (qc_division_reviewed on
        the mothers)."""
        row = self._selected_row()
        tracks = self.session.run_tracks
        if row is not None and tracks is not None:
            item = self.model.items[row]
            key = item.review_key
            added = ensure_features(tracks)
            written = {key: set_nodes(tracks, item.review_nodes, key, True)}
            if item.divisions:
                written[DIVISION_REVIEWED] = set_nodes(
                    tracks, item.divisions, DIVISION_REVIEWED, True
                )
            if added:
                self.session.refresh_tables()
            else:
                for written_key, nodes in written.items():
                    self.session.patch_views(nodes, {written_key: True})
            self.refresh_status()
        self.go_to_next(forward=True)

    # ---------------------------------------------------------------- panel

    def _link_values(self, link: tuple[int, int]) -> str:
        """All scores of one link, as a line of text."""
        scores = self.session.scores
        index = None
        if scores is not None:
            # a few links per item: a vectorised search, no index over all links
            edges = scores.edges
            hits = np.flatnonzero((edges[:, 0] == link[0]) & (edges[:, 1] == link[1]))
            index = int(hits[0]) if len(hits) else None
        if scores is None or index is None:
            return f"{link[0]}→{link[1]}: not scored"
        # NaN ("–") for a score these scores lack
        v = dict.fromkeys(SCORE_INFO, np.nan) | {
            key: float(values[index]) for key, values in scores.values.items()
        }

        def fmt(x: float, digits: int = 1) -> str:
            return "–" if np.isnan(x) else f"{x:.{digits}f}"

        size = v[SIZE_RATIO]
        size_text = (
            "–"
            if np.isnan(size)
            else f"×{2.0**size:.2f} (log2 {size:+.2f}, z {fmt(v[SIZE_Z])})"
        )
        # positions in µm, or in pixels for tracks without any voxel size
        snapshot = self.session.snapshot
        unit = "µm" if snapshot is None or snapshot.has_scale else "px"
        text = (
            f"{link[0]}→{link[1]}: step {fmt(v[STEP])} {unit}/frame "
            f"(z {fmt(v[STEP_Z])}), relative step {fmt(v[REL_STEP], 2)} × diameter/"
            f"frame (z {fmt(v[REL_STEP_Z])}), size {size_text}, swap "
            f"{fmt(v[SWAP], 2)}, ambiguity {fmt(v[AMBIGUITY], 2)}"
        )
        if not np.isnan(v[TRACK_SIZE]):
            text += f", segment size log2 {v[TRACK_SIZE]:+.2f}"
        if not np.isnan(v[DIV_SEP_MIN]):
            text += (
                f", division: daughters {fmt(v[DIV_SEP_MIN], 2)}–"
                f"{fmt(v[DIV_SEP_MAX], 2)} × diameter apart, sizes vs mother log2 "
                f"{fmt(v[DIV_SIZE_SUM], 2)}"
            )
        if v[SKIP] > 0:
            text += f", skips {int(v[SKIP])} frame(s)"
        return text

    def _update_current(self) -> None:
        """Show the selected item, and where the user is, in the panel."""
        n = self.model.rowCount()
        has_scores = self.session.scores is not None
        n_open = sum(1 for status in self.model.status if not status)
        row = self._selected_row()
        for button in (self.previous_button, self.skip_button, self.show_button):
            button.setEnabled(n > 0)
        self.correct_button.setEnabled(row is not None)
        node_item = row is not None and self.model.items[row].is_node_item
        self.correct_button.setText(NODE_CORRECT if node_item else LINKS_CORRECT)
        if not has_scores:
            self.position_label.setText("Score the links to start.")
            self._clear_item()
            return
        if n == 0:
            off = self.session.switched_off(self.review_by.currentData())
            if off:
                names = " and ".join(off)
                self.position_label.setText(
                    f"Nothing listed: {names} {'is' if len(off) == 1 else 'are'} "
                    "switched off in the Proofreading settings tab."
                )
            else:
                frames = self.session.frame_window
                self.position_label.setText(
                    NOTHING_LISTED
                    if frames is None
                    else f"{NOTHING_LISTED} Only frames {frames[0]}–{frames[1]} are "
                    "listed (Proofreading settings tab)."
                )
            self._clear_item()
            return
        if row is None:
            self.position_label.setText(f"{n_open} of {n} items open.")
            self._clear_item()
            return
        item = self.model.items[row]
        info = SCORE_INFO.get(item.feature)
        status = self.model.status[row] or "open"
        tracks = " & ".join(str(t) for t in item.track_ids)
        t0, t1 = item.time_range
        self.position_label.setText(f"Item {row + 1} of {n} ({n_open} open) — {status}")
        # the icons first: they find the item's patterns (hints) too
        self._show_problems(item)
        node = ""
        if not item.links and item.node is not None:
            what = f"{item.kind} node" if item.kind else "node"
            node = "<br>" + html.escape(f"{what.capitalize()} {item.node}")
        note = f"<br><i>{html.escape(item.note)}</i>" if item.note else ""
        hints = "".join(
            f"<br><b>Pattern:</b> {html.escape(hint)}" for hint in self._hints
        )
        label = html.escape(info.label if info else item.feature)
        self.item_label.setText(
            f"<b>{label}: {item.score:.2f}</b><br>"
            f"Track{'s' if len(item.track_ids) > 1 else ''} {html.escape(tracks)}, "
            f"frames {t0}–{t1}{node}{note}{hints}"
        )
        # the old text: every number of every link, to read exactly and copy
        shown = item.links[:PANEL_LINKS]
        lines = [self._link_values(link) for link in shown]
        if len(item.links) > len(shown):
            lines.append(f"… and {len(item.links) - len(shown)} more link(s)")
        self.details_label.setText("\n".join(lines))

    def _clear_item(self) -> None:
        """No item selected: an empty panel."""
        self.item_label.setText("")
        self.details_label.setText("")
        self._show_problems(None)

    # ---------------------------------------------------------------- icons

    def _problem_context(self) -> ProblemContext | None:
        """What the icons are read from, made again when the scores, thresholds or
        settings changed (cheap: no work over all links)."""
        session = self.session
        if session.snapshot is None or session.scores is None:
            return None
        key = (
            id(session.snapshot),
            id(session.scores),
            tuple(sorted(session.thresholds.items())),
            session.settings.combine,
            session.review_settings,
        )
        if key != self._context_key:
            self._context_key = key
            self._context = ProblemContext(
                session.snapshot,
                session.scores,
                session.thresholds,
                {k: SCORE_INFO[k].direction for k in SCORE_INFO},
                combine=session.settings.combine,
                review_settings=session.review_settings,
            )
        return self._context

    def _dark_theme(self) -> bool:
        return self.palette().color(QPalette.Window).lightness() < 128

    def _show_problems(self, item: ReviewItem | None) -> None:
        """One row of icons per link of the item (and one for the item as a whole),
        built again only when the item, the scores, the thresholds, the Details
        toggle or the display changed."""
        context = self._problem_context() if item is not None else None
        details = self.details.isChecked()
        dark = self._dark_theme()
        dpr = self.devicePixelRatioF()
        key = (item, self._context_key, details, dark, dpr)
        if key == self._problems_key:
            return
        self._problems_key = key
        layout = self.problems_layout
        while layout.count():
            child = layout.takeAt(0).widget()
            if child is not None:
                child.hide()
                child.deleteLater()
        self.problem_rows, self.icon_labels, self._hints = [], [], []
        if item is None or context is None:
            return
        self.problem_rows = context.rows(item, max_links=PANEL_LINKS)
        self._hints = context.hints(item)
        for row in self.problem_rows:
            shown = [p for p in row.problems if details or p.shown]
            if row.link is None and not shown:
                continue  # the item's own row has nothing to show
            layout.addWidget(self._problem_row(row, shown, dark, dpr))
        more = len(item.links) - PANEL_LINKS
        if more > 0:
            layout.addWidget(QLabel(f"… and {more} more link(s)"))

    def _problem_row(self, row: ProblemRow, shown, dark: bool, dpr: float) -> QWidget:
        """A row: the link (or what the item is about) and its frames, then an icon
        per problem."""
        widget = QWidget()
        line = QHBoxLayout()
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(4)
        name = QLabel(
            f"<b>{html.escape(row.label)}</b><br>"
            f"<span style='color: gray'>{html.escape(row.frames)}</span>"
        )
        name.setTextFormat(Qt.RichText)
        name.setMinimumWidth(ROW_LABEL_WIDTH)
        if shown:
            # level with the pictures, below the captions; icons of different
            # heights (one or two value lines) aligned at the top
            name.setContentsMargins(0, CAPTION_HEIGHT, 0, 0)
            line.addWidget(name, 0, Qt.AlignTop)
        else:
            line.addWidget(name)
        if not row.scored:
            line.addWidget(QLabel("not scored (changed since the scoring)"))
        elif not shown:
            quiet = QLabel("no notable score")
            quiet.setEnabled(False)
            line.addWidget(quiet)
        for problem in shown:
            icon = ProblemIcon(problem, problem_pixmap(problem, dpr=dpr, dark=dark))
            self.icon_labels.append(icon)
            line.addWidget(icon, 0, Qt.AlignTop)
        line.addStretch(1)
        widget.setLayout(line)
        return widget

    def open_legend(self) -> None:
        """The "?" button: what the icons mean (application_menus.problem_legend,
        imported only when asked for)."""
        from napari_track_edit.application_menus.problem_legend import (
            open_problem_legend,
        )

        open_problem_legend(self)

    def _on_details_toggled(self, on: bool) -> None:
        self.details_label.setVisible(on)
        self._update_current()

    # ---------------------------------------------------------------- selection

    def _on_live_toggled(self, on: bool) -> None:
        self.session.set_live(on)

    def _update_window_label(self) -> None:
        self.window_label.setText(f"Frames to proofread: {self.session.window_text()}")

    def _on_frame_window_changed(self) -> None:
        """The frames to proofread changed (or other tracks are shown): list again,
        from scratch (items done outside the new window are not kept)."""
        self._update_window_label()
        session = self.session
        # not with scores of other tracks (a scoring still running for them)
        if session.scores is not None and session.run_tracks is session.tracks:
            self.update_review_list()
            self._update_current()

    def _on_defaults_applied(self) -> None:
        """Show the session's settings again (e.g. after Reset to defaults)."""
        self.live.blockSignals(True)
        self.live.setChecked(self.session.live)
        self.live.blockSignals(False)

    def toggle_selection(self, key: str) -> None:
        """Set a bool qc_* column on the selected nodes, or clear it if all have it."""
        tracks = self.tracks_viewer.tracks
        if tracks is None:
            self.status.setText("Load tracks first.")
            return
        nodes = existing_nodes(tracks, self.tracks_viewer.selected_nodes.as_list)
        if not nodes:
            self.status.setText("Select nodes first.")
            return
        added = ensure_features(tracks)
        value = not all(bool(v) for v in node_values(tracks, nodes, key))
        written = set_nodes(tracks, nodes, key, value)
        if added:
            self.session.refresh_tables()
        else:
            self.session.patch_views(written, {key: value})
        self.refresh_status()
        self.status.setText(
            f"{len(written)} node(s) {'marked' if value else 'unmarked'} as "
            f"{MARK_NAMES.get(key, key)}."
        )

    def mark_selection(self, kind: str) -> None:
        """A node-level mark (START, END, NODE or DIVISION, see proofreading.marks)
        on the selected nodes it applies to, or cleared if all of them have it; the
        status line says what was marked and what was skipped."""
        tracks = self.tracks_viewer.tracks
        if tracks is None:
            self.status.setText("Load tracks first.")
            return
        selected = self.tracks_viewer.selected_nodes.as_list
        if not selected:
            self.status.setText("Select nodes first.")
            return
        plan = plan_marks(tracks, selected, kind)
        if not plan:
            self.status.setText(nothing_text(plan))
            self.update_mark_buttons()
            return
        added = ensure_features(tracks)
        value = not is_marked(tracks, plan)
        written = apply_marks(tracks, plan, value)
        if added:
            self.session.refresh_tables()
        else:
            for key, nodes in written.items():
                self.session.patch_views(nodes, {key: value})
        self.refresh_status()
        self.status.setText(mark_text(plan, value))

    def _schedule_mark_update(self, *_args) -> None:
        """The selection or the tracks changed: check the mark buttons once the
        burst of changes is over (as _on_tracks_updated does for the status)."""
        if self._closed or self._marks_pending:
            return
        try:
            # the signals outlive this widget (cleanup is not always called):
            # never hand a deleted widget to Qt (QTimer.singleShot crashes then)
            self.isVisible()
        except RuntimeError:  # wrapped C/C++ object has been deleted
            self._closed = True
            return
        self._marks_pending = True
        QTimer.singleShot(0, self._update_marks_later)

    def _update_marks_later(self) -> None:
        self._marks_pending = False
        if not self._closed:
            with contextlib.suppress(RuntimeError):  # the widget is being deleted
                self.update_mark_buttons()

    def update_mark_buttons(self) -> None:
        """Enable each node-level mark button when it applies to a selected node;
        else grey it out, with the reason in its tooltip. Looks at the selected
        nodes and their neighbours only; selections above MARK_CHECK_LIMIT are not
        checked (the buttons stay enabled, pressing one checks)."""
        if self._closed:
            return
        tracks = self.tracks_viewer.tracks
        selected = [] if tracks is None else self.tracks_viewer.selected_nodes.as_list
        plans: dict[str, MarkPlan] | None = None
        reason = ""
        if tracks is None:
            reason = NO_TRACKS_TIP
        elif not selected:
            reason = NOTHING_SELECTED_TIP
        elif len(selected) <= MARK_CHECK_LIMIT:
            try:
                plans = plan_all(tracks, selected)
            except (KeyError, ValueError, RuntimeError, IndexError):
                plans = None  # e.g. the graph is being changed: check on pressing
        for kind, button in self.mark_buttons.items():
            tooltip = MARK_BUTTONS[kind][1]
            if reason:
                enabled, state = False, f"Disabled: {reason}"
            elif plans is None:
                enabled = True
                state = (
                    f"{len(selected)} nodes selected: which of them it applies to "
                    "is checked when you press it."
                )
            else:
                plan = plans[kind]
                enabled = bool(plan)
                state = (
                    self._mark_state(plan)
                    if enabled
                    else (
                        f"Disabled: none of the {plan.selected} selected node(s) is "
                        f"{MARK_TARGETS[kind]}."
                    )
                )
            button.setEnabled(enabled)
            button.setToolTip(f"{tooltip}\n\n{state}")

    @staticmethod
    def _mark_state(plan: MarkPlan) -> str:
        """Tooltip line of an enabled mark button: what it applies to."""
        applies = plan.selected - plan.skipped
        if plan.kind == DIVISION:
            n = len(plan.nodes)
            return (
                f"Applies to {n} division{'s' if n != 1 else ''} ({applies} of the "
                f"{plan.selected} selected node(s))."
            )
        return f"Applies to {applies} of the {plan.selected} selected node(s)."

    # ---------------------------------------------------------------- tracks

    def _on_tracks_updated(self, *_args) -> None:
        self._schedule_mark_update()
        if self._closed or self.session.run_tracks is None:
            return
        if not self._status_pending:
            # once per burst of updates, after the edit is done
            self._status_pending = True
            QTimer.singleShot(0, self._refresh_status_later)

    def _refresh_status_later(self) -> None:
        if not self._closed:
            with contextlib.suppress(RuntimeError):  # the widget is being deleted
                self.refresh_status()

    def cleanup(self) -> None:
        """Stop listening to the session and the TracksViewer, which outlive this
        widget. Called by MenuManager when the dock is destroyed."""
        self._closed = True
        with contextlib.suppress(RuntimeError):
            self._threshold_timer.stop()
        session = self.session
        for signal, slot in (
            (session.progress, self._on_progress),
            (session.message, self.status.setText),
            (session.running_changed, self._on_running_changed),
            (session.scores_changed, self._on_scores_changed),
            (session.thresholds_changed, self._sync_threshold),
            (session.review_settings_changed, self._on_review_settings_changed),
            (session.settings_changed, self._update_tooltips),
            (session.frame_window_changed, self._on_frame_window_changed),
            (session.defaults_applied, self._on_defaults_applied),
        ):
            with contextlib.suppress(TypeError, RuntimeError):
                signal.disconnect(slot)
        for signal, slot in (
            (self.tracks_viewer.tracks_updated, self._on_tracks_updated),
            (self.tracks_viewer.node_selection_updated, self._schedule_mark_update),
        ):
            with contextlib.suppress(ValueError, KeyError, RuntimeError):
                signal.disconnect(slot)
