"""The "Tune from corrected movies" section of the Proofreading settings tab.

A library is a folder of corrected movies (one comparison of the tracker's output
with its corrected version per movie, added with "Add to library..." in Compare with
original, or with proofreading.tuning_cli). From it, proofreading.tuning counts for
every list how many items it would have shown per movie at many thresholds and how
many of them were corrected, and suggests a threshold for a target: a number of
items per movie, or a share of the corrections caught.

The section shows the library's movies (remove one with "Remove..."), runs the tuning
in a background thread with the session's current settings (cancellable; the
settings tab stays usable), and shows one row per list: current and suggested
threshold, what the library expects at the suggestion, what it is based on and
warnings. "Apply" sets the suggested threshold through the session (saved with the
user's defaults, the lists update); thresholds can still be changed by hand. "Apply
all" leaves out the lists whose target cannot be met (marked "target not reached";
they can still be applied one by one). The curve shows, for the selected list, the
items per movie against the share of corrections caught at every threshold tried.

A tuning result belongs to the library and the settings it was made with: when
the library folder, its movies (ProofreadingSession.library_contents_changed, e.g.
after "Add to library...") or the score or list settings change while it runs, its
result is dropped; when the settings change afterwards, it is marked out of date.

Precision and "Caught" are not counted alike on purpose (see proofreading.tuning):
an item counts as corrected when anything in it was corrected (also a deleted
node), but "Caught" of the link lists counts only the relinked or cut links, the
errors these lists are for.

The library folder is kept in the user's defaults (ProofreadingSession.library_folder).
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import threading
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from napari.qt.threading import create_worker
from qtpy.QtCore import Qt, Signal
from qtpy.QtGui import QBrush, QColor
from qtpy.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from napari_track_edit.import_export.menus.file_dialog_options import (
    load_dialog_options,
)
from napari_track_edit.proofreading import user_defaults
from napari_track_edit.proofreading.score_info import SCORE_INFO
from napari_track_edit.proofreading.scores import ScoringStopped
from napari_track_edit.proofreading.tuning import (
    ALL_REMOVED_DEFINITION,
    HIT_DEFINITIONS,
    LINK_KIND,
    LIST_KINDS,
    MIN_MOVIES,
    MIN_POSITIVES,
    TUNABLE_LISTS,
    LibraryInfo,
    Suggestion,
    TuningResult,
    library_index,
    remove_from_library,
    run_tuning,
)

#: The indices of the target box (not the kinds of user_defaults of the same names,
#: see _TARGET_KINDS).
ITEMS_TARGET, RECALL_TARGET = 0, 1
_TARGET_KINDS = (user_defaults.ITEMS_TARGET, user_defaults.RECALL_TARGET)

#: Columns of the suggestions table.
(
    COL_LIST,
    COL_CURRENT,
    COL_SUGGESTED,
    COL_ITEMS,
    COL_RECALL,
    COL_RECALL_ALL,
    COL_PRECISION,
    COL_PRECISION_CHECKED,
    COL_BASED_ON,
    COL_WARNINGS,
    COL_APPLY,
) = range(11)
HEADERS = {
    COL_LIST: (
        "List",
        (
            "The list of the Proofreading tab. Hover over a list for what counts as "
            "corrected for it."
        ),
    ),
    COL_CURRENT: ("Current", "The list's threshold now."),
    COL_SUGGESTED: (
        "Suggested",
        (
            "The threshold that meets the target in the library's movies. Orange: "
            "no threshold tried meets it ('target not reached'): the nearest one, "
            "left out of 'Apply all'."
        ),
    ),
    COL_ITEMS: (
        "Items per movie",
        (
            "Items the list shows per movie at the suggested threshold (within each "
            "movie's frames to proofread), averaged over the library's movies."
        ),
    ),
    COL_RECALL: (
        "Caught (links: relinked or cut)",
        (
            "Share of the corrections of the list's kind (inside the frames to "
            "proofread) that an item of the list holds, at the suggested threshold; "
            "the target 'share of corrections caught' uses it. Link lists: links "
            "relinked or cut (both nodes kept), the errors they are for; other "
            "lists: see the list's tooltip. Not counted like Precision on purpose: "
            "for Precision an item counts as corrected when anything in it was "
            "corrected, also a deleted node."
        ),
    ),
    COL_RECALL_ALL: (
        "Caught (all removed links)",
        (
            f"Link lists only: the share caught of the {ALL_REMOVED_DEFINITION}. "
            "Deleted false tracklets are the job of the segment-size and track "
            "start/end lists, so the main 'Caught' leaves them out."
        ),
    ),
    COL_PRECISION: (
        "Precision",
        (
            "Share of the listed items that were corrected (every item left unchanged "
            "counts as correct): is an item worth looking at? Any correction in the "
            "item counts, also a deleted node (unlike 'Caught')."
        ),
    ),
    COL_PRECISION_CHECKED: (
        "Precision (checked)",
        (
            "Corrected items / (corrected items + unchanged items a person checked): "
            "unchanged items nobody checked are left out, as they may just not have "
            "been looked at."
        ),
    ),
    COL_BASED_ON: (
        "Based on",
        (
            f"Movies and corrections of the list's kind the suggestion rests on; fewer "
            f"than {MIN_MOVIES} movies or {MIN_POSITIVES} corrections give a warning."
        ),
    ),
    COL_WARNINGS: ("Warnings", "Why the suggestion may not be reliable."),
    COL_APPLY: ("", "Set the list's threshold to the suggested one."),
}

_WARNING_BRUSH = QBrush(QColor(230, 160, 40))
_ERROR_BRUSH = QBrush(QColor(220, 90, 90))


def format_threshold(key: str, value: float | None) -> str:
    """A threshold with the decimals and unit of its list (e.g. "10.50 µm/frame")."""
    if value is None or not math.isfinite(value):
        return "-"
    info = SCORE_INFO[key]
    decimals = info.threshold_spec[3]
    unit = f" {info.unit}" if info.unit else ""
    return f"{value:.{decimals}f}{unit}"


def _percent(value: float) -> str:
    return "-" if value is None or not math.isfinite(value) else f"{100 * value:.0f} %"


def list_tooltip(key: str) -> str:
    """What counts for a list (tuning.HIT_DEFINITIONS), for its row."""
    hit, positives = HIT_DEFINITIONS[key]
    text = (
        f"{SCORE_INFO[key].label} ({key}).\n"
        f"An item counts as corrected when {hit}.\n"
        f"Corrections it should catch ('Caught'): {positives}."
    )
    if LIST_KINDS[key] == LINK_KIND:
        text += f"\n'Caught (all removed links)': the {ALL_REMOVED_DEFINITION}."
    return text


class TuningSection(QGroupBox):
    """Tune the list thresholds from a library of corrected movies (see the module
    docstring).

    Attributes:
        result: The latest tuning (None before the first or after the library
            changed).
        suggestions: Its suggestions for the current target, by list.
    """

    #: (fraction done, what is being done), emitted by the worker thread.
    progress_changed = Signal(float, str)

    def __init__(self, session, parent: QWidget | None = None):
        super().__init__("Tune from corrected movies", parent)
        self.session = session
        self.result: TuningResult | None = None
        self.suggestions: dict[str, Suggestion] = {}
        self.movies: list[LibraryInfo] = []
        self._worker = None
        self._stop = threading.Event()
        self._closed = False
        self._stale = False
        #: Counted up when the settings / the library change: a run started
        #: before is out of date (see _on_returned).
        self._settings_generation = 0
        self._library_generation = 0
        self._run_generations = (0, 0)
        self.setToolTip(
            "Suggest list thresholds from movies you corrected: how many items each "
            "list would have shown per movie, and how many of them you corrected."
        )

        layout = QVBoxLayout()
        intro = QLabel(
            "A library is a folder of corrected movies: add one with 'Add to "
            "library...' after 'Compare with original...'. Tuning counts, for every "
            "list, the items it would show per movie and the corrections they hold, "
            "inside each movie's frames to proofread, with the current settings."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        folder_row = QHBoxLayout()
        folder_row.addWidget(QLabel("Library folder:"))
        self.folder_label = QLabel("")
        self.folder_label.setWordWrap(True)
        self.folder_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        folder_row.addWidget(self.folder_label, 1)
        self.choose_button = QPushButton("Choose...")
        self.choose_button.setToolTip(
            "Choose the library folder (remembered with your settings)."
        )
        self.choose_button.clicked.connect(lambda: self.choose_folder())
        folder_row.addWidget(self.choose_button)
        self.reload_button = QPushButton("Reload")
        self.reload_button.setToolTip("Read the library folder again.")
        self.reload_button.clicked.connect(lambda: self.refresh_movies())
        folder_row.addWidget(self.reload_button)
        layout.addLayout(folder_row)

        self.movie_table = QTableWidget(0, 3)
        self.movie_table.setHorizontalHeaderLabels(["Movie", "Frames", "Added"])
        self.movie_table.setToolTip(
            "The corrected movies of the library: their name, the frames to proofread "
            "their labels cover, and when they were added."
        )
        self.movie_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.movie_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.movie_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.movie_table.verticalHeader().setVisible(False)
        self.movie_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeToContents
        )
        self.movie_table.horizontalHeader().setStretchLastSection(True)
        self.movie_table.setMaximumHeight(130)
        self.movie_table.itemSelectionChanged.connect(self._update_buttons)
        layout.addWidget(self.movie_table)
        remove_row = QHBoxLayout()
        self.movies_label = QLabel("")
        remove_row.addWidget(self.movies_label, 1)
        self.remove_button = QPushButton("Remove...")
        self.remove_button.setToolTip(
            "Delete the selected movie from the library (its folder in the library; "
            "the movie's own files are not touched)."
        )
        self.remove_button.clicked.connect(lambda: self.remove_selected())
        remove_row.addWidget(self.remove_button)
        layout.addLayout(remove_row)

        target_row = QHBoxLayout()
        target_row.addWidget(QLabel("Target:"))
        self.target_kind = QComboBox()
        self.target_kind.addItems(["Items per movie", "Share of corrections caught"])
        self.target_kind.setToolTip(
            "Items per movie: the loosest threshold whose list shows at most this "
            "many items per movie. Share of corrections caught: the strictest "
            "threshold whose list holds at least this share of the corrections."
        )
        self.target_kind.currentIndexChanged.connect(self._on_target_kind)
        target_row.addWidget(self.target_kind)
        self.target_value = QDoubleSpinBox()
        self.target_value.setKeyboardTracking(False)
        self.target_value.valueChanged.connect(self._on_target_changed)
        target_row.addWidget(self.target_value)
        target_row.addStretch(1)
        layout.addLayout(target_row)
        # the target saved with the user's defaults
        kind = _TARGET_KINDS.index(session.tuning_target.kind)
        self.target_kind.blockSignals(True)
        self.target_kind.setCurrentIndex(kind)
        self.target_kind.blockSignals(False)
        self._set_target_box(kind)

        run_row = QHBoxLayout()
        self.tune_button = QPushButton("Tune thresholds")
        self.tune_button.setToolTip(
            "Score the library's movies with the current settings and count every "
            "list at many thresholds, in the background. Takes a few seconds per "
            "movie."
        )
        self.tune_button.clicked.connect(lambda: self.start())
        run_row.addWidget(self.tune_button)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setToolTip("Stop the tuning.")
        self.cancel_button.clicked.connect(lambda: self.cancel())
        run_row.addWidget(self.cancel_button)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setVisible(False)
        run_row.addWidget(self.progress, 1)
        layout.addLayout(run_row)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        self.table = QTableWidget(0, len(HEADERS))
        for column, (text, tip) in HEADERS.items():
            header = QTableWidgetItem(text)
            header.setToolTip(tip)
            self.table.setHorizontalHeaderItem(column, header)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.setMinimumHeight(200)
        self.table.itemSelectionChanged.connect(self._update_curve)
        layout.addWidget(self.table)
        apply_row = QHBoxLayout()
        apply_row.addStretch(1)
        self.apply_all_button = QPushButton("Apply all")
        self.apply_all_button.setToolTip(
            "Set every list's threshold to its suggestion. Lists without one, and "
            "lists whose target is not reached, keep theirs (apply those one by one "
            "if wanted). The thresholds are saved with your settings and can still "
            "be changed by hand."
        )
        self.apply_all_button.clicked.connect(lambda: self.apply_all())
        apply_row.addWidget(self.apply_all_button)
        layout.addLayout(apply_row)

        self.curve_label = QLabel("")
        self.curve_label.setWordWrap(True)
        layout.addWidget(self.curve_label)
        self.plot = pg.PlotWidget()
        self.plot.setFixedHeight(150)
        self.plot.setMenuEnabled(False)
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.hideButtons()
        self.plot.setLogMode(x=True, y=False)
        self.plot.setLabel("bottom", "items per movie")
        self.plot.setLabel("left", "caught (%)")
        self.plot.setYRange(0, 100, padding=0.05)
        self.curve = pg.PlotDataItem(
            [], [], pen=pg.mkPen((120, 160, 220), width=2), symbol="o", symbolSize=4
        )
        self.plot.addItem(self.curve)
        # markers as PlotDataItems: they follow the log x axis like the curve
        self.current_point = pg.PlotDataItem(
            [],
            [],
            pen=None,
            symbol="o",
            symbolSize=10,
            symbolBrush=(150, 150, 150),
            symbolPen="k",
        )
        self.plot.addItem(self.current_point)
        self.suggested_point = pg.PlotDataItem(
            [],
            [],
            pen=None,
            symbol="o",
            symbolSize=10,
            symbolBrush=(220, 90, 90),
            symbolPen="k",
        )
        self.plot.addItem(self.suggested_point)
        self.plot.setToolTip(
            "For the selected list: items per movie (log scale) against the share of "
            "corrections caught, at every threshold tried. Grey: the current "
            "threshold; red: the suggestion."
        )
        layout.addWidget(self.plot)
        self.setLayout(layout)

        self.progress_changed.connect(self._on_progress)
        session.thresholds_changed.connect(self._on_thresholds_changed)
        session.settings_changed.connect(self._on_settings_changed)
        session.review_settings_changed.connect(self._on_settings_changed)
        session.library_folder_changed.connect(self._on_library_folder_changed)
        session.library_contents_changed.connect(self._on_library_contents_changed)
        self.refresh_movies()
        self._update_buttons()

    # ---------------------------------------------------------------- library

    @property
    def folder(self) -> str:
        return str(self.session.library_folder or "")

    @property
    def running(self) -> bool:
        return self._worker is not None

    def choose_folder(self, folder: str | None = None) -> None:
        """Choose the library folder (asks when not given); remembered with the
        user's defaults."""
        if folder is None:
            folder = QFileDialog.getExistingDirectory(
                self,
                "Library of corrected movies (a folder)",
                self.folder,
                load_dialog_options(directories=True),
            )
            if not folder:
                return
        if str(folder) == self.folder:
            self.refresh_movies()  # the same folder: read it again
        else:  # refreshes through library_folder_changed
            self.session.set_library_folder(str(folder))

    def refresh_movies(self) -> None:
        """Read the library's movies (their comparison.json only: quick)."""
        folder = self.folder
        self.folder_label.setText(folder or "none chosen")
        self.movies = []
        message = ""
        if not folder:
            message = "Choose a library folder to tune the thresholds from."
        else:
            try:
                self.movies = library_index(folder)
            except OSError as e:
                message = f"The library folder cannot be read: {e}"
        self.movie_table.setRowCount(len(self.movies))
        for row, info in enumerate(self.movies):
            frames = (
                "whole movie"
                if info.frames is None
                else f"{info.frames[0]}–{info.frames[1]}"
            )
            cells = [info.name, frames, info.date.replace("T", " ")[:16]]
            if info.error is not None:
                cells[1] = "cannot be used"
            for column, text in enumerate(cells):
                item = QTableWidgetItem(text)
                tip = info.error or (
                    f"{info.movie}\nCorrected version: {info.corrected or 'unknown'}"
                )
                item.setToolTip(tip)
                if info.error is not None:
                    item.setForeground(_ERROR_BRUSH)
                self.movie_table.setItem(row, column, item)
        usable = sum(info.error is None for info in self.movies)
        if folder and not message:
            broken = len(self.movies) - usable
            message = f"{usable} usable movie(s)" + (
                f", {broken} that cannot be used (hover for why)" if broken else ""
            )
            if not usable:
                message += ": add corrected movies with 'Add to library...'."
        self.movies_label.setText(message)
        self._update_buttons()

    def remove_selected(self, confirm: bool = True) -> bool:
        """Delete the selected movie from the library (asks first)."""
        rows = self.movie_table.selectionModel().selectedRows()
        if not rows or self.running:
            return False
        info = self.movies[rows[0].row()]
        if confirm:
            answer = QMessageBox.question(
                self,
                "Remove from library",
                f"Delete the movie {info.name!r} from the library?\n{info.path}\n"
                "Its folder in the library is deleted; the movie's own files are "
                "not touched.",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                return False
        try:
            remove_from_library(self.folder, info.name)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Remove from library", str(e))
            return False
        self._library_generation += 1
        self._drop_result("The library changed: tune again.")
        self.refresh_movies()
        self.session.notify_library_changed()  # e.g. other views of the library
        return True

    # ---------------------------------------------------------------- tuning

    def start(self) -> bool:
        """Tune in a background thread with the session's current settings and
        thresholds. Returns whether it started."""
        if self.running:
            return False
        folder = self.folder
        if not folder:
            self.status.setText("Choose a library folder first.")
            return False
        if not Path(folder).is_dir():
            self.status.setText(f"The library folder {folder} does not exist.")
            return False
        if not any(info.error is None for info in self.movies):
            self.refresh_movies()
            if not any(info.error is None for info in self.movies):
                self.status.setText(
                    "The library has no usable movie: add corrected movies with "
                    "'Add to library...' in Compare with original."
                )
                return False
        s = self.session
        self._stop = threading.Event()
        self._run_generations = (self._settings_generation, self._library_generation)
        worker = create_worker(
            run_tuning,
            Path(folder),
            s.settings,
            s.review_settings,
            dict(s.thresholds),
            None,
            self._stop.is_set,
            self.progress_changed.emit,
            _start_thread=False,
            _ignore_errors=True,  # shown in _on_errored
        )
        worker.returned.connect(self._on_returned)
        worker.errored.connect(self._on_errored)
        worker.finished.connect(self._on_finished)
        self._worker = worker
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.status.setText("Tuning...")
        self._update_buttons()
        worker.start()
        return True

    def cancel(self) -> None:
        """Stop the tuning (at its next check); the earlier result is kept."""
        if self._worker is not None:
            self._stop.set()
            self.status.setText("Cancelling...")

    def _on_progress(self, fraction: float, text: str) -> None:
        if self._closed or self._worker is None or self._stop.is_set():
            return
        self.progress.setValue(round(100 * fraction))
        self.status.setText(f"Tuning: {text}...")

    def _on_returned(self, result: TuningResult) -> None:
        if self._closed:
            return
        settings_run, library_run = self._run_generations
        library_changed = library_run != self._library_generation or (
            result.folder is not None
            and Path(result.folder) != Path(self.folder or ".")
        )
        if library_changed:
            # the earlier result (if any) was dropped when the library changed
            self.status.setText("The library changed while tuning: tune again.")
            return
        if settings_run != self._settings_generation:
            self.status.setText(
                "The settings changed while tuning: the result was dropped, tune "
                "again for suggestions that fit them."
                + ("\n(The suggestions shown are from before.)" if self.result else "")
            )
            return
        self.result = result
        self._stale = False
        warnings = "".join(f"\nNot read: {text}" for text in result.warnings)
        self.status.setText(
            f"Tuned on {len(result.movies)} movie(s) in {result.seconds:.0f} s with "
            f"the current settings.{warnings}"
        )
        self.update_suggestions()

    def _on_errored(self, error: Exception) -> None:
        if self._closed:
            return
        if isinstance(error, ScoringStopped):
            self.status.setText("Tuning cancelled.")
        elif isinstance(error, (OSError, ValueError)):
            self.status.setText(f"Could not tune: {error}")
        else:
            self.status.setText(f"Could not tune: {type(error).__name__}: {error}")

    def _on_finished(self) -> None:
        self._worker = None
        if self._closed:
            return
        self.progress.setVisible(False)
        self._update_buttons()

    # ---------------------------------------------------------------- results

    def target(self) -> dict[str, float]:
        """The target as suggest_threshold's keyword: items_per_movie or recall
        (the session's, kept in the user's defaults)."""
        return self.session.tuning_target.keywords()

    def update_suggestions(self) -> None:
        """Suggestions of the latest tuning for the current target, in the table."""
        if self.result is None:
            self.suggestions = {}
            self.table.setRowCount(0)
            self._update_curve()
            self._update_buttons()
            return
        self.suggestions = self.result.suggestions(**self.target())
        selected = self.selected_list()
        keys = [k for k in TUNABLE_LISTS if k in self.suggestions]
        self.table.setRowCount(len(keys))
        for row, key in enumerate(keys):
            s = self.suggestions[key]
            curve = self.result.curves[key]
            link = curve.kind == LINK_KIND
            removed = f" ({curve.positives_all} links removed in all)" if link else ""
            cells = {
                COL_LIST: SCORE_INFO[key].label,
                COL_CURRENT: format_threshold(key, self.session.thresholds.get(key)),
                COL_SUGGESTED: format_threshold(key, s.threshold),
                COL_ITEMS: (
                    "-"
                    if not math.isfinite(s.items_per_movie)
                    else f"{s.items_per_movie:.1f}"
                ),
                COL_RECALL: _percent(s.recall),
                COL_RECALL_ALL: _percent(s.recall_all) if link else "",
                COL_PRECISION: _percent(s.precision),
                COL_PRECISION_CHECKED: _percent(s.precision_checked),
                COL_BASED_ON: (
                    f"{s.n_movies} movie(s) / {s.n_positives} correction(s){removed}"
                ),
                COL_WARNINGS: "; ".join(s.warnings),
            }
            tip = list_tooltip(key)
            positives = HIT_DEFINITIONS[key][1]
            tips = {
                COL_RECALL: (
                    f"Caught: {cells[COL_RECALL]} of the {positives} "
                    f"({curve.positives} in the library's frames to proofread) are "
                    "in an item of this list.\n" + tip
                ),
                COL_WARNINGS: "; ".join(s.warnings),
            }
            if link:
                tips[COL_RECALL_ALL] = (
                    f"Caught (all removed links): {cells[COL_RECALL_ALL]} of the "
                    f"{ALL_REMOVED_DEFINITION} ({curve.positives_all}).\n" + tip
                )
            for column, text in cells.items():
                item = QTableWidgetItem(text)
                item.setData(Qt.UserRole, key)
                item.setToolTip(tips.get(column) or tip)
                if (column == COL_WARNINGS and text) or (
                    column == COL_SUGGESTED
                    and s.threshold is not None
                    and not s.target_met
                ):
                    item.setForeground(_WARNING_BRUSH)
                self.table.setItem(row, column, item)
            button = QPushButton("Apply")
            button.setToolTip(
                f"Set the threshold of {SCORE_INFO[key].label} to "
                f"{format_threshold(key, s.threshold)}."
            )
            button.setEnabled(s.threshold is not None)
            button.clicked.connect(lambda _=False, key=key: self.apply(key))
            self.table.setCellWidget(row, COL_APPLY, button)
            if key == selected:
                self.table.selectRow(row)
        if selected is None and keys:
            self.table.selectRow(0)
        self._update_curve()
        self._update_buttons()

    def selected_list(self) -> str | None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        item = self.table.item(rows[0].row(), COL_LIST)
        return None if item is None else item.data(Qt.UserRole)

    def apply(self, key: str) -> bool:
        """Set a list's threshold to its suggestion (through the session: saved,
        the lists update)."""
        s = self.suggestions.get(key)
        if s is None or s.threshold is None:
            return False
        self.session.set_threshold(key, s.threshold)
        return True

    def _all_appliable(self) -> dict[str, float]:
        """The suggestions "Apply all" sets: those that meet their target."""
        return {
            key: s.threshold
            for key, s in self.suggestions.items()
            if s.threshold is not None and s.target_met
        }

    def apply_all(self) -> int:
        """Set every list's threshold to its suggestion, except where the target
        is not reached; returns how many lists were set."""
        values = self._all_appliable()
        if values:
            self.session.set_thresholds(values)
        return len(values)

    # ---------------------------------------------------------------- curve

    def _update_curve(self) -> None:
        key = self.selected_list()
        if self.result is None or key is None or key not in self.result.curves:
            self.curve.setData([], [])
            self.current_point.setData([], [])
            self.suggested_point.setData([], [])
            self.curve_label.setText(
                "Tune, then select a list to see its curve."
                if self.result is None
                else ""
            )
            return
        table = self.result.curves[key].table
        table = table[(table["items_per_movie"] > 0) & table["recall"].notna()]
        x = table["items_per_movie"].to_numpy(float)
        y = 100 * table["recall"].to_numpy(float)
        self.curve.setData(x, y)
        current = self.result.current.get(key)
        at = (
            table[np.isclose(table["threshold"], current)]
            if current is not None
            else table[:0]
        )
        self.current_point.setData(
            at["items_per_movie"].to_numpy(float), 100 * at["recall"].to_numpy(float)
        )
        s = self.suggestions.get(key)
        if (
            s is not None
            and s.threshold is not None
            and s.items_per_movie > 0
            and math.isfinite(s.recall)
        ):
            self.suggested_point.setData([s.items_per_movie], [100 * s.recall])
        else:
            self.suggested_point.setData([], [])
        self.curve_label.setText(
            f"{SCORE_INFO[key].label}: items per movie against the share of "
            "corrections caught, at each threshold tried (grey: the threshold when "
            "tuned, red: the suggestion)."
        )

    # ---------------------------------------------------------------- events

    def _set_target_box(self, kind: int) -> None:
        box = self.target_value
        box.blockSignals(True)
        if kind == RECALL_TARGET:
            box.setRange(1.0, 100.0)
            box.setDecimals(0)
            box.setSingleStep(5.0)
            box.setSuffix(" % caught")
        else:
            box.setRange(0.5, 1000.0)
            box.setDecimals(1)
            box.setSingleStep(1.0)
            box.setSuffix(" items per movie")
        target = self.session.tuning_target
        box.setValue(
            100.0 * target.recall if kind == RECALL_TARGET else target.items_per_movie
        )
        box.blockSignals(False)

    def _on_target_kind(self, kind: int) -> None:
        s = self.session
        s.set_tuning_target(
            dataclasses.replace(s.tuning_target, kind=_TARGET_KINDS[kind])
        )
        self._set_target_box(kind)
        self.update_suggestions()

    def _on_target_changed(self, value: float) -> None:
        s = self.session
        if self.target_kind.currentIndex() == RECALL_TARGET:
            target = dataclasses.replace(s.tuning_target, recall=float(value) / 100.0)
        else:
            target = dataclasses.replace(s.tuning_target, items_per_movie=float(value))
        s.set_tuning_target(target)
        self.update_suggestions()

    def _on_thresholds_changed(self) -> None:
        for row in range(self.table.rowCount()):
            item = self.table.item(row, COL_LIST)
            if item is None:
                continue
            key = item.data(Qt.UserRole)
            current = self.table.item(row, COL_CURRENT)
            if current is not None:
                current.setText(format_threshold(key, self.session.thresholds[key]))

    def _on_settings_changed(self) -> None:
        self._settings_generation += 1
        if self.result is not None and not self._stale:
            self._stale = True
            self.status.setText(
                self.status.text()
                + "\nThe settings changed since: tune again for suggestions that "
                "fit them."
            )

    def _on_library_folder_changed(self) -> None:
        self._library_generation += 1
        self._drop_result("")
        self.refresh_movies()

    def _on_library_contents_changed(self) -> None:
        """Movies were added to (or removed from) the library: list them again; a
        result (or a running tuning) is out of date."""
        self._library_generation += 1
        if self.result is not None or self.running:
            self._drop_result("The library changed: tune again.")
        self.refresh_movies()

    def _drop_result(self, message: str) -> None:
        self.result = None
        self.status.setText(message)
        self.update_suggestions()

    def _update_buttons(self) -> None:
        running = self.running
        usable = any(info.error is None for info in self.movies)
        self.tune_button.setEnabled(not running and usable)
        self.cancel_button.setEnabled(running)
        self.choose_button.setEnabled(not running)
        self.reload_button.setEnabled(not running and bool(self.folder))
        self.remove_button.setEnabled(
            not running and bool(self.movie_table.selectionModel().selectedRows())
        )
        self.apply_all_button.setEnabled(bool(self._all_appliable()))

    def cleanup(self) -> None:
        """Stop the tuning and stop listening to the session (it outlives this
        widget)."""
        self._closed = True
        self._stop.set()
        s = self.session
        for signal, slot in (
            (s.thresholds_changed, self._on_thresholds_changed),
            (s.settings_changed, self._on_settings_changed),
            (s.review_settings_changed, self._on_settings_changed),
            (s.library_folder_changed, self._on_library_folder_changed),
            (s.library_contents_changed, self._on_library_contents_changed),
        ):
            with contextlib.suppress(TypeError, RuntimeError):
                signal.disconnect(slot)
