"""Widget that runs proofreaders in the background and lists what they flag.

Clicking a flag opens it: its nodes are selected and the view centres on it, so the
user can check it and fix it with the normal editing tools (see issue #228).

Outcomes are recorded as qc_* node features, the annotation columns of the Table (see
proofreading.annotations), so they are saved with the geff and come back on the next
run. After a run, the widget keeps the net changes the user makes
(recording.ChangeTracker), so an edit and its undo cancel out:

- A flag with a net change in its nodes, or attributed to it because it was open when
  the change was made, is "corrected". "Done && next" on a flag without one makes it
  "accepted".
- A net change that touches no flag is "missed": an error no check pointed to.
- When changes are undone, the labels they caused are taken back.
- The selection buttons mark any selected nodes as accepted, corrected or interesting.
"""

from __future__ import annotations

import contextlib
import threading

import napari
import numpy as np
import tracksdata as td
from napari.qt.threading import FunctionWorker, create_worker
from qtpy.QtCore import QObject, Qt, QTimer, Signal
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from napari_track_edit.data_views.views_coordinator.tracks_viewer import TracksViewer
from napari_track_edit.proofreading import (
    CloseTracksProofreader,
    Flag,
    JumpProofreader,
    Proofreader,
    ProofreadingStopped,
    TracksSnapshot,
    run_proofreaders,
)
from napari_track_edit.proofreading.annotations import (
    ACCEPTED,
    CORRECTED,
    MISSED,
    QC_INTERESTING,
    AutoLabels,
    accept_flag,
    apply_auto_labels,
    ensure_qc_features,
    existing_nodes,
    flag_outcomes,
    set_interesting,
    write_outcome,
    write_scores,
)
from napari_track_edit.proofreading.recording import ChangeTracker, is_structural
from napari_track_edit.proofreading.snapshot import node_diameters

COLUMNS = ["Score", "Check", "Frames", "Tracks", "Reason", "Outcome"]
_SCORE, _CHECK, _FRAMES, _TRACKS, _REASON, _OUTCOME = range(len(COLUMNS))
_FLAG_INDEX_ROLE = Qt.UserRole + 1

#: Voxel size (µm) assumed when the tracks have none: z, y, x (2D: y, x).
DEFAULT_VOXEL_SIZE = (1.0, 0.26, 0.26)
_VOXEL_TOOLTIP = (
    "Used when the tracks have no voxel size (scale): positions are then in pixels "
    "and are multiplied by this. Tracks with a voxel size use theirs."
)


class _SortItem(QTableWidgetItem):
    """A table item that shows text but sorts by a key, e.g. frames as numbers."""

    def __init__(self, text: str, key: tuple):
        super().__init__(text)
        self.key = key

    def __lt__(self, other: QTableWidgetItem) -> bool:
        if isinstance(other, _SortItem):
            return self.key < other.key
        return super().__lt__(other)


class _ProgressRelay(QObject):
    """Carries progress from the worker thread to the widget in the main thread."""

    progress = Signal(float)


def _spin(
    value: float, minimum: float, maximum: float, step: float, decimals: int = 2
) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(minimum, maximum)
    box.setDecimals(decimals)
    box.setSingleStep(step)
    box.setValue(value)
    return box


def _int_spin(value: int, minimum: int, maximum: int) -> QSpinBox:
    box = QSpinBox()
    box.setRange(minimum, maximum)
    box.setValue(value)
    return box


class ProofreadingWidget(QWidget):
    """Run proofreaders on the shown tracks and step through what they flag."""

    def __init__(self, viewer: napari.Viewer):
        super().__init__()
        self.viewer = viewer
        self.tracks_viewer = TracksViewer.get_instance(viewer)

        self.flags: list[Flag] = []
        self._run_tracks = None  # the Tracks object the current flags belong to
        self._units_tracks = None  # the Tracks object the voxel size was set up for
        self._changed_since_snapshot = False  # structural edits after the snapshot
        self._followed_tracks = None  # Tracks whose action_applied we listen to
        self._filling = False  # True while the table is filled
        self._worker: FunctionWorker | None = None
        self._stop_event = threading.Event()
        self._relay = _ProgressRelay()
        self._relay.progress.connect(self._on_progress)

        # outcome recording, active after a finished run
        self._tracker: ChangeTracker | None = None
        self._auto = AutoLabels()
        self._open_flag: int | None = None  # index of the flag the user has open
        self._corrected: dict[int, list[str]] = {}  # flag index -> net changes
        self._flags_of_node: dict[int, list[int]] = {}
        self._update_pending = False

        layout = QVBoxLayout()
        layout.addWidget(self._make_settings())
        layout.addLayout(self._make_run_controls())
        layout.addWidget(self._make_results())
        layout.addWidget(self._make_selection_box())
        self.setLayout(layout)

        self.tracks_viewer.tracks_updated.connect(self._on_tracks_updated)
        self._update_units()

    # ---------------------------------------------------------------- layout

    def _make_settings(self) -> QWidget:
        box = QGroupBox("Settings")
        form = QFormLayout()

        voxel_row = QHBoxLayout()
        self.voxel_spins = [
            _spin(v, 0.001, 1000.0, 0.01, 3) for v in DEFAULT_VOXEL_SIZE
        ]
        for spin in self.voxel_spins:
            spin.setSuffix(" µm")
            voxel_row.addWidget(spin)
        # the user's own voxel size, kept while tracks with their own scale are shown
        self._user_voxel = list(DEFAULT_VOXEL_SIZE)
        for i, spin in enumerate(self.voxel_spins):
            spin.valueChanged.connect(lambda value, i=i: self._remember_voxel(i, value))
        self.voxel_label = QLabel("Voxel size (z, y, x)")
        self.voxel_label.setToolTip(_VOXEL_TOOLTIP)
        form.addRow(self.voxel_label, voxel_row)

        self.per_frame = QCheckBox("Nucleus diameter per frame, from the data")
        self.per_frame.setChecked(True)
        self.per_frame.setToolTip(
            "Measure the nucleus diameter in each frame from the nodes' sizes "
            "(num_pixels or area): the median over a few frames. Distances below are "
            "multiples of it, so they follow nuclei getting smaller over the movie."
        )
        form.addRow(self.per_frame)

        diameter_row = QHBoxLayout()
        self.diameter = _spin(10.0, 0.01, 10000.0, 1.0)
        self.diameter.setSuffix(" µm")
        self.diameter.setToolTip(
            "Nucleus diameter where it is not known per frame, and everywhere when "
            "'per frame' is off."
        )
        self.diameter_button = QPushButton("From data")
        self.diameter_button.setToolTip(
            "Set it to the median over all nodes, and show the range over the movie."
        )
        self.diameter_button.clicked.connect(self.set_diameter_from_data)
        diameter_row.addWidget(self.diameter)
        diameter_row.addWidget(self.diameter_button)
        form.addRow("Nucleus diameter", diameter_row)

        self.jump_box = QGroupBox("Jumps: a track moves much further than usual")
        self.jump_box.setCheckable(True)
        jump_form = QFormLayout()
        self.jump_window = _int_spin(3, 2, 50)
        self.jump_window.setToolTip(
            "Number of edges before and after an edge to compare it with."
        )
        self.jump_factor = _spin(2.5, 1.0, 100.0, 0.5)
        self.jump_factor.setToolTip(
            "Flag a step longer than this many times the median step around it."
        )
        self.jump_min = _spin(0.5, 0.01, 100.0, 0.1)
        self.jump_min.setToolTip(
            "Never flag steps shorter than this many nucleus diameters per frame."
        )
        jump_form.addRow("Window (frames)", self.jump_window)
        jump_form.addRow("Factor over median", self.jump_factor)
        jump_form.addRow("Shortest jump (× diameter)", self.jump_min)
        self.jump_box.setLayout(jump_form)

        self.close_box = QGroupBox("Close tracks: possible ID swap")
        self.close_box.setCheckable(True)
        close_form = QFormLayout()
        self.close_dist = _spin(1.0, 0.01, 100.0, 0.1)
        self.close_dist.setToolTip("Centres closer than this count as close.")
        self.far_dist = _spin(1.5, 0.01, 100.0, 0.1)
        self.far_dist.setToolTip("Centres further apart than this count as apart.")
        self.min_close_frames = _int_spin(2, 1, 100)
        self.flank_frames = _int_spin(3, 1, 100)
        self.flank_frames.setToolTip(
            "Frames before and after the close stretch in which the tracks must be "
            "apart at least once."
        )
        self.duplicate_dist = _spin(0.5, 0.0, 100.0, 0.1)
        self.duplicate_dist.setToolTip(
            "Closer than this: also say it may be one nucleus detected twice. "
            "0 turns this off."
        )
        close_form.addRow("Close (× diameter)", self.close_dist)
        close_form.addRow("Apart (× diameter)", self.far_dist)
        close_form.addRow("Close for at least (frames)", self.min_close_frames)
        close_form.addRow("Apart within (frames)", self.flank_frames)
        close_form.addRow("Duplicate (× diameter)", self.duplicate_dist)
        self.close_box.setLayout(close_form)

        form.addRow(self.jump_box)
        form.addRow(self.close_box)
        box.setLayout(form)
        return box

    def _make_run_controls(self) -> QVBoxLayout:
        layout = QVBoxLayout()
        buttons = QHBoxLayout()
        self.run_button = QPushButton("Run")
        self.run_button.clicked.connect(self.run)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop)
        buttons.addWidget(self.run_button)
        buttons.addWidget(self.stop_button)
        layout.addLayout(buttons)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        return layout

    def _make_results(self) -> QWidget:
        box = QGroupBox("Flags")
        layout = QVBoxLayout()

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(_REASON, QHeaderView.Stretch)
        self.table.setWordWrap(True)
        self.table.itemSelectionChanged.connect(self._on_row_selected)
        layout.addWidget(self.table)

        self.record_edits = QCheckBox("Record my edits as outcomes")
        self.record_edits.setChecked(True)
        self.record_edits.setToolTip(
            "After a run, net changes to a flag make it 'corrected', and net changes "
            "that touch no flag are 'missed'. Undoing a change takes its label back."
        )
        layout.addWidget(self.record_edits)

        self.open_label = QLabel("")
        self.open_label.setWordWrap(True)
        layout.addWidget(self.open_label)

        navigation = QHBoxLayout()
        self.previous_button = QPushButton("Previous")
        self.previous_button.setToolTip("Go to the previous flag without an outcome.")
        self.previous_button.clicked.connect(lambda: self.go_to_next(forward=False))
        self.done_button = QPushButton("Done && next")
        self.done_button.setToolTip(
            "Close the open flag: 'corrected' if you changed it, 'accepted' if not. "
            "Then go to the next flag without an outcome."
        )
        self.done_button.clicked.connect(self.done_and_next)
        navigation.addWidget(self.previous_button)
        navigation.addWidget(self.done_button)
        layout.addLayout(navigation)

        box.setLayout(layout)
        return box

    def _make_selection_box(self) -> QWidget:
        box = QGroupBox("Selected nodes")
        row = QHBoxLayout()
        self.accept_selection_button = QPushButton("Accepted")
        self.accept_selection_button.setToolTip(
            "Mark the selected nodes as looked at and correct (qc_outcome)."
        )
        self.accept_selection_button.clicked.connect(
            lambda: self.mark_selection(ACCEPTED)
        )
        self.correct_selection_button = QPushButton("Corrected")
        self.correct_selection_button.setToolTip(
            "Mark the selected nodes as corrected (qc_outcome)."
        )
        self.correct_selection_button.clicked.connect(
            lambda: self.mark_selection(CORRECTED)
        )
        self.interesting_button = QPushButton("Interesting")
        self.interesting_button.setToolTip(
            "Mark the selected nodes as biologically interesting (qc_interesting), "
            "or unmark them if all are marked already."
        )
        self.interesting_button.clicked.connect(self.toggle_interesting)
        row.addWidget(self.accept_selection_button)
        row.addWidget(self.correct_selection_button)
        row.addWidget(self.interesting_button)
        box.setLayout(row)
        return box

    # ---------------------------------------------------------------- settings

    def voxel_size(self) -> tuple[float, ...]:
        """The spatial voxel size in use: the tracks' own, or the one entered."""
        tracks = self.tracks_viewer.tracks
        n_space = len(self.voxel_spins) if tracks is None else tracks.ndim - 1
        if tracks is not None and tracks.scale is not None:
            return tuple(float(v) for v in tracks.scale[1:])
        return tuple(spin.value() for spin in self.voxel_spins[-n_space:])

    def _remember_voxel(self, index: int, value: float) -> None:
        """Keep a value the user typed (not one copied from the tracks' scale)."""
        if self.voxel_spins[index].isEnabled():
            self._user_voxel[index] = value

    def _update_units(self) -> None:
        """Show the voxel size boxes that fit the shown tracks."""
        tracks = self.tracks_viewer.tracks
        if tracks is self._units_tracks:
            return
        self._units_tracks = tracks
        n_space = 3 if tracks is None else tracks.ndim - 1
        for i, spin in enumerate(self.voxel_spins):
            spin.setVisible(i >= len(self.voxel_spins) - n_space)
        self.voxel_label.setText(
            "Voxel size (z, y, x)" if n_space == 3 else "Voxel size (y, x)"
        )
        if tracks is not None and tracks.scale is not None:
            for spin, value in zip(
                self.voxel_spins[-n_space:], tracks.scale[1:], strict=True
            ):
                spin.setEnabled(False)
                spin.setValue(float(value))
            for spin in self.voxel_spins[:-n_space]:
                spin.setEnabled(False)
            self.voxel_label.setToolTip("The voxel size of the tracks.")
        else:
            # back to the user's own values
            for spin, value in zip(self.voxel_spins, self._user_voxel, strict=True):
                spin.setEnabled(True)
                spin.setValue(value)
            self.voxel_label.setToolTip(_VOXEL_TOOLTIP)
        if tracks is not None:
            self.set_diameter_from_data(quiet=True)

    def set_diameter_from_data(self, quiet: bool = False) -> None:
        """Set the nucleus diameter to the median over all nodes, and show the range
        of the per-frame diameter."""
        tracks = self.tracks_viewer.tracks
        if tracks is None:
            return
        graph = tracks.graph_solution
        if len(graph.node_ids()) == 0:
            return
        time_key = tracks.features.time_key
        df = graph.node_attrs(attr_keys=[td.DEFAULT_ATTR_KEYS.NODE_ID, time_key])
        node_ids = df[td.DEFAULT_ATTR_KEYS.NODE_ID].to_numpy()
        diameters = node_diameters(tracks, node_ids, self.voxel_size())
        known = None if diameters is None else np.isfinite(diameters)
        if diameters is None or not np.any(known):
            if not quiet:
                self.status.setText("The tracks have no num_pixels or area to use.")
            return
        self.diameter.setValue(float(np.median(diameters[known])))
        times = df[time_key].to_numpy()[known]
        first, last = times.min(), times.max()
        at_first = float(np.median(diameters[known][times == first]))
        at_last = float(np.median(diameters[known][times == last]))
        self.status.setText(
            f"Nucleus diameter: {at_first:.1f} µm in frame {first}, {at_last:.1f} µm "
            f"in frame {last}; median {self.diameter.value():.1f} µm."
        )

    def proofreaders(self) -> list[Proofreader]:
        """The proofreaders the settings ask for (distances in nucleus diameters)."""
        proofreaders: list[Proofreader] = []
        if self.jump_box.isChecked():
            proofreaders.append(
                JumpProofreader(
                    window=self.jump_window.value(),
                    factor=self.jump_factor.value(),
                    min_step=self.jump_min.value(),
                )
            )
        if self.close_box.isChecked():
            duplicate = self.duplicate_dist.value()
            proofreaders.append(
                CloseTracksProofreader(
                    close=self.close_dist.value(),
                    far=self.far_dist.value(),
                    min_close_frames=self.min_close_frames.value(),
                    flank_frames=self.flank_frames.value(),
                    duplicate=duplicate if duplicate > 0 else None,
                )
            )
        return proofreaders

    # ---------------------------------------------------------------- running

    def run(self) -> None:
        """Copy the tracks and run the chosen proofreaders in a background thread."""
        if self._worker is not None:
            return
        tracks = self.tracks_viewer.tracks
        if tracks is None:
            self.status.setText("Load tracks first.")
            return
        proofreaders = self.proofreaders()
        if not proofreaders:
            self.status.setText("Turn on at least one check.")
            return

        # record what was done on the old flags, then start afresh
        self._finish_recording()

        # copy on the main thread, so edits during the run can't change what it reads
        snapshot = TracksSnapshot.from_tracks(
            tracks,
            voxel_size=self.voxel_size(),
            default_diameter=self.diameter.value(),
            diameter_per_frame=self.per_frame.isChecked(),
        )
        self._run_tracks = tracks
        self._follow(tracks)
        self._changed_since_snapshot = False
        self._stop_event = threading.Event()
        self._set_flags([])
        self.progress_bar.setValue(0)
        self.status.setText(f"Checking {len(snapshot.node_ids)} nodes...")

        worker = create_worker(
            run_proofreaders,
            proofreaders,
            snapshot,
            self._relay.progress.emit,
            self._stop_event.is_set,
            _start_thread=False,
            # _on_errored handles errors: Stop is not an error, and real errors are
            # raised there once (by default superqt would raise them as well)
            _ignore_errors=True,
        )
        worker.returned.connect(self._on_returned)
        worker.errored.connect(self._on_errored)
        worker.finished.connect(self._on_finished)
        self._worker = worker
        self.run_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        worker.start()

    def stop(self) -> None:
        """Ask a running check to stop. It stops at its next progress check."""
        self._stop_event.set()

    @property
    def running(self) -> bool:
        return self._worker is not None

    def _on_progress(self, fraction: float) -> None:
        self.progress_bar.setValue(round(100 * fraction))

    def _on_returned(self, flags: list[Flag]) -> None:
        tracks = self._run_tracks
        if self.tracks_viewer.tracks is not tracks:
            # other tracks were loaded during the run
            self._drop_run()
            self.status.setText("Other tracks were loaded during the run. Run again.")
            return
        added = ensure_qc_features(tracks)
        if not write_scores(tracks, flags) and added:
            # nothing written, so nothing refreshed: show the new columns
            tracks.refresh.emit()
        self._set_flags(flags)
        # record the net changes from now on; edits made during the run are not
        # recorded, because the flags were not known yet
        self._tracker = ChangeTracker(tracks)
        self._auto = AutoLabels()
        self.progress_bar.setValue(100)
        if self._changed_since_snapshot:
            self._show_out_of_date()
        else:
            self.status.setText(
                f"{len(flags)} flags. Click one to go to it."
                if flags
                else "Nothing flagged with these settings."
            )

    def _on_errored(self, error: Exception) -> None:
        # no flags: nothing to record edits against
        self._drop_run()
        if isinstance(error, ProofreadingStopped):
            self.status.setText("Stopped.")
        else:
            self.status.setText(f"The check failed: {error}")
            raise error

    def _on_finished(self) -> None:
        self._worker = None
        self.run_button.setEnabled(True)
        self.stop_button.setEnabled(False)

    def _drop_run(self) -> None:
        """Forget the run: no flags, no recording."""
        self._tracker = None
        self._run_tracks = None
        self._follow(None)

    # ---------------------------------------------------------------- results

    def _set_flags(self, flags: list[Flag]) -> None:
        self.flags = list(flags)
        self._open_flag = None
        self._corrected = {}
        self._flags_of_node = {}
        for index, flag in enumerate(self.flags):
            for node in flag.nodes:
                self._flags_of_node.setdefault(int(node), []).append(index)
        self._filling = True
        try:
            self.table.setSortingEnabled(False)
            self.table.setRowCount(len(self.flags))
            for row, flag in enumerate(self.flags):
                score = QTableWidgetItem()
                score.setData(Qt.DisplayRole, round(flag.score, 2))
                score.setData(_FLAG_INDEX_ROLE, row)
                t0, t1 = flag.time_range
                items = {
                    _SCORE: score,
                    _CHECK: QTableWidgetItem(flag.detector),
                    _FRAMES: _SortItem(f"{t0}–{t1}" if t1 != t0 else str(t0), (t0, t1)),
                    _TRACKS: _SortItem(
                        ", ".join(str(t) for t in flag.track_ids), flag.track_ids
                    ),
                    _REASON: QTableWidgetItem(flag.reason),
                    _OUTCOME: QTableWidgetItem(""),
                }
                items[_REASON].setToolTip(flag.reason)
                for column, item in items.items():
                    self.table.setItem(row, column, item)
            self.table.setSortingEnabled(True)
            self.table.resizeRowsToContents()
        finally:
            self._filling = False
        self._update_open_label()
        self.refresh_outcomes()

    def _row_of_flag(self) -> dict[int, int]:
        """Table row of each flag index (rows can be sorted)."""
        return {
            self.table.item(row, _SCORE).data(_FLAG_INDEX_ROLE): row
            for row in range(self.table.rowCount())
        }

    def refresh_outcomes(self) -> None:
        """Show each flag's outcome, read from the qc_outcome column of the tracks."""
        tracks = self._run_tracks
        if tracks is None or not self.flags:
            return
        outcomes = flag_outcomes(tracks, self.flags)
        # sorting off while writing, or changing a cell in the sorted column moves
        # the rows that the next writes go to
        sorting = self.table.isSortingEnabled()
        self.table.setSortingEnabled(False)
        rows = self._row_of_flag()
        self._filling = True
        try:
            for index, outcome in enumerate(outcomes):
                item = self.table.item(rows[index], _OUTCOME)
                if item.text() != outcome:
                    item.setText(outcome)
        finally:
            self._filling = False
            self.table.setSortingEnabled(sorting)

    def flag_at_row(self, row: int) -> Flag:
        """The flag shown in a table row (rows can be sorted)."""
        return self.flags[self.table.item(row, _SCORE).data(_FLAG_INDEX_ROLE)]

    def outcome_at_row(self, row: int) -> str:
        return self.table.item(row, _OUTCOME).text()

    def _selected_index(self) -> int | None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        return self.table.item(rows[0].row(), _SCORE).data(_FLAG_INDEX_ROLE)

    def _on_row_selected(self) -> None:
        if self._filling:
            return
        index = self._selected_index()
        if index != self._open_flag:
            self._close_flag(done=False)
        if index is None:
            return
        self._open_flag = index
        self._update_open_label()
        self.show_flag(self.flags[index])

    def show_flag(self, flag: Flag) -> None:
        """Select the flag's nodes that still exist and centre the view on it."""
        tracks = self.tracks_viewer.tracks
        if tracks is None or tracks is not self._run_tracks:
            return
        graph = tracks.graph_solution
        nodes = [node for node in flag.nodes if graph.has_node(node)]
        if not nodes:
            self.status.setText("The nodes of this flag have been deleted.")
            return
        self.tracks_viewer.selected_nodes.add_list(nodes, append=False)
        focus = flag.focus_node if graph.has_node(flag.focus_node) else nodes[0]
        self.tracks_viewer.center_on_node(focus)

    def _close_flag(self, done: bool) -> None:
        """Close the open flag.

        Args:
            done: The user pressed Done: a flag without net changes is accepted. When
                False (the user went to another flag), it stays undecided.
        """
        index = self._open_flag
        self._open_flag = None
        self._update_open_label()
        tracks = self._run_tracks
        if index is None or tracks is None or index >= len(self.flags):
            return
        self._update_auto_labels()  # changes still waiting to be written
        if done and index not in self._corrected:
            written = accept_flag(tracks, self.flags[index])
            # a later change to the flag may still turn "accepted" into "corrected"
            self._auto.overridable.update(written)
        self.refresh_outcomes()

    def go_to_next(self, forward: bool = True) -> None:
        """Select the next (or previous) row without an outcome, wrapping around."""
        n = self.table.rowCount()
        if n == 0:
            return
        rows = self.table.selectionModel().selectedRows()
        current = rows[0].row() if rows else (-1 if forward else n)
        step = 1 if forward else -1
        for k in range(1, n + 1):
            row = (current + step * k) % n
            if not self.outcome_at_row(row):
                self.table.selectRow(row)
                return
        self.status.setText("All flags have an outcome.")

    def done_and_next(self) -> None:
        """Close the open flag (corrected or accepted) and go to the next one."""
        self._close_flag(done=True)
        self.go_to_next(forward=True)

    def _update_open_label(self) -> None:
        if self._open_flag is None:
            self.open_label.setText("")
            return
        changes = self._corrected.get(self._open_flag, [])
        self.open_label.setText(
            f"Flag open, changed: {', '.join(changes)}. It is saved as 'corrected'."
            if changes
            else "Flag open, no changes: 'Done && next' saves it as 'accepted'."
        )

    # ---------------------------------------------------------------- selection

    def _selected_nodes(self) -> list[int]:
        tracks = self.tracks_viewer.tracks
        if tracks is None:
            return []
        return existing_nodes(tracks, self.tracks_viewer.selected_nodes.as_list)

    def _forget_auto(self, nodes) -> None:
        """A person decided on these nodes: never change them automatically."""
        for node in nodes:
            self._auto.written.pop(node, None)
            self._auto.before.pop(node, None)
            self._auto.overridable.discard(node)

    def mark_selection(self, outcome: str) -> None:
        """Set qc_outcome on the selected nodes."""
        tracks = self.tracks_viewer.tracks
        nodes = self._selected_nodes()
        if tracks is None or not nodes:
            self.status.setText("Select nodes first.")
            return
        self._forget_auto(nodes)
        write_outcome(tracks, nodes, outcome, note="marked by hand")
        self.status.setText(f"{len(nodes)} nodes marked as {outcome}.")

    def toggle_interesting(self) -> None:
        """Mark the selected nodes as interesting, or unmark them if all are."""
        tracks = self.tracks_viewer.tracks
        nodes = self._selected_nodes()
        if tracks is None or not nodes:
            self.status.setText("Select nodes first.")
            return
        ensure_qc_features(tracks)
        value = not all(bool(v) for v in tracks.get_nodes_attr(nodes, QC_INTERESTING))
        set_interesting(tracks, nodes, value)
        self.status.setText(
            f"{len(nodes)} nodes {'marked' if value else 'unmarked'} as interesting."
        )

    # ---------------------------------------------------------------- recording

    def _on_action_applied(self, action) -> None:
        """Note edits: they make flags out of date, and are recorded as outcomes."""
        tracks = self._followed_tracks
        if tracks is None or not is_structural(tracks, action):
            return
        self._changed_since_snapshot = True
        if self._tracker is None or self.running or not self.record_edits.isChecked():
            return
        if self._tracker.apply(action, self._open_flag):
            self._schedule_update()

    def _schedule_update(self) -> None:
        """Update the labels once the whole edit (or undo) is done, not halfway."""
        if not self._update_pending:
            self._update_pending = True
            QTimer.singleShot(0, self._update_auto_labels)

    def _update_auto_labels(self) -> None:
        """Make the automatic outcomes match the net changes so far, in one write."""
        self._update_pending = False
        tracker, tracks = self._tracker, self._run_tracks
        if tracker is None or tracks is None:
            return
        desired: dict[int, tuple[str, str]] = {}
        corrected: dict[int, list[str]] = {}
        for node, items in tracker.net_changes().items():
            texts = [text for text, _ in items]
            owners = {owner for _, owner in items if owner is not None}
            owners |= set(self._flags_of_node.get(node, ()))
            owners = {o for o in owners if o < len(self.flags)}
            if owners:
                names = sorted({self.flags[o].detector for o in owners})
                desired[node] = (CORRECTED, f"{'/'.join(names)}: {', '.join(texts)}")
                for owner in owners:
                    corrected.setdefault(owner, [])
                    corrected[owner] += [t for t in texts if t not in corrected[owner]]
            else:
                desired[node] = (MISSED, ", ".join(texts))
        for owner in corrected:
            flag = self.flags[owner]
            for node in flag.anchor_nodes or (flag.focus_node,):
                desired.setdefault(int(node), (CORRECTED, flag.detector))
        self._corrected = corrected
        apply_auto_labels(tracks, desired, self._auto)
        self._update_open_label()
        self.refresh_outcomes()

    def _finish_recording(self) -> None:
        """Write what is still pending and stop recording (new run, other tracks)."""
        with contextlib.suppress(RuntimeError):
            self._close_flag(done=False)
            self._update_auto_labels()
        self._tracker = None

    # ---------------------------------------------------------------- tracks

    def _show_out_of_date(self) -> None:
        self.status.setText(
            f"{len(self.flags)} flags. The tracks have changed since the run started, "
            "so some flags may be out of date. Run again to refresh them."
        )

    def _on_tracks_updated(self, *_args) -> None:
        self._update_units()
        if self._run_tracks is None:
            return
        if self.tracks_viewer.tracks is not self._run_tracks:
            if not self.running:
                # the pending labels go to the tracks they belong to
                self._finish_recording()
                self._set_flags([])
                self._drop_run()
                self.status.setText("Other tracks are shown. Run again to check them.")
            # a running check notices this itself when it returns
            return
        if not self.running:
            self.refresh_outcomes()
            if self.flags and self._changed_since_snapshot:
                self._show_out_of_date()

    def _follow(self, tracks) -> None:
        """Listen to the actions applied to these tracks (None: to no tracks)."""
        if self._followed_tracks is tracks:
            return
        if self._followed_tracks is not None:
            with contextlib.suppress(ValueError, KeyError, RuntimeError):
                self._followed_tracks.action_applied.disconnect(self._on_action_applied)
        self._followed_tracks = tracks
        if tracks is not None:
            tracks.action_applied.connect(self._on_action_applied)

    def cleanup(self) -> None:
        """Write pending outcomes, stop a running check and stop following the
        TracksViewer, which outlives this widget. Called by MenuManager when the dock
        is destroyed.
        """
        self._finish_recording()
        self._stop_event.set()
        if self._worker is not None:
            for signal, slot in (
                (self._worker.returned, self._on_returned),
                (self._worker.errored, self._on_errored),
                (self._worker.finished, self._on_finished),
            ):
                with contextlib.suppress(TypeError, RuntimeError):
                    signal.disconnect(slot)
        with contextlib.suppress(TypeError, RuntimeError):
            self._relay.progress.disconnect(self._on_progress)
        with contextlib.suppress(ValueError, KeyError, RuntimeError):
            self.tracks_viewer.tracks_updated.disconnect(self._on_tracks_updated)
        self._follow(None)
