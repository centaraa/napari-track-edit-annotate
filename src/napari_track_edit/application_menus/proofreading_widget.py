"""Widget that runs proofreaders in the background and lists what they flag.

Clicking a flag selects its nodes and centres the view on it, so the user can check
it and fix it with the normal editing tools (see issue #228).
"""

from __future__ import annotations

import contextlib
import threading

import napari
from napari.qt.threading import FunctionWorker, create_worker
from qtpy.QtCore import QObject, Qt, Signal
from qtpy.QtWidgets import (
    QAbstractItemView,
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

COLUMNS = ["Score", "Check", "Frames", "Tracks", "Reason", "Done"]
_SCORE, _CHECK, _FRAMES, _TRACKS, _REASON, _DONE = range(len(COLUMNS))
_FLAG_INDEX_ROLE = Qt.UserRole + 1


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
        self._changed_since_snapshot = False  # tracks edited after the last snapshot
        self._worker: FunctionWorker | None = None
        self._stop_event = threading.Event()
        self._relay = _ProgressRelay()
        self._relay.progress.connect(self._on_progress)

        layout = QVBoxLayout()
        layout.addWidget(self._make_settings())
        layout.addLayout(self._make_run_controls())
        layout.addWidget(self._make_results())
        self.setLayout(layout)

        self.tracks_viewer.tracks_updated.connect(self._on_tracks_updated)
        self._update_units()

    # ---------------------------------------------------------------- layout

    def _make_settings(self) -> QWidget:
        box = QGroupBox("Settings")
        form = QFormLayout()

        self.diameter = _spin(10.0, 0.01, 10000.0, 1.0)
        self.diameter.setToolTip(
            "Typical nucleus diameter. The distances below are multiples of it.\n"
            "Distances use the tracks' world coordinates: µm when the voxel size is "
            "set in µm, pixels when no voxel size is set."
        )
        form.addRow("Nucleus diameter", self.diameter)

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

        navigation = QHBoxLayout()
        self.previous_button = QPushButton("Previous")
        self.previous_button.clicked.connect(lambda: self.go_to_next(forward=False))
        self.next_button = QPushButton("Done && next")
        self.next_button.setToolTip(
            "Tick the current flag as done and go to the next one that is not done."
        )
        self.next_button.clicked.connect(self.done_and_next)
        navigation.addWidget(self.previous_button)
        navigation.addWidget(self.next_button)
        layout.addLayout(navigation)

        box.setLayout(layout)
        return box

    # ---------------------------------------------------------------- running

    def proofreaders(self) -> list[Proofreader]:
        """The proofreaders the settings ask for, with distances in world units."""
        diameter = self.diameter.value()
        proofreaders: list[Proofreader] = []
        if self.jump_box.isChecked():
            proofreaders.append(
                JumpProofreader(
                    window=self.jump_window.value(),
                    factor=self.jump_factor.value(),
                    min_step=self.jump_min.value() * diameter,
                )
            )
        if self.close_box.isChecked():
            duplicate = self.duplicate_dist.value()
            proofreaders.append(
                CloseTracksProofreader(
                    close_dist=self.close_dist.value() * diameter,
                    far_dist=self.far_dist.value() * diameter,
                    min_close_frames=self.min_close_frames.value(),
                    flank_frames=self.flank_frames.value(),
                    duplicate_dist=duplicate * diameter if duplicate > 0 else None,
                )
            )
        return proofreaders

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

        # copy on the main thread, so edits during the run can't change what it reads
        snapshot = TracksSnapshot.from_tracks(tracks)
        self._run_tracks = tracks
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
        if self.tracks_viewer.tracks is not self._run_tracks:
            # other tracks were loaded during the run
            self._run_tracks = None
            self.status.setText("Other tracks were loaded during the run. Run again.")
            return
        self._set_flags(flags)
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
        if isinstance(error, ProofreadingStopped):
            self.status.setText("Stopped.")
        else:
            self.status.setText(f"The check failed: {error}")
            raise error

    def _on_finished(self) -> None:
        self._worker = None
        self.run_button.setEnabled(True)
        self.stop_button.setEnabled(False)

    # ---------------------------------------------------------------- results

    def _set_flags(self, flags: list[Flag]) -> None:
        self.flags = list(flags)
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(self.flags))
        for row, flag in enumerate(self.flags):
            score = QTableWidgetItem()
            score.setData(Qt.DisplayRole, round(flag.score, 2))
            score.setData(_FLAG_INDEX_ROLE, row)
            t0, t1 = flag.time_range
            done = QTableWidgetItem()
            done.setFlags(
                Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable
            )
            done.setCheckState(Qt.Unchecked)
            items = {
                _SCORE: score,
                _CHECK: QTableWidgetItem(flag.detector),
                _FRAMES: _SortItem(f"{t0}–{t1}" if t1 != t0 else str(t0), (t0, t1)),
                _TRACKS: _SortItem(
                    ", ".join(str(t) for t in flag.track_ids), flag.track_ids
                ),
                _REASON: QTableWidgetItem(flag.reason),
                _DONE: done,
            }
            items[_REASON].setToolTip(flag.reason)
            for column, item in items.items():
                self.table.setItem(row, column, item)
        self.table.setSortingEnabled(True)
        self.table.resizeRowsToContents()

    def flag_at_row(self, row: int) -> Flag:
        """The flag shown in a table row (rows can be sorted)."""
        return self.flags[self.table.item(row, _SCORE).data(_FLAG_INDEX_ROLE)]

    def is_done(self, row: int) -> bool:
        return self.table.item(row, _DONE).checkState() == Qt.Checked

    def _on_row_selected(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if rows:
            self.show_flag(self.flag_at_row(rows[0].row()))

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

    def go_to_next(self, forward: bool = True) -> None:
        """Select the next (or previous) row that is not done, wrapping around."""
        n = self.table.rowCount()
        if n == 0:
            return
        rows = self.table.selectionModel().selectedRows()
        current = rows[0].row() if rows else (-1 if forward else n)
        step = 1 if forward else -1
        for k in range(1, n + 1):
            row = (current + step * k) % n
            if not self.is_done(row):
                self.table.selectRow(row)
                return
        self.status.setText("All flags are done.")

    def done_and_next(self) -> None:
        """Tick the selected flag as done and go to the next one."""
        rows = self.table.selectionModel().selectedRows()
        if rows:
            self.table.item(rows[0].row(), _DONE).setCheckState(Qt.Checked)
        self.go_to_next(forward=True)

    # ---------------------------------------------------------------- tracks

    def _update_units(self) -> None:
        tracks = self.tracks_viewer.tracks
        unit = "µm" if tracks is None or tracks.scale is not None else "px"
        self.diameter.setSuffix(f" {unit}")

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
                self._set_flags([])
                self._run_tracks = None
                self.status.setText("Other tracks are shown. Run again to check them.")
            # a running check notices this itself when it returns
            return
        self._changed_since_snapshot = True
        if self.flags and not self.running:
            self._show_out_of_date()

    def cleanup(self) -> None:
        """Stop a running check and stop following the TracksViewer, which outlives
        this widget. Called by MenuManager when the dock is destroyed.
        """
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
