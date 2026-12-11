"""Compare with original...: what a person changed in the tracker's output.

Asks for the original tracking (the tracker's output, a geff folder), loads it in a
background thread, compares it with the tracks loaded now (the corrected version,
see proofreading.compare) and shows the label counts, with a button to save the
link and node tables for training. The loaded tracks are only read.

Units: positions in µm, as for the proofreading (the session's voxel size, or the
geff's axes scale when funtracks applied it on import); distances are compared in
nucleus diameters.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from napari.qt.threading import create_worker
from qtpy.QtCore import QObject, Qt, QTimer
from qtpy.QtGui import QFont
from qtpy.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from napari_track_edit.import_export.menus.file_dialog_options import (
    load_dialog_options,
)
from napari_track_edit.proofreading.compare import (
    CORRECTED_KEY,
    CompareError,
    Comparison,
    compare,
    node_reviews,
    reviewed_nodes,
)
from napari_track_edit.proofreading.snapshot import TracksSnapshot, geff_axes_scale

TITLE = "Compare with original"

#: Rows of the summary table: a section title (str) or (summary key, label, tooltip).
#: Indented labels are parts of the row above.
SUMMARY_ROWS: list = [
    "Links",
    ("links_kept", "Kept", "Links in both versions."),
    ("links_removed", "Removed", "Links of the original that were removed."),
    (
        "relinked",
        "    relinked",
        (
            "Both nodes kept; the target got a parent it did not have (the link was "
            "replaced by another one)."
        ),
    ),
    (
        "unlinked",
        "    cut (unlinked)",
        "Both nodes kept; the target got no new parent: the track was cut here.",
    ),
    (
        "removed_endpoint_deleted",
        "    with a deleted node",
        "The source or the target of the link was deleted.",
    ),
    ("links_added", "Added", "Links only in the corrected version."),
    "Nodes",
    ("nodes_kept", "Kept", "Nodes in both versions (same id, same frame)."),
    ("nodes_deleted", "Deleted", "Nodes of the original that were deleted."),
    (
        "deleted_tracklets",
        "    in tracklets",
        "Number of tracklets of the original with deleted nodes.",
    ),
    (
        "fragments_merged",
        "    merged into a neighbour",
        (
            "Over-segmentation fixed by merging the fragment into the next nucleus "
            "of the same frame, which grew by about the fragment's size."
        ),
    ),
    ("nodes_added", "Added", "Nodes only in the corrected version."),
    (
        "added_split_from",
        "    split off a kept node",
        (
            "Under-segmentation fixed by splitting: an added node next to a kept node "
            "that shrank."
        ),
    ),
    ("resegmented", "Resegmented or moved", ""),  # tooltip with the thresholds
    "Divisions",
    ("division_added", "Added", "A kept node got a second child (missed division)."),
    (
        "division_removed",
        "Removed",
        "A kept node lost a child of its division (false or shifted division).",
    ),
    "All track starts and ends",
    (
        "starts",
        "Starts after the first frame",
        (
            "Kept nodes without parent in the original, after its first frame: all "
            "of them, at any position and of any track length. The 'Track starts "
            "and ends' list shows only some of them (not near the first frames or "
            "the border, segments long enough)."
        ),
    ),
    ("starts_joined", "    joined to a parent", "They got a parent."),
    (
        "ends",
        "Ends before the last frame",
        (
            "Kept nodes without child in the original, before its last frame: all "
            "of them, at any position and of any track length. The 'Track starts "
            "and ends' list shows only some of them (not near the last frames or "
            "the border, segments long enough)."
        ),
    ),
    ("ends_extended", "    extended", "They got a child."),
    ("merges_added", "Merges added", "Nodes that got a second parent."),
    "Checked in the corrected version",
    (
        "checked_nodes",
        "Checked nodes (incoming link)",
        (
            "Nodes whose incoming link was marked as reviewed in Proofreading "
            "(qc_reviewed) or that have the 'corrected' flag of older versions of "
            "the plugin."
        ),
    ),
    ("checked_qc_reviewed", "    reviewed (qc_reviewed)", ""),
    ("checked_corrected", "    'corrected' flag (older versions)", ""),
    (
        "checked_starts",
        "Track starts confirmed",
        (
            "Starts marked as correct in the 'Track starts and ends' list "
            "(qc_start_reviewed)."
        ),
    ),
    (
        "checked_ends",
        "Track ends confirmed",
        "Ends marked as correct in the 'Track starts and ends' list (qc_end_reviewed).",
    ),
    (
        "checked_one_node_segments",
        "One-node segments confirmed",
        (
            "Segments of one node marked as correct in the 'Segment size' list "
            "(qc_node_reviewed)."
        ),
    ),
]

_last_dir = ""


# ----------------------------------------------------------------- loading


def find_geff(path: Path | str) -> Path:
    """The geff store at path, or the only one directly inside it.

    Raises:
        CompareError: Neither is a geff.
    """
    from geff_spec import GeffMetadata

    path = Path(path)

    def is_geff(p: Path) -> bool:
        try:
            GeffMetadata.read(p)
        except Exception:  # noqa: BLE001 - any failure: not a readable geff
            return False
        return True

    if is_geff(path):
        return path
    inside = (
        [p for p in path.iterdir() if p.is_dir() and is_geff(p)]
        if path.is_dir()
        else []
    )
    if len(inside) == 1:
        return inside[0]
    raise CompareError(
        f"{path} is not a geff: no geff metadata found. Choose the .geff folder of "
        "the original tracks."
    )


def load_original(
    geff: Path,
    corrected: TracksSnapshot,
    *,
    voxel_size,
    default_diameter: float,
    diameter_per_frame: bool,
    diameter_window: int,
) -> TracksSnapshot:
    """Load the original tracks from a geff and copy them like the corrected ones.

    The positions are in world units if the geff's axes declare a scale (funtracks
    applies it on import, which is then also the voxel size); otherwise they are
    pixels, scaled by voxel_size like those of the corrected version.

    Raises:
        CompareError: The tracks have another number of space dimensions.
    """
    from funtracks.import_export import import_from_geff

    tracks = import_from_geff(geff)
    n_space = tracks.ndim - 1
    if n_space != corrected.positions.shape[1]:
        raise CompareError(
            f"The original is {n_space}D + time and the loaded tracks are "
            f"{corrected.positions.shape[1]}D + time: not the same tracking."
        )
    axes = geff_axes_scale(geff)
    world = axes is not None and tracks.scale is None
    if axes is not None and len(axes) == n_space:
        voxel_size = axes
    return TracksSnapshot.from_tracks(
        tracks,
        voxel_size=voxel_size,
        default_diameter=default_diameter,
        diameter_per_frame=diameter_per_frame,
        diameter_window=diameter_window,
        positions_in_world=world,
    )


def _load_and_compare(geff: Path, corrected: TracksSnapshot, options: dict, extra):
    """Worker: yields the stage, returns the Comparison."""
    yield "Loading the original tracks"
    original = load_original(geff, corrected, **options)
    yield "Comparing"
    return compare(original, corrected, **extra)


# ----------------------------------------------------------------- job


class CompareJob(QObject):
    """One comparison: the progress dialog, the worker, then the summary.

    Attributes:
        geff: The original's geff.
        worker: The background worker (None once finished).
        progress: The busy dialog while the worker runs.
        summary_dialog: The summary, once the comparison is done.
        result: The comparison, once done.
    """

    def __init__(self, parent: QWidget, geff: Path, corrected, session):
        super().__init__(parent)
        self._parent = parent
        self.geff = geff
        self.result: Comparison | None = None
        self.summary_dialog: CompareSummaryDialog | None = None
        self.cancelled = False
        self.voxel_size = tuple(float(v) for v in session.voxel_size())
        options = {
            "voxel_size": self.voxel_size,
            "default_diameter": float(session.diameter),
            "diameter_per_frame": bool(session.per_frame),
            "diameter_window": int(session.diameter_window),
        }
        # copied now, on the main thread: edits made meanwhile are not compared
        self.corrected = TracksSnapshot.from_tracks(
            corrected, positions_in_world=session.positions_in_world, **options
        )
        extra = {
            "reviewed": reviewed_nodes(corrected),
            "corrected_flags": reviewed_nodes(corrected, CORRECTED_KEY),
            "node_reviewed": node_reviews(corrected),
            "score_settings": session.settings,
        }
        self._stage = "Starting"
        self._started = time.perf_counter()
        self.progress = QProgressDialog(parent)
        self.progress.setWindowTitle(TITLE)
        self.progress.setRange(0, 0)  # busy
        self.progress.setMinimumDuration(0)
        self.progress.setAutoClose(False)
        self.progress.setAutoReset(False)
        self.progress.setWindowModality(Qt.NonModal)
        self.progress.canceled.connect(self.cancel)
        self._timer = QTimer(self)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self._show_stage)

        self.worker = create_worker(
            _load_and_compare,
            geff,
            self.corrected,
            options,
            extra,
            _start_thread=False,
            _ignore_errors=True,  # shown in _on_errored
        )
        self.worker.yielded.connect(self._on_stage)
        self.worker.returned.connect(self._on_returned)
        self.worker.errored.connect(self._on_errored)
        self.worker.finished.connect(self._on_finished)

    @property
    def running(self) -> bool:
        return self.worker is not None

    def start(self) -> None:
        self._show_stage()
        self.progress.show()
        self._timer.start()
        self.worker.start()

    def cancel(self) -> None:
        """Stop waiting: the result is dropped (loading itself cannot be
        interrupted and finishes in the background)."""
        if self.worker is None:
            return
        self.cancelled = True
        self.worker.quit()
        self._close_progress()

    def _on_stage(self, stage: str) -> None:
        self._stage = stage
        self._show_stage()

    def _show_stage(self) -> None:
        seconds = time.perf_counter() - self._started
        self.progress.setLabelText(
            f"{self._stage}... {seconds:.0f} s\n{self.geff}\n"
            "Loading takes a while for large tracks; you can keep working."
        )

    def _close_progress(self) -> None:
        self._timer.stop()
        self.progress.hide()

    def _on_returned(self, result: Comparison) -> None:
        if self.cancelled:
            return
        self.result = result
        self.summary_dialog = CompareSummaryDialog(
            result, self.geff, self.voxel_size, self._parent
        )
        self.summary_dialog.show()

    def _on_errored(self, error: Exception) -> None:
        if self.cancelled:
            return
        self._close_progress()
        if isinstance(error, CompareError):
            text = str(error)
        else:
            text = (
                f"Could not load or compare {self.geff}:\n"
                f"{type(error).__name__}: {error}"
            )
        QMessageBox.warning(self._parent, TITLE, text)

    def _on_finished(self) -> None:
        self._close_progress()
        self.worker = None


# ----------------------------------------------------------------- summary


class CompareSummaryDialog(QDialog):
    """The label counts of a comparison, and Save table..."""

    def __init__(
        self,
        result: Comparison,
        geff: Path,
        voxel_size,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.result = result
        self.geff = Path(geff)
        self.setWindowTitle(TITLE)
        self.saved: tuple[Path, Path] | None = None
        summary = result.summary(in_frame_range=True)
        nodes = result.nodes
        diameter = float(np.nanmedian(nodes["diameter"])) if len(nodes) else np.nan
        settings = result.settings

        layout = QVBoxLayout(self)
        in_range = nodes["in_frame_range"].to_numpy(bool)
        t_range = nodes.loc[in_range, "t"]
        frames = (
            f"frames {int(t_range.min())}-{int(t_range.max())}" if len(t_range) else ""
        )
        cropped = int((~in_range).sum())
        lines = [
            f"Original: {self.geff}",
            "Corrected: the tracks loaded now",
            f"Counts within the corrected version's {frames}"
            + (
                f" ({cropped} original nodes outside them are left out)."
                if cropped
                else "."
            ),
            (
                f"Voxel size ({', '.join(('z', 'y', 'x')[-len(voxel_size) :])}): "
                f"{', '.join(f'{v:g}' for v in voxel_size)} µm; "
                f"median nucleus diameter {diameter:.1f} µm."
            ),
            *(f"Warning: {text}." for text in result.warnings),
        ]
        self.info = QLabel("\n".join(lines))
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.info)

        resegment_tip = (
            f"Kept nodes that grew by more than "
            f"{(2**settings.resegment_log2 - 1) * 100:.0f} %, shrank by more than "
            f"{(1 - 2**-settings.resegment_log2) * 100:.0f} % or moved by more "
            f"than {settings.resegment_move:g} nucleus diameters "
            f"(about {settings.resegment_move * diameter:.1f} µm)."
        )
        self.table = QTableWidget(0, 2, self)
        self.table.setHorizontalHeaderLabels(["", "Count"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.NoSelection)
        bold = QFont()
        bold.setBold(True)
        #: summary key -> table row
        self.rows: dict[str, int] = {}
        for entry in SUMMARY_ROWS:
            row = self.table.rowCount()
            self.table.insertRow(row)
            if isinstance(entry, str):
                item = QTableWidgetItem(entry)
                item.setFont(bold)
                self.table.setItem(row, 0, item)
                self.table.setSpan(row, 0, 1, 2)
                continue
            key, label, tip = entry
            if key == "resegmented":
                tip = resegment_tip
            name = QTableWidgetItem(label)
            count = QTableWidgetItem(f"{summary[key]:,}".replace(",", " "))
            count.setTextAlignment(int(Qt.AlignRight | Qt.AlignVCenter))
            for item in (name, count):
                item.setToolTip(tip)
            self.table.setItem(row, 0, name)
            self.table.setItem(row, 1, count)
            self.rows[key] = row
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.setMinimumSize(380, 480)
        layout.addWidget(self.table)

        buttons = QDialogButtonBox(QDialogButtonBox.Close, parent=self)
        self.save_button = QPushButton("Save table...")
        self.save_button.setToolTip(
            "Save the link and node tables (one row per link / node of either "
            "version, with every label) as parquet or CSV."
        )
        buttons.addButton(self.save_button, QDialogButtonBox.ActionRole)
        buttons.rejected.connect(self.reject)
        self.save_button.clicked.connect(lambda: self.save_table())
        layout.addWidget(buttons)

    def count(self, key: str) -> int:
        """The count shown for a summary key."""
        text = self.table.item(self.rows[key], 1).text()
        return int(text.replace(" ", ""))

    def save_table(self, path: Path | str | None = None) -> tuple[Path, Path] | None:
        """Save the tables (asks for the file without path).

        Returns:
            The link and node tables' paths, or None (cancelled or failed).
        """
        if path is None:
            start = str(Path(_last_dir or self.geff.parent) / "comparison.parquet")
            path, chosen = QFileDialog.getSaveFileName(
                self,
                "Save comparison table",
                start,
                "Parquet (*.parquet);;CSV (*.csv)",
            )
            if not path:
                return None
            path = Path(path)
            if path.suffix.lower() not in (".parquet", ".csv"):
                path = path.with_suffix(
                    ".csv" if "csv" in chosen.lower() else ".parquet"
                )
        path = Path(path)
        try:
            self.saved = self.result.save(path)
        except ImportError as e:
            QMessageBox.warning(
                self, TITLE, f"Saving as parquet needs pyarrow ({e}). Save as CSV."
            )
            return None
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, TITLE, f"Could not save the table:\n{e}")
            return None
        links, nodes = self.saved
        QMessageBox.information(
            self, TITLE, f"Saved\n{links}\n{nodes}\n(one row per link / node)."
        )
        return self.saved


# ----------------------------------------------------------------- entry


def open_compare_dialog(parent: QWidget, viewer, session) -> None:
    """Ask for the original tracking and compare the loaded tracks with it.

    Args:
        parent: Parent of the dialogs.
        viewer: The napari viewer (unused: the session knows the tracks).
        session: The ProofreadingSession: its tracks are the corrected version, and
            its voxel size, units and diameter settings are used for both versions.
    """
    global _last_dir
    del viewer
    job = getattr(parent, "_compare_job", None)
    if job is not None and job.running and not job.cancelled:
        job.progress.show()
        job.progress.raise_()
        return
    tracks = session.tracks
    if tracks is None:
        QMessageBox.information(parent, TITLE, "Load the corrected tracks first.")
        return
    folder = QFileDialog.getExistingDirectory(
        parent,
        "Select the original tracks (the tracker's output, a .geff folder)",
        _last_dir,
        load_dialog_options(directories=True),
    )
    if not folder:
        return
    _last_dir = str(Path(folder).parent)
    try:
        geff = find_geff(folder)
    except CompareError as e:
        QMessageBox.warning(parent, TITLE, str(e))
        return
    job = CompareJob(parent, geff, tracks, session)
    parent._compare_job = job
    job.start()
