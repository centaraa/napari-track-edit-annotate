"""Compare with original...: what a person changed in the tracker's output.

Asks for the original tracking (the tracker's output, a geff folder), loads it in a
background thread, compares it with the tracks loaded now (the corrected version,
see proofreading.compare) and shows the label counts, with a button to save the
link and node tables for training and one to add the comparison to a library of
corrected movies (see proofreading.tuning). The loaded tracks are only read.

Frame window: the counts cover the frames to proofread of the loaded (corrected)
tracks, as set in the Proofreading settings tab (kept in their geff; see
proofreading.geff_meta); "Whole movie" there means the whole movie. The window
stored in the original's geff is not used.

Add to library...: the library folder is the one remembered in the user's defaults
(the "Tune from corrected movies" section of the Proofreading settings tab), and is
remembered when another one is chosen here; the section then lists the new movie
(ProofreadingSession.notify_library_changed). The name offered is the corrected
geff's (for funtracks' tracks.geff its folder's), else the original's: the same as
tuning_cli add. It asks before replacing an entry of that name (a folder that is not
an entry is never replaced). When the library holds the same movie (the same
original tracking, see tuning.find_duplicates) under another name, it offers to
replace that older entry (the default), to add anyway (it then counts twice) or to
cancel. The entry is written in a background
thread (the dialog shows that it is busy) and records the corrected geff's path, or
"loaded in napari (unsaved)" when the tracks were edited since they were loaded or
saved (or never were). A comparison without a node in its frames to proofread is
not added.

Units: positions in µm, as for the proofreading (the session's voxel size, or the
geff's axes scale when funtracks applied it on import); distances are compared in
nucleus diameters.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from napari.qt.threading import create_worker
from qtpy.QtCore import QEventLoop, QObject, Qt, QTimer
from qtpy.QtGui import QFont
from qtpy.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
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
from napari_track_edit.proofreading.geff_meta import (
    get_frame_window,
    get_geff_path,
)
from napari_track_edit.proofreading.snapshot import TracksSnapshot, geff_axes_scale
from napari_track_edit.proofreading.tuning import (
    META_FILE,
    add_to_library,
    default_entry_name,
    find_duplicates,
    movie_fingerprint,
    remove_from_library,
    safe_name,
)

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
        "Nodes confirmed (segmentation OK)",
        (
            "Nodes whose segmentation and size were marked as correct "
            "(qc_node_reviewed): 'Node reviewed' on selected nodes, or 'Node correct' "
            "on a one-node item of the 'Segment size' list."
        ),
    ),
    (
        "checked_divisions",
        "Divisions confirmed",
        (
            "Divisions confirmed as a whole (qc_division_reviewed on the dividing "
            "node: 'Division reviewed' on a selected mother or daughter, or 'Links "
            "correct' on an item of a division list) that still divide and whose "
            "daughters all have their incoming link checked."
        ),
    ),
]

_last_dir = ""
#: What add_to_library records as the corrected version's path when the tracks
#: were not loaded from or saved to a geff, or were edited since.
LOADED_IN_NAPARI = "loaded in napari (unsaved)"
#: The answers to "the library holds this movie already" (ask_duplicate).
DUPLICATE_REPLACE, DUPLICATE_ADD, DUPLICATE_CANCEL = "replace", "add", "cancel"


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
        self.session = session
        self.voxel_size = tuple(float(v) for v in session.voxel_size())
        #: The frames to proofread (None: whole movie): the corrected tracks'.
        self.frames, self.frames_source = frames_to_compare(corrected)
        corrected_path = get_geff_path(corrected)
        #: The geff the corrected tracks came from or went to (also when edited
        #: since): the library entry's name by default.
        self.corrected_geff = get_geff_path(corrected, edited=True)
        #: Recorded with the comparison in a library.
        self.record = {
            "score_settings": session.settings,
            "review_settings": getattr(session, "review_settings", None),
            "corrected_path": (
                LOADED_IN_NAPARI if corrected_path is None else str(corrected_path)
            ),
            "extra": {"frames_source": self.frames_source},
        }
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
            "frames": self.frames,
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
            result,
            self.geff,
            self.voxel_size,
            self._parent,
            record=self.record,
            session=self.session,
            frames_source=self.frames_source,
            corrected_geff=self.corrected_geff,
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


#: Where the frames to proofread of a comparison come from (frames_to_compare).
FRAMES_OF_TRACKS = "set for the loaded tracks"
NO_FRAMES = "none set"


def frames_to_compare(corrected) -> tuple[tuple[int, int] | None, str]:
    """The frames to proofread for a comparison and where they come from: those of
    the corrected (loaded) tracks, or none (the whole movie). The window stored in
    the original's geff is not used: "Whole movie" means the whole movie."""
    frames = get_frame_window(corrected)
    if frames is not None:
        return frames, FRAMES_OF_TRACKS
    return None, NO_FRAMES


def describe_window(result: Comparison, source: str = "") -> str:
    """Which frames the counts cover, for the summary."""
    window = result.window
    span = "" if window is None else f"frames {window[0]}–{window[1]}"
    if result.frames is None:
        return f"Counts within the corrected version's {span}".rstrip()
    first, last = result.frames
    text = f"Counts within the frames to proofread, {first}–{last}"
    if source and source != NO_FRAMES:
        text += f" ({source})"
    if window is not None and window != result.frames:
        text += f" (with nodes: {span})"
    elif window is None:
        text += " (no nodes there)"
    return text


class AddToLibraryDialog(QDialog):
    """Asks for the library folder (the remembered one by default) and the movie's
    name in it."""

    def __init__(self, folder: str, name: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Add to library")
        layout = QVBoxLayout(self)
        intro = QLabel(
            "A library is a folder of corrected movies, one entry per movie: the "
            "label tables, the original tracks and the settings used. The list "
            "thresholds can be tuned from it (Proofreading settings tab, Tune from "
            "corrected movies)."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)
        form = QFormLayout()
        row = QHBoxLayout()
        self.folder = QLineEdit(folder)
        self.folder.setPlaceholderText("Choose a folder")
        self.folder.setToolTip("The library folder (remembered for next time).")
        self.browse = QPushButton("Choose...")
        self.browse.clicked.connect(self._browse)
        row.addWidget(self.folder, 1)
        row.addWidget(self.browse)
        form.addRow("Library folder", row)
        self.name = QLineEdit(name)
        self.name.setToolTip(
            "The movie's name in the library (its entry's folder name; characters "
            "not allowed in file names become _)."
        )
        form.addRow("Movie name", self.name)
        layout.addLayout(form)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.ok_button = buttons.button(QDialogButtonBox.Ok)
        self.ok_button.setText("Add")
        layout.addWidget(buttons)
        self.folder.textChanged.connect(self._update_ok)
        self.name.textChanged.connect(self._update_ok)
        self._update_ok()

    def _browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self,
            "Library of corrected movies (a folder)",
            self.folder.text(),
            load_dialog_options(directories=True),
        )
        if folder:
            self.folder.setText(folder)

    def _update_ok(self) -> None:
        self.ok_button.setEnabled(
            bool(self.folder.text().strip() and self.name.text().strip())
        )

    def values(self) -> tuple[str, str]:
        """(folder, name) as entered."""
        return self.folder.text().strip(), self.name.text().strip()


class CompareSummaryDialog(QDialog):
    """The label counts of a comparison, Save table... and Add to library..."""

    def __init__(
        self,
        result: Comparison,
        geff: Path,
        voxel_size,
        parent: QWidget | None = None,
        record: dict | None = None,
        session=None,
        frames_source: str = "",
        corrected_geff: Path | str | None = None,
    ):
        super().__init__(parent)
        self.result = result
        self.geff = Path(geff)
        #: The corrected tracks' geff, if known (for the default entry name).
        self.corrected_geff = corrected_geff
        #: Whether Add to library... is writing (in a background thread).
        self.busy = False
        self.voxel_size = tuple(voxel_size)
        self.record = dict(record or {})
        #: The ProofreadingSession: remembers the library folder (or None).
        self.session = session
        self.setWindowTitle(TITLE)
        self.saved: tuple[Path, Path] | None = None
        #: The library entry written by Add to library... (its folder).
        self.added: Path | None = None
        summary = result.summary(in_frame_range=True, in_window=True)
        nodes = result.nodes
        diameter = float(np.nanmedian(nodes["diameter"])) if len(nodes) else np.nan
        settings = result.settings

        layout = QVBoxLayout(self)
        in_window = nodes["in_window"].to_numpy(bool)
        left_out = int((~in_window).sum())
        lines = [
            f"Original: {self.geff}",
            "Corrected: the tracks loaded now",
            describe_window(result, frames_source)
            + (f" ({left_out} nodes outside them are left out)." if left_out else "."),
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
        self.library_button = QPushButton("Add to library...")
        self.library_button.setToolTip(
            "Keep this comparison in a folder of corrected movies (a library), from "
            "which the list thresholds can be tuned: one entry per movie, with the "
            "label tables, the original tracks and the settings used."
        )
        buttons.addButton(self.library_button, QDialogButtonBox.ActionRole)
        buttons.rejected.connect(self.reject)
        self.save_button.clicked.connect(lambda: self.save_table())
        self.library_button.clicked.connect(lambda: self.add_to_library())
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

    def default_name(self) -> str:
        """The movie's name in a library: the corrected geff's name (for funtracks'
        tracks.geff its folder's), else the original's (as tuning_cli add)."""
        return default_entry_name(self.corrected_geff, self.geff)

    def library_folder(self) -> str:
        """The library folder to offer: the one remembered in the user's defaults."""
        return str(getattr(self.session, "library_folder", "") or "")

    def add_to_library(
        self, folder: Path | str | None = None, name: str | None = None
    ) -> Path | None:
        """Add the comparison to a library (asks for the folder, the remembered
        one by default, and the name when not given; asks before replacing an entry
        of that name). The folder is remembered in the user's defaults.

        Returns:
            The entry's folder, or None (cancelled or failed).
        """
        if folder is None or name is None:
            dialog = AddToLibraryDialog(
                str(folder) if folder is not None else self.library_folder(),
                name if name is not None else self.default_name(),
                self,
            )
            if dialog.exec_() != QDialog.Accepted:
                return None
            folder, name = dialog.values()
            if not folder or not name:
                return None
        folder = Path(folder)
        try:
            entry = safe_name(name)
        except ValueError as e:
            QMessageBox.warning(self, TITLE, str(e))
            return None
        if self.result.window is None:
            QMessageBox.warning(
                self,
                TITLE,
                "No node of the comparison is in its frames to proofread: there is "
                "nothing to learn from, so it is not added to the library.",
            )
            return None
        target = folder / entry
        overwrite = False
        if target.exists():
            if not (target.is_dir() and (target / META_FILE).is_file()):
                QMessageBox.warning(
                    self,
                    TITLE,
                    f"{target} exists and is not a movie of the library: it is not "
                    "replaced. Choose another name or another library folder.",
                )
                return None
            answer = QMessageBox.question(
                self,
                TITLE,
                f"The library has a movie {entry!r} already. Replace it?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                return None
            overwrite = True
        same = find_duplicates(
            folder,
            movie_fingerprint(self.result.nodes, self.result.links),
            exclude=entry,
        )
        replace: list[str] = []
        if same:
            choice = self.ask_duplicate(same)
            if choice == DUPLICATE_CANCEL:
                return None
            if choice == DUPLICATE_REPLACE:
                replace = same
        error = self._write_entry(
            folder,
            name,
            original_path=self.geff,
            voxel_size=self.voxel_size,
            overwrite=overwrite,
            **self.record,
        )
        if isinstance(error, ImportError):
            QMessageBox.warning(
                self, TITLE, f"Adding to a library needs pyarrow ({error})."
            )
            return None
        if error is not None:
            QMessageBox.warning(self, TITLE, f"Could not add to the library:\n{error}")
            return None
        for older in replace:  # only once the new entry is written
            try:
                remove_from_library(folder, older)
            except (OSError, ValueError) as e:
                QMessageBox.warning(
                    self, TITLE, f"Could not remove the older entry {older!r}:\n{e}"
                )
        if hasattr(self.session, "set_library_folder"):
            self.session.set_library_folder(str(folder))
            # the tuning section lists the new movie (also for the same folder)
            self.session.notify_library_changed()
        QMessageBox.information(
            self, TITLE, f"Added {entry!r} to the library\n{folder}"
        )
        return self.added

    def ask_duplicate(self, same: list[str]) -> str:
        """Ask what to do with a movie the library holds already (same original):
        DUPLICATE_REPLACE (default), DUPLICATE_ADD or DUPLICATE_CANCEL."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle(TITLE)
        box.setText(
            f"The library holds this movie already (the same original tracking), "
            f"as {', '.join(map(repr, same))}. Added again, it counts twice in the "
            "tuning."
        )
        replace = box.addButton("Replace the older entry", QMessageBox.AcceptRole)
        add = box.addButton("Add anyway", QMessageBox.DestructiveRole)
        box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(replace)
        box.exec_()
        clicked = box.clickedButton()
        if clicked is replace:
            return DUPLICATE_REPLACE
        if clicked is add:
            return DUPLICATE_ADD
        return DUPLICATE_CANCEL

    def _write_entry(self, folder: Path, name: str, **kwargs) -> Exception | None:
        """add_to_library in a background thread; waits for it with the events
        running (the dialog says it is busy, its buttons are off). Sets
        self.added; returns the error (OSError, ValueError, ImportError) or None."""
        outcome: dict = {}
        loop = QEventLoop()
        worker = create_worker(
            add_to_library,
            self.result,
            folder,
            name,
            **kwargs,
            _start_thread=False,
            _ignore_errors=True,  # returned below
        )
        worker.returned.connect(lambda path: outcome.update(path=path))
        worker.errored.connect(lambda e: outcome.update(error=e))
        worker.finished.connect(loop.quit)
        self._set_busy(True)
        try:
            worker.start()
            loop.exec_()
        finally:
            self._set_busy(False)
        error = outcome.get("error")
        if error is not None and not isinstance(
            error, (OSError, ValueError, ImportError)
        ):
            error = RuntimeError(f"{type(error).__name__}: {error}")
        if error is None:
            self.added = outcome.get("path")
        return error

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy
        for button in (self.library_button, self.save_button):
            button.setEnabled(not busy)
        self.library_button.setText(
            "Adding to library..." if busy else "Add to library..."
        )
        if busy:
            QApplication.setOverrideCursor(Qt.BusyCursor)
        else:
            QApplication.restoreOverrideCursor()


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
