"""The Proofreading settings tab: every scoring setting, one section per score.

Each section switches its score on or off, holds all its settings, and shows the
distribution of its values over all links from the latest scoring, with the list
threshold (drag the line to change it) and how many links are at or above it.
Changing a setting scores the links again in the background (see
ProofreadingSession), so the effect shows right away.
"""

from __future__ import annotations

import contextlib

import napari
import numpy as np
import pyqtgraph as pg
from qtpy.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from napari_track_edit.application_menus.proofreading_session import (
    SCORE_INFO,
    ProofreadingSession,
)
from napari_track_edit.proofreading.scores import (
    COMBINABLE,
    SCORE,
    SIZE_RATIO,
    SIZE_Z,
    STEP,
    STEP_Z,
    SWAP,
)

_VOXEL_TOOLTIP = (
    "The tracks have no voxel size, so their positions are taken to be pixels. For "
    "scoring they are multiplied by this voxel size, to get µm, and so are the "
    "nuclei's sizes (num_pixels or area)."
)
_VOXEL_TOOLTIP_WORLD = (
    "The positions are in µm already, so they are used as they are. This voxel size "
    "only converts the nuclei's sizes (num_pixels or area) to µm."
)
_WORLD_TOOLTIP = (
    "Tick if the positions of these tracks are in µm already although they have no "
    "voxel size, e.g. tracks from a geff whose axes declare a scale (funtracks "
    "converts their positions to µm on import, but keeps no voxel size). Ticked "
    "for you when such a geff is loaded."
)


def _spin(value, minimum, maximum, step, decimals=2, suffix="") -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    # report a typed value only when it is complete (Enter, focus out, arrows), not
    # after every keystroke: each value is a new scoring, and "10" passes through 1
    box.setKeyboardTracking(False)
    box.setRange(minimum, maximum)
    box.setDecimals(decimals)
    box.setSingleStep(step)
    box.setValue(value)
    if suffix:
        box.setSuffix(suffix)
    return box


def _int_spin(value, minimum, maximum) -> QSpinBox:
    box = QSpinBox()
    box.setKeyboardTracking(False)  # see _spin
    box.setRange(minimum, maximum)
    box.setValue(value)
    return box


class ScoreHistogram(QWidget):
    """Distribution of one score over all links, with the list threshold."""

    def __init__(self, session: ProofreadingSession, key: str, parent=None):
        super().__init__(parent)
        self.session = session
        self.key = key
        self.values = np.zeros(0)
        info = SCORE_INFO[key]

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        self.label = QLabel("")
        self.label.setWordWrap(True)
        layout.addWidget(self.label)
        self.plot = pg.PlotWidget()
        self.plot.setFixedHeight(110)
        self.plot.setMenuEnabled(False)
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.hideButtons()
        # heights are log10(count + 1); the axis is labelled with the counts
        self.plot.setLabel("left", "links")
        self.plot.setLabel(
            "bottom",
            f"{key}" + (f" ({info.unit})" if info.unit and info.unit != "z" else ""),
        )
        self.bars = pg.BarGraphItem(x=[], height=[], width=1.0, brush=(120, 160, 220))
        self.plot.addItem(self.bars)
        self.line = pg.InfiniteLine(
            pos=session.thresholds[key],
            angle=90,
            movable=True,
            pen=pg.mkPen("r", width=2),
        )
        self.line.setToolTip("The list threshold: drag it to change it.")
        self.line.sigPositionChangeFinished.connect(self._on_line_moved)
        self.plot.addItem(self.line)
        layout.addWidget(self.plot)
        self.setLayout(layout)
        self.update_values()

    def update_values(self) -> None:
        """Draw the latest scores of this key."""
        scores = self.session.scores
        values = np.zeros(0) if scores is None else scores.values[self.key]
        if self.key == SIZE_RATIO:
            values = np.abs(values)
        self.values = values[np.isfinite(values)]
        low, high = SCORE_INFO[self.key].hist_range
        if len(self.values):
            counts, edges = np.histogram(
                np.clip(self.values, low, high), bins=60, range=(low, high)
            )
            self.bars.setOpts(
                x=(edges[:-1] + edges[1:]) / 2,
                height=np.log10(counts + 1),
                width=edges[1] - edges[0],
            )
            largest = int(counts.max())
        else:
            self.bars.setOpts(x=[], height=[], width=1.0)
            largest = 0
        ticks = [0] + [10**k for k in range(len(str(max(largest, 1))))]
        self.plot.getAxis("left").setTicks(
            [[(float(np.log10(c + 1)), str(c)) for c in ticks]]
        )
        self.plot.setXRange(low, high, padding=0.02)
        self.update_threshold()

    def update_threshold(self) -> None:
        threshold = self.session.thresholds[self.key]
        if self.line.value() != threshold:
            self.line.setValue(threshold)
        info = SCORE_INFO[self.key]
        if self.session.scores is None:
            self.label.setText(f"{info.label}: score the links to see the values.")
            return
        n_total = len(self.values)
        n_above = int((self.values >= threshold).sum())
        self.label.setText(
            f"{info.label}: {n_above} of {n_total} links at or above {threshold:g}"
        )

    def _on_line_moved(self) -> None:
        self.session.set_threshold(self.key, round(float(self.line.value()), 2))
        # the session keeps thresholds within its range: put the line there
        self.update_threshold()


class ProofreadingSettingsWidget(QWidget):
    """All settings of the scoring, with the distribution of each score."""

    def __init__(self, viewer: napari.Viewer):
        super().__init__()
        self.viewer = viewer
        self.session = ProofreadingSession.get_instance(viewer)
        self.histograms: dict[str, ScoreHistogram] = {}

        layout = QVBoxLayout()
        layout.addWidget(self._make_general())
        layout.addWidget(self._make_comparison())
        layout.addWidget(self._make_step())
        layout.addWidget(self._make_size())
        layout.addWidget(self._make_swap())
        layout.addWidget(self._make_combined())
        layout.addStretch(1)
        self.setLayout(layout)

        session = self.session
        session.scores_changed.connect(self._on_scores_changed)
        session.thresholds_changed.connect(self._on_thresholds_changed)
        session.tracks_changed.connect(self._on_tracks_changed)
        session.diameter_message.connect(self._on_message)
        self.viewer.dims.events.current_step.connect(self._update_frame_diameter)
        self._on_tracks_changed()

    # ---------------------------------------------------------------- layout

    def _make_general(self) -> QWidget:
        s = self.session
        box = QGroupBox("General")
        form = QFormLayout()

        voxel_row = QHBoxLayout()
        self.voxel_spins = [
            _spin(v, 0.001, 1000.0, 0.01, 3, " µm") for v in s.user_voxel
        ]
        for i, spin in enumerate(self.voxel_spins):
            spin.valueChanged.connect(lambda value, i=i: self._on_voxel(i, value))
            voxel_row.addWidget(spin)
        self.voxel_label = QLabel("Voxel size for scoring (z, y, x)")
        self.voxel_label.setToolTip(_VOXEL_TOOLTIP)
        form.addRow(self.voxel_label, voxel_row)

        self.positions_in_world = QCheckBox("Positions are already in µm")
        self.positions_in_world.setChecked(s.positions_in_world)
        self.positions_in_world.setToolTip(_WORLD_TOOLTIP)
        self.positions_in_world.toggled.connect(self._on_positions_in_world)
        form.addRow(self.positions_in_world)

        self.per_frame = QCheckBox("Scale distances by each frame's nucleus diameter")
        self.per_frame.setChecked(s.per_frame)
        self.per_frame.setToolTip(
            "For each frame: the median diameter of the nuclei in that frame and the "
            "frames around it (below), from their sizes (num_pixels or area). "
            "Distances given in diameters use it, so they follow nuclei getting "
            "smaller over the movie. Off: the whole-movie diameter is used everywhere."
        )
        self.per_frame.toggled.connect(self._on_per_frame)
        form.addRow(self.per_frame)

        self.diameter_window = _int_spin(s.diameter_window, 0, 50)
        self.diameter_window.setToolTip(
            "A frame's diameter is the median over the nuclei of that frame and of "
            "this many frames before and after it."
        )
        self.diameter_window.setEnabled(s.per_frame)
        self.diameter_window.valueChanged.connect(
            lambda v: s.set_option("diameter_window", v)
        )
        form.addRow("Frames on each side for the diameter", self.diameter_window)

        self.frame_diameter_label = QLabel("")
        self.frame_diameter_label.setWordWrap(True)
        form.addRow(self.frame_diameter_label)

        diameter_row = QHBoxLayout()
        self.diameter = _spin(s.diameter, 0.01, 10000.0, 1.0, 2, " µm")
        self.diameter.setToolTip(
            "Measured as the median nucleus diameter of the movie (Recompute); you "
            "can change it. Used for all frames when scaling per frame is off, else "
            "for frames without nucleus sizes."
        )
        self.diameter.valueChanged.connect(lambda v: s.set_option("diameter", v))
        self.diameter_button = QPushButton("Recompute")
        self.diameter_button.setToolTip(
            "Set it again to the median diameter of all nuclei of the movie."
        )
        self.diameter_button.clicked.connect(s.recompute_diameters)
        diameter_row.addWidget(self.diameter)
        diameter_row.addWidget(self.diameter_button)
        form.addRow("Whole-movie diameter", diameter_row)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        form.addRow(self.status)
        box.setLayout(form)
        return box

    def _make_comparison(self) -> QWidget:
        """The settings of the z-scores, shared by step length and size change."""
        s = self.session
        box = QGroupBox("z-scores: comparison with the track's neighbouring links")
        form = QFormLayout()
        self.window = _int_spin(s.settings.window, 1, 20)
        self.window.setToolTip(
            "Each link is compared with this many links before it and after it on "
            "the same track (3: six links); near a track end, more on the other "
            "side. For the step length and the size change."
        )
        self.window.valueChanged.connect(self._on_window)
        form.addRow("Links compared, each side", self.window)
        self.min_reference = _int_spin(
            min(s.settings.min_reference, 2 * s.settings.window),
            1,
            2 * s.settings.window,
        )
        self.min_reference.setToolTip(
            "Fewest links to compare with; links of shorter tracks get no z-score. "
            "At most twice the links compared on each side. For the step length "
            "and the size change."
        )
        self.min_reference.valueChanged.connect(
            lambda v: s.update_settings(min_reference=v)
        )
        form.addRow("Fewest links to compare with", self.min_reference)
        box.setLayout(form)
        return box

    def _make_step(self) -> QWidget:
        s = self.session
        box = QGroupBox("Step length: how far a track moves in a frame")
        box.setCheckable(True)
        box.setChecked(s.settings.step)
        box.toggled.connect(lambda on: s.update_settings(step=on))
        self.step_box = box
        form = QFormLayout()
        self.step_floor = _spin(s.settings.step_floor, 0.001, 10.0, 0.01, 3)
        self.step_floor.setToolTip(
            "The spread of the compared steps never counts as less than this many "
            "nucleus diameters per frame, so that a tiny wobble of a cell that hardly "
            "moves does not get a high z-score."
        )
        self.step_floor.valueChanged.connect(lambda v: s.update_settings(step_floor=v))
        form.addRow("Minimum step spread (× diameter per frame)", self.step_floor)
        for key in (STEP_Z, STEP):
            form.addRow(self._histogram(key))
        box.setLayout(form)
        return box

    def _make_size(self) -> QWidget:
        s = self.session
        box = QGroupBox("Size change: how much a nucleus grows or shrinks in a link")
        box.setCheckable(True)
        box.setChecked(s.settings.size)
        box.toggled.connect(lambda on: s.update_settings(size=on))
        self.size_box = box
        form = QFormLayout()
        self.size_floor = _spin(s.settings.size_floor, 0.001, 10.0, 0.01, 3)
        self.size_floor.setToolTip(
            "The spread of the compared size changes (|log2 ratio|) never counts as "
            "less than this; 0.1 is about a 7 % change."
        )
        self.size_floor.valueChanged.connect(lambda v: s.update_settings(size_floor=v))
        form.addRow("Minimum size-change spread (log2)", self.size_floor)
        form.addRow(QLabel("Links compared: see the z-scores section."))
        for key in (SIZE_Z, SIZE_RATIO):
            form.addRow(self._histogram(key))
        box.setLayout(form)
        return box

    def _make_swap(self) -> QWidget:
        s = self.session
        box = QGroupBox("Swap score: would swapping two neighbours' links fit better?")
        box.setCheckable(True)
        box.setChecked(s.settings.swap)
        box.setToolTip(
            "For every two neighbouring tracks in a frame, each track's next position "
            "is predicted from its motion over the link before. The swap score is the "
            "prediction error of the current links divided by that of the swapped "
            "links (plus the minimum below). Above 1: the swapped links fit better."
        )
        box.toggled.connect(lambda on: s.update_settings(swap=on))
        self.swap_box = box
        form = QFormLayout()
        self.neighbour_dist = _spin(s.settings.neighbour, 0.01, 100.0, 0.1)
        self.neighbour_dist.setToolTip(
            "Two tracks are neighbours in a frame when their centres are less than "
            "this many nucleus diameters apart."
        )
        self.neighbour_dist.valueChanged.connect(
            lambda v: s.update_settings(neighbour=v)
        )
        form.addRow("Neighbours: centres within (× diameter)", self.neighbour_dist)
        self.swap_floor = _spin(s.settings.swap_floor, 0.001, 10.0, 0.05, 3)
        self.swap_floor.setToolTip(
            "Added to the swapped links' prediction error, in nucleus diameters, so "
            "that a tiny difference between two good fits does not give a high score."
        )
        self.swap_floor.valueChanged.connect(lambda v: s.update_settings(swap_floor=v))
        form.addRow("Added to the swapped links' error (× diameter)", self.swap_floor)
        form.addRow(self._histogram(SWAP))
        box.setLayout(form)
        return box

    def _make_combined(self) -> QWidget:
        s = self.session
        box = QGroupBox("Largest z-score: the larger of the chosen z-scores")
        form = QFormLayout()
        row = QHBoxLayout()
        self.combine_checks = {}
        for key in COMBINABLE:
            check = QCheckBox(SCORE_INFO[key].label)
            check.setToolTip(SCORE_INFO[key].tooltip)
            check.setChecked(key in s.settings.combine)
            check.toggled.connect(self._on_combine)
            self.combine_checks[key] = check
            row.addWidget(check)
        form.addRow(row)
        form.addRow(self._histogram(SCORE))
        box.setLayout(form)
        return box

    def _histogram(self, key: str) -> ScoreHistogram:
        histogram = ScoreHistogram(self.session, key, self)
        self.histograms[key] = histogram
        return histogram

    # ---------------------------------------------------------------- events

    def _on_voxel(self, index: int, value: float) -> None:
        if self.voxel_spins[index].isEnabled():
            self.session.set_voxel(index, value)

    def _on_window(self, value: int) -> None:
        # min_reference above 2 * window would give no z-score at all
        self.min_reference.setMaximum(2 * value)  # may lower min_reference first
        self.session.update_settings(window=value)

    def _on_positions_in_world(self, on: bool) -> None:
        self.session.set_positions_in_world(on)
        self._on_tracks_changed()

    def _on_per_frame(self, on: bool) -> None:
        self.session.set_option("per_frame", on)
        self.diameter_window.setEnabled(on)
        self._update_frame_diameter()

    def _on_combine(self) -> None:
        chosen = tuple(
            k for k, check in self.combine_checks.items() if check.isChecked()
        )
        self.session.update_settings(combine=chosen)

    def _on_scores_changed(self, _live: bool) -> None:
        for histogram in self.histograms.values():
            histogram.update_values()

    def _on_thresholds_changed(self) -> None:
        for histogram in self.histograms.values():
            histogram.update_threshold()

    def _on_message(self, text: str) -> None:
        self.status.setText(text)

    def _on_tracks_changed(self) -> None:
        """Show the voxel size and diameter that fit the shown tracks."""
        s = self.session
        n_space = s.n_space()
        own = s.has_own_scale()
        world = s.positions_in_world and not own
        axes = "z, y, x" if n_space == 3 else "y, x"
        if own:
            self.voxel_label.setText(f"Voxel size of the tracks ({axes})")
            self.voxel_label.setToolTip("The voxel size of the tracks.")
        elif world:
            self.voxel_label.setText(f"Voxel size for node sizes ({axes})")
            self.voxel_label.setToolTip(_VOXEL_TOOLTIP_WORLD)
        else:
            self.voxel_label.setText(f"Voxel size for scoring ({axes})")
            self.voxel_label.setToolTip(_VOXEL_TOOLTIP)
        self.positions_in_world.setVisible(not own)
        self.positions_in_world.blockSignals(True)
        self.positions_in_world.setChecked(s.positions_in_world)
        self.positions_in_world.blockSignals(False)
        values = s.voxel_size() if own else s.user_voxel
        offset = len(self.voxel_spins) - len(values)
        for i, spin in enumerate(self.voxel_spins):
            spin.setVisible(i >= len(self.voxel_spins) - n_space)
            spin.setEnabled(not own)
            spin.blockSignals(True)
            spin.setValue(float(values[i - offset]) if i >= offset else spin.value())
            spin.blockSignals(False)
        self.diameter.blockSignals(True)
        self.diameter.setValue(s.diameter)
        self.diameter.blockSignals(False)
        self._update_frame_diameter()

    def _current_frame(self) -> int | None:
        tv = self.session.tracks_viewer
        if tv.tracks is None:
            return None
        with contextlib.suppress(Exception):
            return int(self.viewer.dims.current_step[tv.tracks_dims.time_axis])
        return None

    def _update_frame_diameter(self, *_args) -> None:
        """Show the nucleus diameter used for the frame shown in the viewer."""
        diameters = self.session.frame_diameters
        frame = self._current_frame()
        if not diameters or frame is None:
            self.frame_diameter_label.setText("")
            return
        if not self.per_frame.isChecked():
            self.frame_diameter_label.setText(
                f"Frame {frame}: the whole-movie diameter is used for all frames."
            )
            return
        value = diameters.get(frame)
        values = list(diameters.values())
        text = (
            f"Frame {frame}: no nucleus sizes, the whole-movie diameter is used."
            if value is None
            else f"Nucleus diameter in frame {frame}: {value:.1f} µm"
        )
        self.frame_diameter_label.setText(
            f"{text} (per frame: {min(values):.1f}–{max(values):.1f} µm)"
        )

    def cleanup(self) -> None:
        """Stop listening to the session and the viewer, which outlive this widget.
        Called by MenuManager when the dock is destroyed."""
        s = self.session
        for signal, slot in (
            (s.scores_changed, self._on_scores_changed),
            (s.thresholds_changed, self._on_thresholds_changed),
            (s.tracks_changed, self._on_tracks_changed),
            (s.diameter_message, self._on_message),
        ):
            with contextlib.suppress(TypeError, RuntimeError):
                signal.disconnect(slot)
        with contextlib.suppress(ValueError, KeyError, RuntimeError, TypeError):
            self.viewer.dims.events.current_step.disconnect(self._update_frame_diameter)
