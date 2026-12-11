"""The Proofreading settings tab: every scoring setting, one section per score.

Each section switches its score on or off, holds all its settings, and shows the
distribution of its values from the latest scoring (one value per link, per division
or per segment, see ScoreInfo.counts), with the list threshold (drag the line to
change it), the bars on its suspicious side drawn in red, and how many values are on
that side. Changing a setting scores the links again in the background (see
ProofreadingSession), so the effect shows right away. The settings of the lists built
from several scores (suspicious divisions, cascades, missed divisions, track starts
and ends) only rebuild the list; they stay editable when a score switch is off.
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
from napari_track_edit.proofreading.divisions import (
    CASCADE,
    DIV_CHILDREN,
    DIV_CYCLE,
    DIV_SEP_MAX,
    DIV_SEP_MIN,
    DIV_SIZE_ASYM,
    DIV_SIZE_SUM,
    SKIP,
)
from napari_track_edit.proofreading.review import (
    BELOW,
    BOTH,
    LIFECYCLE,
    MISSED_DIVISION,
    SUSPICIOUS,
    exceeds,
)
from napari_track_edit.proofreading.scores import (
    AMBIGUITY,
    COMBINABLE,
    REL_STEP,
    REL_STEP_Z,
    SCORE,
    SIZE_RATIO,
    SIZE_VS_SEGMENT,
    SIZE_Z,
    STEP,
    STEP_Z,
    SWAP,
    TRACK_SIZE,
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


#: Bars of the histograms: on the unsuspicious and on the suspicious (listed) side
#: of the threshold.
_BAR_BRUSH = (120, 160, 220)
_BAD_BAR_BRUSH = (220, 90, 90)

#: How a histogram's label says which links are on the suspicious side.
_SIDE_WORDS = {BELOW: "below", BOTH: "with |value| at or above"}


def counted_values(scores, key: str) -> np.ndarray:
    """The values of a score that its histogram counts (ScoreInfo.counts), without
    NaN: one per link, one per division (the per-division features are the same on
    each of its links: the first link of each mother) or one per segment
    (qc_track_size: every segment, also those of one node)."""
    if scores is None:
        return np.zeros(0)
    counts = SCORE_INFO[key].counts
    if counts == "segments" and scores.segment_sizes is not None:
        values = np.asarray(scores.segment_sizes.segment_track_size, dtype=float)
        return values[~np.isnan(values)]
    values = scores.values.get(key)
    if values is None:
        return np.zeros(0)
    values = np.asarray(values, dtype=float)
    finite = ~np.isnan(values)
    if counts == "divisions":
        sources = np.asarray(scores.edges, dtype=np.int64).reshape(-1, 2)[finite, 0]
        _, first = np.unique(sources, return_index=True)
        return values[finite][np.sort(first)]
    return values[finite]


class ScoreHistogram(QWidget):
    """Distribution of one score (one value per link, division or segment, see
    ScoreInfo.counts), with the list threshold; the bars on its suspicious side
    (above, below, or both sides for "|value| at least": then a second line at minus
    the threshold) are drawn in red.

    Red bars rather than a shaded region: a region's edges are pyqtgraph
    InfiniteLines, which fail when Qt asks for their size after the plot is gone.
    """

    def __init__(self, session: ProofreadingSession, key: str, parent=None):
        super().__init__(parent)
        self.session = session
        self.key = key
        self.values = np.zeros(0)
        info = SCORE_INFO[key]
        self.direction = info.direction
        self.setToolTip(session.score_tooltip(key))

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
        self.plot.setLabel("left", info.counts)
        self.plot.setLabel(
            "bottom",
            f"{key}" + (f" ({info.unit})" if info.unit and info.unit != "z" else ""),
        )
        self.bars = pg.BarGraphItem(x=[], height=[], width=1.0, brush=_BAR_BRUSH)
        self.plot.addItem(self.bars)
        self.bad_bars = pg.BarGraphItem(
            x=[], height=[], width=1.0, brush=_BAD_BAR_BRUSH
        )
        self.plot.addItem(self.bad_bars)
        # bin centres, heights and width of the latest values
        self._bins = (np.zeros(0), np.zeros(0), 1.0)
        self.line = pg.InfiniteLine(
            pos=session.thresholds[key],
            angle=90,
            movable=True,
            pen=pg.mkPen("r", width=2),
        )
        self.line.setToolTip("The list threshold: drag it to change it.")
        self.line.sigPositionChangeFinished.connect(self._on_line_moved)
        self.plot.addItem(self.line)
        # "|value| at least": the threshold on both sides of 0
        self.mirror = None
        if self.direction == BOTH:
            self.mirror = pg.InfiniteLine(
                pos=-session.thresholds[key],
                angle=90,
                movable=True,
                pen=pg.mkPen("r", width=2),
            )
            self.mirror.setToolTip(
                "Minus the list threshold (|value| at least it is listed): drag it "
                "to change the threshold."
            )
            self.mirror.sigPositionChangeFinished.connect(self._on_mirror_moved)
            self.plot.addItem(self.mirror)
        layout.addWidget(self.plot)
        self.setLayout(layout)
        self.update_values()

    def update_values(self) -> None:
        """Draw the latest scores of this key."""
        self.setToolTip(self.session.score_tooltip(self.key))
        # inf (e.g. an ambiguity where another node sits on the prediction) counts as
        # above any threshold, in the last bin
        self.values = counted_values(self.session.scores, self.key)
        low, high = SCORE_INFO[self.key].hist_range
        if len(self.values):
            counts, edges = np.histogram(
                np.clip(self.values, low, high), bins=60, range=(low, high)
            )
            self._bins = (
                (edges[:-1] + edges[1:]) / 2,
                np.log10(counts + 1),
                float(edges[1] - edges[0]),
            )
            largest = int(counts.max())
        else:
            self._bins = (np.zeros(0), np.zeros(0), 1.0)
            largest = 0
        ticks = [0] + [10**k for k in range(len(str(max(largest, 1))))]
        self.plot.getAxis("left").setTicks(
            [[(float(np.log10(c + 1)), str(c)) for c in ticks]]
        )
        self.plot.setXRange(low, high, padding=0.02)
        self.update_threshold()

    def update_threshold(self) -> None:
        threshold = self.session.thresholds[self.key]
        line = abs(threshold) if self.direction == BOTH else threshold
        if self.line.value() != line:
            self.line.setValue(line)
        if self.mirror is not None and self.mirror.value() != -line:
            self.mirror.setValue(-line)
        self._update_bars(threshold)
        info = SCORE_INFO[self.key]
        if self.session.scores is None:
            self.label.setText(f"{info.label}: score the links to see the values.")
            return
        n_total = len(self.values)
        n_bad = int(exceeds(self.values, threshold, self.direction).sum())
        side = _SIDE_WORDS.get(self.direction, "at or above")
        self.label.setText(
            f"{info.label}: {n_bad} of {n_total} {info.counts} {side} {threshold:g}"
        )

    def _update_bars(self, threshold: float) -> None:
        """Draw the bins whose centre is on the suspicious side of the threshold in
        red, the others in blue."""
        centres, heights, width = self._bins
        bad = exceeds(centres, threshold, self.direction)
        self.bars.setOpts(x=centres[~bad], height=heights[~bad], width=width)
        self.bad_bars.setOpts(x=centres[bad], height=heights[bad], width=width)

    def suspicious_bins(self) -> np.ndarray:
        """Centres of the bins drawn as suspicious (red), with any count."""
        return np.asarray(self.bad_bars.opts["x"], dtype=float)

    def bin_heights(self) -> np.ndarray:
        """log10(count + 1) of every bin, by centre (both colours)."""
        return self._bins[1]

    def _on_line_moved(self) -> None:
        value = float(self.line.value())
        if self.direction == BOTH:
            value = abs(value)
        self.session.set_threshold(self.key, round(value, 2))
        # the session keeps thresholds within its range: put the line there
        self.update_threshold()

    def _on_mirror_moved(self) -> None:
        self.session.set_threshold(self.key, round(abs(float(self.mirror.value())), 2))
        self.update_threshold()


class ProofreadingSettingsWidget(QWidget):
    """All settings of the scoring, with the distribution of each score."""

    def __init__(self, viewer: napari.Viewer):
        super().__init__()
        self.viewer = viewer
        self.session = ProofreadingSession.get_instance(viewer)
        self.histograms: dict[str, ScoreHistogram] = {}
        #: Spin boxes of list thresholds without a histogram, by key.
        self.threshold_spins: dict[str, QDoubleSpinBox | QSpinBox] = {}

        layout = QVBoxLayout()
        layout.addWidget(self._make_general())
        layout.addWidget(self._make_compare())
        layout.addWidget(self._make_comparison())
        layout.addWidget(self._make_step())
        layout.addWidget(self._make_size())
        layout.addWidget(self._make_swap())
        layout.addWidget(self._make_drift())
        layout.addWidget(self._make_rel_step())
        layout.addWidget(self._make_ambiguity())
        layout.addWidget(self._make_combined())
        layout.addWidget(self._make_segment_size())
        layout.addWidget(self._make_divisions())
        layout.addWidget(self._make_division_lists())
        layout.addWidget(self._make_missed_divisions())
        layout.addWidget(self._make_lifecycle())
        layout.addWidget(self._make_skip())
        layout.addStretch(1)
        self.setLayout(layout)

        session = self.session
        session.scores_changed.connect(self._on_scores_changed)
        session.thresholds_changed.connect(self._on_thresholds_changed)
        session.tracks_changed.connect(self._on_tracks_changed)
        session.diameter_message.connect(self._on_message)
        session.review_settings_changed.connect(self._on_review_settings_changed)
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
        """The settings of the z-scores, shared by step length, size change and the
        relative step."""
        s = self.session
        box = QGroupBox("z-scores: comparison with the track's neighbouring links")
        form = QFormLayout()
        self.window = _int_spin(s.settings.window, 1, 20)
        self.window.setToolTip(
            "Each link is compared with this many links before it and after it on "
            "the same track (3: six links); near a track end, more on the other "
            "side. For the step length, the size change and the relative step."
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
            "At most twice the links compared on each side. For the step length, "
            "the size change and the relative step."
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

    def _make_drift(self) -> QWidget:
        """The local drift, shared by the relative step and the link ambiguity."""
        s = self.session
        box = QGroupBox("Local drift: how the nuclei around a link move")
        box.setToolTip(
            "The local drift of a link is the median motion of the nearest links "
            "leaving nuclei around its source (links within a track only). The "
            "relative step and the link ambiguity subtract it, so that a tissue "
            "flowing as a whole does not raise them."
        )
        form = QFormLayout()
        self.drift_radius = _spin(s.settings.drift_radius, 0.1, 50.0, 0.5)
        self.drift_radius.setToolTip(
            "Links leaving nuclei whose centres are within this many nucleus "
            "diameters of the link's source count for its drift."
        )
        self.drift_radius.valueChanged.connect(
            lambda v: s.update_settings(drift_radius=v)
        )
        form.addRow("Nuclei within (× diameter)", self.drift_radius)
        self.drift_links = _int_spin(s.settings.drift_links, 1, 50)
        self.drift_links.setToolTip(
            "At most this many of the nearest links count for the drift."
        )
        self.drift_links.valueChanged.connect(self._on_drift_links)
        form.addRow("Links used, at most", self.drift_links)
        self.drift_min_links = _int_spin(
            min(s.settings.drift_min_links, s.settings.drift_links),
            1,
            s.settings.drift_links,
        )
        self.drift_min_links.setToolTip(
            "With fewer links than this nearby, the drift is the median motion of "
            "all links of the frame instead."
        )
        self.drift_min_links.valueChanged.connect(
            lambda v: s.update_settings(drift_min_links=v)
        )
        form.addRow("Fewest links, else the whole frame", self.drift_min_links)
        box.setLayout(form)
        return box

    def _make_rel_step(self) -> QWidget:
        s = self.session
        box = QGroupBox("Relative step: how far a nucleus moves against its neighbours")
        box.setCheckable(True)
        box.setChecked(s.settings.rel_step)
        box.setToolTip(
            "The link's motion minus the local drift, in nucleus diameters per "
            "frame. Only links within a track: a daughter moves away from its "
            "mother anyway."
        )
        box.toggled.connect(lambda on: s.update_settings(rel_step=on))
        self.rel_step_box = box
        form = QFormLayout()
        self.rel_step_floor = _spin(s.settings.rel_step_floor, 0.001, 10.0, 0.01, 3)
        self.rel_step_floor.setToolTip(
            "The spread of the compared relative steps never counts as less than "
            "this many nucleus diameters per frame, so that a tiny wobble does not "
            "get a high z-score."
        )
        self.rel_step_floor.valueChanged.connect(
            lambda v: s.update_settings(rel_step_floor=v)
        )
        form.addRow(
            "Minimum relative step spread (× diameter per frame)", self.rel_step_floor
        )
        form.addRow(QLabel("Links compared: see the z-scores section."))
        for key in (REL_STEP_Z, REL_STEP):
            form.addRow(self._histogram(key))
        box.setLayout(form)
        return box

    def _make_ambiguity(self) -> QWidget:
        s = self.session
        box = QGroupBox("Link ambiguity: is the linked nucleus the nearest one?")
        box.setCheckable(True)
        box.setChecked(s.settings.ambiguity)
        box.setToolTip(
            "Forward: the source moved on by the local drift, compared with the "
            "nuclei of the target's frame; backward: the target moved back, "
            "compared with the nuclei of the source's frame. Each gives the distance "
            "to the linked nucleus divided by that to the nearest other one; the "
            "link gets the larger. Above 1: another nucleus is nearer than the "
            "linked one. Not a z-score, so it is not part of the largest z-score."
        )
        box.toggled.connect(lambda on: s.update_settings(ambiguity=on))
        self.ambiguity_box = box
        form = QFormLayout()
        form.addRow(QLabel("Local drift: see its section."))
        form.addRow(self._histogram(AMBIGUITY))
        box.setLayout(form)
        return box

    def _make_combined(self) -> QWidget:
        s = self.session
        box = QGroupBox("Largest z-score: the largest of the chosen z-scores")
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

    def _make_compare(self) -> QWidget:
        """Compare the tracks with their original tracking (another geff version),
        in compare_dialog.open_compare_dialog."""
        box = QGroupBox("Compare with the original tracking")
        row = QHBoxLayout()
        self.compare_button = QPushButton("Compare with original…")
        self.compare_button.setToolTip(
            "Load the original tracker output (a geff with the same node ids) and "
            "compare it with the shown tracks: which links, nodes and divisions "
            "were kept, removed or added."
        )
        self.compare_button.clicked.connect(self._on_compare)
        row.addWidget(self.compare_button)
        row.addStretch(1)
        box.setLayout(row)
        return box

    def _make_segment_size(self) -> QWidget:
        s = self.session
        box = QGroupBox(
            "Segment size: nuclei much smaller or larger than their frame's"
        )
        box.setCheckable(True)
        box.setChecked(s.settings.segment_size)
        box.setToolTip(
            "A segment is a chain of links without divisions or merges. For each of "
            "its nodes: log2(its size / the median size of the nodes in the frames "
            "around it); the segment's value is the median of that. Fragments and "
            "debris come out far below 0, two nuclei taken as one far above."
        )
        box.toggled.connect(lambda on: s.update_settings(segment_size=on))
        self.segment_size_box = box
        form = QFormLayout()
        self.segment_size_window = _int_spin(s.settings.segment_size_window, 0, 50)
        self.segment_size_window.setToolTip(
            "A node's size is compared with the median size of the nodes in its frame "
            "and this many frames before and after it."
        )
        self.segment_size_window.valueChanged.connect(
            lambda v: s.update_settings(segment_size_window=v)
        )
        form.addRow("Frames on each side for the median size", self.segment_size_window)
        for key in (TRACK_SIZE, SIZE_VS_SEGMENT):
            form.addRow(self._histogram(key))
        box.setLayout(form)
        return box

    def _make_divisions(self) -> QWidget:
        s = self.session
        box = QGroupBox("Divisions: daughters' positions and sizes, cycle length")
        box.setCheckable(True)
        box.setChecked(s.settings.divisions)
        box.setToolTip(
            "Features of each division, written to each of its links (qc_div_*): "
            "number of daughters, their sizes against the mother's, how far apart "
            "they are, and the frames since the previous division."
        )
        box.toggled.connect(lambda on: s.update_settings(divisions=on))
        self.divisions_box = box
        form = QFormLayout()
        for key in (
            DIV_SEP_MIN,
            DIV_SIZE_SUM,
            DIV_SIZE_ASYM,
            DIV_SEP_MAX,
            DIV_CYCLE,
            DIV_CHILDREN,
        ):
            form.addRow(self._histogram(key))
        box.setLayout(form)
        return box

    def _make_division_lists(self) -> QWidget:
        """The settings of "Suspicious divisions" and "Short division cascades":
        not in the checkable Divisions box, so that they stay editable when the
        division features are switched off (cascades are found from the links
        alone; suspicious divisions then only by the ambiguity rule)."""
        s = self.session
        rs = s.review_settings
        box = QGroupBox("Division lists: suspicious divisions, short cascades")
        form = QFormLayout()
        suspicious = QLabel(
            "<b>Suspicious divisions</b> (list): a division breaking at least one rule"
        )
        suspicious.setToolTip(SCORE_INFO[SUSPICIOUS].full_tooltip)
        form.addRow(suspicious)
        form.addRow(
            "List a division with a score of at least",
            self._threshold_spin(SUSPICIOUS),
        )
        self.suspicious_sep = _spin(rs.suspicious_sep_min, 0.0, 10.0, 0.05, 2)
        self.suspicious_sep.setToolTip(
            "Daughters whose centres are closer than this many nucleus diameters."
        )
        self.suspicious_sep.valueChanged.connect(
            lambda v: s.update_review_settings(suspicious_sep_min=v)
        )
        form.addRow("Daughters closer than (× diameter)", self.suspicious_sep)
        self.suspicious_size = _spin(rs.suspicious_size_sum, 0.01, 10.0, 0.1, 2)
        self.suspicious_size.setToolTip(
            "|log2(sum of the daughters' sizes / the mother's size)| above this: 0.8 "
            "is the daughters together below 0.57× or above 1.74× the mother."
        )
        self.suspicious_size.valueChanged.connect(
            lambda v: s.update_review_settings(suspicious_size_sum=v)
        )
        form.addRow("Daughters' sizes vs mother, |log2| above", self.suspicious_size)
        self.suspicious_ambiguity = _spin(rs.suspicious_ambiguity, 0.01, 100.0, 0.5, 2)
        self.suspicious_ambiguity.setToolTip(
            "A division link whose link ambiguity is above this: another nucleus is "
            "this many times nearer than the linked daughter."
        )
        self.suspicious_ambiguity.valueChanged.connect(
            lambda v: s.update_review_settings(suspicious_ambiguity=v)
        )
        form.addRow("Division link ambiguity above", self.suspicious_ambiguity)

        cascade = QLabel("<b>Short division cascades</b> (list)")
        cascade.setToolTip(SCORE_INFO[CASCADE].full_tooltip)
        form.addRow(cascade)
        form.addRow(
            "Two divisions fewer than this apart",
            self._threshold_spin(CASCADE),
        )
        box.setLayout(form)
        return box

    def _make_missed_divisions(self) -> QWidget:
        s = self.session
        box = QGroupBox(
            "Possible missed divisions: a shrinking nucleus next to a start"
        )
        box.setToolTip(SCORE_INFO[MISSED_DIVISION].full_tooltip)
        form = QFormLayout()
        form.addRow(
            "Size change below",
            self._threshold_spin(MISSED_DIVISION),
        )
        self.missed_radius = _spin(s.review_settings.missed_radius, 0.01, 20.0, 0.1)
        self.missed_radius.setToolTip(
            "A track start (a node without parent) whose centre is within this many "
            "nucleus diameters of the shrinking link's target, in its frame or the "
            "next, could be the second daughter."
        )
        self.missed_radius.valueChanged.connect(
            lambda v: s.update_review_settings(missed_radius=v)
        )
        form.addRow("Track start within (× diameter)", self.missed_radius)
        box.setLayout(form)
        return box

    def _make_lifecycle(self) -> QWidget:
        s = self.session
        rs = s.review_settings
        box = QGroupBox("Track starts and ends in mid-movie")
        box.setToolTip(SCORE_INFO[LIFECYCLE].full_tooltip)
        form = QFormLayout()
        form.addRow(
            "Shortest segment listed",
            self._threshold_spin(LIFECYCLE),
        )
        self.edge_frames = _int_spin(rs.edge_frames, 0, 1000)
        self.edge_frames.setToolTip(
            "Starts in the first frames and ends in the last frames of the movie are "
            "expected: only starts later than the first frame + this, and ends "
            "earlier than the last frame - this, are listed."
        )
        self.edge_frames.valueChanged.connect(
            lambda v: s.update_review_settings(edge_frames=v)
        )
        form.addRow("Frames ignored at the movie's start and end", self.edge_frames)
        self.min_border = _spin(rs.min_border, 0.0, 100.0, 0.5)
        self.min_border.setToolTip(
            "Nuclei can enter or leave the field of view: only starts and ends more "
            "than this many nucleus diameters from the border (of the box around all "
            "nodes) are listed."
        )
        self.min_border.valueChanged.connect(
            lambda v: s.update_review_settings(min_border=v)
        )
        form.addRow("Distance from the border, more than (× diameter)", self.min_border)
        self.border_yx_only = QCheckBox("Border distance in y and x only (3D)")
        self.border_yx_only.setChecked(rs.border_yx_only)
        self.border_yx_only.setToolTip(
            "Leave z out of the border distance, e.g. when nuclei cannot enter "
            "through the top or bottom of the stack."
        )
        self.border_yx_only.toggled.connect(
            lambda on: s.update_review_settings(border_yx_only=on)
        )
        form.addRow(self.border_yx_only)
        self.lifecycle_radius = _spin(rs.lifecycle_radius, 0.01, 20.0, 0.1)
        self.lifecycle_radius.setToolTip(
            "Nodes within this many nucleus diameters of a start (in the frames "
            "before it) or of an end (in the frames after it) are shown as "
            "candidates to continue it."
        )
        self.lifecycle_radius.valueChanged.connect(
            lambda v: s.update_review_settings(lifecycle_radius=v)
        )
        form.addRow("Candidates within (× diameter)", self.lifecycle_radius)
        self.gap_frames = _int_spin(rs.gap_frames, 1, 100)
        self.gap_frames.setToolTip(
            "Candidates are looked for in this many frames before a start or after "
            "an end."
        )
        self.gap_frames.valueChanged.connect(
            lambda v: s.update_review_settings(gap_frames=v)
        )
        self.gap_frames.setSuffix(" frames")
        form.addRow("Candidates in frames before/after", self.gap_frames)
        box.setLayout(form)
        return box

    def _make_skip(self) -> QWidget:
        box = QGroupBox("Skipped frames: links over a gap")
        form = QFormLayout()
        form.addRow(self._histogram(SKIP))
        box.setLayout(form)
        return box

    def _threshold_spin(self, key: str) -> QDoubleSpinBox:
        """A spin box for the list threshold of a list without a histogram: range,
        step and decimals as in the Proofreading tab (ScoreInfo.threshold_spec)."""
        info = SCORE_INFO[key]
        minimum, maximum, step, decimals = info.threshold_spec
        suffix = f" {info.unit}" if info.unit and info.unit != "z" else ""
        box = _spin(
            self.session.thresholds[key], minimum, maximum, step, decimals, suffix
        )
        box.setToolTip(info.full_tooltip)
        box.valueChanged.connect(lambda v: self.session.set_threshold(key, v))
        self.threshold_spins[key] = box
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

    def _on_drift_links(self, value: int) -> None:
        # more links required than used would always fall back to the whole frame
        self.drift_min_links.setMaximum(value)  # may lower drift_min_links first
        self.session.update_settings(drift_links=value)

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
        for key, box in self.threshold_spins.items():
            value = self.session.thresholds[key]
            if box.value() != value:
                box.blockSignals(True)
                box.setValue(value)
                box.blockSignals(False)

    def _on_review_settings_changed(self) -> None:
        """Show ReviewSettings changed elsewhere (e.g. by a script)."""
        rs = self.session.review_settings
        for box, value in (
            (self.suspicious_sep, rs.suspicious_sep_min),
            (self.suspicious_size, rs.suspicious_size_sum),
            (self.suspicious_ambiguity, rs.suspicious_ambiguity),
            (self.missed_radius, rs.missed_radius),
            (self.edge_frames, rs.edge_frames),
            (self.min_border, rs.min_border),
            (self.lifecycle_radius, rs.lifecycle_radius),
            (self.gap_frames, rs.gap_frames),
            (self.border_yx_only, rs.border_yx_only),
        ):
            box.blockSignals(True)
            if isinstance(box, QCheckBox):
                box.setChecked(value)
            else:
                box.setValue(value)
            box.blockSignals(False)

    def _on_compare(self) -> None:
        """Open the comparison with the original tracking (compare_dialog.py)."""
        from napari_track_edit.application_menus.compare_dialog import (
            open_compare_dialog,
        )

        open_compare_dialog(self, self.viewer, self.session)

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
            (s.review_settings_changed, self._on_review_settings_changed),
        ):
            with contextlib.suppress(TypeError, RuntimeError):
                signal.disconnect(slot)
        with contextlib.suppress(ValueError, KeyError, RuntimeError, TypeError):
            self.viewer.dims.events.current_step.disconnect(self._update_frame_diameter)
