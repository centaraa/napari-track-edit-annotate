"""The proofreading state shared by the Proofreading and Proofreading settings tabs.

One session per viewer (kept on its TracksViewer). It holds the settings, runs the
scoring in a background thread, writes the results to the tracks (see
proofreading.storage) and keeps the latest scores. The tabs only show and change it:

- Proofreading: the list of items to review, by any score, and the review actions.
- Proofreading settings: general settings, one section per score with a histogram.

Scoring again after a setting changed or after an edit is "live": it updates the
scores, the list and the links' edge attributes (only the links whose values
changed), but not the nodes' qc_in_* columns. Those are written by a full scoring
("Score all links"), and only for each node's original link (qc_parent0), so that a
link the user changed keeps the values of the original one.
"""

from __future__ import annotations

import contextlib
import dataclasses
import threading
import weakref

import numpy as np
import pandas as pd
import tracksdata as td
from napari.qt.threading import FunctionWorker, create_worker
from qtpy.QtCore import QObject, QTimer, Signal

from napari_track_edit.data_views.views_coordinator.tracks_viewer import TracksViewer
from napari_track_edit.proofreading import (
    LinkScores,
    ScoreSettings,
    ScoringStopped,
    TracksSnapshot,
    compute_link_scores,
)
from napari_track_edit.proofreading.divisions import (
    CASCADE,
    CASCADE_MESSAGE,
    DIV_CHILDREN,
    DIV_CYCLE,
    DIV_SEP_MAX,
    DIV_SEP_MIN,
    DIV_SIZE_ASYM,
    DIV_SIZE_SUM,
    SKIP,
)
from napari_track_edit.proofreading.review import (
    ABOVE,
    BELOW,
    BOTH,
    LIFECYCLE,
    MISSED_DIVISION,
    SUSPICIOUS,
    ReviewSettings,
)
from napari_track_edit.proofreading.scores import (
    AMBIGUITY,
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
from napari_track_edit.proofreading.snapshot import (
    diameters_from_sizes,
    positions_axes_scale,
    raw_node_sizes,
    scale_sizes,
)
from napari_track_edit.proofreading.storage import (
    ensure_features,
    fix_defaults,
    is_structural,
    set_baseline,
    write_edge_scores,
    write_node_scores,
)

#: Voxel size (µm) assumed when the tracks have none: z, y, x (2D: y, x).
DEFAULT_VOXEL_SIZE = (1.0, 0.26, 0.26)
#: Nucleus diameter (µm) used when the tracks have no node sizes to measure it from.
DEFAULT_DIAMETER = 10.0
#: Smallest and largest list threshold (the threshold box and the histogram lines),
#: unless a ScoreInfo narrows it (ScoreInfo.threshold_spec).
THRESHOLD_RANGE = (-1000.0, 1000.0)
#: Placeholder in ScoreInfo.tooltip for the segment-size window setting.
WINDOW_PLACEHOLDER = "{window}"


@dataclasses.dataclass(frozen=True)
class ScoreInfo:
    """How a score (or a list built from several) is shown: its label, unit,
    default list threshold and which side of the threshold is bad."""

    label: str
    unit: str
    threshold: float
    #: Histogram range shown in the settings tab (values outside are clipped);
    #: None: no histogram (lists that are not one score per link).
    hist_range: tuple[float, float] | None
    #: What the score is, with its qc_* key (tooltips).
    tooltip: str = ""
    #: The bad side: "above" (high values are listed), "below" (low values), or
    #: "both" (|value| at or above the threshold). See proofreading.review.
    direction: str = ABOVE
    #: Offered in the "List by" box; False: histogram (and classifier input) only.
    listed: bool = True
    #: The threshold boxes of both tabs: (minimum, maximum, step, decimals); None:
    #: see threshold_spec.
    spin: tuple[float, float, float, int] | None = None
    #: What the histogram counts, one value each: "links", "divisions" (the
    #: per-division features, the same on each division link) or "segments".
    counts: str = "links"
    #: The score switch of ScoreSettings the values need (None: always computed);
    #: with it off, the list says so instead of "nothing listed".
    switch: tuple[str, ...] = ()

    @property
    def threshold_spec(self) -> tuple[float, float, float, int]:
        """(minimum, maximum, step, decimals) of the list threshold, the same in
        both tabs: "|value| at least" thresholds start at 0 (a negative one would
        list everything), thresholds in frames are whole numbers."""
        if self.spin is not None:
            return self.spin
        low, high = THRESHOLD_RANGE
        if self.direction == BOTH:
            low = 0.0
        if self.unit == "frames":
            return (max(low, 0.0), high, 1.0, 0)
        return (low, high, 0.5, 2)

    def clamp(self, value: float) -> float:
        """A threshold within threshold_spec's range, with its decimals."""
        low, high, _step, decimals = self.threshold_spec
        return round(float(min(max(value, low), high)), decimals)

    @property
    def comparison(self) -> str:
        """How the list compares with the threshold, for labels: "at least",
        "below" or "|value| at least"."""
        return {BELOW: "below", BOTH: "|value| at least"}.get(
            self.direction, "at least"
        )

    @property
    def direction_text(self) -> str:
        """One sentence on the bad side, for tooltips."""
        if self.direction == BELOW:
            return "Low values are suspicious: listed below the threshold."
        if self.direction == BOTH:
            return (
                "Values far from 0 on either side are suspicious: listed when "
                "|value| is at least the threshold."
            )
        return "High values are suspicious: listed at or above the threshold."

    @property
    def full_tooltip(self) -> str:
        """The tooltip and the direction (with the default segment-size window)."""
        return self.tooltip_for(ScoreSettings().segment_size_window)

    def tooltip_for(self, window: int) -> str:
        """The tooltip and the direction, with this segment-size window."""
        text = self.tooltip.replace(WINDOW_PLACEHOLDER, str(int(window)))
        return f"{text} {self.direction_text}".strip()


#: Every score the list can be built from, in the order shown; then the scores shown
#: as histograms only (listed=False).
SCORE_INFO: dict[str, ScoreInfo] = {
    SCORE: ScoreInfo(
        "Largest z-score",
        "z",
        3.0,
        (-3.0, 15.0),
        "The largest of the chosen z-scores: step length, size change and relative "
        "step by default, see the Proofreading settings tab (qc_score).",
    ),
    STEP_Z: ScoreInfo(
        "Step length z-score",
        "z",
        3.0,
        (-3.0, 15.0),
        "Robust z-score of the step length against the track's neighbouring links "
        "(qc_step_z).",
        switch=("step",),
    ),
    STEP: ScoreInfo(
        "Step length",
        "µm/frame",
        10.0,
        (0.0, 30.0),
        "Distance per frame between the link's two nodes, in µm per frame "
        "(qc_step). Division links are not listed.",
        switch=("step",),
    ),
    SIZE_Z: ScoreInfo(
        "Size change z-score",
        "z",
        3.0,
        (-3.0, 15.0),
        "Robust z-score of the |log2 size ratio| against the track's neighbouring "
        "links (qc_size_z).",
        switch=("size",),
    ),
    SIZE_RATIO: ScoreInfo(
        "Size change",
        "log2",
        0.5,
        (-2.0, 2.0),
        "log2(size of the target / size of the source): 1 = doubled, -1 = halved "
        "(qc_size_ratio). Division links are not listed.",
        direction=BOTH,
        switch=("size",),
    ),
    SWAP: ScoreInfo(
        "Swap score",
        "",
        1.0,
        (0.0, 3.0),
        "Above 1: swapping the links of two neighbouring tracks would fit their "
        "motion better (qc_swap).",
        switch=("swap",),
    ),
    REL_STEP_Z: ScoreInfo(
        "Relative step z-score",
        "z",
        3.0,
        (-3.0, 15.0),
        "Robust z-score of the relative step against the track's neighbouring links "
        "(qc_rel_step_z).",
        switch=("rel_step",),
    ),
    REL_STEP: ScoreInfo(
        "Relative step",
        "× diameter/frame",
        1.0,
        (0.0, 2.0),
        "How fast the nucleus moves relative to the nuclei around it: the link's "
        "motion minus their median motion (the local drift), in nucleus diameters "
        "per frame (qc_rel_step). Links within a track only, no divisions.",
        switch=("rel_step",),
    ),
    AMBIGUITY: ScoreInfo(
        "Link ambiguity",
        "",
        2.0,
        (0.0, 5.0),
        "Distance to the linked node divided by the distance to the nearest other "
        "node, forward and backward with the local drift; the larger of the two "
        "(qc_ambiguity). Above 1: another node is nearer than the linked one. "
        "Division links included.",
        switch=("ambiguity",),
    ),
    TRACK_SIZE: ScoreInfo(
        "Segment size (log2 vs frame)",
        "log2",
        1.5,
        (-4.0, 4.0),
        "How large a segment's nuclei are against the nuclei of their frames: the "
        "median over the segment of log2(node size / median size of the nodes in "
        f"frames t-{WINDOW_PLACEHOLDER} .. t+{WINDOW_PLACEHOLDER}, see the Proofreading "
        "settings tab) (qc_track_size). A segment is a chain of links without "
        "divisions or merges; e.g. -1.5: about a third of the usual size (a "
        "fragment), +1.5: nearly three times (two nuclei as one). One item per "
        "segment; a segment of one node is an item about that node ('Links "
        "correct' marks it reviewed in qc_node_reviewed).",
        direction=BOTH,
        counts="segments",
        switch=("segment_size",),
    ),
    LIFECYCLE: ScoreInfo(
        "Track starts and ends",
        "frames",
        5.0,
        None,
        "Tracks that start or end in mid-movie, away from the border, with the "
        "nodes nearby that could continue them. The threshold is the shortest "
        "segment listed, in frames; the score is the segment's length (longer "
        "first). One item per start or end: 'Node correct' marks the start "
        "(qc_start_reviewed) or the end (qc_end_reviewed) of its node reviewed.",
        spin=(1.0, 1000.0, 1.0, 0),
    ),
    SUSPICIOUS: ScoreInfo(
        "Suspicious divisions",
        "",
        2.0,
        None,
        "Divisions that break at least one rule: daughters too close, daughter "
        "sizes against the mother, an ambiguous division link (thresholds in the "
        "Proofreading settings tab). Score = rules broken + the largest ratio of a "
        "value to its rule's threshold, so every listed division scores at least 2; "
        "the item names the rules broken. One item per division.",
        spin=(0.0, 1000.0, 0.5, 2),
        switch=("divisions",),
    ),
    DIV_SEP_MIN: ScoreInfo(
        "Daughters too close",
        "× diameter",
        0.75,
        (0.0, 5.0),
        "Smallest distance between the daughters of a division, in nucleus "
        "diameters (qc_div_sep_min); close daughters can be one nucleus split in "
        "two. One item per division.",
        direction=BELOW,
        counts="divisions",
        switch=("divisions",),
    ),
    DIV_SIZE_SUM: ScoreInfo(
        "Daughter sizes vs mother",
        "log2",
        0.8,
        (-2.0, 2.0),
        "log2(sum of the daughters' sizes / the mother's size) (qc_div_size_sum): "
        "about 0 for a division; far below, a daughter is missing or too small; far "
        "above, a daughter is too large or not one. One item per division.",
        direction=BOTH,
        counts="divisions",
        switch=("divisions",),
    ),
    CASCADE: ScoreInfo(
        "Short division cascades",
        "frames",
        5.0,
        None,
        "Two divisions fewer than this many frames apart, the second in a "
        f"daughter's lineage: {CASCADE_MESSAGE}. The score is the shortest cycle, "
        "in frames. One item per cascade. Found from the links alone, also with "
        "the division features switched off.",
        direction=BELOW,
        spin=(1.0, 1000.0, 1.0, 0),
    ),
    MISSED_DIVISION: ScoreInfo(
        "Possible missed divisions",
        "log2",
        -0.5,
        None,
        "Links whose nucleus shrinks (qc_size_ratio below the threshold, log2) with "
        "a track start next to the target, in its frame or the next (distance in "
        "the Proofreading settings tab): the start could be the second daughter of "
        "a division the tracking missed.",
        direction=BELOW,
        spin=(-10.0, 0.0, 0.1, 2),
        switch=("size",),
    ),
    SIZE_VS_SEGMENT: ScoreInfo(
        "Size vs segment",
        "log2",
        1.0,
        (-3.0, 3.0),
        "log2(size of the link's target / median size of its segment) "
        "(qc_size_vs_segment). Classifier input.",
        direction=BOTH,
        listed=False,
        switch=("segment_size",),
    ),
    DIV_SIZE_ASYM: ScoreInfo(
        "Daughter size asymmetry",
        "log2",
        1.0,
        (0.0, 3.0),
        "log2(largest / smallest daughter size) of a division (qc_div_size_asym). "
        "Classifier input.",
        listed=False,
        counts="divisions",
        switch=("divisions",),
    ),
    DIV_SEP_MAX: ScoreInfo(
        "Daughter separation (largest)",
        "× diameter",
        3.0,
        (0.0, 6.0),
        "Largest distance between the daughters of a division, in nucleus "
        "diameters (qc_div_sep_max). Classifier input.",
        listed=False,
        counts="divisions",
        switch=("divisions",),
    ),
    DIV_CYCLE: ScoreInfo(
        "Cycle length",
        "frames",
        20.0,
        (0.0, 200.0),
        "Frames since the previous division of the mother's lineage "
        "(qc_div_cycle); none after a track start or a merge. Classifier input.",
        direction=BELOW,
        listed=False,
        counts="divisions",
        switch=("divisions",),
    ),
    DIV_CHILDREN: ScoreInfo(
        "Daughters per division",
        "",
        3.0,
        (0.0, 5.0),
        "Number of daughters of a division (qc_div_children). Classifier input.",
        listed=False,
        counts="divisions",
        switch=("divisions",),
    ),
    SKIP: ScoreInfo(
        "Skipped frames",
        "frames",
        1.0,
        (0.0, 5.0),
        "Frames a link skips, dt - 1 (qc_skip). Classifier input.",
        listed=False,
    ),
}

#: The "List by" options, in order.
LIST_KEYS = tuple(key for key, info in SCORE_INFO.items() if info.listed)

#: Names of the score switches (ScoreSettings fields) in the Proofreading settings
#: tab, for messages.
SWITCH_NAMES = {
    "step": "Step length",
    "size": "Size change",
    "swap": "Swap score",
    "rel_step": "Relative step",
    "ambiguity": "Link ambiguity",
    "segment_size": "Segment size",
    "divisions": "Divisions",
}


class ProofreadingSession(QObject):
    """Settings, scoring and latest scores of one viewer (see module docstring)."""

    #: Fraction done of the running scoring.
    progress = Signal(float)
    #: A message for the user.
    message = Signal(str)
    #: A message about measuring the nucleus diameter (for the settings tab).
    diameter_message = Signal(str)
    #: Scoring started (True) or ended (False).
    running_changed = Signal(bool)
    #: New scores; True when they come from a live update.
    scores_changed = Signal(bool)
    #: A setting changed.
    settings_changed = Signal()
    #: A list threshold changed.
    thresholds_changed = Signal()
    #: Other tracks are shown, or the diameters were measured again.
    tracks_changed = Signal()
    #: A setting of the lists built from several scores changed (ReviewSettings).
    review_settings_changed = Signal()

    @classmethod
    def get_instance(cls, viewer) -> ProofreadingSession:
        """The session of a viewer, made on first use."""
        tracks_viewer = TracksViewer.get_instance(viewer)
        session = getattr(tracks_viewer, "_proofreading_session", None)
        if session is None or session._closed:
            session = cls(viewer, tracks_viewer)
            tracks_viewer._proofreading_session = session
        return session

    def __init__(self, viewer, tracks_viewer: TracksViewer):
        super().__init__()
        self.viewer = viewer
        self.tracks_viewer = tracks_viewer

        # settings
        self.settings = ScoreSettings()
        self.user_voxel = list(DEFAULT_VOXEL_SIZE)
        #: The positions of tracks without a scale are in µm already (see
        #: proofreading.snapshot): the voxel size is then used for node sizes only.
        self.positions_in_world = False
        self.per_frame = True
        self.diameter = DEFAULT_DIAMETER  # whole-movie median, the fallback
        self.diameter_window = 2
        self.live = True
        self.thresholds = {key: info.threshold for key, info in SCORE_INFO.items()}
        self.review_settings = ReviewSettings()

        # results
        self.snapshot: TracksSnapshot | None = None
        self.scores: LinkScores | None = None
        self.run_tracks = None  # the Tracks object the scores belong to
        self.frame_diameters: dict[int, float] = {}
        #: The tracks were edited since the snapshot of the latest scoring.
        self.changed_since_run = False
        self.last_was_live = False

        self._settings_dirty = False  # a setting changed while scoring
        self._stopped = False  # the user stopped the running scoring
        self._closed = False
        self._in_graph: LinkScores | None = None  # see storage.write_edge_scores
        self._diameter_typed = False  # the user typed the whole-movie diameter
        # (times, raw sizes, physical) of the shown tracks' nodes, read once per tracks
        self._sizes: tuple[np.ndarray, np.ndarray, bool] | None = None
        # positions_in_world as chosen per Tracks object
        self._world_choice: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        self._units_tracks = None
        self._followed_tracks = None
        self._worker: FunctionWorker | None = None
        self._stop_event = threading.Event()
        self._rescore_timer = QTimer(self)
        self._rescore_timer.setSingleShot(True)
        self._rescore_timer.setInterval(300)
        self._rescore_timer.timeout.connect(self._rescore)

        tracks_viewer.tracks_updated.connect(self._on_tracks_updated)
        # stop scoring and listening when the viewer closes
        window = getattr(getattr(viewer, "window", None), "_qt_window", None)
        if window is not None:
            window.destroyed.connect(self.close)
        self._update_tracks()

    # ---------------------------------------------------------------- settings

    @property
    def tracks(self):
        return self.tracks_viewer.tracks

    def n_space(self) -> int:
        return 3 if self.tracks is None else self.tracks.ndim - 1

    def has_own_scale(self) -> bool:
        return self.tracks is not None and self.tracks.scale is not None

    def voxel_size(self) -> tuple[float, ...]:
        """The spatial voxel size in use: the tracks' own, or the one entered."""
        if self.has_own_scale():
            return tuple(float(v) for v in self.tracks.scale[1:])
        return tuple(self.user_voxel[-self.n_space() :])

    def set_voxel(self, index: int, value: float) -> None:
        """Set one value of the entered voxel size (index into z, y, x)."""
        if self.user_voxel[index] != value:
            self.user_voxel[index] = value
            self._update_diameters()
            self._settings_changed()

    def set_positions_in_world(self, on: bool) -> None:
        """Say whether the positions of the shown tracks (without a scale) are in µm
        already, so that they are not multiplied by the voxel size."""
        if self.positions_in_world != on:
            self.positions_in_world = on
            with contextlib.suppress(TypeError):
                if self.tracks is not None:
                    self._world_choice[self.tracks] = on
            self._settings_changed()

    def update_settings(self, **changes) -> None:
        """Change ScoreSettings fields, e.g. update_settings(window=4)."""
        new = dataclasses.replace(self.settings, **changes)
        if new != self.settings:
            self.settings = new
            self._settings_changed()

    def set_option(self, name: str, value) -> None:
        """Change one of per_frame, diameter, diameter_window."""
        if getattr(self, name) != value:
            setattr(self, name, value)
            if name == "diameter":
                # a typed diameter is kept when the voxel size changes
                self._diameter_typed = True
            elif name == "diameter_window":
                self._update_diameters()
            self._settings_changed()

    def update_review_settings(self, **changes) -> None:
        """Change ReviewSettings fields (the lists only: no new scoring), e.g.
        update_review_settings(missed_radius=2.0)."""
        new = dataclasses.replace(self.review_settings, **changes)
        if new != self.review_settings:
            self.review_settings = new
            self.review_settings_changed.emit()

    def set_threshold(self, key: str, value: float) -> None:
        """Set a list threshold, within its range and with its decimals
        (ScoreInfo.threshold_spec; THRESHOLD_RANGE for other keys)."""
        info = SCORE_INFO.get(key)
        if info is None:
            low, high = THRESHOLD_RANGE
            value = float(min(max(value, low), high))
        else:
            value = info.clamp(value)
        if self.thresholds.get(key) != value:
            self.thresholds[key] = value
            self.thresholds_changed.emit()

    def score_tooltip(self, key: str) -> str:
        """The tooltip of a score or list, with the current settings."""
        return SCORE_INFO[key].tooltip_for(self.settings.segment_size_window)

    def switched_off(self, key: str) -> list[str]:
        """The names of the score switches (Proofreading settings tab) that are off
        and that the list or score ``key`` needs; [] if it can be computed."""
        info = SCORE_INFO.get(key)
        if key == SCORE:
            chosen = [SCORE_INFO[k] for k in self.settings.combine if k in SCORE_INFO]
            needed = [name for i in chosen for name in i.switch]
            if not chosen or all(
                not getattr(self.settings, name, True) for name in needed
            ):
                return [SWITCH_NAMES[name] for name in dict.fromkeys(needed)] or [
                    "every z-score of the largest z-score"
                ]
            return []
        if info is None:
            return []
        return [
            SWITCH_NAMES.get(name, name)
            for name in info.switch
            if not getattr(self.settings, name, True)
        ]

    def _settings_changed(self) -> None:
        self.settings_changed.emit()
        # show what the new settings give, without waiting for Score all links
        if self.running:
            self._settings_dirty = True  # score again after this scoring
        elif self.scores is not None:
            self._rescore_timer.start()

    def measure_diameters(self, quiet: bool = True) -> None:
        """Read the nuclei's sizes from the tracks and measure the whole-movie median
        and the per-frame nucleus diameters ("Recompute"; also for other tracks).

        Args:
            quiet: Do not report the result (diameter_message).
        """
        self._sizes = None
        tracks = self.tracks
        if tracks is not None and len(tracks.graph_solution.node_ids()) > 0:
            time_key = tracks.features.time_key
            df = tracks.graph_solution.node_attrs(
                attr_keys=[td.DEFAULT_ATTR_KEYS.NODE_ID, time_key]
            )
            raw = raw_node_sizes(tracks, df[td.DEFAULT_ATTR_KEYS.NODE_ID].to_numpy())
            if raw is not None and np.any(np.isfinite(raw[0])):
                self._sizes = (df[time_key].to_numpy(), raw[0], raw[1])
        if self._sizes is not None:
            self._diameter_typed = False
        self._update_diameters(quiet=quiet)

    def recompute_diameters(self) -> None:
        """Measure the diameters again ("Recompute") and score again with them."""
        if self.tracks is None:
            self.diameter_message.emit("Load tracks first.")
            return
        self.measure_diameters(quiet=False)
        self._settings_changed()

    def _update_diameters(self, quiet: bool = True) -> None:
        """Whole-movie and per-frame diameters from the sizes read last, in the
        voxel size in use (no graph access: cheap enough for every keystroke)."""
        self.frame_diameters = {}
        if self._sizes is None:
            # the diameter stays as it is (DEFAULT_DIAMETER for other tracks)
            if not quiet and self.tracks is not None:
                self.diameter_message.emit(
                    "The tracks have no node sizes (num_pixels or area), so the "
                    "nucleus diameter cannot be measured."
                )
            self.tracks_changed.emit()
            return
        times, raw, physical = self._sizes
        voxel = self.voxel_size()
        diameters = diameters_from_sizes(scale_sizes(raw, physical, voxel), len(voxel))
        if not self._diameter_typed:
            self.diameter = float(np.nanmedian(diameters))
        self.frame_diameters = TracksSnapshot.from_arrays(
            np.arange(len(times)),
            times,
            np.zeros((len(times), 1)),
            np.zeros(len(times)),
            diameters=diameters,
            diameter_window=self.diameter_window,
        ).frame_diameters
        if not quiet:
            values = list(self.frame_diameters.values())
            self.diameter_message.emit(
                f"Whole-movie diameter: {self.diameter:.1f} µm; per frame: "
                f"{min(values):.1f}–{max(values):.1f} µm."
            )
        self.tracks_changed.emit()

    # ---------------------------------------------------------------- running

    @property
    def running(self) -> bool:
        return self._worker is not None

    def run(self, live: bool = False) -> None:
        """Copy the tracks and score their links in a background thread.

        Args:
            live: An update (after an edit or a setting change): the nodes' qc_in_*
                are not written. Without scores to update, a full scoring.
        """
        if self._worker is not None or self._closed:
            return
        tracks = self.tracks
        if tracks is None:
            self.message.emit("Load tracks first.")
            return
        self._rescore_timer.stop()
        if live and self.scores is None:
            live = False  # nothing to update: a full scoring
        # copy on the main thread, so edits during the run can't change what it reads
        snapshot = TracksSnapshot.from_tracks(
            tracks,
            voxel_size=self.voxel_size(),
            default_diameter=self.diameter,
            diameter_per_frame=self.per_frame,
            diameter_window=self.diameter_window,
            positions_in_world=self.positions_in_world,
        )
        self.run_tracks = tracks
        self._follow(tracks)
        self.changed_since_run = False
        self._settings_dirty = False
        self._stopped = False
        self._stop_event = threading.Event()
        self.progress.emit(0.0)
        self.message.emit(
            "Updating the scores..."
            if live
            else f"Scoring {len(snapshot.edges)} links..."
        )
        worker = create_worker(
            compute_link_scores,
            snapshot,
            self.settings,
            self.progress.emit,
            self._stop_event.is_set,
            _start_thread=False,
            # _on_errored handles errors: Stop is not an error, and real errors are
            # raised there once (by default superqt would raise them as well)
            _ignore_errors=True,
        )
        worker.returned.connect(
            lambda scores: self._on_returned(snapshot, scores, live)
        )
        worker.errored.connect(self._on_errored)
        worker.finished.connect(self._on_finished)
        self._worker = worker
        self.running_changed.emit(True)
        worker.start()

    def stop(self) -> None:
        """Stop the running scoring (at its next check), and do not score again
        for changes made while it ran. Scores of an earlier scoring are kept."""
        self._rescore_timer.stop()
        if self._worker is not None:
            self._stopped = True
            self._stop_event.set()

    def _on_returned(
        self, snapshot: TracksSnapshot, scores: LinkScores, live: bool = False
    ) -> None:
        if self._closed:
            return
        tracks = self.run_tracks
        if tracks is None or self.tracks is not tracks:
            self.drop()
            self.message.emit(
                "Other tracks were loaded while scoring. Press 'Score all links' to "
                "score them."
            )
            return
        if live and self.scores is None:
            return  # the scores were dropped meanwhile: nothing to update
        if live:
            self._in_graph = write_edge_scores(tracks, scores, self._in_graph)
            message = "Scores updated."
        else:
            # the baseline from the snapshot, so that edits made during the run are
            # not part of the "original"; it is only recorded when qc_parent0 is new
            new_baseline = set_baseline(tracks, snapshot)
            added = new_baseline or bool(ensure_features(tracks))
            self._in_graph = write_edge_scores(tracks, scores, self._in_graph)
            nodes, values = write_node_scores(tracks, scores)
            if added:
                self.refresh_tables()  # new columns
            else:
                self.patch_views(nodes, values)
            message = f"{len(scores)} links scored."
            if new_baseline:
                message += " Original links recorded (qc_parent0)."
        if self._settings_dirty:
            message += " Settings changed while scoring; scoring again."
        elif self.changed_since_run:
            message += (
                " The tracks changed while scoring; scoring again."
                if self.live
                else " The tracks changed while scoring; press 'Score all links' to "
                "update."
            )
        self.snapshot, self.scores = snapshot, scores
        self.last_was_live = live
        self.progress.emit(1.0)
        self.scores_changed.emit(live)
        self.message.emit(message)

    def _on_errored(self, error: Exception) -> None:
        if self._closed:
            return
        # keep the scores of an earlier run on the same tracks
        if self.scores is None or self.tracks is not self.run_tracks:
            self.drop()
        if isinstance(error, ScoringStopped):
            self.message.emit("Scoring stopped.")
        else:
            self.message.emit(f"Scoring failed: {error}")
            raise error

    def _on_finished(self) -> None:
        self._worker = None
        if self._closed:
            return
        self.running_changed.emit(False)
        if self._stopped:
            # stopped by the user: no scoring again for changes made meanwhile
            self._stopped = False
            self._settings_dirty = False
            return
        if (
            self._settings_dirty
            and self.scores is not None
            and self.run_tracks is self.tracks
        ):
            # a setting changed while scoring: score again with it (live), also
            # without live updates after edits
            self._rescore_timer.start()
            return
        # edits made while scoring: score again
        self.schedule_rescore()

    def drop(self) -> None:
        """Forget the scores (other tracks)."""
        self.run_tracks = None
        self.snapshot = self.scores = None
        self._in_graph = None
        self._follow(None)
        self.scores_changed.emit(False)

    def schedule_rescore(self) -> None:
        """Score again shortly, if the tracks changed and live updates are on."""
        if (
            not self._closed
            and self.changed_since_run
            and self.scores is not None
            and self.run_tracks is self.tracks
            and self.live
        ):
            self._rescore_timer.start()

    def _rescore(self) -> None:
        if self._closed:
            return
        if self.running:
            # after the running scoring, score again
            self._settings_dirty = True
            return
        if self.scores is None or self.run_tracks is not self.tracks:
            return
        with contextlib.suppress(RuntimeError):  # being deleted
            self.run(live=True)

    # ---------------------------------------------------------------- views

    def refresh_tables(self) -> None:
        """Show new qc_* columns: rebuild the track table and tell the widgets.

        Lighter than a full refresh (tracks.refresh): the layers and the colormap do
        not depend on qc_* values, so they are left alone.
        """
        tv = self.tracks_viewer
        if tv.tracks is None:
            return
        tv.update_track_df(initialization=False, refresh_view=False)
        tv.tracks_updated.emit(False)

    def patch_views(self, nodes, values: dict[str, object]) -> None:
        """Show written node values in the Table without a full refresh.

        Args:
            nodes: The nodes written (array-like).
            values: Per node attribute, its values for those nodes (array-like or one
                value for all).
        """
        tv = self.tracks_viewer
        df = tv.track_df
        tracks = tv.tracks
        nodes = np.asarray(nodes, dtype=np.int64).ravel()
        if tracks is None or len(nodes) == 0 or not values:
            return
        if len(df) == 0 or "node_id" not in df.columns:
            return
        positions = pd.Index(df["node_id"]).get_indexer(nodes)
        hit = positions >= 0
        columns = {}
        for key, column in values.items():
            name = tracks.features[key].get("display_name", key)
            if name not in df.columns:
                self.refresh_tables()
                return
            column = np.broadcast_to(np.asarray(column), nodes.shape)
            columns[name] = column
            target = df[name]
            if target.dtype.kind in "fiub" and column.dtype.kind in "fiub":
                df.iloc[positions[hit], df.columns.get_loc(name)] = column[hit]
            else:
                # e.g. a column pandas holds as objects (all None after a reload)
                updated = target.astype(object).to_numpy(copy=True)
                updated[positions[hit]] = column[hit]
                df[name] = updated
        with contextlib.suppress(RuntimeError):
            from napari_track_edit.data_views.views.table.custom_table_widget import (
                ColoredTableWidget,
            )

            window = getattr(self.viewer.window, "_qt_window", None)
            table = None if window is None else window.findChild(ColoredTableWidget)
            if table is not None:
                for name, column in columns.items():
                    if not table.update_values(name, nodes, column):
                        table.update_data()  # column not shown yet
                        break

    # ---------------------------------------------------------------- tracks

    def _update_tracks(self) -> None:
        tracks = self.tracks
        if tracks is self._units_tracks:
            return
        self._units_tracks = tracks
        self._in_graph = None
        # other tracks: nothing measured or typed for them yet
        self._diameter_typed = False
        self.diameter = DEFAULT_DIAMETER
        world = False
        if tracks is not None:
            # qc_* defaults are lost when a geff is loaded: restore them before the
            # user adds nodes or links (TracksViewer does this too)
            fix_defaults(tracks)
            axes_scale = positions_axes_scale(tracks)
            if axes_scale is not None:
                # positions already in µm: the geff's axes scale is the voxel size
                # of the segmentation, for the node sizes
                self.user_voxel[-len(axes_scale) :] = list(axes_scale)
            with contextlib.suppress(TypeError):
                world = self._world_choice.get(tracks, axes_scale is not None)
        self.positions_in_world = world
        self.measure_diameters()

    def _on_tracks_updated(self, *_args) -> None:
        if self._closed:
            return
        self._update_tracks()
        if self.run_tracks is None:
            return
        if self.tracks is not self.run_tracks:
            if not self.running:
                self.drop()
                self.message.emit(
                    "Other tracks are shown. Press 'Score all links' to score them."
                )
            return
        if not self.running:
            self.schedule_rescore()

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

    def _on_action_applied(self, action) -> None:
        """Edits that change the tracking make the scores out of date."""
        tracks = self._followed_tracks
        if tracks is not None and is_structural(tracks, action):
            self.changed_since_run = True

    def close(self) -> None:
        """Stop and stop listening (the viewer goes). A running scoring stops at its
        next check, and its result is dropped."""
        if self._closed:
            return
        self._closed = True
        self._rescore_timer.stop()
        self._stop_event.set()
        with contextlib.suppress(ValueError, KeyError, RuntimeError, TypeError):
            self.tracks_viewer.tracks_updated.disconnect(self._on_tracks_updated)
        self._follow(None)
