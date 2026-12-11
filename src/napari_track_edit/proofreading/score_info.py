"""How each score and list is shown, and its default list threshold (no Qt).

ScoreInfo: label, unit, default threshold, bad side, threshold box range and
histogram range of every score of the Proofreading tabs (SCORE_INFO), the "List by"
options (LIST_KEYS) and the default voxel size and nucleus diameter. Kept apart from
the Qt session (application_menus.proofreading_session, which re-exports them) so
that the command lines and the threshold tuning (proofreading.tuning, tuning_cli)
read the same defaults without Qt.
"""

from __future__ import annotations

import dataclasses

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
    ScoreSettings,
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

#: Allowed (minimum, maximum) of each number of ScoreSettings: the range of its box
#: in the Proofreading settings tab, and of the values read from the saved defaults
#: (proofreading.user_defaults), so that both accept the same values. min_reference
#: is also at most 2 × window, drift_min_links at most drift_links.
SCORE_SETTING_RANGES: dict[str, tuple[float, float]] = {
    "window": (1, 20),
    "min_reference": (1, 40),
    "step_floor": (0.001, 10.0),
    "size_floor": (0.001, 10.0),
    "neighbour": (0.01, 100.0),
    "swap_floor": (0.001, 10.0),
    "rel_step_floor": (0.001, 10.0),
    "drift_radius": (0.1, 50.0),
    "drift_links": (1, 50),
    "drift_min_links": (1, 50),
    "segment_size_window": (0, 50),
}
#: The same for the numbers of ReviewSettings (proofreading.review).
REVIEW_SETTING_RANGES: dict[str, tuple[float, float]] = {
    "suspicious_sep_min": (0.0, 10.0),
    "suspicious_size_sum": (0.01, 10.0),
    "suspicious_ambiguity": (0.01, 100.0),
    "missed_radius": (0.01, 20.0),
    "edge_frames": (0, 1000),
    "min_border": (0.0, 100.0),
    "lifecycle_radius": (0.01, 20.0),
    "gap_frames": (1, 100),
}
#: The voxel size entered (µm, each axis).
VOXEL_RANGE = (0.001, 1000.0)
#: The whole-movie nucleus diameter (µm).
DIAMETER_RANGE = (0.01, 10000.0)
#: Frames on each side of a frame for its nucleus diameter.
DIAMETER_WINDOW_RANGE = (0, 50)
#: The frames to proofread (the frame boxes).
FRAME_RANGE = (0, 1_000_000)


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


def default_thresholds() -> dict[str, float]:
    """The built-in list threshold of every score and list (SCORE_INFO)."""
    return {key: info.threshold for key, info in SCORE_INFO.items()}
