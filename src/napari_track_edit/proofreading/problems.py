"""What is wrong with a review item, as one "problem" per kind of problem (no Qt).

The Proofreading tab shows the item to fix next as small pictures, one per problem
(application_menus.problem_icons draws them): a long step, a size jump, a possible
swap, an ambiguous link, a segment of odd size, a division whose daughters are too
close, and so on. Each picture is drawn from the item's own numbers (the step
lengths before, at and after the link; the sizes before and after; the cell's motion
against its neighbours'), so that it shows the problem rather than a symbol for it.

This module decides which problems an item has, how bad each is and what the picture
needs; it reads only the snapshot and the scores the list was built from, plus the
list thresholds:

- severity: NORMAL, NOTABLE or BAD, from the same thresholds and bad sides
  (ScoreInfo.direction) as the lists: BAD at or beyond the list threshold, NOTABLE
  within a third of it (e.g. a z-score of 2 for a threshold of 3), NORMAL else.
- Problem: one picture: its kind (which glyph), severity, whether it is the score
  that put the item on the list (primary: always shown, outlined), its caption
  (KIND_CAPTIONS, above the picture), a short value for under the picture (the real
  quantity with its unit, and its z-score where there is one: "6.2 µm · z 4.9"), a
  tooltip with the full numbers in plain words (starting with the caption), and the
  glyph's inputs (params).
- ProblemContext.link_problems / item_problems: the problems of one link and those
  of the item as a whole (divisions, cascades, a missed division, a track start or
  end, the size of a segment).
- ProblemContext.hints: patterns over consecutive links that one link's numbers
  hide, found by simple rules: a size that flickers up and down from frame to frame
  (the segmentation alternates), a jump out and back.

Everything is looked up for the one item shown: a few binary searches and array
reads (TracksSnapshot.edge_index, continuation_links), no scan over all links,
except for the partner of a swap (one vectorised pass over the swap pairs, only for
a link with a notable swap score).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from napari_track_edit.proofreading.divisions import (
    CASCADE,
    DIV_SEP_MIN,
    DIV_SIZE_ASYM,
    DIV_SIZE_SUM,
    SKIP,
)
from napari_track_edit.proofreading.review import (
    ABOVE,
    BELOW,
    BOTH,
    END_KIND,
    LIFECYCLE,
    MISSED_DIVISION,
    START_KIND,
    SUSPICIOUS,
    ReviewItem,
    ReviewSettings,
    direction_of,
)
from napari_track_edit.proofreading.score_info import SCORE_INFO
from napari_track_edit.proofreading.scores import (
    AMBIGUITY,
    REL_STEP,
    REL_STEP_Z,
    SCORE,
    SIZE_RATIO,
    SIZE_Z,
    STEP,
    STEP_Z,
    SWAP,
    TRACK_SIZE,
    LinkScores,
)
from napari_track_edit.proofreading.snapshot import DIVISION, TracksSnapshot

# ---------------------------------------------------------------- severity

#: How bad a value is: within the normal range, notable, at or beyond the list
#: threshold.
NORMAL, NOTABLE, BAD = 0, 1, 2
SEVERITY_NAMES = {NORMAL: "normal", NOTABLE: "notable", BAD: "over the threshold"}
#: A value is NOTABLE from this fraction of the way to the threshold (a third of the
#: threshold before it): e.g. a z-score of 2 for a threshold of 3.
NOTABLE_FRACTION = 2.0 / 3.0


def severity(value: float, threshold: float, direction: str = ABOVE) -> int | None:
    """NORMAL, NOTABLE or BAD for a value against a list threshold and its bad
    side; None for NaN (no value).

    BAD is exactly what the list would pick (review.exceeds): at or above the
    threshold ("above"), below it ("below"), |value| at or above it ("both").
    NOTABLE is the third of the threshold before that: from threshold - |threshold|
    / 3 ("above"), below threshold + |threshold| / 3 ("below"), |value| from 2/3 of
    the threshold ("both"). A threshold of 0 has no notable range.
    """
    value = float(value)
    if math.isnan(value):
        return None
    margin = abs(threshold) * (1.0 - NOTABLE_FRACTION)
    if direction == BELOW:
        if value < threshold:
            return BAD
        return NOTABLE if value < threshold + margin else NORMAL
    if direction == BOTH:
        size = abs(value)
        if size >= threshold:
            return BAD
        return NOTABLE if size >= threshold * NOTABLE_FRACTION else NORMAL
    if value >= threshold:
        return BAD
    return NOTABLE if margin > 0 and value >= threshold - margin else NORMAL


# ---------------------------------------------------------------- problems

#: Kinds of problems (one glyph each, see application_menus.problem_icons).
STEP_KIND = "step"
REL_STEP_KIND = "rel_step"
SIZE_KIND = "size"
SWAP_KIND = "swap"
AMBIGUITY_KIND = "ambiguity"
SKIP_KIND = "skip"
SEGMENT_KIND = "segment"
DIV_SEP_KIND = "div_sep"
DIV_SIZE_KIND = "div_size"
CASCADE_KIND = "cascade"
MISSED_KIND = "missed_division"
START_KIND_ICON = "start"
END_KIND_ICON = "end"
#: Every kind, in the order the icons of a row are shown.
KINDS = (
    STEP_KIND,
    REL_STEP_KIND,
    SIZE_KIND,
    SWAP_KIND,
    AMBIGUITY_KIND,
    SKIP_KIND,
    SEGMENT_KIND,
    DIV_SEP_KIND,
    DIV_SIZE_KIND,
    CASCADE_KIND,
    MISSED_KIND,
    START_KIND_ICON,
    END_KIND_ICON,
)
#: Captions of the kinds: one or two words above each icon, the first words of its
#: tooltip, and the names in the legend (application_menus.problem_legend).
KIND_CAPTIONS = {
    STEP_KIND: "Step",
    REL_STEP_KIND: "Rel. step",
    SIZE_KIND: "Size",
    SWAP_KIND: "Swap",
    AMBIGUITY_KIND: "Ambiguity",
    SKIP_KIND: "Skipped",
    SEGMENT_KIND: "Segment",
    DIV_SEP_KIND: "Daughters",
    DIV_SIZE_KIND: "Daughter sizes",
    CASCADE_KIND: "Cascade",
    MISSED_KIND: "Missed div.",
    START_KIND_ICON: "Start",
    END_KIND_ICON: "End",
}
#: Between the real quantity and its z-score in a value text ("6.2 µm · z 4.9"); the
#: icon puts the two on two lines where one is too narrow.
VALUE_SEPARATOR = " · "
#: Full names of the kinds (accessible names, the gallery, tests).
KIND_LABELS = {
    STEP_KIND: "Step length",
    REL_STEP_KIND: "Relative step",
    SIZE_KIND: "Size change",
    SWAP_KIND: "Swap",
    AMBIGUITY_KIND: "Link ambiguity",
    SKIP_KIND: "Skipped frames",
    SEGMENT_KIND: "Segment size",
    DIV_SEP_KIND: "Daughters' distance",
    DIV_SIZE_KIND: "Daughter sizes",
    CASCADE_KIND: "Division cascade",
    MISSED_KIND: "Possible missed division",
    START_KIND_ICON: "Track start",
    END_KIND_ICON: "Track end",
}

#: The kind of problem each "List by" score is about (the item's primary problem).
#: SCORE is the largest z-score of the link (see ProblemContext.primary_kind);
#: SUSPICIOUS the rules that fired; LIFECYCLE the start or end.
LIST_KIND = {
    STEP: STEP_KIND,
    STEP_Z: STEP_KIND,
    SIZE_RATIO: SIZE_KIND,
    SIZE_Z: SIZE_KIND,
    SWAP: SWAP_KIND,
    REL_STEP: REL_STEP_KIND,
    REL_STEP_Z: REL_STEP_KIND,
    AMBIGUITY: AMBIGUITY_KIND,
    TRACK_SIZE: SEGMENT_KIND,
    DIV_SEP_MIN: DIV_SEP_KIND,
    DIV_SIZE_SUM: DIV_SIZE_KIND,
    CASCADE: CASCADE_KIND,
    MISSED_DIVISION: MISSED_KIND,
}
#: The z-score behind each kind, for the largest z-score (SCORE).
Z_KIND = {STEP_Z: STEP_KIND, SIZE_Z: SIZE_KIND, REL_STEP_Z: REL_STEP_KIND}

#: Size changes (|log2|) from this on count for the flicker rule: x1.41 or x0.71.
FLICKER_LOG2 = 0.5
#: A jump out and back: the node after the jump is back within this fraction of the
#: jump's length of where the track was before it.
JUMP_BACK_FRACTION = 0.5


@dataclass(frozen=True)
class Problem:
    """One problem of a link or an item, drawn as one icon.

    Attributes:
        kind: Which glyph (one of KINDS).
        severity: NORMAL, NOTABLE or BAD.
        primary: The score that put the item on the list: always shown, outlined.
        value_text: A very short value for under the icon: the real quantity with
            its unit, and its z-score where there is one (e.g. "6.2 µm · z 4.9",
            "×2.8 · z 9.5", "0.30 d"; see VALUE_SEPARATOR).
        tooltip: The full numbers and what they likely mean, in plain words,
            starting with the caption.
        params: The glyph's inputs, as (name, value) pairs (hashable, so that the
            rendered icon can be cached).
    """

    kind: str
    severity: int
    primary: bool
    value_text: str
    tooltip: str
    params: tuple[tuple[str, float], ...] = ()

    @property
    def caption(self) -> str:
        """The one or two words above the icon (KIND_CAPTIONS)."""
        return KIND_CAPTIONS.get(self.kind, self.kind)

    @property
    def shown(self) -> bool:
        """Shown by default: notable or worse, or the item's primary problem."""
        return self.primary or self.severity >= NOTABLE

    def param(self, name: str, default: float = math.nan) -> float:
        """One of the glyph's inputs."""
        return dict(self.params).get(name, default)


@dataclass(frozen=True)
class ProblemRow:
    """A row of the panel: a label (a link, or what the item is about) and its
    problems, all of them (Problem.shown says which are shown by default).

    Attributes:
        label: E.g. "5499→5521" or "Division of 12".
        frames: E.g. "t 12→13" or "t 7".
        problems: In the order of KINDS.
        link: The link of the row, or None for the item's own row.
        scored: False for a link the scores do not have (changed since).
    """

    label: str
    frames: str
    problems: tuple[Problem, ...]
    link: tuple[int, int] | None = None
    scored: bool = True


def _params(**values: float) -> tuple[tuple[str, float], ...]:
    return tuple((k, float(v)) for k, v in sorted(values.items()))


def _num(value: float, digits: int = 1) -> str:
    """A number for a short label: '–' for NaN, '∞' for inf."""
    value = float(value)
    if math.isnan(value):
        return "–"
    if math.isinf(value):
        return "∞" if value > 0 else "-∞"
    return f"{value:.{digits}f}"


def _times(log2: float, digits: int = 2) -> str:
    """'×2.76' for a log2 ratio (bounded, so that inf stays readable)."""
    if math.isnan(log2):
        return "×–"
    if log2 > 30:
        return "×∞"
    if log2 < -30:
        return "×0"
    return f"×{2.0**log2:.{digits}f}"


def _short_times(log2: float) -> str:
    """'×2.8', '×0.37', '×12' for a log2 ratio: as few digits as are readable under
    an icon."""
    if math.isnan(log2):
        return "–"
    factor = 2.0 ** min(max(log2, -30.0), 30.0)
    if factor >= 9.95:
        return f"×{factor:.0f}"
    if factor >= 1:
        return f"×{factor:.1f}"
    return f"×{factor:.2f}"


def with_z(text: str, z: float) -> str:
    """A value text with its z-score: "6.2 µm · z 4.9"; only "z 4.9" without a
    quantity, only the quantity without a z-score."""
    z = float(z)
    if math.isnan(z):
        return text
    if not text or text == "–":
        return f"z {_num(z)}"
    return f"{text}{VALUE_SEPARATOR}z {_num(z)}"


def _worst(*levels: int | None) -> int | None:
    known = [level for level in levels if level is not None]
    return max(known) if known else None


def _severity_words(level: int) -> str:
    return {
        BAD: "At or over the list threshold.",
        NOTABLE: "Notable (close to the list threshold).",
        NORMAL: "Within the normal range.",
    }[level]


class ProblemContext:
    """The data the problems of the items of one scoring are read from.

    Made once per scoring (and threshold change) by the Proofreading tab; reading
    one item's problems is then cheap (see the module docstring).

    Args:
        snapshot: The snapshot the scores were computed on.
        scores: The scores.
        thresholds: The list threshold of every score (ScoreInfo keys).
        directions: The bad side of every score (default: review.direction_of).
        combine: The z-scores combined into the largest z-score (ScoreSettings).
        review_settings: The rules of the "Suspicious divisions" list.
    """

    def __init__(
        self,
        snapshot: TracksSnapshot,
        scores: LinkScores,
        thresholds: Mapping[str, float],
        directions: Mapping[str, str] | None = None,
        combine: tuple[str, ...] = (STEP_Z, SIZE_Z, REL_STEP_Z),
        review_settings: ReviewSettings | None = None,
    ):
        self.snapshot = snapshot
        self.scores = scores
        self.thresholds = dict(thresholds)
        self.directions = dict(directions or {})
        self.combine = tuple(k for k in combine if k in Z_KIND)
        self.review = review_settings or ReviewSettings()
        self.unit = "µm" if snapshot.has_scale else "px"
        # the scores of compute_link_scores are aligned with the snapshot's links;
        # others (built by hand, read back) are looked up by a scan per link
        self.aligned = len(scores.edges) == len(snapshot.edges) and np.array_equal(
            scores.edges, snapshot.edges
        )
        n_space = snapshot.positions.shape[1] if snapshot.positions.ndim == 2 else 1
        #: The columns of the positions drawn (y and x: the view from above).
        self.plane = tuple(range(max(n_space - 2, 0), n_space))

    # ------------------------------------------------------------ lookups

    def direction(self, key: str) -> str:
        return self.directions.get(key) or direction_of(key)

    def threshold(self, key: str) -> float:
        value = self.thresholds.get(key)
        if value is None:
            info = SCORE_INFO.get(key)
            value = info.threshold if info is not None else math.inf
        return float(value)

    def level(self, key: str, value: float) -> int | None:
        """The severity of one score's value (None for NaN)."""
        return severity(value, self.threshold(key), self.direction(key))

    def link_index(self, link: tuple[int, int]) -> int:
        """Index of a link in the snapshot's edges, -1 if it is not there."""
        return int(self.snapshot.edge_index([link])[0])

    def _score_index(self, link: tuple[int, int], k: int) -> int:
        """Index of a link in the scores' arrays, -1 if it was not scored."""
        if self.aligned:
            return k
        edges = self.scores.edges
        if len(edges) == 0:
            return -1
        hits = np.flatnonzero((edges[:, 0] == link[0]) & (edges[:, 1] == link[1]))
        return int(hits[0]) if len(hits) else -1

    def values_at(self, index: int) -> dict[str, float]:
        """Every score of the link at this index of the scores (NaN when missing)."""
        if index < 0:
            return {}
        return {key: float(v[index]) for key, v in self.scores.values.items()}

    def _value(self, key: str, index: int) -> float:
        values = self.scores.values.get(key)
        if values is None or index < 0 or index >= len(values):
            return math.nan
        return float(values[index])

    def _edge_score(self, key: str, k: int) -> float:
        """A score of the snapshot's link k (NaN if not scored)."""
        if k < 0:
            return math.nan
        if self.aligned:
            return self._value(key, k)
        link = tuple(int(v) for v in self.snapshot.edges[k])
        return self._value(key, self._score_index(link, k))

    def _step_of(self, k: int) -> float:
        """Distance per frame of the snapshot's link k (NaN for -1)."""
        if k < 0:
            return math.nan
        s = self.snapshot
        src, tgt = int(s.source_rows[k]), int(s.target_rows[k])
        dt = int(s.times[tgt] - s.times[src])
        if dt <= 0:
            return math.nan
        return float(np.linalg.norm(s.positions[tgt] - s.positions[src])) / dt

    def _chain(self, k: int, before: int, after: int) -> tuple[list[int], list[int]]:
        """The continuation links before (nearest first) and after link k on its
        segment, at most ``before`` and ``after`` of them."""
        s = self.snapshot
        link_in, link_out = s.continuation_links
        back, forth = [], []
        row = int(s.source_rows[k])
        for _ in range(before):
            j = int(link_in[row])
            if j < 0:
                break
            back.append(j)
            row = int(s.source_rows[j])
        row = int(s.target_rows[k])
        for _ in range(after):
            j = int(link_out[row])
            if j < 0:
                break
            forth.append(j)
            row = int(s.target_rows[j])
        return back, forth

    def _path(self, k: int, back: list[int], forth: list[int]) -> dict[str, float]:
        """The node before the link (py, px), the link's target (ty, tx) and the
        node after it (ny, nx), relative to the link's source, seen from above (NaN
        where there is no node): the step glyph draws this path to scale."""
        s = self.snapshot
        origin = s.positions[s.source_rows[k]]
        points = {
            "p": s.positions[s.source_rows[back[0]]] if back else None,
            "t": s.positions[s.target_rows[k]],
            "n": s.positions[s.target_rows[forth[0]]] if forth else None,
        }
        path = {}
        for name, point in points.items():
            y, x = (
                (math.nan, math.nan) if point is None else self._plane(point - origin)
            )
            path[f"{name}y"], path[f"{name}x"] = y, x
        return path

    def _plane(self, vector: np.ndarray) -> tuple[float, float]:
        """(y, x) of a position or motion (the last two axes; 1D: (0, x))."""
        v = np.atleast_1d(np.asarray(vector, dtype=np.float64))
        if len(self.plane) == 1:
            return 0.0, float(v[self.plane[0]])
        return float(v[self.plane[0]]), float(v[self.plane[1]])

    # ------------------------------------------------------------ primary

    def primary_kind(self, item: ReviewItem, values: Mapping[str, float]) -> set[str]:
        """The kinds of problem that put the item on its list, for one link's
        values (the largest z-score: the z-score that is largest at the link)."""
        feature = item.feature
        if feature == SCORE:
            best, kind = -math.inf, None
            for key in self.combine:
                v = values.get(key, math.nan)
                if not math.isnan(v) and v > best:
                    best, kind = v, Z_KIND[key]
            return {kind} if kind else set()
        if feature == SUSPICIOUS:
            kinds = set()
            if self.review.suspicious_ambiguity < values.get(AMBIGUITY, math.nan):
                kinds.add(AMBIGUITY_KIND)
            return kinds
        if feature == LIFECYCLE:
            return {START_KIND_ICON if item.kind == START_KIND else END_KIND_ICON}
        if feature == MISSED_DIVISION:
            # listed by the link's size change, with a track start next to it
            return {MISSED_KIND, SIZE_KIND}
        kind = LIST_KIND.get(feature)
        return {kind} if kind else set()

    # ------------------------------------------------------------ links

    def link_row(self, item: ReviewItem, link: tuple[int, int]) -> ProblemRow:
        """The row of one link of an item: all its problems."""
        label = f"{link[0]}→{link[1]}"
        k = self.link_index(link)
        index = -1 if k < 0 else self._score_index(link, k)
        if k < 0 or index < 0:
            return ProblemRow(label, "", (), link=link, scored=False)
        s = self.snapshot
        t0 = int(s.times[s.source_rows[k]])
        t1 = int(s.times[s.target_rows[k]])
        values = self.values_at(index)
        primary = self.primary_kind(item, values)
        problems = self._link_problems(item, link, k, index, values, primary)
        return ProblemRow(label, f"t {t0}→{t1}", tuple(problems), link=link)

    def _link_problems(self, item, link, k, index, values, primary) -> list[Problem]:
        s = self.snapshot
        division = int(s.link_kinds[k]) == DIVISION
        v = (
            dict.fromkeys(
                (
                    STEP,
                    STEP_Z,
                    SIZE_RATIO,
                    SIZE_Z,
                    SWAP,
                    REL_STEP,
                    REL_STEP_Z,
                    AMBIGUITY,
                ),
                math.nan,
            )
            | values
        )
        found: list[Problem] = []
        if not division:
            found.append(self._step_problem(k, v, STEP_KIND in primary, item))
            found.append(self._rel_step_problem(k, index, v, REL_STEP_KIND in primary))
            found.append(self._size_problem(v, SIZE_KIND in primary, item))
        found.append(self._swap_problem(item, link, k, v, SWAP_KIND in primary))
        found.append(
            self._ambiguity_problem(v, AMBIGUITY_KIND in primary, item.feature)
        )
        skip = v.get(SKIP, math.nan)
        if not math.isnan(skip) and skip > 0:
            n = int(skip)
            found.append(
                Problem(
                    SKIP_KIND,
                    NOTABLE,
                    False,
                    f"+{n} f",
                    f"Skipped: the link skips {n} frame(s); the nucleus is "
                    "not tracked in between (missing in the segmentation, or a link "
                    "to a nucleus further on).",
                    _params(skip=n),
                )
            )
        return [p for p in found if p is not None]

    def _step_problem(self, k, v, primary, item) -> Problem | None:
        step, z = v[STEP], v[STEP_Z]
        level = _worst(self.level(STEP, step), self.level(STEP_Z, z))
        if level is None:
            return None
        back, forth = self._chain(k, 3, 3)
        prev = self._step_of(back[0]) if back else math.nan
        nxt = self._step_of(forth[0]) if forth else math.nan
        others = [self._step_of(j) for j in back + forth]
        others = [x for x in others if not math.isnan(x)]
        reference = float(np.median(others)) if others else math.nan
        d = self.snapshot.diameter_at(
            int(self.snapshot.times[self.snapshot.source_rows[k]])
        )
        unit = self.unit
        text = with_z("" if math.isnan(step) else f"{_num(step, 1)} {unit}", z)
        around = (
            f"Steps before and after: {_num(prev)} and {_num(nxt)} {unit}/frame; "
            f"usual on this segment: {_num(reference)} {unit}/frame."
            if others
            else "No steps around it on the segment to compare with."
        )
        meaning = (
            " Much longer than the track's usual steps: the link may go to another "
            "nucleus (a wrong link), or the track jumps over a gap."
            if level >= NOTABLE
            else ""
        )
        tooltip = (
            f"Step: step length {_num(step)} {unit}/frame (z {_num(z)}; "
            f"{_num(step / d if d else math.nan, 2)} × nucleus diameter). {around}"
            f"{meaning} {_severity_words(level)}"
        )
        return Problem(
            STEP_KIND,
            level,
            primary,
            text,
            tooltip,
            _params(
                prev=prev,
                step=step,
                next=nxt,
                reference=reference,
                **self._path(k, back[:1], forth[:1]),
            ),
        )

    def _rel_step_problem(self, k, index, v, primary) -> Problem | None:
        rel, z = v[REL_STEP], v[REL_STEP_Z]
        level = _worst(self.level(REL_STEP, rel), self.level(REL_STEP_Z, z))
        if level is None:
            return None
        s = self.snapshot
        src, tgt = int(s.source_rows[k]), int(s.target_rows[k])
        dt = max(int(s.times[tgt] - s.times[src]), 1)
        d = s.diameter_at(int(s.times[src])) or 1.0
        motion = (s.positions[tgt] - s.positions[src]) / dt / d
        my, mx = self._plane(motion)
        drift = self.scores.drift
        if drift is not None and self.aligned and index < len(drift):
            dy, dx = self._plane(np.asarray(drift[index]) / d)
        else:
            dy = dx = math.nan
        text = with_z("" if math.isnan(rel) else f"{_num(rel, 2)} d/f", z)
        neighbours = (
            f" The nucleus moves {math.hypot(my, mx):.2f}, its neighbours "
            f"{math.hypot(dy, dx):.2f} nucleus diameters per frame (arrows: the "
            "nucleus in colour, its neighbours in grey; seen from above)."
            if not math.isnan(dx)
            else ""
        )
        meaning = (
            " It moves unlike the nuclei around it: likely a link to the wrong nucleus."
            if level >= NOTABLE
            else ""
        )
        tooltip = (
            f"Rel. step (relative step): {_num(rel, 2)} nucleus diameters per frame "
            "(d/f) against the "
            f"local drift (z {_num(z)}).{neighbours}{meaning} {_severity_words(level)}"
        )
        return Problem(
            REL_STEP_KIND,
            level,
            primary,
            text,
            tooltip,
            _params(my=my, mx=mx, dy=dy, dx=dx),
        )

    def _size_problem(self, v, primary, item) -> Problem | None:
        ratio, z = v[SIZE_RATIO], v[SIZE_Z]
        key = MISSED_DIVISION if item.feature == MISSED_DIVISION else SIZE_RATIO
        level = _worst(self.level(key, ratio), self.level(SIZE_Z, z))
        if level is None:
            return None
        if math.isnan(ratio):
            verb = "Size change unknown"
        elif ratio >= 0:
            verb = f"Size jumps to {_times(ratio)[1:]}× the previous nucleus"
        else:
            verb = f"Size drops to {_times(ratio)[1:]}× the previous nucleus"
        meaning = ""
        if level >= NOTABLE and not math.isnan(ratio):
            meaning = (
                " — likely two nuclei segmented as one (a merge), or a link to a "
                "larger nucleus."
                if ratio > 0
                else " — likely a nucleus split in two, a fragment, or a missed "
                "division."
            )
        tooltip = (
            f"Size: {verb} (log2 {_num(ratio, 2)}, z {_num(z)}){meaning}. "
            f"{_severity_words(level)}"
        )
        return Problem(
            SIZE_KIND,
            level,
            primary,
            with_z("" if math.isnan(ratio) else _short_times(ratio), z) or "–",
            tooltip,
            _params(ratio=ratio),
        )

    def _swap_problem(self, item, link, k, v, primary) -> Problem | None:
        value = v[SWAP]
        if math.isnan(value) or (value <= 0 and not primary):
            return None  # 0: never compared with a neighbour
        level = self.level(SWAP, value)
        a1 = b1 = math.nan
        partner_text = ""
        if primary or level >= NOTABLE:
            partner = self._swap_partner(link)
            if partner is not None:
                a1, b1 = self._swap_geometry(link, partner)
                track = self.snapshot.track_ids[self.snapshot.rows_of([partner[1]])[0]]
                partner_text = (
                    f" Compared with the link {partner[0]}→{partner[1]} of track "
                    f"{int(track)} (second colour)."
                )
        meaning = (
            " Swapping the two links would fit the tracks' motion better: the two "
            "tracks may have been swapped here."
            if value > 1
            else " The links as they are fit the motion better than swapped."
        )
        tooltip = (
            f"Swap: score {_num(value, 2)}, the current links' error over the swapped "
            f"links' error.{partner_text}{meaning} {_severity_words(level)}"
        )
        return Problem(
            SWAP_KIND,
            level,
            primary,
            _num(value, 2),
            tooltip,
            _params(value=value, a1=a1, b1=b1),
        )

    def _swap_partner(self, link) -> tuple[int, int] | None:
        """The link compared with this one in its highest swap pair."""
        pairs = self.scores.swap_pairs
        if len(pairs) == 0:
            return None
        links = pairs.links  # (P, 2, 2)
        hit = (links[:, :, 0] == link[0]) & (links[:, :, 1] == link[1])
        rows = np.flatnonzero(hit.any(axis=1))
        if len(rows) == 0:
            return None
        best = int(rows[np.argmax(pairs.values[rows])])
        side = 1 if hit[best, 0] else 0
        return tuple(int(x) for x in links[best, side])

    def _swap_geometry(self, link, partner) -> tuple[float, float]:
        """Where the two targets lie along the line from this link's source (0) to
        the partner's source (1): a crossing (a1 > b1) is a swap."""
        s = self.snapshot
        rows = s.rows_of([link[0], partner[0], link[1], partner[1]])
        if (rows < 0).any():
            return math.nan, math.nan
        p = s.positions[rows]
        axis = p[1] - p[0]
        length = float(axis @ axis)
        if length <= 0:
            return math.nan, math.nan
        return float((p[2] - p[0]) @ axis) / length, float(
            (p[3] - p[0]) @ axis
        ) / length

    def _ambiguity_problem(self, v, primary, feature) -> Problem | None:
        value = v[AMBIGUITY]
        if feature == SUSPICIOUS:
            level = severity(value, self.review.suspicious_ambiguity, ABOVE)
        else:
            level = self.level(AMBIGUITY, value)
        if level is None:
            return None
        if value > 1:
            meaning = (
                f" Another node is {_num(value, 2)}× nearer to where the nucleus "
                "should be than the linked one (dashed): the link may go to the "
                "wrong nucleus."
            )
        elif value > 0:
            meaning = (
                f" The linked node is the nearest; the next other node is "
                f"{_num(1 / value, 2)}× as far (dashed)."
            )
        else:
            meaning = " No other node nearby."
        tooltip = (
            f"Ambiguity (link ambiguity): {_num(value, 2)}, the distance to the linked "
            "node over the "
            f"distance to the nearest other node, after the local drift.{meaning} "
            f"{_severity_words(level)}"
        )
        return Problem(
            AMBIGUITY_KIND,
            level,
            primary,
            _num(value, 2),
            tooltip,
            _params(value=value),
        )

    # ------------------------------------------------------------ item

    def item_row(self, item: ReviewItem) -> ProblemRow | None:
        """The item's own row: what it is about as a whole (a division, a cascade, a
        missed division, a track start or end, the size of its segment); None when
        it has nothing beyond its links' problems."""
        problems: list[Problem] = []
        label, frames = "", ""
        s = self.snapshot
        if item.is_node_item:
            row = int(s.rows_of([item.node])[0])
            frames = f"t {int(s.times[row])}" if row >= 0 else ""
            if item.kind in (START_KIND, END_KIND):
                label = f"{item.kind.capitalize()} {item.node}"
                problems.append(self._lifecycle_problem(item, row))
            else:
                label = f"Node {item.node}"
                problems.append(self._segment_problem(item, row, primary=True))
        else:
            t0, t1 = item.time_range
            frames = f"t {t0}–{t1}"
            if item.feature == CASCADE:
                label = "Cascade"
                problems.append(self._cascade_problem(item))
            elif item.feature == MISSED_DIVISION:
                label = "Second daughter?"
                problems.append(self._missed_problem(item))
            problems += self._division_problems(item)
            segment = self._segment_of_links(item)
            if segment is not None:
                problems.append(segment)
            if not label:
                label = (
                    f"Division of {item.links[0][0]}"
                    if any(p.kind in (DIV_SEP_KIND, DIV_SIZE_KIND) for p in problems)
                    else "Segment"
                )
        problems = [p for p in problems if p is not None]
        if not problems:
            return None
        order = {kind: i for i, kind in enumerate(KINDS)}
        problems.sort(key=lambda p: (not p.primary, order.get(p.kind, len(order))))
        return ProblemRow(label, frames, tuple(problems))

    def _segment_of_links(self, item: ReviewItem) -> Problem | None:
        """The segment size of the item's links (one value per segment, the most
        extreme), as an item-level problem."""
        if not item.links:
            return None
        ks = self.snapshot.edge_index(item.links)
        ks = ks[ks >= 0]
        if len(ks) == 0:
            return None
        values = [self._edge_score(TRACK_SIZE, int(k)) for k in ks]
        values = [x for x in values if not math.isnan(x)]
        if not values:
            return None
        value = max(values, key=abs)
        segments = np.unique(self.snapshot.link_segments[ks])
        return self._segment_from(
            value,
            self._segment_nodes(segments, len(ks) + 1),
            item.feature == TRACK_SIZE,
        )

    def _segment_nodes(self, segments: np.ndarray, default: int) -> int:
        """Number of nodes of these segments (from the scores' segment sizes, a
        binary search each), or ``default`` when unknown."""
        sizes = self.scores.segment_sizes
        if sizes is None or len(sizes.segments.ids) == 0:
            return default
        seg = sizes.segments
        at = np.clip(np.searchsorted(seg.ids, segments), 0, len(seg.ids) - 1)
        known = seg.ids[at] == segments
        return int(seg.n_nodes[at[known]].sum()) if known.any() else default

    def _segment_problem(self, item, row, primary) -> Problem | None:
        sizes = self.scores.segment_sizes
        value = math.nan
        if row >= 0 and sizes is not None and len(sizes.node_track_size) > row:
            value = float(sizes.node_track_size[row])
        if math.isnan(value) and item.score is not None:
            value = float(item.score)
        return self._segment_from(value, 1, primary)

    def _segment_from(
        self, value: float, n_nodes: int, primary: bool
    ) -> Problem | None:
        level = self.level(TRACK_SIZE, value)
        if level is None:
            return None
        meaning = ""
        if level >= NOTABLE:
            meaning = (
                " — two nuclei segmented as one?"
                if value > 0
                else " — a fragment or debris rather than a nucleus?"
            )
        tooltip = (
            f"Segment (size): the segment's {n_nodes} nucleus/nuclei are "
            f"{_times(value)[1:]}× the usual size of the nuclei in their frames "
            f"(log2 {_num(value, 2)}; grey: the usual size){meaning}. "
            f"{_severity_words(level)}"
        )
        return Problem(
            SEGMENT_KIND,
            level,
            primary,
            _short_times(value),
            tooltip,
            _params(value=value, n=n_nodes),
        )

    def _division_problems(self, item: ReviewItem) -> list[Problem]:
        """The daughters' distance and sizes of each division among the item's
        links (one division per mother)."""
        s = self.snapshot
        ks = s.edge_index(item.links)
        ks = ks[ks >= 0]
        ks = ks[s.link_kinds[ks] == DIVISION]
        if len(ks) == 0:
            return []
        problems = []
        suspicious = item.feature == SUSPICIOUS
        seen = set()
        for k in ks.tolist():
            mother = int(s.source_rows[k])
            if mother in seen:
                continue
            seen.add(mother)
            sep = self._edge_score(DIV_SEP_MIN, k)
            size_sum = self._edge_score(DIV_SIZE_SUM, k)
            asym = self._edge_score(DIV_SIZE_ASYM, k)
            mother_id = int(s.node_ids[mother])
            if suspicious:
                sep_level = severity(sep, self.review.suspicious_sep_min, BELOW)
                size_level = severity(size_sum, self.review.suspicious_size_sum, BOTH)
            else:
                sep_level = self.level(DIV_SEP_MIN, sep)
                size_level = self.level(DIV_SIZE_SUM, size_sum)
            if sep_level is not None:
                primary = item.feature == DIV_SEP_MIN or (
                    suspicious and sep_level == BAD
                )
                meaning = (
                    " — close daughters can be one nucleus split in two."
                    if sep_level >= NOTABLE
                    else "."
                )
                problems.append(
                    Problem(
                        DIV_SEP_KIND,
                        sep_level,
                        primary,
                        f"{_num(sep, 2)} d",
                        f"Daughters (distance): the daughters of {mother_id} are "
                        f"{_num(sep, 2)} nucleus diameters (d) apart (the mother's "
                        "disc "
                        f"is one diameter){meaning} {_severity_words(sep_level)}",
                        _params(sep=sep),
                    )
                )
            if size_level is not None:
                primary = item.feature == DIV_SIZE_SUM or (
                    suspicious and size_level == BAD
                )
                if size_level >= NOTABLE:
                    meaning = (
                        " — a daughter is too large, or not a daughter."
                        if size_sum > 0
                        else " — a daughter is missing or too small."
                    )
                else:
                    meaning = "."
                problems.append(
                    Problem(
                        DIV_SIZE_KIND,
                        size_level,
                        primary,
                        _short_times(size_sum),
                        f"Daughter sizes: together {_times(size_sum)[1:]}× the "
                        f"mother {mother_id} (log2 {_num(size_sum, 2)}; about ×1 "
                        f"for a division; the larger daughter "
                        f"{_times(asym)[1:]}× the smaller){meaning} "
                        f"{_severity_words(size_level)}",
                        _params(sum=size_sum, asym=asym),
                    )
                )
        return problems

    def _cascade_problem(self, item: ReviewItem) -> Problem:
        cycle = float(item.score)
        threshold = self.threshold(CASCADE)
        level = severity(cycle, threshold, BELOW)
        level = BAD if level is None else level
        return Problem(
            CASCADE_KIND,
            level,
            True,
            f"{_num(cycle, 0)} f",
            f"Cascade (division cascade): {len(item.context_nodes)} divisions only "
            f"{_num(cycle, 0)} frame(s) (f) apart (listed below "
            f"{_num(threshold, 0)}). "
            f"{item.note[:1].upper()}{item.note[1:]}.",
            _params(cycle=cycle, threshold=threshold),
        )

    def _missed_problem(self, item: ReviewItem) -> Problem:
        """The shrinking link with the nearest track start next to its target."""
        s = self.snapshot
        ratio = float(item.score)
        distance = dt = math.nan
        if item.links and item.context_nodes:
            rows = s.rows_of([item.links[0][1], item.context_nodes[0]])
            if (rows >= 0).all():
                d = s.diameter_at(int(s.times[rows[0]])) or 1.0
                distance = (
                    float(np.linalg.norm(s.positions[rows[1]] - s.positions[rows[0]]))
                    / d
                )
                dt = float(s.times[rows[1]] - s.times[rows[0]])
        level = severity(ratio, self.threshold(MISSED_DIVISION), BELOW)
        level = BAD if level is None else level
        return Problem(
            MISSED_KIND,
            level,
            True,
            _short_times(ratio),
            f"Missed div. (possible missed division): {item.note[:1].upper()}"
            f"{item.note[1:]}. "
            "Drawn: the nucleus (grey) shrinks (colour), a track start (dashed) "
            "next to it could be the second daughter.",
            _params(ratio=ratio, distance=distance, dt=dt),
        )

    def _lifecycle_problem(self, item: ReviewItem, row: int) -> Problem:
        """A track start or end with its nearest candidate partners (up to three),
        each by its frame offset and distance in nucleus diameters."""
        s = self.snapshot
        start = item.kind == START_KIND
        values: dict[str, float] = {"n": 0.0}
        nearest = math.nan
        if row >= 0:
            d = s.diameter_at(int(s.times[row])) or 1.0
            candidates = [c for c in item.context_nodes if c != item.node][:3]
            rows = s.rows_of(candidates)
            k = 0
            for c_row in rows.tolist():
                if c_row < 0:
                    continue
                distance = (
                    float(np.linalg.norm(s.positions[c_row] - s.positions[row])) / d
                )
                dt = int(s.times[c_row] - s.times[row])
                free = (
                    int(s.n_children[c_row] == 0)
                    if start
                    else int(s.n_parents[c_row] == 0)
                )
                values[f"dt{k}"] = abs(dt)
                values[f"d{k}"] = distance
                values[f"free{k}"] = free
                if math.isnan(nearest):
                    nearest = distance
                k += 1
            values["n"] = float(k)
        role = "parent" if start else "child"
        text = f"{_num(nearest, 1)} d" if not math.isnan(nearest) else "none"
        kind = START_KIND_ICON if start else END_KIND_ICON
        return Problem(
            kind,
            BAD,
            True,
            text,
            f"{KIND_CAPTIONS[kind]}: track {item.kind} in mid-movie: "
            f"{item.note[:1].upper()}{item.note[1:]}. Value: distance to the nearest "
            "candidate in nucleus diameters (d). "
            f"Drawn: the track (solid) {'starting' if start else 'ending'} at the "
            f"node, the candidate {role}s (dashed) by frame and distance; filled: "
            f"a candidate that is a track {'end' if start else 'start'} itself.",
            _params(**values),
        )

    # ------------------------------------------------------------ rows

    def rows(self, item: ReviewItem, max_links: int = 8) -> list[ProblemRow]:
        """The panel's rows for an item: its own row (if any), then one per link
        (at most max_links)."""
        rows = []
        own = self.item_row(item)
        if own is not None:
            rows.append(own)
        rows += [self.link_row(item, link) for link in item.links[:max_links]]
        return rows

    # ------------------------------------------------------------ hints

    def hints(self, item: ReviewItem) -> list[str]:
        """Patterns over consecutive links that the single values hide (see
        size_flicker and jump_back)."""
        if not item.links:
            return []
        s = self.snapshot
        ks = s.edge_index(item.links)
        ks = ks[ks >= 0]
        if len(ks) == 0:
            return []
        hints = []
        flicker = self._flicker_hint(ks)
        if flicker:
            hints.append(flicker)
        jump = self._jump_hint(ks)
        if jump:
            hints.append(jump)
        return hints

    def _flicker_hint(self, ks: np.ndarray) -> str:
        """The longest run of size changes around the item's links that alternate
        up and down (see size_flicker)."""
        best: list[float] = []
        for k in ks.tolist():
            back, forth = self._chain(k, 4, 4)
            chain = back[::-1] + [k] + forth
            ratios = [self._edge_score(SIZE_RATIO, j) for j in chain]
            run = longest_flicker(ratios, centre=len(back))
            if len(run) > len(best):
                best = run
        return size_flicker(best)

    def _jump_hint(self, ks: np.ndarray) -> str:
        s = self.snapshot
        for k in ks.tolist():
            back, forth = self._chain(k, 1, 1)
            for first, second in (
                (k, forth[0] if forth else -1),
                (back[0] if back else -1, k),
            ):
                if first < 0 or second < 0:
                    continue
                p0 = s.positions[s.source_rows[first]]
                p1 = s.positions[s.target_rows[first]]
                p2 = s.positions[s.target_rows[second]]
                node = int(s.node_ids[s.target_rows[first]])
                d = s.diameter_at(int(s.times[s.target_rows[first]])) or 1.0
                if jump_back(p0, p1, p2, d):
                    return (
                        f"Jumps out and back: node {node} is off the track for one "
                        "frame (a wrong node linked, or the nucleus missing there)."
                    )
        return ""


def longest_flicker(ratios: list[float], centre: int = 0) -> list[float]:
    """The longest run of consecutive size changes (log2) through ``centre`` whose
    signs alternate, each at least FLICKER_LOG2 in size; [] if the change at
    ``centre`` is not part of a run of two or more."""

    def strong(x: float) -> bool:
        return not math.isnan(x) and abs(x) >= FLICKER_LOG2

    if not ratios or not 0 <= centre < len(ratios) or not strong(ratios[centre]):
        return []
    lo = hi = centre
    while (
        lo > 0 and strong(ratios[lo - 1]) and (ratios[lo - 1] > 0) != (ratios[lo] > 0)
    ):
        lo -= 1
    while (
        hi < len(ratios) - 1
        and strong(ratios[hi + 1])
        and (ratios[hi + 1] > 0) != (ratios[hi] > 0)
    ):
        hi += 1
    run = ratios[lo : hi + 1]
    return run if len(run) >= 2 else []


def size_flicker(run: list[float]) -> str:
    """A note for a run of alternating size changes (longest_flicker): three or
    more flicker (the segmentation alternates between frames); two are a jump up and
    back down (or down and back up)."""
    if len(run) < 2:
        return ""
    changes = ", ".join(_times(x) for x in run)
    if len(run) >= 3:
        return (
            f"Size flickers between frames ({changes}): the segmentation alternates, "
            "e.g. one nucleus split or merged every other frame."
        )
    return (
        f"Size jumps and comes back the next frame ({changes}): one frame with a "
        "different segmentation (nuclei merged or split there)."
    )


def jump_back(p0, p1, p2, diameter: float) -> bool:
    """A jump out and back: p1 is at least half a diameter from p0, and p2 is back
    within JUMP_BACK_FRACTION of that distance of p0."""
    out = float(np.linalg.norm(np.asarray(p1) - np.asarray(p0)))
    back = float(np.linalg.norm(np.asarray(p2) - np.asarray(p0)))
    return out >= 0.5 * diameter and back <= JUMP_BACK_FRACTION * out
