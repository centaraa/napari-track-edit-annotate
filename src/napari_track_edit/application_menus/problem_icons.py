"""Small pictures of what is wrong with a review item: one icon per problem.

The "Next to fix" panel of the Proofreading tab shows each link of the item as a row
of icons, one per kind of problem (proofreading.problems decides which problems a
link has and how bad each is). Each icon is drawn from the item's own numbers, so
that the picture itself shows the problem, at a glance and without reading numbers:

- step: the steps before, at and after the link as gaps between dots on a line, to
  scale; the link's step is the arrow.
- relative step: the nucleus's motion (arrow in colour) next to its neighbours'
  motion (the local drift, grey), seen from above, to scale.
- size change: the nucleus before (grey) and after (colour), the discs' areas in
  the true ratio.
- swap: the two tracks from one frame to the next, the second track in a second
  colour; they cross where they would fit better swapped.
- link ambiguity: the linked node (solid) and the nearest other node (dashed), at
  their true distance ratio from where the nucleus should be.
- skipped frames: the missing frames as hollow dashed circles.
- segment size: a few discs of the segment next to a dashed disc of the usual size
  of the nuclei in their frames.
- daughters' distance: the mother (one nucleus diameter) and her daughters that far
  apart.
- daughter sizes: the mother and both daughters, areas to scale.
- division cascade: the time line of the two divisions, the short cycle marked, the
  list threshold dashed.
- possible missed division: the shrinking nucleus and the track start next to it
  (dashed) that could be the second daughter.
- track start / end: the track beginning (ending) at the node, the candidate parents
  (children) dashed by frame and distance; filled: a free one (itself an end/start).

Each icon has a caption above it (one or two words, problems.KIND_CAPTIONS, the
same names as in the legend) and the real quantity with its unit under it, with its
z-score where there is one ("6.2 µm · z 4.9", on two lines where one is too narrow);
the tooltip (set by the panel) has the full numbers.

Colour by severity (grey normal, amber notable, red at or over the list threshold):
the glyph, the value and the frame. A notable or bad icon has a thin frame in its
colour; the score that put the item on the list (the trigger) a thick one, so that
the frame and the value under it always agree.

One pure function per glyph, ``draw_<kind>(painter, rect, params, style)``, which
never raises for NaN, 0 or inf values (they are replaced by neutral values, drawn
grey). Rendered icons are cached by (kind, rounded values, severity, outline, value,
size, devicePixelRatio, theme, caption), so showing an item draws only icons not
seen before.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

from qtpy.QtCore import QPointF, QRectF, Qt
from qtpy.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from qtpy.QtWidgets import QLabel

from napari_track_edit.proofreading.problems import (
    AMBIGUITY_KIND,
    BAD,
    CASCADE_KIND,
    DIV_SEP_KIND,
    DIV_SIZE_KIND,
    END_KIND_ICON,
    KIND_CAPTIONS,
    KIND_LABELS,
    MISSED_KIND,
    NORMAL,
    NOTABLE,
    REL_STEP_KIND,
    SEGMENT_KIND,
    SIZE_KIND,
    SKIP_KIND,
    START_KIND_ICON,
    STEP_KIND,
    SWAP_KIND,
    VALUE_SEPARATOR,
    Problem,
)

#: Side of an icon's picture, in logical pixels (the value is drawn below it).
ICON_SIZE = 34
#: Height of one line of the value under the picture, in logical pixels.
TEXT_HEIGHT = 12
#: Height of the caption above the picture, in logical pixels.
CAPTION_HEIGHT = 11
#: Extra width of an icon for its caption and value: the narrowest icon is
#: ICON_SIZE + TEXT_MARGIN wide, a wider caption or value widens it up to
#: MAX_WIDTH (and is elided beyond), so that a row of icons fits the panel.
TEXT_MARGIN = 10
MAX_WIDTH = 62
#: Font sizes of the caption and the value, in logical pixels; a caption too wide
#: for MAX_WIDTH is drawn smaller, down to MIN_CAPTION_PIXELS, before it is elided.
CAPTION_PIXELS = 9
MIN_CAPTION_PIXELS = 7
VALUE_PIXELS = TEXT_HEIGHT - 2
#: Frame widths: a notable or bad icon, and the trigger (the primary problem).
FRAME_WIDTH = 1.0
PRIMARY_FRAME_WIDTH = 2.4
#: Rendered icons kept (see problem_pixmap).
CACHE_SIZE = 1024


@dataclass(frozen=True)
class Style:
    """Colours of one icon: the severity colour (accent), the neutral grey, the
    second track's colour, the strong foreground, and whether the theme is dark."""

    accent: QColor
    neutral: QColor
    second: QColor
    foreground: QColor
    dark: bool


#: Severity colours for a dark and a light theme: notable amber, bad red.
_SEVERITY = {
    True: {NOTABLE: "#f0a830", BAD: "#ff5c5c"},
    False: {NOTABLE: "#b86e00", BAD: "#cc2020"},
}
_NEUTRAL = {True: "#9a9a9a", False: "#6e6e6e"}
_SECOND = {True: "#4fa8ff", False: "#1f68c8"}
_FOREGROUND = {True: "#e8e8e8", False: "#202020"}


def style_for(severity: int, dark: bool = True) -> Style:
    """The colours of an icon of this severity in a dark or light theme."""
    neutral = QColor(_NEUTRAL[dark])
    accent = QColor(_SEVERITY[dark].get(severity, _NEUTRAL[dark]))
    return Style(
        accent=accent,
        neutral=neutral,
        second=QColor(_SECOND[dark]),
        foreground=QColor(_FOREGROUND[dark]),
        dark=dark,
    )


# ---------------------------------------------------------------- helpers


def _finite(value, default: float) -> float:
    """The value, or the default for NaN, inf or anything that is not a number."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def _clip(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


def _pen(color: QColor, width: float = 1.4, dashed: bool = False) -> QPen:
    pen = QPen(color)
    pen.setWidthF(width)
    pen.setCapStyle(Qt.RoundCap)
    if dashed:
        pen.setDashPattern([2.5, 2.0])
    return pen


def _disc(
    p: QPainter,
    centre: QPointF,
    diameter: float,
    color: QColor,
    filled: bool = True,
    dashed: bool = False,
    alpha: float = 0.75,
) -> None:
    radius = max(diameter, 2.0) / 2.0
    p.setPen(_pen(color, 1.2, dashed))
    if filled:
        fill = QColor(color)
        fill.setAlphaF(alpha)
        p.setBrush(QBrush(fill))
    else:
        p.setBrush(Qt.NoBrush)
    p.drawEllipse(centre, radius, radius)


def _arrow(
    p: QPainter, start: QPointF, end: QPointF, color: QColor, width: float = 1.8
) -> None:
    """A line with an arrow head at its end (only the head for very short ones)."""
    p.setPen(_pen(color, width))
    p.setBrush(Qt.NoBrush)
    p.drawLine(start, end)
    dx, dy = end.x() - start.x(), end.y() - start.y()
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return
    ux, uy = dx / length, dy / length
    head = min(4.5, max(length * 0.6, 2.5))
    path = QPainterPath(end)
    path.lineTo(
        end.x() - head * ux + head * 0.55 * uy, end.y() - head * uy - head * 0.55 * ux
    )
    path.lineTo(
        end.x() - head * ux - head * 0.55 * uy, end.y() - head * uy + head * 0.55 * ux
    )
    path.closeSubpath()
    p.setPen(_pen(color, 1.0))
    p.setBrush(QBrush(color))
    p.drawPath(path)


Params = dict[str, float]


# ---------------------------------------------------------------- glyphs


def draw_step(p: QPainter, r: QRectF, params: Params, style: Style) -> None:
    """The track around the link seen from above, to scale: the node before (grey),
    the link's source, its target (the arrow) and the node after; the gaps between
    the dots are the steps. A long arrow among short steps is a jump; a grey line
    going back is a jump out and back. Without positions (params py.. nx): the steps
    before, at and after the link as gaps between dots on a line (see _step_line)."""
    target = (_finite(params.get("ty"), math.nan), _finite(params.get("tx"), math.nan))
    if math.isnan(target[0]) or math.isnan(target[1]):
        _step_line(p, r, params, style)
        return
    points = [(0.0, 0.0), target]
    before = (_finite(params.get("py"), math.nan), _finite(params.get("px"), math.nan))
    after = (_finite(params.get("ny"), math.nan), _finite(params.get("nx"), math.nan))
    has_before = not math.isnan(before[0] + before[1])
    has_after = not math.isnan(after[0] + after[1])
    if has_before:
        points.append(before)
    if has_after:
        points.append(after)
    ys = [y for y, _ in points]
    xs = [x for _, x in points]
    extent = max(max(ys) - min(ys), max(xs) - min(xs), 1e-9)
    inner = r.adjusted(4.0, 4.0, -4.0, -4.0)
    scale = min(inner.width(), inner.height()) / extent
    cy = inner.center().y() - (max(ys) + min(ys)) / 2 * scale
    cx = inner.center().x() - (max(xs) + min(xs)) / 2 * scale

    def at(point) -> QPointF:
        return QPointF(cx + point[1] * scale, cy + point[0] * scale)

    source, end = at((0.0, 0.0)), at(target)
    p.setPen(_pen(style.neutral, 1.4))
    if has_before:
        p.drawLine(at(before), source)
    if has_after:
        p.drawLine(end, at(after))
    _arrow(p, source, end, style.accent, 2.0)
    if has_before:
        _disc(p, at(before), 4.0, style.neutral)
    if has_after:
        _disc(p, at(after), 4.0, style.neutral)
    _disc(p, source, 4.6, style.foreground)
    _disc(p, end, 4.6, style.accent)


def _step_line(p: QPainter, r: QRectF, params: Params, style: Style) -> None:
    """Four dots on a line: the steps before, at and after the link as the gaps
    between them, to scale; the link's step as the arrow. A missing step before or
    after is drawn dashed with the segment's usual step (or the link's own)."""
    step = _finite(params.get("step"), math.nan)
    reference = _finite(params.get("reference"), math.nan)
    if math.isnan(step):
        step = 1.0 if math.isnan(reference) else reference
    fallback = step if math.isnan(reference) else reference
    prev = _finite(params.get("prev"), math.nan)
    nxt = _finite(params.get("next"), math.nan)
    gaps = [
        (max(fallback if math.isnan(prev) else prev, 0.0), math.isnan(prev)),
        (max(step, 0.0), False),
        (max(fallback if math.isnan(nxt) else nxt, 0.0), math.isnan(nxt)),
    ]
    total = sum(g for g, _ in gaps)
    left, width = r.left() + 3.0, r.width() - 6.0
    scale = width / total if total > 0 else 0.0
    lengths = [g * scale if total > 0 else width / 3 for g, _ in gaps]
    y = r.center().y()
    xs = [left]
    for length in lengths:
        xs.append(xs[-1] + length)
    for i, (_, estimated) in enumerate(gaps):
        a, b = QPointF(xs[i], y), QPointF(xs[i + 1], y)
        if i == 1:
            _arrow(p, a, b, style.accent, 2.0)
        else:
            p.setPen(_pen(style.neutral, 1.2, dashed=estimated))
            p.drawLine(a, b)
    for i, x in enumerate(xs):
        color = style.accent if i in (1, 2) else style.neutral
        _disc(
            p,
            QPointF(x, y),
            4.2,
            color,
            filled=not (i in (0, 3) and gaps[0 if i == 0 else 2][1]),
        )


def draw_rel_step(p: QPainter, r: QRectF, params: Params, style: Style) -> None:
    """The nucleus's motion (colour) and its neighbours' (grey) from the centre, in
    nucleus diameters per frame, seen from above, to scale; a faint circle of one
    diameter per frame where it fits."""
    my, mx = _finite(params.get("my"), 0.0), _finite(params.get("mx"), 0.0)
    dy, dx = _finite(params.get("dy"), math.nan), _finite(params.get("dx"), math.nan)
    has_drift = not (math.isnan(dy) or math.isnan(dx))
    if not has_drift:
        dy = dx = 0.0
    longest = max(math.hypot(my, mx), math.hypot(dy, dx), 0.05)
    reach = 0.44 * min(r.width(), r.height())
    scale = reach / longest
    c = r.center()
    if scale <= reach * 1.05:  # one diameter per frame fits
        ring = QColor(style.neutral)
        ring.setAlphaF(0.35)
        p.setPen(_pen(ring, 1.0, dashed=True))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(c, scale, scale)
    if has_drift:
        _arrow(
            p, c, QPointF(c.x() + dx * scale, c.y() + dy * scale), style.neutral, 1.6
        )
    _arrow(p, c, QPointF(c.x() + mx * scale, c.y() + my * scale), style.accent, 2.0)
    _disc(p, c, 3.0, style.foreground)


def draw_size(p: QPainter, r: QRectF, params: Params, style: Style) -> None:
    """The nucleus before (grey) and after the link (colour); the discs' areas in
    the true size ratio."""
    ratio = _clip(_finite(params.get("ratio"), 0.0), -8.0, 8.0)
    factor = 2.0**ratio
    biggest = 0.46 * min(r.width(), r.height())
    before, after = (
        (biggest / math.sqrt(factor), biggest)
        if factor >= 1
        else (
            biggest,
            biggest * math.sqrt(factor),
        )
    )
    y = r.center().y()
    _disc(p, QPointF(r.left() + 0.27 * r.width(), y), before, style.neutral)
    _disc(p, QPointF(r.left() + 0.73 * r.width(), y), after, style.accent)


def draw_swap(p: QPainter, r: QRectF, params: Params, style: Style) -> None:
    """Two tracks from one frame (left) to the next (right): the link in colour, the
    other track's link in a second colour. Where each target lies along the line
    between the two sources sets its height: crossing lines are a likely swap."""
    a1 = _finite(params.get("a1"), math.nan)
    b1 = _finite(params.get("b1"), math.nan)
    known = not (math.isnan(a1) or math.isnan(b1))
    if not known:
        value = _finite(params.get("value"), 0.0)
        # unknown partner: cross the more the higher the score
        a1, b1 = (1.0, 0.0) if value > 1 else (0.0, 1.0)

    def height(u: float) -> float:
        u = _clip(_finite(u, 0.5), -0.5, 1.5)
        return r.top() + (0.3 + 0.4 * u) * r.height()

    xl, xr = r.left() + 0.18 * r.width(), r.left() + 0.82 * r.width()
    frame = QColor(style.neutral)
    frame.setAlphaF(0.3)
    p.setPen(_pen(frame, 1.0))
    p.drawLine(QPointF(xl, r.top() + 2), QPointF(xl, r.bottom() - 2))
    p.drawLine(QPointF(xr, r.top() + 2), QPointF(xr, r.bottom() - 2))
    first = style.accent
    second = style.second if known else style.neutral
    for color, y0, y1 in (
        (second, height(1.0), height(b1)),
        (first, height(0.0), height(a1)),
    ):
        p.setPen(_pen(color, 1.8))
        p.drawLine(QPointF(xl, y0), QPointF(xr, y1))
        _disc(p, QPointF(xl, y0), 4.0, color)
        _disc(p, QPointF(xr, y1), 4.0, color)


def draw_ambiguity(p: QPainter, r: QRectF, params: Params, style: Style) -> None:
    """Where the nucleus should be (a cross), the linked node (solid, colour) and
    the nearest other node (dashed, second colour), at their true distance ratio:
    the dashed one nearer means another node fits better."""
    value = _finite(params.get("value"), math.nan)
    raw = params.get("value")
    linked = 1.0
    if raw is not None and isinstance(raw, float) and math.isinf(raw) and raw > 0:
        other = 0.0  # another node exactly where the nucleus should be
    elif math.isnan(value):
        other = 1.0
    elif value <= 0:
        other = math.nan  # no other node
    else:
        other = linked / value
    longest = max(linked, 0.0 if math.isnan(other) else other)
    reach = 0.68 * r.width()
    scale = reach / longest if longest > 0 else 0.0
    c = QPointF(r.left() + 0.2 * r.width(), r.center().y())
    angle = math.radians(28)
    up = QPointF(math.cos(angle), -math.sin(angle))
    down = QPointF(math.cos(angle), math.sin(angle))
    target = QPointF(c.x() + up.x() * linked * scale, c.y() + up.y() * linked * scale)
    p.setPen(_pen(style.accent, 1.8))
    p.drawLine(c, target)
    _disc(p, target, 5.0, style.accent)
    if not math.isnan(other):
        o = QPointF(c.x() + down.x() * other * scale, c.y() + down.y() * other * scale)
        p.setPen(_pen(style.second, 1.6, dashed=True))
        p.drawLine(c, o)
        _disc(p, o, 5.0, style.second, filled=False)
    p.setPen(_pen(style.foreground, 1.3))
    p.drawLine(QPointF(c.x() - 2.5, c.y() - 2.5), QPointF(c.x() + 2.5, c.y() + 2.5))
    p.drawLine(QPointF(c.x() - 2.5, c.y() + 2.5), QPointF(c.x() + 2.5, c.y() - 2.5))


def draw_skip(p: QPainter, r: QRectF, params: Params, style: Style) -> None:
    """The link's two nodes with the skipped frames between them as hollow circles
    (up to three)."""
    n = int(_clip(_finite(params.get("skip"), 1.0), 1.0, 3.0))
    y = r.center().y()
    xs = [r.left() + 4 + i * (r.width() - 8) / (n + 1) for i in range(n + 2)]
    p.setPen(_pen(style.neutral, 1.2, dashed=True))
    p.drawLine(QPointF(xs[0], y), QPointF(xs[-1], y))
    _disc(p, QPointF(xs[0], y), 5.0, style.neutral)
    _disc(p, QPointF(xs[-1], y), 5.0, style.neutral)
    for x in xs[1:-1]:
        _disc(p, QPointF(x, y), 6.0, style.accent, filled=False)


def draw_segment(p: QPainter, r: QRectF, params: Params, style: Style) -> None:
    """A few discs of the segment (colour, overlapping like a short track) next to a
    dashed disc of the usual size of the nuclei in their frames; areas to scale."""
    value = _clip(_finite(params.get("value"), 0.0), -8.0, 8.0)
    n = int(_clip(_finite(params.get("n"), 3.0), 1.0, 3.0))
    factor = 2.0**value
    biggest = 0.42 * min(r.width(), r.height())
    seg, ref = (
        (biggest, biggest / math.sqrt(factor))
        if factor >= 1
        else (
            biggest * math.sqrt(factor),
            biggest,
        )
    )
    y = r.center().y()
    x_ref = r.right() - 2.0 - ref / 2
    _disc(p, QPointF(x_ref, y), ref, style.neutral, filled=False, dashed=True)
    room = x_ref - ref / 2 - 2.0 - (r.left() + 2.0)
    step = min(max(seg * 0.7, 3.0), max((room - seg) / max(n - 1, 1), 1.0))
    x0 = r.left() + 2.0 + max(seg, 2.0) / 2
    for i in range(n):
        _disc(p, QPointF(x0 + i * step, y), seg, style.accent)


def draw_div_sep(p: QPainter, r: QRectF, params: Params, style: Style) -> None:
    """The mother (grey, one nucleus diameter) and her two daughters (colour) as far
    apart as measured, in diameters: overlapping daughters are too close."""
    sep = _finite(params.get("sep"), math.nan)
    known = not math.isnan(sep)
    sep = _clip(sep if known else 1.5, 0.0, 4.0)
    daughter = 0.75
    diameter = min(0.32 * r.width(), 0.92 * r.height() / (sep + daughter))
    mother = QPointF(r.left() + 0.2 * r.width(), r.center().y())
    x = r.left() + 0.74 * r.width()
    color = style.accent if known else style.neutral
    for sign in (-1, 1):
        d = QPointF(x, r.center().y() + sign * sep * diameter / 2)
        p.setPen(_pen(style.neutral, 1.1))
        p.drawLine(mother, d)
        # see-through: overlapping daughters show both outlines
        _disc(p, d, daughter * diameter, color, alpha=0.4)
    _disc(p, mother, diameter, style.neutral)


def draw_div_size(p: QPainter, r: QRectF, params: Params, style: Style) -> None:
    """The mother (grey) and her daughters (colour), areas to scale: the daughters
    together about the mother's size for a division."""
    total = 2.0 ** _clip(_finite(params.get("sum"), 0.0), -5.0, 5.0)
    q = 2.0 ** _clip(_finite(params.get("asym"), 0.0), 0.0, 8.0)
    big, small = total * q / (1 + q), total / (1 + q)
    sb, ss = math.sqrt(big), math.sqrt(small)
    mother_d = min(
        0.40 * r.width(),
        0.94 * r.height() / (sb + ss + 0.08),
        0.40 * r.width() / max(sb, 1e-6),
    )
    mother = QPointF(r.left() + 0.24 * r.width(), r.center().y())
    x = r.left() + 0.74 * r.width()
    gap = 0.08 * mother_d
    y_big = r.center().y() - (ss * mother_d + gap) / 2
    y_small = r.center().y() + (sb * mother_d + gap) / 2
    for y, size in ((y_big, sb), (y_small, ss)):
        p.setPen(_pen(style.neutral, 1.0))
        p.drawLine(mother, QPointF(x, y))
        _disc(p, QPointF(x, y), size * mother_d, style.accent)
    _disc(p, mother, mother_d, style.neutral)


def draw_cascade(p: QPainter, r: QRectF, params: Params, style: Style) -> None:
    """A time line (left to right) of a division followed by a second one in a
    daughter's lineage after the cycle length (the marked stretch); the list
    threshold dashed: a mark left of it is a short cycle."""
    cycle = max(_finite(params.get("cycle"), 1.0), 0.0)
    threshold = max(_finite(params.get("threshold"), 5.0), 0.0)
    span = max(threshold * 1.6, cycle * 1.3, 6.0)
    x1 = r.left() + 0.22 * r.width()
    per_frame = 0.70 * r.width() / span
    x2 = min(x1 + cycle * per_frame, r.right() - 3)
    mid, top, low = (
        r.center().y(),
        r.top() + 0.32 * r.height(),
        r.top() + 0.78 * r.height(),
    )
    p.setPen(_pen(style.neutral, 1.4))
    p.drawLine(QPointF(r.left() + 2, mid), QPointF(x1, mid))
    p.drawLine(QPointF(x1, mid), QPointF(x1 + 3, top))
    p.drawLine(QPointF(x1 + 3, top), QPointF(x2, top))
    p.drawLine(QPointF(x1, mid), QPointF(x1 + 3, low))
    p.drawLine(QPointF(x1 + 3, low), QPointF(r.right() - 2, low))
    p.drawLine(QPointF(x2, top), QPointF(r.right() - 2, r.top() + 0.12 * r.height()))
    p.drawLine(QPointF(x2, top), QPointF(r.right() - 2, r.top() + 0.5 * r.height()))
    x_t = x1 + threshold * per_frame
    if x_t < r.right():
        p.setPen(_pen(style.neutral, 1.0, dashed=True))
        p.drawLine(QPointF(x_t, r.top() + 1), QPointF(x_t, r.bottom() - 1))
    p.setPen(_pen(style.accent, 2.6))
    p.drawLine(QPointF(x1 + 3, top), QPointF(x2, top))
    _disc(p, QPointF(x1, mid), 4.5, style.neutral)
    _disc(p, QPointF(x2, top), 4.5, style.accent)


def draw_missed_division(p: QPainter, r: QRectF, params: Params, style: Style) -> None:
    """The nucleus (grey) shrinking over the link (colour, area to scale) and the
    track start next to it (dashed, second colour; distance in nucleus diameters)
    that could be the second daughter."""
    ratio = _clip(_finite(params.get("ratio"), -1.0), -8.0, 8.0)
    distance = _clip(_finite(params.get("distance"), 1.0), 0.0, 4.0)
    dt = _clip(_finite(params.get("dt"), 0.0), 0.0, 3.0)
    diameter = 0.40 * min(r.width(), r.height())
    after = diameter * math.sqrt(2.0**ratio)
    mother = QPointF(r.left() + 0.2 * r.width(), r.top() + 0.36 * r.height())
    target = QPointF(r.left() + 0.62 * r.width(), mother.y())
    start = QPointF(
        min(target.x() + dt * 0.12 * r.width(), r.right() - after / 2 - 1),
        min(mother.y() + distance * diameter, r.bottom() - after / 2 - 1),
    )
    p.setPen(_pen(style.neutral, 1.2))
    p.drawLine(mother, target)
    p.setPen(_pen(style.second, 1.3, dashed=True))
    p.drawLine(mother, start)
    _disc(p, mother, diameter, style.neutral)
    _disc(p, target, after, style.accent)
    _disc(p, start, max(after, 4.0), style.second, filled=False, dashed=True)


def _lifecycle(
    p: QPainter, r: QRectF, params: Params, style: Style, start: bool
) -> None:
    """A track starting (ending) at the node, with the candidate partners in the
    frames before (after) as dashed links, by frame offset (across) and distance in
    nucleus diameters (up and down); filled: a free candidate."""
    sign = 1 if start else -1  # the track goes on to the right of a start
    x_node = r.left() + (0.5 if start else 0.5) * r.width()
    y = r.center().y()
    per_frame = 0.14 * r.width()
    per_diameter = 0.24 * r.height()
    edge = r.right() - 2 if start else r.left() + 2
    p.setPen(_pen(style.accent, 2.0))
    p.drawLine(QPointF(x_node, y), QPointF(edge, y))
    for i in (1, 2):
        _disc(p, QPointF(x_node + sign * i * per_frame, y), 3.5, style.accent)
    bar = x_node - sign * 4.0
    p.setPen(_pen(style.foreground, 1.6))
    p.drawLine(QPointF(bar, y - 5), QPointF(bar, y + 5))
    n = int(_clip(_finite(params.get("n"), 0.0), 0.0, 3.0))
    for k in range(n):
        dt = _clip(_finite(params.get(f"dt{k}"), 1.0), 1.0, 3.0)
        d = _clip(_finite(params.get(f"d{k}"), 1.0), 0.0, 2.0)
        free = _finite(params.get(f"free{k}"), 0.0) > 0
        offset = d * per_diameter * (-1 if k % 2 == 0 else 1)
        c = QPointF(
            x_node - sign * dt * per_frame,
            _clip(y + offset, r.top() + 3, r.bottom() - 3),
        )
        p.setPen(_pen(style.second, 1.2, dashed=True))
        p.drawLine(c, QPointF(x_node, y))
        _disc(p, c, 5.0, style.second, filled=free)
    _disc(p, QPointF(x_node, y), 6.0, style.accent)


def draw_start(p: QPainter, r: QRectF, params: Params, style: Style) -> None:
    """A track start in mid-movie (see _lifecycle)."""
    _lifecycle(p, r, params, style, start=True)


def draw_end(p: QPainter, r: QRectF, params: Params, style: Style) -> None:
    """A track end in mid-movie (see _lifecycle)."""
    _lifecycle(p, r, params, style, start=False)


#: The glyph of each kind of problem.
GLYPHS: dict[str, Callable[[QPainter, QRectF, Params, Style], None]] = {
    STEP_KIND: draw_step,
    REL_STEP_KIND: draw_rel_step,
    SIZE_KIND: draw_size,
    SWAP_KIND: draw_swap,
    AMBIGUITY_KIND: draw_ambiguity,
    SKIP_KIND: draw_skip,
    SEGMENT_KIND: draw_segment,
    DIV_SEP_KIND: draw_div_sep,
    DIV_SIZE_KIND: draw_div_size,
    CASCADE_KIND: draw_cascade,
    MISSED_KIND: draw_missed_division,
    START_KIND_ICON: draw_start,
    END_KIND_ICON: draw_end,
}


# ---------------------------------------------------------------- icons


def _rounded(value: float):
    """A value rounded for the cache key: 3 significant digits; None for NaN (NaN
    never equals itself, so it would never be found in the cache)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if math.isinf(value) or value == 0:
        return float(value)
    return float(f"{value:.3g}")


def _font(pixels: int, bold: bool) -> QFont:
    font = QFont()
    font.setPixelSize(pixels)
    font.setBold(bold)
    return font


@dataclass(frozen=True)
class IconLayout:
    """Where the parts of an icon go (logical pixels).

    Attributes:
        width: The icon's width: ICON_SIZE + TEXT_MARGIN up to MAX_WIDTH.
        height: Caption, picture and value lines.
        top: Height of the caption above the picture (0 without one).
        caption: The caption ("" for none; elided only if it is too wide even in
            the smallest caption font).
        caption_pixels: The caption's font size (CAPTION_PIXELS, smaller for a
            long caption).
        lines: The value's lines (elided to the width): one, or the quantity and
            its z-score on two where one line is too wide.
    """

    width: int
    height: int
    top: int
    caption: str
    caption_pixels: int
    lines: tuple[str, ...]


def icon_layout(
    caption: str,
    value_text: str,
    size: int = ICON_SIZE,
    primary: bool = False,
    bad: bool = False,
) -> IconLayout:
    """The layout of an icon with this caption and value (see IconLayout): as
    narrow as the picture allows, the value on two lines where it is wider than
    that ("6.2 µm" over "z 4.9")."""
    value_metrics = QFontMetricsF(_font(VALUE_PIXELS, bad))
    narrow = size + TEXT_MARGIN
    widest = max(MAX_WIDTH, narrow)
    # the whole caption: smaller rather than cut ("Daughter sizes" in bold)
    caption_pixels = CAPTION_PIXELS
    caption_metrics = QFontMetricsF(_font(caption_pixels, primary))
    while (
        caption
        and caption_pixels > MIN_CAPTION_PIXELS
        and caption_metrics.horizontalAdvance(caption) + 3 > widest
    ):
        caption_pixels -= 1
        caption_metrics = QFontMetricsF(_font(caption_pixels, primary))
    lines = [value_text] if value_text else []
    parts = value_text.split(VALUE_SEPARATOR)
    if len(parts) > 1 and value_metrics.horizontalAdvance(value_text) + 2 > narrow:
        lines = [part.strip() for part in parts]
    needed = max(
        [caption_metrics.horizontalAdvance(caption) if caption else 0.0]
        + [value_metrics.horizontalAdvance(line) for line in lines]
    )
    width = int(min(max(math.ceil(needed + 3), narrow), widest))
    caption = (
        caption_metrics.elidedText(caption, Qt.ElideRight, width) if caption else ""
    )
    lines = [value_metrics.elidedText(line, Qt.ElideRight, width) for line in lines]
    top = CAPTION_HEIGHT if caption else 0
    return IconLayout(
        width,
        top + size + TEXT_HEIGHT * len(lines),
        top,
        caption,
        caption_pixels,
        tuple(lines),
    )


def frame_pen(severity: int, primary: bool, style: Style) -> QPen | None:
    """The frame of an icon: thick for the trigger (the primary problem), thin for
    a notable or bad one, in the severity colour; none for a normal one."""
    if primary:
        return _pen(style.accent, PRIMARY_FRAME_WIDTH)
    if severity > NORMAL:
        return _pen(style.accent, FRAME_WIDTH)
    return None


def paint_icon(
    p: QPainter,
    kind: str,
    params: Params,
    severity: int,
    primary: bool,
    value_text: str,
    size: int = ICON_SIZE,
    dark: bool = True,
    caption: bool = True,
    layout: IconLayout | None = None,
) -> None:
    """Paint one icon at (0, 0): the caption, a tile with the glyph framed by
    severity (see frame_pen), and the value under it (see icon_layout; the tile
    centred)."""
    style = style_for(severity, dark)
    if layout is None:
        layout = icon_layout(
            KIND_CAPTIONS.get(kind, kind) if caption else "",
            value_text,
            size,
            primary,
            severity == BAD,
        )
    p.setRenderHint(QPainter.Antialiasing, True)
    width = layout.width
    if layout.caption:
        p.setFont(_font(layout.caption_pixels, primary))
        p.setPen(style.foreground if primary else style.neutral)
        p.drawText(
            QRectF(0.0, 0.0, width, layout.top),
            Qt.AlignHCenter | Qt.AlignBottom,
            layout.caption,
        )
    inset = PRIMARY_FRAME_WIDTH / 2
    tile = QRectF(
        (width - size) / 2 + inset,
        layout.top + inset,
        size - 2 * inset,
        size - 2 * inset,
    )
    background = QColor(style.foreground)
    background.setAlphaF(0.07)
    pen = frame_pen(severity, primary, style)
    p.setPen(pen if pen is not None else Qt.NoPen)
    p.setBrush(QBrush(background))
    p.drawRoundedRect(tile, 4.0, 4.0)
    glyph = GLYPHS.get(kind)
    if glyph is not None:
        p.save()
        p.setClipRect(tile)
        glyph(p, tile.adjusted(1.6, 1.6, -1.6, -1.6), params, style)
        p.restore()
    if layout.lines:
        p.setFont(_font(VALUE_PIXELS, severity == BAD))
        p.setPen(style.accent if severity > NORMAL else style.neutral)
        y = layout.top + size
        for line in layout.lines:
            p.drawText(
                QRectF(0.0, y, width, TEXT_HEIGHT),
                Qt.AlignHCenter | Qt.AlignVCenter,
                line,
            )
            y += TEXT_HEIGHT


@lru_cache(maxsize=CACHE_SIZE)
def _render(
    kind: str,
    params: tuple,
    severity: int,
    primary: bool,
    value_text: str,
    size: int,
    dpr: float,
    dark: bool,
    caption: bool,
) -> QPixmap:
    layout = icon_layout(
        KIND_CAPTIONS.get(kind, kind) if caption else "",
        value_text,
        size,
        primary,
        severity == BAD,
    )
    pixmap = QPixmap(
        max(round(layout.width * dpr), 1), max(round(layout.height * dpr), 1)
    )
    pixmap.setDevicePixelRatio(dpr)
    pixmap.fill(Qt.transparent)
    values = {k: (math.nan if v is None else v) for k, v in params}
    painter = QPainter(pixmap)
    try:
        paint_icon(
            painter,
            kind,
            values,
            severity,
            primary,
            value_text,
            size,
            dark,
            caption,
            layout,
        )
    finally:
        painter.end()
    return pixmap


def problem_pixmap(
    problem: Problem,
    size: int = ICON_SIZE,
    dpr: float = 1.0,
    dark: bool = True,
    caption: bool = True,
) -> QPixmap:
    """The icon of a problem, with its caption above it unless ``caption`` is
    False (cached: the same values give the same pixmap)."""
    params = tuple((k, _rounded(v)) for k, v in problem.params)
    return _render(
        problem.kind,
        params,
        int(problem.severity),
        bool(problem.primary),
        problem.value_text,
        int(size),
        round(float(dpr), 2) or 1.0,
        bool(dark),
        bool(caption),
    )


def cache_info():
    """Hits and misses of the icon cache (tests, benchmarks)."""
    return _render.cache_info()


class ProblemIcon(QLabel):
    """One problem's icon in the panel (caption, picture, value), with the full
    numbers as its tooltip.

    Attributes:
        problem: The problem shown (kind, severity, values; for tests too).
    """

    def __init__(self, problem: Problem, pixmap: QPixmap, parent=None):
        super().__init__(parent)
        self.problem = problem
        self.setPixmap(pixmap)
        self.setToolTip(problem.tooltip)
        self.setAccessibleName(f"{KIND_LABELS.get(problem.kind, problem.kind)}")
        self.setAccessibleDescription(problem.tooltip)
