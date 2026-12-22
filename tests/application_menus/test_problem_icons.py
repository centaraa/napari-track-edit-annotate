"""Tests for application_menus.problem_icons: every glyph draws for normal, extreme
and missing values, in both themes and at HiDPI, and rendered icons are cached; the
caption above and the value (quantity and z-score) under each icon, and the frames
by severity.

Set NTE_ICON_PNG_DIR to a folder to also save a gallery of every glyph there (to look
at them; see test_save_gallery)."""

from __future__ import annotations

import math
import os
from pathlib import Path

import pytest
from qtpy.QtCore import QRectF, Qt
from qtpy.QtGui import QColor, QImage, QPainter

from napari_track_edit.application_menus.problem_icons import (
    CAPTION_HEIGHT,
    FRAME_WIDTH,
    GLYPHS,
    ICON_SIZE,
    MAX_WIDTH,
    PRIMARY_FRAME_WIDTH,
    TEXT_HEIGHT,
    TEXT_MARGIN,
    ProblemIcon,
    frame_pen,
    icon_layout,
    problem_pixmap,
    style_for,
)
from napari_track_edit.proofreading.problems import (
    AMBIGUITY_KIND,
    BAD,
    CASCADE_KIND,
    DIV_SEP_KIND,
    DIV_SIZE_KIND,
    END_KIND_ICON,
    KIND_CAPTIONS,
    KIND_LABELS,
    KINDS,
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
    Problem,
)

#: The inputs of each glyph, by name.
PARAMS = {
    STEP_KIND: (
        "prev",
        "step",
        "next",
        "reference",
        "ty",
        "tx",
        "py",
        "px",
        "ny",
        "nx",
    ),
    REL_STEP_KIND: ("my", "mx", "dy", "dx"),
    SIZE_KIND: ("ratio",),
    SWAP_KIND: ("value", "a1", "b1"),
    AMBIGUITY_KIND: ("value",),
    SKIP_KIND: ("skip",),
    SEGMENT_KIND: ("value", "n"),
    DIV_SEP_KIND: ("sep",),
    DIV_SIZE_KIND: ("sum", "asym"),
    CASCADE_KIND: ("cycle", "threshold"),
    MISSED_KIND: ("ratio", "distance", "dt"),
    START_KIND_ICON: ("n", "dt0", "d0", "free0", "dt1", "d1", "free1"),
    END_KIND_ICON: ("n", "dt0", "d0", "free0"),
}
#: Values every input is tried with: normal, extreme, missing, zero, infinite.
VALUES = (1.0, 2.5, -1.4, 1e9, -1e9, 0.0, math.nan, math.inf, -math.inf)


def test_every_kind_has_a_glyph():
    assert set(GLYPHS) == set(KINDS) == set(PARAMS)


def _image(size: int = 40) -> QImage:
    image = QImage(size, size, QImage.Format_ARGB32_Premultiplied)
    image.fill(Qt.transparent)
    return image


def _drawn(image: QImage) -> int:
    """Number of pixels that are not transparent."""
    return sum(
        1
        for y in range(image.height())
        for x in range(image.width())
        if QColor.fromRgba(image.pixel(x, y)).alpha() > 0
    )


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("dark", [True, False])
def test_glyph_draws_for_any_value(qapp, kind, dark):
    for value in VALUES:
        params = dict.fromkeys(PARAMS[kind], value)
        image = _image()
        painter = QPainter(image)
        try:
            GLYPHS[kind](painter, QRectF(2, 2, 34, 34), params, style_for(BAD, dark))
        finally:
            painter.end()
        assert _drawn(image) > 0, (kind, value)
    # and without any input at all
    image = _image()
    painter = QPainter(image)
    GLYPHS[kind](painter, QRectF(2, 2, 34, 34), {}, style_for(NORMAL, dark))
    painter.end()
    assert _drawn(image) > 0


@pytest.mark.parametrize("dpr", [1.0, 2.0, 1.5])
def test_pixmap_size_and_hidpi(qapp, dpr):
    problem = Problem(SIZE_KIND, BAD, True, "×2.8", "", (("ratio", 1.46),))
    pixmap = problem_pixmap(problem, dpr=dpr)
    assert pixmap.devicePixelRatio() == pytest.approx(dpr)
    # caption, picture, one line of value; as narrow as the picture allows
    assert pixmap.width() == round((ICON_SIZE + TEXT_MARGIN) * dpr)
    assert pixmap.height() == round((CAPTION_HEIGHT + ICON_SIZE + TEXT_HEIGHT) * dpr)
    assert not pixmap.toImage().isNull()
    # without the caption (e.g. where the name is written next to it)
    bare = problem_pixmap(problem, dpr=dpr, caption=False)
    assert bare.height() == round((ICON_SIZE + TEXT_HEIGHT) * dpr)


def test_value_with_z_on_two_lines(qapp):
    """The quantity and its z-score go on two lines where one is too wide; a short
    value stays on one."""
    layout = icon_layout("Step", "6.2 µm · z 4.9")
    assert layout.lines == ("6.2 µm", "z 4.9")
    assert layout.top == CAPTION_HEIGHT and layout.caption == "Step"
    assert layout.height == CAPTION_HEIGHT + ICON_SIZE + 2 * TEXT_HEIGHT
    assert layout.width == ICON_SIZE + TEXT_MARGIN
    assert icon_layout("Size", "×2.8").lines == ("×2.8",)
    assert icon_layout("Size", "").lines == ()
    assert icon_layout("", "0.30 d").top == 0


@pytest.mark.parametrize("kind", KINDS)
def test_every_caption_fits_the_panel(qapp, kind):
    """Each caption is shown whole, in an icon no wider than MAX_WIDTH, also with
    the widest values the panel shows (two lines, bold)."""
    caption = KIND_CAPTIONS[kind]
    for value in ("", "123.4 µm · z 12.3", "0.92 d/f · z 6.4", "×0.37 · z 3.1"):
        for primary in (True, False):
            layout = icon_layout(caption, value, primary=primary, bad=True)
            assert ICON_SIZE + TEXT_MARGIN <= layout.width <= MAX_WIDTH
            assert layout.caption == caption  # never cut, also in bold
        assert all("…" not in line for line in layout.lines), (value, layout)


def test_long_values_are_elided(qapp):
    layout = icon_layout("Swap", "a value far too long for any icon at all")
    assert layout.width == MAX_WIDTH
    assert layout.lines[0].endswith("…")


def test_frames_follow_the_severity(qapp):
    """A thick frame for the trigger, a thin one for any notable or bad icon, both
    in the severity colour (the value's colour); none for a normal icon."""
    for severity_ in (NORMAL, NOTABLE, BAD):
        style = style_for(severity_)
        primary = frame_pen(severity_, True, style)
        assert primary.widthF() == PRIMARY_FRAME_WIDTH
        assert primary.color().name() == style.accent.name()
        thin = frame_pen(severity_, False, style)
        if severity_ == NORMAL:
            assert thin is None
        else:
            assert thin.widthF() == FRAME_WIDTH < PRIMARY_FRAME_WIDTH
            assert thin.color().name() == style.accent.name()


def _frame_colour(problem: Problem, dark: bool = True) -> QColor:
    """The most opaque colour drawn on the left edge of the icon's tile, half way
    down."""
    image = problem_pixmap(problem, dpr=1.0, dark=dark).toImage()
    layout = icon_layout(problem.caption, problem.value_text)
    left = (layout.width - ICON_SIZE) // 2
    y = layout.top + ICON_SIZE // 2
    return max(
        (image.pixelColor(x, y) for x in range(left, left + 3)),
        key=lambda c: c.alpha(),
    )


def test_red_value_has_a_red_frame(qapp):
    """The user's case: a red step that did not put the item on the list (no
    outline before) now has a red frame like its red value."""
    params = (("ratio", 1.46),)
    for primary in (True, False):
        colour = _frame_colour(Problem(SIZE_KIND, BAD, primary, "×2.8", "", params))
        assert colour.alpha() > 100
        assert colour.red() > 2 * colour.green()  # red (#ff5c5c), not grey
    normal = _frame_colour(Problem(SIZE_KIND, NORMAL, False, "×1.0", "", params))
    assert normal.alpha() < 60  # only the faint tile, no frame


def test_pixmaps_are_cached_by_rounded_values(qapp):
    a = Problem(SIZE_KIND, BAD, True, "×2.8", "tip a", (("ratio", 1.4612),))
    b = Problem(SIZE_KIND, BAD, True, "×2.8", "tip b", (("ratio", 1.4613),))
    assert problem_pixmap(a) is problem_pixmap(b)  # the tooltip is not drawn
    # NaN values are found again too
    c = Problem(SIZE_KIND, NOTABLE, False, "–", "", (("ratio", math.nan),))
    d = Problem(SIZE_KIND, NOTABLE, False, "–", "", (("ratio", float("nan")),))
    assert problem_pixmap(c) is problem_pixmap(d)
    # another severity, outline, theme or scale is another icon
    assert problem_pixmap(a) is not problem_pixmap(a, dark=False)
    assert problem_pixmap(a) is not problem_pixmap(a, dpr=2.0)
    other = Problem(SIZE_KIND, NOTABLE, True, "×2.8", "", a.params)
    assert problem_pixmap(other) is not problem_pixmap(a)


def test_severity_colours_differ_per_theme(qapp):
    for dark in (True, False):
        normal, notable, bad = (
            style_for(s, dark).accent for s in (NORMAL, NOTABLE, BAD)
        )
        assert len({normal.name(), notable.name(), bad.name()}) == 3
        assert normal.name() == style_for(BAD, dark).neutral.name()
    assert style_for(BAD, True).accent.name() != style_for(BAD, False).accent.name()


def test_problem_icon_label(qtbot):
    problem = Problem(SWAP_KIND, BAD, True, "1.80", "Swap: score 1.80, ...", ())
    icon = ProblemIcon(problem, problem_pixmap(problem))
    qtbot.addWidget(icon)
    assert icon.problem is problem
    assert icon.toolTip() == "Swap: score 1.80, ..."
    assert icon.accessibleName() == "Swap"
    assert not icon.pixmap().isNull()


#: A gallery row per kind: normal, notable and bad examples (params, value text).
GALLERY = {
    STEP_KIND: [
        (
            {"py": 0.2, "px": -2, "ty": -0.1, "tx": 2.2, "ny": 0.1, "nx": 4.1},
            "2.2 µm · z 0.3",
        ),
        ({"py": 0, "px": -2, "ty": 2, "tx": 6, "ny": 2, "nx": 8}, "6.3 µm · z 2.4"),
        ({"py": 0, "px": -2, "ty": -8, "tx": 41, "ny": 0, "nx": 2}, "41.8 µm · z 9.1"),
    ],
    REL_STEP_KIND: [
        ({"my": 0.02, "mx": 0.2, "dy": 0.0, "dx": 0.18}, "0.03 d/f · z 0.2"),
        ({"my": -0.3, "mx": 0.3, "dy": 0.0, "dx": 0.2}, "0.32 d/f · z 2.2"),
        ({"my": 0.5, "mx": 0.9, "dy": 0.0, "dx": 0.18}, "0.82 d/f · z 6.4"),
    ],
    SIZE_KIND: [
        ({"ratio": 0.05}, "×1.0 · z 0.3"),
        ({"ratio": -0.45}, "×0.73 · z 2.1"),
        ({"ratio": 1.46}, "×2.8 · z 9.5"),
    ],
    SWAP_KIND: [
        ({"value": 0.3, "a1": 0.05, "b1": 1.0}, "0.30"),
        ({"value": 0.8, "a1": 0.4, "b1": 0.6}, "0.80"),
        ({"value": 2.6, "a1": 1.0, "b1": 0.0}, "2.60"),
    ],
    AMBIGUITY_KIND: [
        ({"value": 0.3}, "0.30"),
        ({"value": 1.5}, "1.50"),
        ({"value": 3.2}, "3.20"),
    ],
    SKIP_KIND: [({"skip": 1}, "+1 f"), ({"skip": 2}, "+2 f"), ({"skip": 5}, "+5 f")],
    SEGMENT_KIND: [
        ({"value": 0.1, "n": 12}, "×1.1"),
        ({"value": 0.8, "n": 3}, "×1.7"),
        ({"value": -1.6, "n": 1}, "×0.33"),
    ],
    DIV_SEP_KIND: [
        ({"sep": 1.8}, "1.80 d"),
        ({"sep": 0.9}, "0.90 d"),
        ({"sep": 0.3}, "0.30 d"),
    ],
    DIV_SIZE_KIND: [
        ({"sum": 0.05, "asym": 0.2}, "×1.0"),
        ({"sum": 0.6, "asym": 0.4}, "×1.5"),
        ({"sum": -1.3, "asym": 1.5}, "×0.41"),
    ],
    CASCADE_KIND: [
        ({"cycle": 20, "threshold": 5}, "20 f"),
        ({"cycle": 6, "threshold": 5}, "6 f"),
        ({"cycle": 2, "threshold": 5}, "2 f"),
    ],
    MISSED_KIND: [
        ({"ratio": -0.6, "distance": 1.4, "dt": 1}, "×0.66"),
        ({"ratio": -1.0, "distance": 0.8, "dt": 0}, "×0.50"),
        ({"ratio": -1.6, "distance": 0.4, "dt": 0}, "×0.33"),
    ],
    START_KIND_ICON: [
        ({"n": 0}, "none"),
        ({"n": 1, "dt0": 2, "d0": 1.2, "free0": 0}, "1.2 d"),
        (
            {"n": 2, "dt0": 1, "d0": 0.4, "free0": 1, "dt1": 2, "d1": 1.1, "free1": 0},
            "0.4 d",
        ),
    ],
    END_KIND_ICON: [
        ({"n": 0}, "none"),
        ({"n": 1, "dt0": 3, "d0": 1.4, "free0": 0}, "1.4 d"),
        ({"n": 1, "dt0": 1, "d0": 0.5, "free0": 1}, "0.5 d"),
    ],
}


def gallery_image(dark: bool, dpr: float = 2.0) -> QImage:
    """Every glyph as normal, notable (thin frame), bad (thin frame) and bad as the
    trigger (thick frame), one row per kind."""
    cell_w = MAX_WIDTH + 4
    cell_h = CAPTION_HEIGHT + ICON_SIZE + 2 * TEXT_HEIGHT + 6
    label_w = 150
    columns = ((NORMAL, False), (NOTABLE, False), (BAD, False), (BAD, True))
    width, height = label_w + len(columns) * cell_w, len(GALLERY) * cell_h + 4
    image = QImage(round(width * dpr), round(height * dpr), QImage.Format_ARGB32)
    image.setDevicePixelRatio(dpr)
    image.fill(QColor("#262930" if dark else "#efefef"))
    painter = QPainter(image)
    painter.setPen(QColor("#e8e8e8" if dark else "#202020"))
    for row, (kind, examples) in enumerate(GALLERY.items()):
        y = 4 + row * cell_h
        painter.drawText(
            QRectF(4, y + CAPTION_HEIGHT, label_w - 8, ICON_SIZE),
            Qt.AlignVCenter,
            KIND_LABELS[kind],
        )
        for col, (level, primary) in enumerate(columns):
            params, text = examples[min(level, 2)]
            problem = Problem(
                kind, level, primary, text, "", tuple(sorted(params.items()))
            )
            pixmap = problem_pixmap(problem, dpr=dpr, dark=dark)
            x = label_w + col * cell_w + (cell_w - pixmap.width() / dpr) / 2
            painter.drawPixmap(int(x), int(y), pixmap)
    painter.end()
    return image


@pytest.mark.skipif(
    not os.environ.get("NTE_ICON_PNG_DIR"), reason="NTE_ICON_PNG_DIR not set"
)
def test_save_gallery(qapp):
    folder = Path(os.environ["NTE_ICON_PNG_DIR"])
    folder.mkdir(parents=True, exist_ok=True)
    for dark in (True, False):
        path = folder / f"gallery_{'dark' if dark else 'light'}.png"
        assert gallery_image(dark).save(str(path))
