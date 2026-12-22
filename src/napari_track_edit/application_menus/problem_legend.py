"""The legend of the proofreading problem icons: "What do the icons mean?".

``open_problem_legend(parent)`` opens one non-modal, scrollable dialog (reused per
parent: opened again, it is raised) with an introduction and one row per kind of
problem: its caption, the icon as normal, noticeable and over the threshold (drawn
with the real glyph functions of problem_icons, from example values), and a few
plain words on what the drawing shows and what to check in napari.

LEGEND_ENTRIES holds the caption and texts of every kind in one place; a kind in
proofreading.problems.KINDS without an entry fails the tests.
"""

from __future__ import annotations

import html
from dataclasses import dataclass

from qtpy.QtCore import Qt
from qtpy.QtGui import QPalette
from qtpy.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QGridLayout,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from napari_track_edit.application_menus.problem_icons import (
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

TITLE = "What do the icons mean?"
#: Attribute of the parent that keeps its legend dialog.
_ATTRIBUTE = "_problem_legend_dialog"
#: Legend dialog without a parent.
_orphan: QDialog | None = None

INTRO = (
    "Each link of a review item shows one icon per problem. The colour is the "
    "severity: <b>grey</b> normal, <b>amber</b> noticeable, <b>red</b> over the "
    "list's threshold; the <b>outlined</b> icon is the reason the item is listed. "
    "Under each icon is the real quantity with its unit (µm, d = nucleus diameters, "
    "f = frames) or the z-score (how many robust spreads away from the comparison "
    "links on the same track)."
    "<br>Hover over an icon for the exact numbers; <b>Details</b> shows the full "
    "text."
)
#: Titles of the three example columns, by severity.
SEVERITY_TITLES = {NORMAL: "normal", NOTABLE: "noticeable", BAD: "over threshold"}


@dataclass(frozen=True)
class LegendEntry:
    """One kind of problem in the legend.

    Attributes:
        caption: The name above the icons (the panel uses the same).
        drawing: What the drawing shows.
        meaning: What it usually means and what to check in napari.
        examples: Three (params, value text) pairs for normal, noticeable and
            over-threshold, as the glyph takes them (see problem_icons).
    """

    caption: str
    drawing: str
    meaning: str
    examples: tuple[tuple[dict[str, float], str], ...]


#: The legend of every kind of problem, in the order of problems.KINDS.
LEGEND_ENTRIES: dict[str, LegendEntry] = {
    STEP_KIND: LegendEntry(
        "Step",
        "The track seen from above, to scale: grey dots are the positions before "
        "and after, the white dot is where the link starts, the coloured arrow is "
        "this link. A long arrow compared with the grey steps is a jump.",
        "The link may go to another nucleus, or the track jumps over a gap. In "
        "napari, check that the nucleus really moved that far; a grey line going "
        "back means a jump out and back.",
        (
            (
                {"py": 0.2, "px": -2, "ty": -0.1, "tx": 2.2, "ny": 0.1, "nx": 4.1},
                "2.2 µm · z 0.4",
            ),
            (
                {"py": 0, "px": -2, "ty": 2, "tx": 6, "ny": 2, "nx": 8},
                "6.3 µm · z 2.4",
            ),
            (
                {"py": 0, "px": -2, "ty": -8, "tx": 41, "ny": 0, "nx": 2},
                "42 µm · z 9.1",
            ),
        ),
    ),
    REL_STEP_KIND: LegendEntry(
        "Rel. step",
        "The nucleus's motion (coloured arrow) next to its neighbours' motion "
        "(grey arrow, the local drift), seen from above, to scale. The faint "
        "dashed circle is a step of one nucleus diameter per frame (d/f).",
        "A coloured arrow unlike the grey one means the nucleus moves against the "
        "nuclei around it: likely a link to the wrong nucleus. Compare it with its "
        "neighbours in napari.",
        (
            ({"my": 0.02, "mx": 0.2, "dy": 0.0, "dx": 0.18}, "0.03 d/f · z 0.3"),
            ({"my": -0.3, "mx": 0.3, "dy": 0.0, "dx": 0.2}, "0.32 d/f · z 2.4"),
            ({"my": 0.5, "mx": 0.9, "dy": 0.0, "dx": 0.18}, "0.82 d/f · z 6.8"),
        ),
    ),
    SIZE_KIND: LegendEntry(
        "Size",
        "The nucleus before the link (grey) and after it (coloured); the areas of "
        "the discs are in the true ratio.",
        "A big jump up is likely two nuclei segmented as one, or a link to a larger "
        "nucleus; a big drop a split nucleus, a fragment or a missed division. "
        "Check the segmentation of both nodes.",
        (
            ({"ratio": 0.05}, "×1.0 · z 0.1"),
            ({"ratio": -0.45}, "×0.73 · z 2.2"),
            ({"ratio": 1.46}, "×2.8 · z 5.7"),
        ),
    ),
    SWAP_KIND: LegendEntry(
        "Swap",
        "Two tracks from one frame (left) to the next (right); this link is "
        "coloured, the other track's link blue. Where the lines cross, the two "
        "links would fit the motion better swapped.",
        "The two tracks may have been swapped here. In napari, follow both tracks "
        "across the frames and check which nucleus belongs to which.",
        (
            ({"value": 0.3, "a1": 0.05, "b1": 1.0}, "0.30"),
            ({"value": 0.8, "a1": 0.4, "b1": 0.6}, "0.80"),
            ({"value": 2.6, "a1": 1.0, "b1": 0.0}, "2.60"),
        ),
    ),
    AMBIGUITY_KIND: LegendEntry(
        "Ambiguity",
        "The cross is where the nucleus should be. The linked node is solid, the "
        "nearest other node dashed blue, at their true distance ratio.",
        "A dashed node nearer than the solid one means another node fits better "
        "and the link may go to the wrong nucleus. Check the nodes around the "
        "target in napari.",
        (
            ({"value": 0.3}, "0.30"),
            ({"value": 1.5}, "1.50"),
            ({"value": 3.2}, "3.20"),
        ),
    ),
    SKIP_KIND: LegendEntry(
        "Skipped",
        "The link's two nodes (grey) with the skipped frames between them as "
        "hollow circles (up to three).",
        "The nucleus is not tracked in the skipped frames: missing in the "
        "segmentation, or a link to a nucleus further on. Check those frames in "
        "napari.",
        (
            ({"skip": 1}, "+1 f"),
            ({"skip": 2}, "+2 f"),
            ({"skip": 5}, "+5 f"),
        ),
    ),
    SEGMENT_KIND: LegendEntry(
        "Segment",
        "A few discs of the segment (coloured) next to a dashed disc of the usual "
        "size of the nuclei in their frames; the areas are to scale.",
        "A segment much larger than usual may be two nuclei segmented as one; a "
        "much smaller one a fragment or debris rather than a nucleus. Check its "
        "nuclei in napari.",
        (
            ({"value": 0.1, "n": 12}, "×1.1"),
            ({"value": 0.8, "n": 3}, "×1.7"),
            ({"value": -1.6, "n": 1}, "×0.33"),
        ),
    ),
    DIV_SEP_KIND: LegendEntry(
        "Daughters",
        "The mother (grey, one nucleus diameter) and her two daughters (coloured) "
        "as far apart as measured, in nucleus diameters (d). Overlapping "
        "daughters are too close.",
        "Daughters that close can be one nucleus split in two. Check in napari "
        "whether the segmentation really has two nuclei there.",
        (
            ({"sep": 1.8}, "1.80 d"),
            ({"sep": 0.9}, "0.90 d"),
            ({"sep": 0.3}, "0.30 d"),
        ),
    ),
    DIV_SIZE_KIND: LegendEntry(
        "Daughter sizes",
        "The mother (grey) and her two daughters (coloured), the areas to scale. "
        "Together the daughters are about the mother's size in a division.",
        "A daughter that is too large may not be a daughter; a missing or too "
        "small one may be a segmentation or tracking gap. Check both daughters and "
        "the mother in napari.",
        (
            ({"sum": 0.05, "asym": 0.2}, "×1.0"),
            ({"sum": 0.6, "asym": 0.4}, "×1.5"),
            ({"sum": -1.3, "asym": 1.5}, "×0.41"),
        ),
    ),
    CASCADE_KIND: LegendEntry(
        "Cascade",
        "A time line (left to right) of a division followed by a second division "
        "in a daughter's lineage. The marked stretch is the cycle length; the "
        "dashed line is the list's threshold (f = frames).",
        "A mark left of the dashed line is a very short cycle between two "
        "divisions. Check whether one of them is a false division, e.g. a "
        "split nucleus.",
        (
            ({"cycle": 20, "threshold": 5}, "20 f"),
            ({"cycle": 6, "threshold": 5}, "6 f"),
            ({"cycle": 2, "threshold": 5}, "2 f"),
        ),
    ),
    MISSED_KIND: LegendEntry(
        "Missed div.",
        "The nucleus (grey) shrinks over the link (coloured, area to scale); a "
        "track start next to it (dashed blue) could be the second daughter. "
        "Its distance is in nucleus diameters.",
        "The nucleus may have divided without the division being linked. Check "
        "whether the dashed track start is the second daughter and, if so, link "
        "it as a division in napari.",
        (
            ({"ratio": -0.6, "distance": 1.4, "dt": 1}, "×0.66"),
            ({"ratio": -1.0, "distance": 0.8, "dt": 0}, "×0.50"),
            ({"ratio": -1.6, "distance": 0.4, "dt": 0}, "×0.33"),
        ),
    ),
    START_KIND_ICON: LegendEntry(
        "Start",
        "A track starting in mid-movie (white bar). Dashed links lead to the "
        "candidate parents in the frames before, by frame (across) and distance "
        "in nucleus diameters d (up and down); filled: a candidate that is a "
        "track end itself.",
        "A nucleus does not appear from nowhere: check whether the track "
        "continues one that ended nearby (a filled candidate), or is a daughter "
        "of a division.",
        (
            ({"n": 0}, "none"),
            ({"n": 1, "dt0": 2, "d0": 1.2, "free0": 0}, "1.2 d"),
            (
                {
                    "n": 2,
                    "dt0": 1,
                    "d0": 0.4,
                    "free0": 1,
                    "dt1": 2,
                    "d1": 1.1,
                    "free1": 0,
                },
                "0.4 d",
            ),
        ),
    ),
    END_KIND_ICON: LegendEntry(
        "End",
        "A track ending in mid-movie (white bar). Dashed links lead to the "
        "candidate children in the frames after, by frame (across) and distance "
        "in nucleus diameters d (up and down); filled: a candidate that is a "
        "track start itself.",
        "A nucleus does not vanish: check whether the track continues in a "
        "nearby track start (a filled candidate), or leaves the field of view, "
        "or the tracking lost it.",
        (
            ({"n": 0}, "none"),
            ({"n": 1, "dt0": 3, "d0": 1.4, "free0": 0}, "1.4 d"),
            ({"n": 1, "dt0": 1, "d0": 0.5, "free0": 1}, "0.5 d"),
        ),
    ),
}

#: Width of the caption column and of the text column, in logical pixels.
CAPTION_WIDTH = 100
#: Width of an example icon's column (the widest icon, problem_icons.MAX_WIDTH).
COLUMN_WIDTH = 70
TEXT_MIN_WIDTH = 280


def _is_dark(widget: QWidget | None) -> bool:
    """Whether the widget's (or the application's) theme is dark."""
    palette = widget.palette() if widget is not None else QApplication.palette()
    return palette.color(QPalette.Window).lightness() < 128


def example_problem(kind: str, level: int) -> Problem:
    """The example icon of a kind at a severity (NORMAL, NOTABLE or BAD)."""
    params, text = LEGEND_ENTRIES[kind].examples[level]
    return Problem(kind, level, level == BAD, text, "", tuple(sorted(params.items())))


class ProblemLegendDialog(QDialog):
    """The scrollable legend (see the module).

    Attributes:
        dark: Whether the icons are drawn for a dark theme.
        entry_kinds: The kinds with a row, in order (tests).
        icon_labels: The example icons, by kind (normal, noticeable, bad).
    """

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle(TITLE)
        self.setModal(False)
        self.resize(760, 640)
        self.dark = _is_dark(parent)
        self.entry_kinds: list[str] = []
        self.icon_labels: dict[str, list[QLabel]] = {}
        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        outer.addWidget(self.scroll)
        self.refresh(self.dark)

    def refresh(self, dark: bool) -> None:
        """Build the content for a dark or light theme."""
        self.dark = dark
        self.entry_kinds = []
        self.icon_labels = {}
        content = QWidget()
        layout = QVBoxLayout(content)
        intro = QLabel(INTRO)
        intro.setTextFormat(Qt.RichText)
        intro.setWordWrap(True)
        layout.addWidget(intro)
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(12)
        icon_width = COLUMN_WIDTH
        for column, level in enumerate((NORMAL, NOTABLE, BAD), start=1):
            title = QLabel(SEVERITY_TITLES[level])
            title.setAlignment(Qt.AlignCenter)
            title.setWordWrap(True)
            colour = style_for(level, dark).accent.name()
            title.setStyleSheet(f"color: {colour}; font-size: 9pt;")
            title.setFixedWidth(icon_width)
            grid.addWidget(title, 0, column)
        grid.setColumnMinimumWidth(0, CAPTION_WIDTH)
        grid.setColumnStretch(4, 1)
        dpr = self.devicePixelRatioF()
        for row, kind in enumerate(KINDS, start=1):
            entry = LEGEND_ENTRIES[kind]
            self.entry_kinds.append(kind)
            caption = QLabel(f"<b>{html.escape(entry.caption)}</b>")
            caption.setTextFormat(Qt.RichText)
            caption.setWordWrap(True)
            caption.setMinimumWidth(CAPTION_WIDTH)
            caption.setMaximumWidth(CAPTION_WIDTH + 20)
            grid.addWidget(caption, row, 0, Qt.AlignTop)
            labels = []
            for column, level in enumerate((NORMAL, NOTABLE, BAD), start=1):
                pixmap = problem_pixmap(
                    example_problem(kind, level), dpr=dpr, dark=dark
                )
                icon = QLabel()
                icon.setPixmap(pixmap)
                icon.setFixedSize(
                    max(icon_width, round(pixmap.width() / pixmap.devicePixelRatio())),
                    round(pixmap.height() / pixmap.devicePixelRatio()) + 2,
                )
                icon.setAlignment(Qt.AlignHCenter | Qt.AlignTop)
                icon.setAccessibleName(f"{entry.caption}, {SEVERITY_TITLES[level]}")
                grid.addWidget(icon, row, column, Qt.AlignTop)
                labels.append(icon)
            self.icon_labels[kind] = labels
            text = QLabel(
                f"{html.escape(entry.drawing)}<br>"
                f"<span style='color: gray'>{html.escape(entry.meaning)}</span>"
            )
            text.setTextFormat(Qt.RichText)
            text.setWordWrap(True)
            text.setMinimumWidth(TEXT_MIN_WIDTH)
            grid.addWidget(text, row, 4, Qt.AlignTop)
        layout.addLayout(grid)
        layout.addStretch(1)
        self.scroll.setWidget(content)  # the old content is deleted


def open_problem_legend(parent: QWidget | None) -> None:
    """Open the legend of the problem icons (non-modal): a dialog is kept per parent
    and raised when it is already open; it follows the parent's theme."""
    global _orphan
    holder = parent
    dialog = getattr(holder, _ATTRIBUTE, None) if holder is not None else _orphan
    if dialog is not None:
        try:
            dialog.isVisible()
        except RuntimeError:  # its C++ object is gone
            dialog = None
    if dialog is None:
        dialog = ProblemLegendDialog(parent)
        if holder is not None:
            setattr(holder, _ATTRIBUTE, dialog)
        else:
            _orphan = dialog
    else:
        dark = _is_dark(parent)
        if dark != dialog.dark:
            dialog.refresh(dark)
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()
