"""Tests for application_menus.problem_legend: the dialog opens, is reused and closes
in both themes, has one row per kind of problem and renders its example icons.

Set NTE_LEGEND_PNG_DIR to a folder to also save screenshots of the dialog there."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from qtpy.QtGui import QColor, QPalette
from qtpy.QtWidgets import QLabel, QScrollArea, QWidget

from napari_track_edit.application_menus import problem_icons, problem_legend
from napari_track_edit.application_menus.problem_legend import (
    LEGEND_ENTRIES,
    TITLE,
    ProblemLegendDialog,
    example_problem,
    open_problem_legend,
)
from napari_track_edit.proofreading.problems import BAD, KIND_LABELS, KINDS, NORMAL


def themed_parent(qtbot, dark: bool) -> QWidget:
    parent = QWidget()
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor("#262930" if dark else "#efefef"))
    palette.setColor(QPalette.WindowText, QColor("#e8e8e8" if dark else "#202020"))
    parent.setPalette(palette)
    qtbot.addWidget(parent)
    return parent


def test_every_kind_has_a_legend_entry():
    # a new kind of problem needs its legend entry
    assert set(LEGEND_ENTRIES) == set(KINDS) == set(problem_icons.GLYPHS)
    for kind, entry in LEGEND_ENTRIES.items():
        assert entry.caption and entry.drawing and entry.meaning
        assert len(entry.examples) == 3, kind
        assert all(text for _, text in entry.examples)
    captions = [e.caption for e in LEGEND_ENTRIES.values()]
    assert len(set(captions)) == len(captions)
    assert set(KIND_LABELS) == set(KINDS)


@pytest.mark.parametrize("dark", [True, False])
def test_dialog_has_a_row_per_kind_with_rendered_icons(qtbot, dark):
    parent = themed_parent(qtbot, dark)
    dialog = ProblemLegendDialog(parent)
    assert dialog.dark == dark
    assert dialog.windowTitle() == TITLE
    assert not dialog.isModal()
    assert dialog.findChild(QScrollArea) is not None
    assert dialog.entry_kinds == list(KINDS)
    for kind in KINDS:
        labels = dialog.icon_labels[kind]
        assert len(labels) == 3
        for label in labels:
            assert not label.pixmap().isNull()
        # the examples are the real icons: same pixmap as the panel's
        expected = problem_icons.problem_pixmap(
            example_problem(kind, BAD), dpr=dialog.devicePixelRatioF(), dark=dark
        )
        assert labels[2].pixmap().cacheKey() == expected.cacheKey()
        assert labels[0].pixmap().cacheKey() != labels[2].pixmap().cacheKey()


def test_example_icons_differ_by_theme(qtbot):
    dark_parent, light_parent = themed_parent(qtbot, True), themed_parent(qtbot, False)
    dark, light = ProblemLegendDialog(dark_parent), ProblemLegendDialog(light_parent)
    assert (
        dark.icon_labels[KINDS[0]][2].pixmap().toImage()
        != light.icon_labels[KINDS[0]][2].pixmap().toImage()
    )


@pytest.mark.parametrize("dark", [True, False])
def test_open_reuses_and_raises_one_dialog(qtbot, dark):
    parent = themed_parent(qtbot, dark)
    open_problem_legend(parent)
    dialog = parent._problem_legend_dialog
    assert isinstance(dialog, ProblemLegendDialog)
    assert dialog.isVisible()
    open_problem_legend(parent)  # open: raised, not a second one
    assert parent._problem_legend_dialog is dialog
    assert len(parent.findChildren(ProblemLegendDialog)) == 1
    dialog.close()
    assert not dialog.isVisible()
    open_problem_legend(parent)  # closed: shown again
    assert parent._problem_legend_dialog is dialog
    assert dialog.isVisible()
    dialog.close()


def test_other_parent_gets_its_own_dialog(qtbot):
    a, b = themed_parent(qtbot, True), themed_parent(qtbot, True)
    open_problem_legend(a)
    open_problem_legend(b)
    assert a._problem_legend_dialog is not b._problem_legend_dialog
    a._problem_legend_dialog.close()
    b._problem_legend_dialog.close()


def test_reopened_dialog_follows_a_theme_change(qtbot):
    parent = themed_parent(qtbot, True)
    open_problem_legend(parent)
    dialog = parent._problem_legend_dialog
    dark_key = dialog.icon_labels[KINDS[0]][2].pixmap().cacheKey()
    dialog.close()
    palette = parent.palette()
    palette.setColor(QPalette.Window, QColor("#efefef"))
    parent.setPalette(palette)
    open_problem_legend(parent)
    assert parent._problem_legend_dialog is dialog
    assert not dialog.dark
    assert dialog.icon_labels[KINDS[0]][2].pixmap().cacheKey() != dark_key
    dialog.close()


def test_open_without_parent(qtbot):
    open_problem_legend(None)
    dialog = problem_legend._orphan
    assert dialog is not None and dialog.isVisible()
    open_problem_legend(None)
    assert problem_legend._orphan is dialog
    dialog.close()
    problem_legend._orphan = None


def test_intro_explains_colours_and_units(qtbot):
    parent = themed_parent(qtbot, True)
    dialog = ProblemLegendDialog(parent)
    text = " ".join(label.text() for label in dialog.findChildren(QLabel))
    for word in ("grey", "amber", "red", "outlined", "z-score", "Details", "µm"):
        assert word in text
    assert NORMAL < BAD  # the example order is normal, noticeable, over threshold


@pytest.mark.skipif(
    not os.environ.get("NTE_LEGEND_PNG_DIR"), reason="NTE_LEGEND_PNG_DIR not set"
)
@pytest.mark.parametrize("dark", [True, False])
def test_save_screenshot(qtbot, dark):
    folder = Path(os.environ["NTE_LEGEND_PNG_DIR"])
    folder.mkdir(parents=True, exist_ok=True)
    parent = themed_parent(qtbot, dark)
    open_problem_legend(parent)
    dialog = parent._problem_legend_dialog
    qtbot.waitExposed(dialog)
    dialog.resize(dialog.width(), 1500)  # all rows, without scrolling
    qtbot.wait(100)
    name = "legend.png" if dark else "legend_light.png"
    assert dialog.grab().save(str(folder / name))
    dialog.close()
