"""Shows whether rule-breaking edits are forced without asking, and switches it."""

from __future__ import annotations

from typing import TYPE_CHECKING

from qtpy.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

if TYPE_CHECKING:
    from napari_track_edit.data_views.views_coordinator.force_report import (
        ForcedEditReport,
    )
    from napari_track_edit.data_views.views_coordinator.tracks_viewer import (
        TracksViewer,
    )

#: the warning shown while forcing is on
FORCE_BAR_TEXT = "Forcing rule-breaking edits without asking"

FORCE_TOOLTIP = (
    "Some edits break a tracking rule, e.g. a new cell in a track that divides "
    "already, or a cell that would get a second parent. Such edits normally ask "
    "whether to force them. Forcing deletes the conflicting links: it may delete "
    "division links (the daughters then become separate tracks) or relink cells to a "
    "different parent.\n\n"
    "When this is on, such edits are forced without asking. Every forced edit is "
    "still reported, and Z (Undo) undoes it. It is off in every new session."
)

DIVISION_TOOLTIP = (
    "Also force edits that delete a division link without asking. When off, those "
    "still ask, even while forcing is on."
)


class ForceModeBar(QWidget):
    """A checkbox that switches forcing without asking on and off, a warning bar with
    a 'Stop forcing' button while it is on, and the report of the last forced edit.

    The state lives on the TracksViewer (``force``, ``set_force``, ``force_changed``);
    this widget only shows and switches it.
    """

    def __init__(self, tracks_viewer: TracksViewer):
        super().__init__()
        self.tracks_viewer = tracks_viewer

        self.force_checkbox = QCheckBox("Force rule-breaking edits without asking")
        self.force_checkbox.setToolTip(FORCE_TOOLTIP)
        self.force_checkbox.toggled.connect(self._on_force_toggled)

        # the warning bar, only shown while forcing is on
        self.warning_bar = QFrame()
        self.warning_bar.setObjectName("forceWarningBar")
        self.warning_bar.setStyleSheet(
            "#forceWarningBar { background-color: #8a4b00; border: 1px solid #ffb000; "
            "border-radius: 3px; } "
            "#forceWarningBar QLabel, #forceWarningBar QCheckBox { color: white; }"
        )
        self.warning_bar.setToolTip(FORCE_TOOLTIP)
        self.warning_label = QLabel(FORCE_BAR_TEXT)
        self.warning_label.setStyleSheet("font-weight: bold;")
        self.warning_label.setWordWrap(True)
        self.stop_button = QPushButton("Stop forcing")
        self.stop_button.setToolTip("Ask again before forcing a rule-breaking edit.")
        self.stop_button.clicked.connect(lambda: self.tracks_viewer.set_force(False))
        self.division_checkbox = QCheckBox("Also when it deletes a division link")
        self.division_checkbox.setToolTip(DIVISION_TOOLTIP)
        self.division_checkbox.toggled.connect(self._on_division_toggled)

        top_row = QHBoxLayout()
        top_row.addWidget(self.warning_label, stretch=1)
        top_row.addWidget(self.stop_button)
        bar_layout = QVBoxLayout(self.warning_bar)
        bar_layout.setContentsMargins(6, 4, 6, 4)
        bar_layout.setSpacing(2)
        bar_layout.addLayout(top_row)
        bar_layout.addWidget(self.division_checkbox)

        # the last forced edit, asked or not
        self.report_label = QLabel()
        self.report_label.setWordWrap(True)
        self.report_label.setToolTip("The last edit that was forced.")
        self.report_label.setVisible(False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.force_checkbox)
        layout.addWidget(self.warning_bar)
        layout.addWidget(self.report_label)

        self.tracks_viewer.force_changed.connect(self._sync)
        self.tracks_viewer.forced_edit_reported.connect(self._show_report)
        self._sync()
        if self.tracks_viewer.last_forced_edit is not None:
            self._show_report(self.tracks_viewer.last_forced_edit)

    def _on_force_toggled(self, on: bool) -> None:
        self.tracks_viewer.set_force(on)

    def _on_division_toggled(self, on: bool) -> None:
        if self.tracks_viewer.force:
            self.tracks_viewer.set_force(True, division_links=on)

    def _sync(self, *_args) -> None:
        """Show the force state of the TracksViewer."""

        on = self.tracks_viewer.force
        for checkbox, checked in (
            (self.force_checkbox, on),
            (self.division_checkbox, self.tracks_viewer.force_division_links),
        ):
            checkbox.blockSignals(True)
            checkbox.setChecked(checked)
            checkbox.blockSignals(False)
        self.warning_bar.setVisible(on)

    def _show_report(self, report: ForcedEditReport) -> None:
        self.report_label.setText(report.text)
        self.report_label.setVisible(True)
