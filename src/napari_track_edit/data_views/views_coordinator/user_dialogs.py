from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

from qtpy.QtCore import Qt, QTimer
from qtpy.QtGui import QIcon
from qtpy.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

if TYPE_CHECKING:
    from funtracks.data_model import Tracks


def run_after_mouse_event(callback: Callable[[], object]) -> None:
    """Run ``callback`` once the mouse event that is being handled is over.

    Use this for anything that opens a modal dialog (such as confirm_force_operation)
    from a mouse callback, or from a signal emitted by one, e.g. a Labels paint event
    or a Points data event. napari runs a mouse drag as a generator and emits those
    events from inside it: the paint event of a stroke comes when the stroke is
    committed on release, while the generator is still executing. A modal dialog spins
    a nested event loop, and when that loop delivers a mouse move to the canvas, napari
    advances the drag generator that is still executing, which raises "ValueError:
    generator already executing" (napari/utils/interactions.py).

    The callback is queued to the Qt event loop, which runs it after the current event
    handler, and with it the drag generator, has returned.
    """

    QTimer.singleShot(0, callback)


def history_state(tracks: Tracks) -> tuple[int, int]:
    """A fingerprint of the edit history of ``tracks``.

    It changes with every action, undo and redo, so an unchanged fingerprint means the
    tracks are as they were. Use it to check that an edit deferred with
    run_after_mouse_event still applies when it runs.
    """

    history = tracks.action_history
    return len(history.undo_stack), len(history.redo_stack)


def explain_add_node_conflict(
    tracks: Tracks,
    error: Exception,
    time: int,
    track_id: int | None,
    node: int | None = None,
    how: str = "painting",
) -> str:
    """Explain a forceable "Cannot add node here" error in terms of the user's tracks.

    funtracks raises it when a new node in ``track_id`` at ``time`` would conflict with a
    division of that track (upstream) or of the track it is a daughter of (downstream).
    Returns funtracks' message unchanged for other errors, or if the conflicting cells
    cannot be found.

    Args:
        tracks: The tracks the node was added to (unchanged, the add was rejected).
        error: The InvalidActionError funtracks raised.
        time: The time point of the new node.
        track_id: The tracklet id the new node was given.
        node: The id of the new node, if known.
        how: How the node was added, used in the hint ("painting", "adding the point").

    Returns:
        str: the explanation, ending with funtracks' own message.
    """

    original = str(error)
    if track_id is None:
        return original
    cell = f"cell {node}" if node is not None else "cell"
    hint = (
        "To add an independent new cell instead, answer No and press M (start a new "
        f"track) before {how}."
    )
    try:
        nodes = tracks.get_track_node_times(track_id)
        before = [(t, n) for t, n in nodes if t < time]
        after = [(t, n) for t, n in nodes if t > time]

        if "upstream division" in original and before:
            pred_time, pred = before[-1]
            daughters = sorted(int(d) for d in tracks.successors(pred))
            if len(daughters) != 2:
                return original
            text = (
                f"The new {cell} in frame {time} would continue track {track_id}, but "
                f"track {track_id} already divides before that: its cell {pred} in "
                f"frame {pred_time} divides into cells {daughters[0]} and "
                f"{daughters[1]}.\n\n"
                f"Forcing it removes both division links of cell {pred} (to cells "
                f"{daughters[0]} and {daughters[1]}) and links the new cell to cell "
                f"{pred} instead. The two daughters then become separate tracks."
            )
        elif "downstream division" in original and after:
            succ_time, succ = after[0]
            parents = tracks.predecessors(succ)
            if not parents:
                return original
            parent = parents[0]
            parent_track = tracks.get_track_id(parent)
            parent_time = tracks.get_time(parent)
            sisters = sorted(int(d) for d in tracks.successors(parent) if d != succ)
            sister = f" (cell {sisters[0]})" if sisters else ""
            if before:
                where = f"its next cell, {succ} in frame {succ_time}, is"
            else:
                where = (
                    f"track {track_id} only starts in frame {succ_time} (cell {succ}),"
                )
            text = (
                f"The new {cell} in frame {time} would be added to track {track_id}, "
                f"but {where} a daughter of cell {parent} (track {parent_track}), "
                f"which divides in frame {parent_time}. A cell of track {track_id} in "
                f"frame {time} would give cell {succ} a second parent.\n\n"
                f"Forcing it removes the division link {parent} -> {succ}: track "
                f"{track_id} then starts with the new cell in frame {time} and is no "
                f"longer a daughter of track {parent_track}, and the other "
                f"daughter{sister} continues track {parent_track}."
            )
        else:
            return original
    except Exception:  # noqa: BLE001 - an explanation must never break the edit
        return original
    return f"{text}\n\n{hint}\n\n(funtracks: {original})"


#: what "Yes, always" in the force question means
FORCE_ALWAYS_TEXT = (
    "'Yes, always' forces such edits without asking until you click 'Stop forcing' "
    "in the Editing widget or restart napari. Every forced edit is reported, and Z "
    "(Undo) undoes it."
)


def confirm_force_operation(message: str) -> tuple[bool, bool]:
    """
    Ask the user if they want to force the operation by breaking conflicting edges.

    Returns:
        (force_now, set_always)
        - force_now: True if user selected 'Yes' or 'Yes, always'
        - set_always: True if user selected 'Yes, always'. The caller switches force
          mode on with TracksViewer.set_force (see TracksViewer.decide_force).
    """

    msg = QMessageBox()
    msg.setWindowTitle("Force operation?")
    msg.setTextFormat(Qt.PlainText)

    message += "\n\nDo you want to force this operation by breaking conflicting edges?"
    msg.setText(message)
    msg.setInformativeText(FORCE_ALWAYS_TEXT)
    msg.setIconPixmap(QIcon.fromTheme("dialog-question").pixmap(64, 64))

    yes_button = msg.addButton("Yes", QMessageBox.YesRole)
    always_button = msg.addButton("Yes, always", QMessageBox.AcceptRole)
    always_button.setToolTip(FORCE_ALWAYS_TEXT)
    msg.addButton("No", QMessageBox.NoRole)

    msg.setDefaultButton(yes_button)

    msg.exec_()
    clicked = msg.clickedButton()

    if clicked == yes_button:
        return True, False
    elif clicked == always_button:
        return True, True
    else:
        return False, False


def ask_connect_mode() -> bool | None:
    """
    Ask whether the selected nodes should be connected with divisions or linearly.

    Returns:
        True to connect linearly, False to connect with divisions, and None if the
        user cancelled.
    """

    msg = QMessageBox()
    msg.setWindowTitle("Connect nodes")
    msg.setTextFormat(Qt.PlainText)
    msg.setText(
        "One or more of the selected nodes already has an outgoing edge.\n\n"
        "Connect with divisions to keep those edges, or connect linearly to break "
        "them and turn the selection into one linear track."
    )
    msg.setIconPixmap(QIcon.fromTheme("dialog-question").pixmap(64, 64))

    divisions_button = msg.addButton("With divisions [C]", QMessageBox.YesRole)
    linear_button = msg.addButton("Linear [Shift+C]", QMessageBox.AcceptRole)
    msg.addButton("Cancel", QMessageBox.RejectRole)

    msg.setDefaultButton(divisions_button)

    msg.exec_()
    clicked = msg.clickedButton()

    if clicked is divisions_button:
        return False
    elif clicked is linear_button:
        return True
    else:
        return None


def _track_id_button_style(color) -> str:
    """Style a tracklet ID button with the color that tracklet has in the viewer."""

    r, g, b = (int(channel * 255) for channel in color[:3])
    return f"""
        QPushButton {{
            border: 3px solid rgb({r}, {g}, {b});
            border-radius: 4px;
            padding: 6px 16px;
            font-weight: bold;
            background-color: rgba({r}, {g}, {b}, 40);
        }}
        QPushButton:hover {{
            background-color: rgba({r}, {g}, {b}, 100);
        }}
    """


class MergeTrackIDDialog(QDialog):
    """Dialog asking which tracklet ID a set of merged nodes should keep.

    Shows one button per tracklet ID, bordered in the color that tracklet has in
    the viewer, plus a cancel button. The chosen ID is available as
    :attr:`track_id` after the dialog closes, and is None if the user cancelled.
    """

    def __init__(
        self, track_ids: list[int], times: list[int], node_colormap, parent=None
    ):
        """
        Args:
            track_ids: The tracklet IDs of the nodes that will be merged.
            times: The time points in which this set of tracklet IDs is merged.
            node_colormap: The viewer's node colormap, used to color each
                tracklet ID button.
            parent: The parent widget of the dialog. Defaults to None.
        """

        super().__init__(parent)
        self.setWindowTitle("Merge nodes")
        self.track_id: int | None = None

        if len(times) == 1:
            where = f"time point {times[0]}"
        else:
            where = "time points " + ", ".join(str(time) for time in times)

        layout = QVBoxLayout()
        layout.addWidget(
            QLabel(
                f"The selected nodes in {where} will be merged into one node.\n"
                "Which tracklet ID should the merged node keep?"
            )
        )

        self.track_id_btns: dict[int, QPushButton] = {}
        track_id_layout = QHBoxLayout()
        for track_id in track_ids:
            button = QPushButton(str(track_id))
            button.setStyleSheet(_track_id_button_style(node_colormap.map(track_id)))
            button.clicked.connect(partial(self._select, track_id))
            track_id_layout.addWidget(button)
            self.track_id_btns[track_id] = button
        layout.addLayout(track_id_layout)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)
        layout.addWidget(self.cancel_btn)

        self.setLayout(layout)

    def _select(self, track_id: int) -> None:
        """Store the clicked tracklet ID and close the dialog."""

        self.track_id = track_id
        self.accept()


def select_merge_track_id(
    track_ids: list[int], times: list[int], node_colormap
) -> int | None:
    """
    Ask the user which of the given tracklet IDs the merged node should keep.

    Args:
        track_ids: The tracklet IDs of the nodes that will be merged.
        times: The time points in which this set of tracklet IDs is merged.
        node_colormap: The viewer's node colormap, used to color each tracklet
            ID button.

    Returns:
        The chosen tracklet ID, or None if the user cancelled.
    """

    dialog = MergeTrackIDDialog(track_ids, times, node_colormap)
    dialog.exec_()
    return dialog.track_id
