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

The settings are the user's defaults: read from the user config dir when the session
is made and saved shortly after every change (see proofreading.user_defaults). A
session saves only the values it changed, so two napari windows do not undo each
other's saved changes; a save that fails is said once (defaults_save_failed).
The frames to proofread are not: they belong to the shown tracks (the movie), kept
with the Tracks object and in its geff (see proofreading.geff_meta); the lists and
the histograms show only that window, the scores are computed over the whole movie.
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
    user_defaults,
)
from napari_track_edit.proofreading.geff_meta import (
    get_frame_window,
    parse_frame_window,
    set_frame_window,
)
from napari_track_edit.proofreading.review import ReviewSettings

# How the scores are shown and their default thresholds live without Qt (for the
# command lines and the tuning); re-exported here, where the tabs import them.
from napari_track_edit.proofreading.score_info import (  # noqa: F401
    DEFAULT_DIAMETER,
    DEFAULT_VOXEL_SIZE,
    LIST_KEYS,
    SCORE_INFO,
    SWITCH_NAMES,
    THRESHOLD_RANGE,
    WINDOW_PLACEHOLDER,
    ScoreInfo,
    default_thresholds,
)
from napari_track_edit.proofreading.scores import SCORE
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

#: Wait this long (ms) after the last change of a setting before saving the defaults.
SAVE_DELAY = 500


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
    #: The frames to proofread changed, or other tracks are shown.
    frame_window_changed = Signal()
    #: All settings were replaced (the defaults were reset): show them again.
    defaults_applied = Signal()
    #: The settings could not be saved as the user's defaults (a message; emitted
    #: once until a save succeeds again).
    defaults_save_failed = Signal(str)
    #: Another library of corrected movies was chosen (library_folder).
    library_folder_changed = Signal()
    #: The movies in the library may have changed (e.g. one was added to it), also
    #: when the folder stayed the same (notify_library_changed): read it again.
    library_contents_changed = Signal()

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
        self.thresholds = default_thresholds()
        self.review_settings = ReviewSettings()
        #: The voxel size the user entered last (saved; user_voxel can also come
        #: from a geff's axes, see _update_tracks).
        self.saved_voxel = list(DEFAULT_VOXEL_SIZE)
        #: First and last frame of the shown tracks' nodes (None: no nodes).
        self.movie_frames: tuple[int, int] | None = None
        #: Why the saved defaults could not be used, or None.
        self.defaults_message: str | None = None
        #: The saved defaults as this session read or saved them last (see
        #: user_defaults.flatten): a save writes only the values changed since.
        self._synced: dict | None = None
        #: The last save failed (said once, see defaults_save_failed).
        self._save_failed = False
        #: The library of corrected movies to tune the thresholds from (a folder;
        #: "" for none), kept in the user's defaults.
        self.library_folder = ""
        #: The target of the threshold tuning (user_defaults.TuningTarget), kept in
        #: the user's defaults.
        self.tuning_target = user_defaults.TuningTarget()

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
        # the frames to proofread used last per Tracks object (last_frame_window)
        self._last_windows: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        self._units_tracks = None
        self._followed_tracks = None
        self._worker: FunctionWorker | None = None
        self._stop_event = threading.Event()
        self._rescore_timer = QTimer(self)
        self._rescore_timer.setSingleShot(True)
        self._rescore_timer.setInterval(300)
        self._rescore_timer.timeout.connect(self._rescore)
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(SAVE_DELAY)
        self._save_timer.timeout.connect(self.save_defaults)

        self.load_defaults()
        for signal in (
            self.settings_changed,
            self.thresholds_changed,
            self.review_settings_changed,
        ):
            signal.connect(self._schedule_save)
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
        self.saved_voxel[index] = value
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
                # a typed diameter is kept when the voxel size changes (it belongs
                # to the shown tracks: not saved with the defaults)
                self._diameter_typed = True
            elif name == "diameter_window":
                self._update_diameters()
            self._settings_changed()

    def set_live(self, on: bool) -> None:
        """Score again after each edit (or not); saved with the defaults."""
        if self.live != on:
            self.live = on
            self._schedule_save()
            if on:
                # catch up with edits made while live updates were off
                self.schedule_rescore()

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
        self.set_thresholds({key: value})

    def set_thresholds(self, values: dict[str, float]) -> None:
        """Set several list thresholds at once (like set_threshold; one
        thresholds_changed for all), e.g. the suggestions of the tuning."""
        changed = False
        for key, value in values.items():
            info = SCORE_INFO.get(key)
            if info is None:
                low, high = THRESHOLD_RANGE
                value = float(min(max(value, low), high))
            else:
                value = info.clamp(value)
            if self.thresholds.get(key) != value:
                self.thresholds[key] = value
                changed = True
        if changed:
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

    # ---------------------------------------------------------------- defaults

    def defaults_dict(self) -> dict:
        """The settings saved as the user's defaults (see user_defaults)."""
        return {
            "score_settings": user_defaults.dataclass_to_dict(self.settings),
            "review_settings": user_defaults.dataclass_to_dict(self.review_settings),
            "thresholds": dict(self.thresholds),
            "voxel_size": [float(v) for v in self.saved_voxel],
            "per_frame": bool(self.per_frame),
            "diameter_window": int(self.diameter_window),
            "live": bool(self.live),
            user_defaults.LIBRARY_KEY: str(self.library_folder),
            user_defaults.TARGET_KEY: self.tuning_target.as_dict(),
        }

    def apply_defaults(self, data: dict) -> list[str]:
        """Take the settings from saved defaults: missing or invalid values keep
        the built-in defaults, unknown keys are ignored (see
        user_defaults.settings_from_defaults). Does not score again or emit
        anything (see load_defaults, reset_to_defaults).

        Returns:
            The names of the values that were invalid.
        """
        saved = user_defaults.settings_from_defaults(data)
        self.settings = saved.score_settings
        self.review_settings = saved.review_settings
        self.thresholds = dict(saved.thresholds)
        self.saved_voxel = list(saved.voxel_size)
        self.user_voxel = list(self.saved_voxel)
        self.per_frame = saved.per_frame
        self.live = saved.live
        self.diameter_window = saved.diameter_window
        self.library_folder = saved.library
        self.tuning_target = saved.target
        return saved.invalid

    def load_defaults(self) -> None:
        """Read the user's defaults (on making the session). Never fails: a file that
        cannot be used gives the built-in defaults and defaults_message."""
        data, message = user_defaults.read_user_defaults()
        invalid = self.apply_defaults(data)
        if invalid and message is None:
            message = (
                "Some saved proofreading settings were invalid and are back to their "
                f"defaults: {', '.join(invalid)}."
            )
        self.defaults_message = message
        # a file that could not be used, or with invalid values, is written whole
        # with the next change
        self._synced = None if message else user_defaults.flatten(self.defaults_dict())

    def set_library_folder(self, folder) -> None:
        """Remember the library of corrected movies (a folder; "" for none) in the
        user's defaults (see proofreading.tuning)."""
        folder = "" if not folder else str(folder)
        if folder != self.library_folder:
            self.library_folder = folder
            self.library_folder_changed.emit()
            self._schedule_save()

    def notify_library_changed(self) -> None:
        """Say that the movies in the library changed (e.g. "Add to library" in the
        compare dialog): emits library_contents_changed, also when the folder is the
        one remembered already."""
        if not self._closed:
            self.library_contents_changed.emit()

    def set_tuning_target(self, target: user_defaults.TuningTarget) -> None:
        """Remember the tuning target in the user's defaults."""
        if target != self.tuning_target:
            self.tuning_target = target
            self._schedule_save()

    def save_defaults(self, everything: bool = False) -> bool:
        """Save the settings as the user's defaults now: the values changed since
        they were read or saved last (other values in the file, e.g. saved by
        another napari window, stay), or all of them.

        Returns:
            Whether the file was written (also when nothing changed).
        """
        self._save_timer.stop()
        data = self.defaults_dict()
        current = user_defaults.flatten(data)
        if everything or self._synced is None:
            changed = None
        else:
            changed = [
                key
                for key, value in current.items()
                if key not in self._synced or self._synced[key] != value
            ]
            if not changed and user_defaults.settings_path().is_file():
                return True
        ok = user_defaults.update_user_defaults(data, changed)
        if ok:
            self._synced = current
            self._save_failed = False
        elif not self._save_failed:
            self._save_failed = True
            self.defaults_save_failed.emit(
                "Your proofreading settings could not be saved as your defaults "
                f"(in {user_defaults.settings_path().parent}); they are used until "
                "napari closes."
            )
        return ok

    def _schedule_save(self, *_args) -> None:
        if not self._closed:
            self._save_timer.start()

    def reset_to_defaults(self) -> None:
        """Every setting back to the built-in defaults (and saved so); the frames to
        proofread, the library folder and the tuning target stay. Scores again
        with them if there are scores."""
        library, target = self.library_folder, self.tuning_target
        self.apply_defaults({})
        self.library_folder, self.tuning_target = library, target
        axes_scale = None if self.tracks is None else positions_axes_scale(self.tracks)
        if axes_scale is not None:
            self.user_voxel[-len(axes_scale) :] = list(axes_scale)
        self.diameter = DEFAULT_DIAMETER
        self.measure_diameters()  # the measured median again, if there are sizes
        self.defaults_message = None
        self.defaults_applied.emit()
        self.thresholds_changed.emit()
        self.review_settings_changed.emit()
        self._settings_changed()
        self.save_defaults(everything=True)

    # ---------------------------------------------------------------- frames

    @property
    def frame_window(self) -> tuple[int, int] | None:
        """The frames to proofread of the shown tracks, (first, last) both included;
        None: the whole movie."""
        return get_frame_window(self.tracks)

    def set_frame_window(self, frames: tuple[int, int] | None) -> None:
        """Set the frames to proofread of the shown tracks (None: the whole movie).
        Kept with the tracks and saved in their geff; only the lists change."""
        tracks = self.tracks
        if tracks is None:
            return
        frames = None if frames is None else parse_frame_window(frames)
        old = get_frame_window(tracks)
        if frames == old:
            return
        with contextlib.suppress(TypeError):
            if frames is not None or old is not None:
                self._last_windows[tracks] = frames or old
        set_frame_window(tracks, frames)
        self.frame_window_changed.emit()

    def last_frame_window(self) -> tuple[int, int] | None:
        """The frames to proofread used last for the shown tracks (also after
        "Whole movie" was ticked), or None if they never had any."""
        tracks = self.tracks
        if tracks is None:
            return None
        frames = get_frame_window(tracks)
        if frames is not None:
            return frames
        try:
            return self._last_windows.get(tracks)
        except TypeError:  # not weak-referenceable
            return None

    def frames_outside_movie(self) -> bool:
        """Whether the frames to proofread hold no frame of the shown tracks' nodes
        (the lists are then empty)."""
        frames, movie = self.frame_window, self.movie_frames
        return (
            frames is not None
            and movie is not None
            and (frames[1] < movie[0] or frames[0] > movie[1])
        )

    def window_text(self) -> str:
        """The frames to proofread, for labels."""
        frames = self.frame_window
        if frames is None:
            return "whole movie"
        return f"frames {frames[0]}–{frames[1]}"

    def measure_diameters(self, quiet: bool = True) -> None:
        """Read the nuclei's sizes from the tracks and measure the whole-movie median
        and the per-frame nucleus diameters ("Recompute"; also for other tracks).

        Args:
            quiet: Do not report the result (diameter_message).
        """
        self._sizes = None
        self.movie_frames = None
        tracks = self.tracks
        if tracks is not None and len(tracks.graph_solution.node_ids()) > 0:
            time_key = tracks.features.time_key
            df = tracks.graph_solution.node_attrs(
                attr_keys=[td.DEFAULT_ATTR_KEYS.NODE_ID, time_key]
            )
            times = df[time_key].to_numpy()
            if len(times):
                self.movie_frames = (int(times.min()), int(times.max()))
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
        if (
            self.run_tracks is not None
            and tracks is not self.run_tracks
            and not self.running
        ):
            # the scores belong to the tracks shown before: drop them first, so that
            # the lists are not built again with them for the new window
            self.drop()
            self.message.emit(
                "Other tracks are shown. Press 'Score all links' to score them."
            )
        self.frame_window_changed.emit()

    def _on_tracks_updated(self, *_args) -> None:
        if self._closed:
            return
        self._update_tracks()  # drops the scores of other tracks (not while scoring)
        if self.run_tracks is None or self.tracks is not self.run_tracks:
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
        if self._save_timer.isActive():
            self.save_defaults()  # a change made just before the viewer closed
        self._closed = True
        self._rescore_timer.stop()
        self._stop_event.set()
        with contextlib.suppress(ValueError, KeyError, RuntimeError, TypeError):
            self.tracks_viewer.tracks_updated.disconnect(self._on_tracks_updated)
        self._follow(None)
