"""Proofreaders that look for likely tracking errors in the motion of tracks.

Distances are in world coordinates (see TracksSnapshot.positions): µm when the voxel
size is known, pixels otherwise. Distance settings are multiples of the nucleus
diameter in the frame they apply to (TracksSnapshot.diameter_at), because nuclei can
change size a lot over a movie (e.g. they get smaller with each cleavage division).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from napari_track_edit.proofreading.base import (
    Flag,
    ProgressCallback,
    Proofreader,
    StopCallback,
    check_stop,
)
from napari_track_edit.proofreading.snapshot import TracksSnapshot

# Number of tracklets (or frames) between two progress / stop checks.
_CHECK_EVERY = 50
# Smallest distance used in a denominator, so that scores stay finite.
_TINY = 1e-9


def distance_unit(snapshot: TracksSnapshot) -> str:
    """Unit to print distances in: µm when a voxel size is set, else pixels."""
    return "µm" if snapshot.has_scale else "px"


def _report(
    progress: ProgressCallback | None,
    should_stop: StopCallback | None,
    fraction: float,
) -> None:
    check_stop(should_stop)
    if progress is not None:
        progress(fraction)


def _consecutive_runs(times: list[int]) -> list[list[int]]:
    """Split sorted, unique frame numbers into runs of consecutive frames."""
    runs: list[list[int]] = []
    for t in times:
        if runs and t == runs[-1][-1] + 1:
            runs[-1].append(t)
        else:
            runs.append([t])
    return runs


def _merge_runs(runs: list[list[int]], both_exist) -> list[list[int]]:
    """Join runs whose gap holds only frames in which one of the tracks is missing.

    Args:
        runs: Runs of consecutive frames, sorted.
        both_exist: Tells whether both tracks have a node in a frame.
    """
    merged: list[list[int]] = []
    for run in runs:
        if merged and not any(both_exist(t) for t in range(merged[-1][-1] + 1, run[0])):
            merged[-1].extend(run)
        else:
            merged.append(list(run))
    return merged


@dataclass
class JumpProofreader(Proofreader):
    """Flags edges where a track moves much further than it usually does.

    For each edge, the step length per frame is compared with the median step of the
    same track in the ``window`` edges before and after it (the edge itself left out).
    The edge is flagged when its step is more than ``factor`` times that median and
    also longer than ``min_step`` nucleus diameters (of the frame the edge starts in).
    The lower limit keeps slow cells from being flagged for small steps that are only
    large in relative terms.

    Edges at divisions are skipped: daughters always move off the mother's centre.

    Attributes:
        window: Number of edges before and after an edge to take the median over.
        factor: How many times the local median a step must be to be flagged.
        min_step: Steps shorter than this many nucleus diameters per frame are never
            flagged.
        min_reference: Smallest number of neighbouring edges needed for a median.
    """

    name = "Jump"

    window: int = 3
    factor: float = 2.5
    min_step: float = 0.5
    min_reference: int = 2

    def run(
        self,
        snapshot: TracksSnapshot,
        progress: ProgressCallback | None = None,
        should_stop: StopCallback | None = None,
    ) -> list[Flag]:
        unit = distance_unit(snapshot)
        positions = snapshot.positions
        times = snapshot.times
        tracklets = snapshot.tracklets()

        # (row_a, row_b, step, median, threshold, row_back); row_back is the node the
        # track jumps back to in the next frame, or -1
        found: list[tuple[int, int, float, float, float, int]] = []
        for k, rows in enumerate(tracklets.values()):
            if k % _CHECK_EVERY == 0:
                _report(progress, should_stop, k / max(len(tracklets), 1))
            if len(rows) < 2:
                continue
            row_a, row_b = rows[:-1], rows[1:]
            # only steps that are real edges; a tracklet never contains a division
            linked = snapshot.parent_row[row_b] == row_a
            dt = times[row_b] - times[row_a]
            linked &= dt > 0
            step_index = np.flatnonzero(linked)
            if len(step_index) < self.min_reference + 1:
                continue
            steps = (
                np.linalg.norm(
                    positions[row_b[step_index]] - positions[row_a[step_index]], axis=1
                )
                / dt[step_index]
            )

            returns: set[int] = set()  # steps that undo the jump before them
            for j, i in enumerate(step_index):
                if i in returns:
                    continue
                # does the track come back in the next frame? Then the next step only
                # undoes this one: it is left out of the reference (it would raise the
                # median) and reported with this step rather than on its own.
                returns_next = False
                if j + 1 < len(step_index) and step_index[j + 1] == i + 1:
                    there = np.linalg.norm(positions[row_b[i]] - positions[row_a[i]])
                    back = np.linalg.norm(positions[row_b[i + 1]] - positions[row_a[i]])
                    returns_next = bool(back < 0.5 * there)
                after_start = j + 2 if returns_next else j + 1
                reference = np.concatenate(
                    [
                        steps[max(0, j - self.window) : j],
                        steps[after_start : after_start + self.window],
                    ]
                )
                if len(reference) < self.min_reference:
                    continue
                median = float(np.median(reference))
                floor = self.min_step * snapshot.diameter_at(times[row_a[i]])
                threshold = max(self.factor * median, floor, _TINY)
                if steps[j] <= threshold:
                    continue
                row_back = -1
                if returns_next:
                    row_back = int(row_b[i + 1])
                    returns.add(i + 1)
                found.append(
                    (
                        int(row_a[i]),
                        int(row_b[i]),
                        float(steps[j]),
                        median,
                        threshold,
                        row_back,
                    )
                )

        swap_partner = self._find_swaps(snapshot, found)

        flags = []
        for n, (ra, rb, step, median, threshold, row_back) in enumerate(found):
            ta, tb = int(times[ra]), int(times[rb])
            track = int(snapshot.track_ids[ra])
            reason = (
                f"Moves {step:.1f} {unit}/frame between frames {ta} and {tb}; "
                f"the frames around it move {median:.1f} {unit}/frame (median)"
            )
            if median > 0:
                reason += f", {step / median:.1f}×"
            reason += "."
            if n in swap_partner:
                other = found[swap_partner[n]]
                reason += (
                    f" Track {int(snapshot.track_ids[other[0]])} jumps in the same "
                    "frame, and swapping the two links shortens both: possible ID swap."
                )
            elif row_back >= 0:
                reason += (
                    " It jumps back in the next frame: one wrong link or detection?"
                )
            else:
                reason += (
                    " It doesn't come back: the track may go on with another cell."
                )
            node_a, node_b = int(snapshot.node_ids[ra]), int(snapshot.node_ids[rb])
            nodes: tuple[int, ...] = (node_a, node_b)
            edges: tuple[tuple[int, int], ...] = ((node_a, node_b),)
            if row_back >= 0:
                node_c = int(snapshot.node_ids[row_back])
                nodes += (node_c,)
                edges += ((node_b, node_c),)
            flags.append(
                Flag(
                    detector=self.name,
                    score=step / threshold,
                    reason=reason,
                    nodes=nodes,
                    focus_node=node_b,
                    time_range=(ta, int(times[row_back]) if row_back >= 0 else tb),
                    track_ids=(track,),
                    edges=edges,
                    anchor_nodes=(node_b,),
                )
            )
        _report(progress, should_stop, 1.0)
        return flags

    @staticmethod
    def _find_swaps(
        snapshot: TracksSnapshot,
        found: list[tuple[int, int, float, float, float, int]],
    ) -> dict[int, int]:
        """Pair up jumps in the same frames whose links fit better when swapped."""
        positions = snapshot.positions
        by_frames: dict[tuple[int, int], list[int]] = defaultdict(list)
        for n, (ra, rb, *_rest) in enumerate(found):
            by_frames[(int(snapshot.times[ra]), int(snapshot.times[rb]))].append(n)

        partner: dict[int, int] = {}
        for members in by_frames.values():
            for x, n1 in enumerate(members):
                for n2 in members[x + 1 :]:
                    if n1 in partner or n2 in partner:
                        continue
                    a1, b1 = positions[found[n1][0]], positions[found[n1][1]]
                    a2, b2 = positions[found[n2][0]], positions[found[n2][1]]
                    # both links must get shorter when swapped
                    if np.linalg.norm(b2 - a1) < np.linalg.norm(
                        b1 - a1
                    ) and np.linalg.norm(b1 - a2) < np.linalg.norm(b2 - a2):
                        partner[n1] = n2
                        partner[n2] = n1
        return partner


@dataclass
class CloseTracksProofreader(Proofreader):
    """Flags two tracks that come close for a few frames and are apart around it.

    Two tracks are close in a frame when their centres are less than ``close``
    nucleus diameters apart. A run of at least ``min_close_frames`` consecutive close
    frames is flagged when the two tracks are more than ``far`` diameters apart at some
    frame within ``flank_frames`` before the run, and again within ``flank_frames``
    after it. That is where a tracker can swap the two identities. The diameter is the
    one of each frame (TracksSnapshot.diameter_at).

    Sister cells after a division are not flagged by this rule, because they don't
    exist before the run.

    Close frames separated only by frames in which one of the tracks has no node (a
    missed detection, often because touching nuclei were segmented as one) count as
    one run.

    The score compares two ways to continue the tracks' motion before the run to the
    first frame after it: with the links as they are, and with the two tracks swapped.
    It is (error of current links) / (error of swapped links + close distance), so
    it is above 1 when the swapped links fit better by more than the close distance.

    Attributes:
        close: Centre distance, in nucleus diameters, below which two tracks count as
            close.
        far: Centre distance, in nucleus diameters, above which two tracks count as
            apart.
        min_close_frames: Fewest consecutive close frames to flag.
        flank_frames: Number of frames before and after the run to look for the
            tracks being apart.
        duplicate: Closest distance, in nucleus diameters, below which the reason also
            says that this may be one nucleus detected twice. None turns this off.
    """

    name = "Close tracks"

    close: float = 1.0
    far: float = 1.5
    min_close_frames: int = 2
    flank_frames: int = 3
    duplicate: float | None = 0.5

    def run(
        self,
        snapshot: TracksSnapshot,
        progress: ProgressCallback | None = None,
        should_stop: StopCallback | None = None,
    ) -> list[Flag]:
        unit = distance_unit(snapshot)
        positions = snapshot.positions
        track_ids = snapshot.track_ids
        row_at: dict[tuple[int, int], int] = {
            (int(track), int(t)): row
            for row, (track, t) in enumerate(
                zip(track_ids, snapshot.times, strict=True)
            )
        }

        # frames in which each pair of tracks is close
        close: dict[tuple[int, int], set[int]] = defaultdict(set)
        frames = sorted(snapshot.frames().items())
        for k, (t, rows) in enumerate(frames):
            if k % _CHECK_EVERY == 0:
                _report(progress, should_stop, 0.8 * k / max(len(frames), 1))
            if len(rows) < 2:
                continue
            pairs = cKDTree(positions[rows]).query_pairs(
                self.close * snapshot.diameter_at(t), output_type="ndarray"
            )
            for i, j in pairs:
                a, b = int(track_ids[rows[i]]), int(track_ids[rows[j]])
                if a != b:
                    close[(min(a, b), max(a, b))].add(t)

        def dist(a: int, b: int, t: int) -> float:
            return float(
                np.linalg.norm(positions[row_at[a, t]] - positions[row_at[b, t]])
            )

        def both(a: int, b: int, t: int) -> bool:
            return (a, t) in row_at and (b, t) in row_at

        def apart(a: int, b: int, t: int) -> bool:
            return dist(a, b, t) > self.far * snapshot.diameter_at(t)

        flags = []
        for k, ((a, b), close_times) in enumerate(close.items()):
            if k % _CHECK_EVERY == 0:
                _report(progress, should_stop, 0.8 + 0.2 * k / max(len(close), 1))
            for run in _merge_runs(
                _consecutive_runs(sorted(close_times)),
                lambda t, a=a, b=b: both(a, b, t),
            ):
                if len(run) < self.min_close_frames:
                    continue
                t1, t2 = run[0], run[-1]
                before = [t for t in range(t1 - self.flank_frames, t1) if both(a, b, t)]
                after = [
                    t
                    for t in range(t2 + 1, t2 + 1 + self.flank_frames)
                    if both(a, b, t)
                ]
                if not before or not after:
                    continue
                if not any(apart(a, b, t) for t in before):
                    continue
                if not any(apart(a, b, t) for t in after):
                    continue
                flags.append(
                    self._make_flag(snapshot, row_at, a, b, run, before, after, unit)
                )
        _report(progress, should_stop, 1.0)
        return flags

    def _make_flag(
        self,
        snapshot: TracksSnapshot,
        row_at: dict[tuple[int, int], int],
        a: int,
        b: int,
        run: list[int],
        before: list[int],
        after: list[int],
        unit: str,
    ) -> Flag:
        positions = snapshot.positions

        def pos(track: int, t: int) -> np.ndarray:
            return positions[row_at[track, t]]

        def velocity(track: int) -> np.ndarray:
            if len(before) < 2:
                return np.zeros(positions.shape[1])
            return (pos(track, before[-1]) - pos(track, before[0])) / (
                before[-1] - before[0]
            )

        t_in, t_out = before[-1], after[0]
        pred_a = pos(a, t_in) + velocity(a) * (t_out - t_in)
        pred_b = pos(b, t_in) + velocity(b) * (t_out - t_in)
        keep = np.linalg.norm(pred_a - pos(a, t_out)) + np.linalg.norm(
            pred_b - pos(b, t_out)
        )
        swap = np.linalg.norm(pred_a - pos(b, t_out)) + np.linalg.norm(
            pred_b - pos(a, t_out)
        )
        t1, t2 = run[0], run[-1]
        diameter = snapshot.diameter_at(t2)
        close_dist = self.close * diameter
        ratio = float(keep / (swap + close_dist))

        closest = min(float(np.linalg.norm(pos(a, t) - pos(b, t))) for t in run)
        reason = (
            f"Tracks {a} and {b} are within {close_dist:.1f} {unit} ({self.close:g}× "
            f"the nucleus diameter of {diameter:.1f} {unit}) in frames {t1}–{t2} "
            f"(closest {closest:.1f} {unit}), and more than {self.far:g} diameters "
            f"apart within {self.flank_frames} frames before and after."
        )
        reason += (
            f" Continuing their earlier motion, the current links are off by "
            f"{keep:.1f} {unit} and swapped links by {swap:.1f} {unit}"
        )
        reason += ": possible ID swap." if ratio > 1 else "."
        score = ratio
        if self.duplicate is not None and closest < self.duplicate * diameter:
            reason += " Very close: possibly one nucleus detected twice."
            # at most 10, when the two centres coincide
            score = max(score, close_dist / (closest + 0.1 * close_dist))

        nodes = tuple(
            int(snapshot.node_ids[row_at[track, t]])
            for t in range(before[0], after[-1] + 1)
            for track in (a, b)
            if (track, t) in row_at
        )
        return Flag(
            detector=self.name,
            score=score,
            reason=reason,
            nodes=nodes,
            focus_node=int(snapshot.node_ids[row_at[a, t2]]),
            time_range=(t1, t2),
            track_ids=(a, b),
            # the two nodes where the tracks part, where a swap would show
            anchor_nodes=(
                int(snapshot.node_ids[row_at[a, t2]]),
                int(snapshot.node_ids[row_at[b, t2]]),
            ),
        )
