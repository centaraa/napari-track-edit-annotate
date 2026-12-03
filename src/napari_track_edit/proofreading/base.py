"""Common pieces of all proofreaders: the Flag they return and their base class.

A proofreader looks at a tracking solution and returns the places a person should
check, each with a score and a reason in words (see issue #182). Proofreaders only
read the graph, so they work for any tracker that produced the solution.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import ClassVar

from napari_track_edit.proofreading.snapshot import TracksSnapshot

ProgressCallback = Callable[[float], None]
StopCallback = Callable[[], bool]


class ProofreadingStopped(Exception):
    """Raised inside a proofreader when the user stops a run."""


@dataclass(frozen=True)
class Flag:
    """One place in the tracks that a person should check.

    Attributes:
        detector: Name of the proofreader that raised it.
        score: How suspicious it is. 1.0 means just over the detector's threshold,
            higher means more suspicious. Scores of different detectors are on the same
            footing only roughly.
        reason: Short explanation in words, shown to the user.
        nodes: Node ids to select when the user opens the flag.
        focus_node: Node to center the view on.
        time_range: First and last frame the flag is about.
        track_ids: Tracks (tracklets) involved.
        edges: Edges the flag is about, as (source, target), if any.
        anchor_nodes: Nodes that a person's decision about the flag is stored on
            (see proofreading.annotations). Empty means the focus node.
    """

    detector: str
    score: float
    reason: str
    nodes: tuple[int, ...]
    focus_node: int
    time_range: tuple[int, int]
    track_ids: tuple[int, ...]
    edges: tuple[tuple[int, int], ...] = ()
    anchor_nodes: tuple[int, ...] = ()


class Proofreader(ABC):
    """Base class: looks at a snapshot of the tracks and returns flags."""

    name: ClassVar[str] = "Proofreader"

    @abstractmethod
    def run(
        self,
        snapshot: TracksSnapshot,
        progress: ProgressCallback | None = None,
        should_stop: StopCallback | None = None,
    ) -> list[Flag]:
        """Find the places to check.

        Args:
            snapshot: The tracks to check.
            progress: Called now and then with the fraction done (0 to 1).
            should_stop: Called now and then; when it returns True the proofreader
                raises ProofreadingStopped.

        Returns:
            The flags, in no particular order.
        """


def check_stop(should_stop: StopCallback | None) -> None:
    """Raise ProofreadingStopped if the user asked to stop."""
    if should_stop is not None and should_stop():
        raise ProofreadingStopped


def run_proofreaders(
    proofreaders: Sequence[Proofreader],
    snapshot: TracksSnapshot,
    progress: ProgressCallback | None = None,
    should_stop: StopCallback | None = None,
) -> list[Flag]:
    """Run several proofreaders one after the other.

    Returns:
        All flags, most suspicious first.
    """
    flags: list[Flag] = []
    n = max(len(proofreaders), 1)
    for i, proofreader in enumerate(proofreaders):

        def _scaled(fraction: float, i: int = i) -> None:
            if progress is not None:
                progress((i + min(max(fraction, 0.0), 1.0)) / n)

        flags.extend(proofreader.run(snapshot, _scaled, should_stop))
        _scaled(1.0)
    flags.sort(key=lambda flag: flag.score, reverse=True)
    return flags
