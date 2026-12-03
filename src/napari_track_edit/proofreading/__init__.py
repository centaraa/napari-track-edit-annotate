"""Proofreading: find places in a tracking solution that a person should check.

The proofreaders here only read the solution graph (positions, times, links), so they
work for tracks from any tracker. See issues #182 and #228.
"""

from napari_track_edit.proofreading.base import (
    Flag,
    Proofreader,
    ProofreadingStopped,
    run_proofreaders,
)
from napari_track_edit.proofreading.detectors import (
    CloseTracksProofreader,
    JumpProofreader,
)
from napari_track_edit.proofreading.snapshot import TracksSnapshot

__all__ = [
    "CloseTracksProofreader",
    "Flag",
    "JumpProofreader",
    "Proofreader",
    "ProofreadingStopped",
    "TracksSnapshot",
    "run_proofreaders",
]
