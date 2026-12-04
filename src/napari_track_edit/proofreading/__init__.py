"""Proofreading: score every link of a tracking solution, and record what a person
finds when reviewing the high-scoring ones.

- snapshot: a read-only copy of the tracks to score in a background thread, and the
  units of their positions.
- scores: one float per link and feature (step, size change, swap score, and their
  robust z-scores against the track's neighbouring links).
- review: the review list, high-scoring links grouped per track.
- storage: the scores as edge attributes and on the links' target nodes, the original
  parent of every node (qc_parent0) as ground truth, and the review annotations.

Only the graph is read, so this works for tracks from any tracker (see #182, #228).
"""

from napari_track_edit.proofreading.review import ReviewItem, review_items
from napari_track_edit.proofreading.scores import (
    FEATURES,
    LinkScores,
    ScoreSettings,
    ScoringStopped,
    compute_link_scores,
)
from napari_track_edit.proofreading.snapshot import TracksSnapshot

__all__ = [
    "FEATURES",
    "LinkScores",
    "ReviewItem",
    "ScoreSettings",
    "ScoringStopped",
    "TracksSnapshot",
    "compute_link_scores",
    "review_items",
]
