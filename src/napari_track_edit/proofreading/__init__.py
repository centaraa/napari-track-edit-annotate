"""Proofreading: score every link of a tracking solution, and record what a person
finds when reviewing the high-scoring ones.

- snapshot: a read-only copy of the tracks to score in a background thread, the
  units of their positions, and the links' kinds (continuation, division, merge) and
  segments (chains of continuation links).
- scores: one float per link and feature (step, size change, swap score, relative
  step, ambiguity, segment size, division features, skipped frames, and robust
  z-scores against the segment's neighbouring links).
- lifecycle: segments, track starts and ends in mid-movie, segment sizes.
- divisions: division features, frame gaps and short division cascades.
- review: the review lists, high-scoring links grouped per segment (or per
  division, cascade, start/end node).
- problems: what is wrong with a review item, one problem per kind (a long step, a
  size jump, a swap, ...) with its severity against the list thresholds, the inputs
  of its icon in the Proofreading tab, and patterns over consecutive links (a size
  that flickers from frame to frame, a jump out and back).
- storage: the scores as edge attributes and on the links' target nodes, the original
  parent of every node (qc_parent0), and the review annotations (qc_reviewed for
  links; qc_start_reviewed, qc_end_reviewed, qc_node_reviewed for node-level items;
  qc_division_reviewed for a division confirmed as a whole).
- marks: the review annotations set on selected nodes ("Mark the selected nodes":
  starts, ends, one-node segments, divisions), each only where it applies.
- compare: the original tracking against the corrected one, link by link and node
  by node (the ground truth for training), with every feature.
- compare_cli: the comparison from the command line
  (``python -m napari_track_edit.proofreading.compare_cli``).
- geff_meta: the frames to proofread of a movie, kept in its geff's metadata
  (``extra["napari_track_edit"]["proofreading"]``) and with its Tracks object, and
  the geff the tracks were last loaded from or saved to.
- score_info: how each score and list is shown (label, unit, bad side) and its
  default list threshold, without Qt (the tabs, the command lines and the tuning
  share it).
- user_defaults: the user's proofreading settings, kept between sessions as JSON in
  the user config dir (also read by the tuning command line).
- tuning: list thresholds tuned from a library of corrected movies: per list and
  threshold the items per movie, the share of the corrections caught and the
  precision, and a suggested threshold for a target.
- tuning_cli: the library and the tuning from the command line
  (``python -m napari_track_edit.proofreading.tuning_cli``).

Nothing assumes one parent per node: a person can merge two tracks, and a loaded
graph can hold merges.

Only the graph is read, so this works for tracks from any tracker (see #182, #228).
"""

from napari_track_edit.proofreading.review import (
    ReviewItem,
    ReviewSettings,
    review_items,
)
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
    "ReviewSettings",
    "ScoreSettings",
    "ScoringStopped",
    "TracksSnapshot",
    "compute_link_scores",
    "review_items",
]
