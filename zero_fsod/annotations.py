"""Annotation-file resolution shared by evaluation and calibration.

A split directory may contain a densified, re-labelled annotation file produced
by an external relabeling pipeline (not part of this repo). When present (and
preferred), it is used in place of the raw COCO annotations — it gives a more
complete ground truth, which matters both for scoring (sparse GT unfairly
penalises dense detectors) and for second-stage classifier training (sparse GT
mislabels real objects as background negatives).
"""
from pathlib import Path

ANNOTATION_FILE = "_annotations.coco.json"
RELABELED_ANNOTATION_FILE = "merged_annotation_fuse.json"


def resolve_annotation_path(split_dir, prefer_relabeled: bool = True) -> Path:
    """Return the annotation path to use for ``split_dir``.

    Prefers ``merged_annotation_fuse.json`` when present and ``prefer_relabeled``
    is set; otherwise falls back to the standard ``_annotations.coco.json``.
    """
    split_dir = Path(split_dir)
    if prefer_relabeled:
        relabeled = split_dir / RELABELED_ANNOTATION_FILE
        if relabeled.is_file():
            return relabeled
    return split_dir / ANNOTATION_FILE
