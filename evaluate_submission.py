"""Compatibility shim for the post-processing fusion scripts.

The fusion modules under ``postprocess/`` import ``evaluate_submission`` from the
repo root (``pp_lib.CVPR_ROOT``). The real implementation lives in
:mod:`zero_fsod.pipeline.evaluation`; this re-exports it so those scripts run unchanged.

You can also run it as the evaluation CLI: ``python evaluate_submission.py ...``.
"""
from zero_fsod.pipeline.evaluation import (  # noqa: F401
    RELABELED_ANNOTATION_FILE,
    coco_map,
    evaluate_domain,
    evaluate_submission,
    flatten_predictions,
    load_coco,
    load_submission_members,
    main,
    resolve_annotation_path,
)

if __name__ == "__main__":
    main()
