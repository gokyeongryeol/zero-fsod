"""Diagnostic detection metrics via pycocotools (no torchmetrics dependency).

``compute_metrics`` runs COCO bbox evaluation on in-memory prediction / target
dicts and returns ``{"map", "map_per_class_dict"}`` in the [0, 1] range —
matching the keys the workflow report expects. These numbers are informational
only; threshold calibration uses its own F1 search, not these.
"""
import contextlib
import io
from typing import Any, Dict, List, Mapping

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def _build_coco_gt(targets: List[Dict[str, torch.Tensor]], category_ids: List[int]) -> COCO:
    images = []
    annotations = []
    ann_id = 1
    for image_id, target in enumerate(targets):
        images.append({"id": image_id})
        boxes = target["boxes"].tolist()
        labels = target["labels"].tolist()
        for box, label in zip(boxes, labels):
            x1, y1, x2, y2 = box
            w, h = x2 - x1, y2 - y1
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": int(label) + 1,
                    "bbox": [x1, y1, w, h],
                    "area": float(max(w * h, 0.0)),
                    "iscrowd": 0,
                }
            )
            ann_id += 1
    coco_gt = COCO()
    coco_gt.dataset = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": c + 1, "name": str(c)} for c in category_ids],
    }
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt.createIndex()
    return coco_gt


def _detections(predictions: List[Dict[str, torch.Tensor]]) -> List[Dict[str, Any]]:
    dets = []
    for image_id, prediction in enumerate(predictions):
        boxes = prediction["boxes"].tolist()
        labels = prediction["labels"].tolist()
        scores = prediction["scores"].tolist()
        for box, label, score in zip(boxes, labels, scores):
            x1, y1, x2, y2 = box
            dets.append(
                {
                    "image_id": image_id,
                    "category_id": int(label) + 1,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": float(score),
                }
            )
    return dets


def _coco_map(coco_gt: COCO, dets: List[Dict[str, Any]], cat_ids: List[int]) -> float:
    if not dets:
        return 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(dets)
        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        coco_eval.params.catIds = cat_ids
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
    value = float(coco_eval.stats[0])
    return value if np.isfinite(value) else 0.0


def compute_metrics(
    predictions: List[Dict[str, torch.Tensor]],
    targets: List[Dict[str, torch.Tensor]],
    class_metrics: bool = True,
) -> Dict[str, Any]:
    category_ids = set()
    for target in targets:
        category_ids.update(int(label) for label in target["labels"].tolist())
    for prediction in predictions:
        category_ids.update(int(label) for label in prediction["labels"].tolist())
    category_ids = sorted(category_ids)

    if not category_ids:
        return {"map": 0.0, "map_per_class_dict": {}}

    coco_gt = _build_coco_gt(targets, category_ids)
    dets = _detections(predictions)

    overall = _coco_map(coco_gt, dets, [c + 1 for c in category_ids])
    metrics: Dict[str, Any] = {"map": overall}

    if class_metrics:
        metrics["map_per_class_dict"] = {
            category_id: _coco_map(coco_gt, dets, [category_id + 1]) for category_id in category_ids
        }
    return metrics


def summarize_metrics(metrics: Mapping[str, Any], id2label: Mapping[int, str]) -> Dict[str, Any]:
    return {
        "map": metrics.get("map", 0.0),
        "map_per_class": {
            id2label[category_id]: ap
            for category_id, ap in metrics.get("map_per_class_dict", {}).items()
            if category_id in id2label
        },
    }
