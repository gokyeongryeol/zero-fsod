"""Detection + per-class threshold calibration over the detector API.

Ported from the adapt workflow. The detector is called through
``zero_fsod.client.ZeroAPIClient`` (``self.zero_api``); everything else is local.
Thresholds are chosen to maximise per-class F1 on the calibration split.
"""
import logging
from typing import Any, Dict, Iterable, List, Mapping, Optional

import numpy as np
import torch

from zero_fsod.calibrate.data import CocoSplit, convert_ground_truth
from zero_fsod.boxes import match_category_predictions
from zero_fsod.calibrate.metrics import compute_metrics
from zero_fsod.calibrate.prompt_utils import expand_thresholds_for_prompts, flatten_prompts
from zero_fsod.calibrate.records import prediction_dict, target_dict

LOGGER = logging.getLogger(__name__)


def _suppress_nested_boxes(boxes, scores, labels, threshold: float = 0.85):
    """Drop boxes heavily contained inside a higher-scoring box (cross-class)."""
    if boxes.shape[0] <= 1:
        return torch.arange(boxes.shape[0])
    order = torch.argsort(scores, descending=True)
    boxes_s = boxes[order]
    keep_local = []
    areas = (boxes_s[:, 2] - boxes_s[:, 0]).clamp(min=0) * (boxes_s[:, 3] - boxes_s[:, 1]).clamp(min=0)
    for idx in range(boxes_s.shape[0]):
        if not keep_local:
            keep_local.append(idx)
            continue
        kept = torch.tensor(keep_local, dtype=torch.long)
        cand = boxes_s[idx]
        ks = boxes_s[kept]
        inter_x1 = torch.maximum(ks[:, 0], cand[0])
        inter_y1 = torch.maximum(ks[:, 1], cand[1])
        inter_x2 = torch.minimum(ks[:, 2], cand[2])
        inter_y2 = torch.minimum(ks[:, 3], cand[3])
        inter = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)
        smaller = torch.minimum(areas[kept], areas[idx]).clamp(min=1e-6)
        containment = inter / smaller
        if torch.any(containment >= threshold):
            continue
        keep_local.append(idx)
    return order[torch.tensor(keep_local, dtype=torch.long)]


class DetectionStepsMixin:
    def build_queries(
        self,
        prompts_by_category: Mapping[int, List[str]],
        thresholds: Optional[Mapping[int, float]] = None,
    ) -> List[Dict[str, Any]]:
        prompt_thresholds = (
            expand_thresholds_for_prompts(prompts_by_category, thresholds, self.config.multimodal_threshold)
            if thresholds is not None
            else [self.config.multimodal_threshold] * sum(len(v) for v in prompts_by_category.values())
        )
        prompt_texts, _ = flatten_prompts(prompts_by_category)
        queries = []
        for prompt_index, prompt in enumerate(prompt_texts):
            queries.append(
                {
                    "prompts": [
                        {
                            "text": prompt,
                            "box": [],
                            "box_threshold": self.config.box_threshold,
                            "multimodal_threshold": prompt_thresholds[prompt_index],
                        }
                    ]
                }
            )
        return queries

    def run_inference_on_split(
        self,
        split: CocoSplit,
        prompts_by_category: Mapping[int, List[str]],
        thresholds: Optional[Mapping[int, float]],
    ) -> List[Dict[str, Any]]:
        queries = self.build_queries(prompts_by_category, thresholds)
        _, prompt_to_category = flatten_prompts(prompts_by_category)
        remap_table = torch.as_tensor(prompt_to_category, dtype=torch.long)
        results = []
        for image_id in sorted(split.images):
            image_info = split.images[image_id]
            prediction = self.zero_api.predict_image(
                search_image=str(split.root / image_info.file_name),
                queries=queries,
                apply_nms="batched_nms",
                apply_topk=self.config.apply_topk,
                apply_area_filter=None,
                iou_threshold=self.config.iou_threshold,
            )[0]
            pred_boxes_t = torch.as_tensor(prediction["boxes"], dtype=torch.float32)
            raw_labels = torch.as_tensor(prediction["labels"], dtype=torch.long)
            # ZERO returns labels as flat prompt indices (flatten_prompts order);
            # remap them to category_ids so downstream code matches target labels.
            pred_labels_t = remap_table[raw_labels] if raw_labels.numel() > 0 else raw_labels
            pred_scores_t = torch.as_tensor(prediction["scores"], dtype=torch.float32)
            nested_thr = float(getattr(self.config, "nested_suppression_threshold", 0.0))
            if nested_thr > 0:
                keep_idx = _suppress_nested_boxes(pred_boxes_t, pred_scores_t, pred_labels_t, nested_thr)
                pred_boxes_t = pred_boxes_t[keep_idx]
                pred_labels_t = pred_labels_t[keep_idx]
                pred_scores_t = pred_scores_t[keep_idx]
            gt_boxes, gt_labels = convert_ground_truth(split, image_id)
            results.append(
                {
                    "image_id": image_id,
                    "prediction": prediction_dict(pred_boxes_t, pred_labels_t, pred_scores_t),
                    "target": target_dict(gt_boxes, gt_labels),
                }
            )
        return results

    def estimate_thresholds(
        self,
        results: List[Dict[str, Any]],
        category_ids: Iterable[int],
    ) -> Dict[int, float]:
        thresholds: Dict[int, float] = {}
        for category_id in category_ids:
            scores = []
            for result in results:
                labels = result["prediction"]["labels"]
                scores.extend(
                    float(score)
                    for score in result["prediction"]["scores"][labels == category_id].tolist()
                )
            candidate_thresholds = sorted(set(scores))
            if not candidate_thresholds:
                thresholds[category_id] = self.config.multimodal_threshold
                continue
            if len(candidate_thresholds) > 50:
                sample_positions = np.linspace(0, len(candidate_thresholds) - 1, 50, dtype=int)
                candidate_thresholds = [candidate_thresholds[index] for index in sample_positions]

            best_threshold = self.config.multimodal_threshold
            best_f1 = -1.0
            for threshold in candidate_thresholds:
                tp_total = fp_total = fn_total = 0
                for result in results:
                    prediction = result["prediction"]
                    target = result["target"]
                    pred_mask = (prediction["labels"] == category_id) & (prediction["scores"] >= threshold)
                    gt_mask = target["labels"] == category_id
                    matches, fps, fns = match_category_predictions(
                        prediction["boxes"][pred_mask],
                        prediction["scores"][pred_mask],
                        target["boxes"][gt_mask],
                        self.config.iou_threshold,
                    )
                    tp_total += len(matches)
                    fp_total += len(fps)
                    fn_total += len(fns)
                precision = tp_total / max(tp_total + fp_total, 1)
                recall = tp_total / max(tp_total + fn_total, 1)
                f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
                if f1 > best_f1:
                    best_f1 = f1
                    best_threshold = float(threshold)
            thresholds[category_id] = best_threshold
        return thresholds

    def apply_thresholds(
        self,
        results: List[Dict[str, Any]],
        thresholds: Mapping[int, float],
    ) -> List[Dict[str, Any]]:
        filtered = []
        for result in results:
            prediction = result["prediction"]
            keep_mask = torch.zeros_like(prediction["scores"], dtype=torch.bool)
            for category_id, threshold in thresholds.items():
                keep_mask |= (prediction["labels"] == category_id) & (prediction["scores"] >= threshold)
            filtered.append(
                {
                    "image_id": result["image_id"],
                    "prediction": prediction_dict(
                        prediction["boxes"][keep_mask],
                        prediction["labels"][keep_mask],
                        prediction["scores"][keep_mask],
                    ),
                    "target": result["target"],
                }
            )
        return filtered

    def action_run_inference(self):
        LOGGER.info("Action: run_inference")
        thresholds = self.state["thresholds"]
        self.state["train_raw_detections"] = self.run_inference_on_split(
            self.train_split, self.state["prompts"], thresholds
        )
        self.state["test_raw_detections"] = self.run_inference_on_split(
            self.test_split, self.state["prompts"], thresholds
        )

    def action_calibrate_threshold(self):
        LOGGER.info("Action: calibrate_threshold")
        self.state["thresholds"] = self.estimate_thresholds(
            self.state["test_raw_detections"], self.test_split.id2label.keys()
        )
        self.state["train_filtered_detections"] = self.apply_thresholds(
            self.state["train_raw_detections"], self.state["thresholds"]
        )
        self.state["test_filtered_detections"] = self.apply_thresholds(
            self.state["test_raw_detections"], self.state["thresholds"]
        )
        self.state["one_stage_metrics"] = compute_metrics(
            [item["prediction"] for item in self.state["test_filtered_detections"]],
            [item["target"] for item in self.state["test_filtered_detections"]],
            class_metrics=True,
        )

    def action_record_baseline_performance(self):
        LOGGER.info("Action: record_baseline_performance")
        self.state["baseline_one_stage_metrics"] = dict(self.state["one_stage_metrics"])
