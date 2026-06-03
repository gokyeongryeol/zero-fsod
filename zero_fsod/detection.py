"""Detector inference over the API + conversion of raw detections to instances.

This is the API-based replacement for the old in-process detector pipeline. One
``predict_image`` call is made per prompt type (text / visual); test-time
augmentation runs several calls on transformed images and merges the results in
original-image coordinates. The merged per-prompt-type detections are then
mapped from prompt strings back to category ids and de-duplicated with
``batched_nms`` (re-applied because aliases share a category id).
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from zero_fsod.client import ZeroAPIClient
from zero_fsod.boxes import xyxy_to_xywh
from zero_fsod.tta import (
    hflip_image,
    hflip_prediction_result,
    image_tiles,
    merge_prediction_results,
    rescale_prediction_result,
    resize_image_shortest_edge,
    translate_prediction_result,
)


def _detected_category_id(text: str, label2id: Mapping[str, int]) -> int:
    if text not in label2id:
        raise KeyError(
            f"Predicted prompt {text!r} is missing from train categories. "
            "Add it to the matching category's aliases field in the train annotation "
            "file or pass an adapt prompts.json with the matching category prompts."
        )
    return int(label2id[text]) - 1


def predict_prompt_types(
    client: ZeroAPIClient,
    search_image,
    queries_by_prompt_type: Mapping[str, List[Dict[str, Any]]],
    topk: Optional[int],
    iou_threshold: float,
    apply_area_filter: Optional[float] = None,
    apply_nms: Optional[str] = "batched_nms",
) -> Dict[str, dict]:
    """Run one detector call per prompt type; return ``{prompt_type: result}``."""
    predictions: Dict[str, dict] = {}
    for prompt_type, queries in queries_by_prompt_type.items():
        result = client.predict_image(
            search_image=search_image,
            queries=queries,
            apply_nms=apply_nms,
            apply_topk=topk,
            apply_area_filter=apply_area_filter,
            iou_threshold=iou_threshold,
        )[0]
        predictions[prompt_type] = result
    return predictions


def predict_with_tta(
    client: ZeroAPIClient,
    search_image: np.ndarray,
    queries_by_prompt_type: Mapping[str, List[Dict[str, Any]]],
    topk: Optional[int],
    iou_threshold: float,
    *,
    tile_size: int = 0,
    tile_overlap: float = 0.25,
    tile_topk: Optional[int] = None,
    tile_include_full_image: bool = False,
    tta_hflip: bool = False,
    tta_scales: Optional[Sequence[int]] = None,
) -> Dict[str, dict]:
    """Run inference (optionally tiled / flipped / multi-scale) and merge results.

    Tiling, hflip and multi-scale are mutually layered the same way the original
    pipeline layered them: multi-scale/hflip take precedence over tiling.
    """
    tta_scales = list(tta_scales) if tta_scales else []
    tta_enabled = tta_hflip or bool(tta_scales)
    img_h, img_w = search_image.shape[:2]

    if tta_enabled:
        sizes = tta_scales or [None]
        flipped_image = hflip_image(search_image) if tta_hflip else None
        results: List[Dict[str, dict]] = []
        for shortest in sizes:
            results.append(
                _predict_one_scale(
                    client, search_image, queries_by_prompt_type, topk, iou_threshold, shortest
                )
            )
            if tta_hflip:
                flipped = _predict_one_scale(
                    client, flipped_image, queries_by_prompt_type, topk, iou_threshold, shortest
                )
                results.append(
                    {pt: hflip_prediction_result(r, img_w) for pt, r in flipped.items()}
                )
        return merge_prediction_results(results)

    if tile_size > 0:
        tile_topk = tile_topk or topk
        tile_results: List[Dict[str, dict]] = []
        if tile_include_full_image:
            tile_results.append(
                predict_prompt_types(
                    client, search_image, queries_by_prompt_type, tile_topk, iou_threshold
                )
            )
        for x0, y0, x1, y1 in image_tiles(img_h, img_w, tile_size, tile_overlap):
            tile_image = search_image[y0:y1, x0:x1]
            tile_pred = predict_prompt_types(
                client, tile_image, queries_by_prompt_type, tile_topk, iou_threshold
            )
            tile_results.append(
                {
                    pt: translate_prediction_result(r, x0, y0, img_w, img_h)
                    for pt, r in tile_pred.items()
                }
            )
        return merge_prediction_results(tile_results)

    return predict_prompt_types(
        client, search_image, queries_by_prompt_type, topk, iou_threshold
    )


def _predict_one_scale(client, image, queries_by_prompt_type, topk, iou_threshold, shortest):
    if shortest is None:
        return predict_prompt_types(client, image, queries_by_prompt_type, topk, iou_threshold)
    resized, scale = resize_image_shortest_edge(image, int(shortest))
    pred = predict_prompt_types(client, resized, queries_by_prompt_type, topk, iou_threshold)
    return {pt: rescale_prediction_result(r, scale) for pt, r in pred.items()}


def result_to_instances(
    result: Mapping[str, Any],
    image_id: int,
    label2id: Mapping[str, int],
    iou_threshold: float,
    topk: Optional[int],
    classifier=None,
    search_image: Optional[np.ndarray] = None,
    detector_thresholds_by_category_id: Optional[Mapping[int, float]] = None,
) -> List[Dict[str, Any]]:
    """Turn one image's merged detections into COCO-style instance dicts.

    Prompt strings are mapped to 0-based category ids via ``label2id``. When a
    ``classifier`` is given, proposals at/above the per-category detector
    threshold are re-classified (background / low-confidence dropped); proposals
    below threshold pass through with their detector category. ``batched_nms`` +
    top-k is then re-applied per image because categories may now collide.
    """
    import torch
    from torchvision.ops import batched_nms

    if "boxes" not in result or len(result["boxes"]) == 0:
        return []

    boxes: List[Any] = []
    scores: List[float] = []
    category_ids: List[int] = []

    if classifier is None:
        for box, score, txt in zip(result["boxes"], result["scores"], result["text"]):
            boxes.append(torch.as_tensor(box, dtype=torch.float32))
            scores.append(float(score))
            category_ids.append(_detected_category_id(txt, label2id))
    else:
        if search_image is None:
            raise ValueError("search_image is required when classifier re-classification is enabled.")
        if detector_thresholds_by_category_id is None:
            raise ValueError(
                "detector_thresholds_by_category_id is required when classifier "
                "re-classification is enabled."
            )

        candidate_boxes: List[Any] = []
        candidate_scores: List[float] = []
        for box, det_score, txt in zip(result["boxes"], result["scores"], result["text"]):
            detected_category_id = _detected_category_id(txt, label2id)
            threshold = detector_thresholds_by_category_id.get(detected_category_id)
            if threshold is None:
                raise KeyError(
                    f"Missing calibrated detector threshold for category_id {detected_category_id}."
                )
            det_score = float(det_score)
            box_t = torch.as_tensor(box, dtype=torch.float32)
            if det_score < float(threshold):
                boxes.append(box_t)
                scores.append(det_score)
                category_ids.append(detected_category_id)
                continue
            candidate_boxes.append(box_t)
            candidate_scores.append(det_score)

        cls_labels, cls_scores = classifier.predict_boxes(search_image, candidate_boxes)
        for box_t, det_score, cls_label, cls_score in zip(
            candidate_boxes, candidate_scores, cls_labels, cls_scores
        ):
            if cls_label == 0 or cls_score < classifier.accept_threshold:
                continue
            boxes.append(box_t)
            scores.append(float(det_score))
            category_ids.append(int(cls_label) - 1)

    if not boxes:
        return []

    boxes_t = torch.stack(boxes)
    scores_t = torch.as_tensor(scores, dtype=torch.float32)
    category_ids_t = torch.tensor(category_ids, dtype=torch.long)

    keep_indices = batched_nms(boxes_t, scores_t, category_ids_t, iou_threshold)
    if topk is not None and len(keep_indices) > topk:
        keep_indices = keep_indices[torch.topk(scores_t[keep_indices], topk).indices]

    instances = []
    for index in keep_indices:
        instances.append(
            {
                "image_id": image_id,
                "bbox": xyxy_to_xywh(boxes_t[index]).numpy(),
                "category_id": int(category_ids_t[index].item()),
                "score": float(scores_t[index].item()),
            }
        )
    return instances
