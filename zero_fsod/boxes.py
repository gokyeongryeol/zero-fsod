"""Pure bounding-box math — the single source for coordinate conversions, IoU
and greedy prediction/GT matching, shared by the top-level pipeline and the
calibration workflow.

Conventions: ``xyxy`` = ``[x1, y1, x2, y2]``, ``xywh`` = ``[x, y, w, h]`` (COCO).
"""
from typing import List, Sequence, Tuple

import torch


def xywh_to_xyxy(box):
    """Single ``[x, y, w, h]`` box → ``[x1, y1, x2, y2]`` (list in, list out)."""
    x, y, w, h = box
    return [x, y, x + w, y + h]


def xyxy_to_xywh(box):
    """``[x1, y1, x2, y2]`` → ``[x, y, w, h]``.

    Tensor in → tensor out (cloned); any other sequence → plain list, so callers
    that need ``.numpy()`` and callers that need a JSON-serialisable list both work.
    """
    if hasattr(box, "detach"):
        box = box.detach()
    if hasattr(box, "clone"):
        xywh = box.clone()
        xywh[2] = box[2] - box[0]
        xywh[3] = box[3] - box[1]
        return xywh
    x1, y1, x2, y2 = box
    return [x1, y1, x2 - x1, y2 - y1]


def coco_xywh_to_xyxy(boxes: Sequence[Sequence[float]]) -> torch.Tensor:
    """Batch of COCO ``[x, y, w, h]`` boxes → ``(N, 4)`` xyxy float tensor."""
    if not boxes:
        return torch.zeros((0, 4), dtype=torch.float32)
    tensor = torch.tensor(boxes, dtype=torch.float32)
    tensor[:, 2] = tensor[:, 0] + tensor[:, 2]
    tensor[:, 3] = tensor[:, 1] + tensor[:, 3]
    return tensor


def compute_iou_matrix(pred_boxes: torch.Tensor, gt_boxes: torch.Tensor) -> torch.Tensor:
    if pred_boxes.numel() == 0 or gt_boxes.numel() == 0:
        return torch.zeros((pred_boxes.shape[0], gt_boxes.shape[0]), dtype=torch.float32)

    x1 = torch.maximum(pred_boxes[:, None, 0], gt_boxes[None, :, 0])
    y1 = torch.maximum(pred_boxes[:, None, 1], gt_boxes[None, :, 1])
    x2 = torch.minimum(pred_boxes[:, None, 2], gt_boxes[None, :, 2])
    y2 = torch.minimum(pred_boxes[:, None, 3], gt_boxes[None, :, 3])

    intersection = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    pred_area = (pred_boxes[:, 2] - pred_boxes[:, 0]).clamp(min=0) * (pred_boxes[:, 3] - pred_boxes[:, 1]).clamp(min=0)
    gt_area = (gt_boxes[:, 2] - gt_boxes[:, 0]).clamp(min=0) * (gt_boxes[:, 3] - gt_boxes[:, 1]).clamp(min=0)
    union = pred_area[:, None] + gt_area[None, :] - intersection
    return intersection / union.clamp_min(1e-12)


def match_category_predictions(
    pred_boxes: torch.Tensor,
    pred_scores: torch.Tensor,
    gt_boxes: torch.Tensor,
    iou_threshold: float,
    allow_duplicate: bool = False,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Greedy score-ordered matching → ``(matches, false_positives, false_negatives)``."""
    if pred_boxes.numel() == 0:
        return [], [], list(range(len(gt_boxes)))
    if gt_boxes.numel() == 0:
        return [], list(range(len(pred_boxes))), []

    order = torch.argsort(pred_scores, descending=True)
    ious = compute_iou_matrix(pred_boxes, gt_boxes)
    matched_gt: set = set()
    matches: List[Tuple[int, int]] = []
    false_positives: List[int] = []

    for pred_idx in order.tolist():
        row = ious[pred_idx]
        best_iou, gt_idx = torch.max(row, dim=0)
        gt_index = int(gt_idx.item())
        if best_iou.item() >= iou_threshold and (allow_duplicate or gt_index not in matched_gt):
            matched_gt.add(gt_index)
            matches.append((pred_idx, gt_index))
        else:
            false_positives.append(pred_idx)

    false_negatives = [index for index in range(len(gt_boxes)) if index not in matched_gt]
    return matches, false_positives, false_negatives
