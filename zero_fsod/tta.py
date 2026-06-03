"""Client-side test-time augmentation: tiling, horizontal flip, multi-scale.

Every augmentation is performed before the API call — the image is cropped /
flipped / resized and the returned boxes are mapped back into original-image
coordinates — so the detector API stays a plain ``predict_image(image, queries)``
call with no augmentation-specific parameters.

A "prediction result" is the per-prompt-type dict returned by the detector for
one image: ``{"boxes": [[x1,y1,x2,y2], ...], "scores": [...], "text": [...]}``.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np


# --------------------------------------------------------------------------- #
# Tiling
# --------------------------------------------------------------------------- #
def tile_starts(length: int, tile_size: int, overlap: float) -> List[int]:
    if tile_size <= 0 or length <= tile_size:
        return [0]
    stride = max(1, int(round(tile_size * (1.0 - overlap))))
    starts = list(range(0, max(length - tile_size, 0) + 1, stride))
    last = length - tile_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def image_tiles(height: int, width: int, tile_size: int, overlap: float):
    if tile_size <= 0 or (height <= tile_size and width <= tile_size):
        return [(0, 0, width, height)]
    return [
        (x0, y0, min(width, x0 + tile_size), min(height, y0 + tile_size))
        for y0 in tile_starts(height, tile_size, overlap)
        for x0 in tile_starts(width, tile_size, overlap)
    ]


def translate_prediction_result(result, x0: int, y0: int, width: int, height: int):
    """Shift tile-local boxes back into the full image and clip to its bounds."""
    boxes, scores, texts = [], [], []
    for box, score, text in zip(
        result.get("boxes", []), result.get("scores", []), result.get("text", [])
    ):
        translated = _as_box_tensor(box)
        translated[0::2] += float(x0)
        translated[1::2] += float(y0)
        translated[0::2].clamp_(0, float(width))
        translated[1::2].clamp_(0, float(height))
        if translated[2] <= translated[0] or translated[3] <= translated[1]:
            continue
        boxes.append(translated)
        scores.append(_as_score(score))
        texts.append(text)
    return {"boxes": boxes, "scores": scores, "text": texts}


# --------------------------------------------------------------------------- #
# Horizontal flip
# --------------------------------------------------------------------------- #
def hflip_image(image: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(image[:, ::-1, :])


def hflip_prediction_result(result, width: int):
    """Mirror predictions made on a horizontally flipped image back to original coords."""
    boxes, scores, texts = [], [], []
    for box, score, text in zip(
        result.get("boxes", []), result.get("scores", []), result.get("text", [])
    ):
        mirrored = _as_box_tensor(box)
        x1 = float(mirrored[0])
        x2 = float(mirrored[2])
        mirrored[0] = float(width) - x2
        mirrored[2] = float(width) - x1
        boxes.append(mirrored)
        scores.append(_as_score(score))
        texts.append(text)
    return {"boxes": boxes, "scores": scores, "text": texts}


# --------------------------------------------------------------------------- #
# Multi-scale (client-side resize, replaces in-processor size override)
# --------------------------------------------------------------------------- #
def resize_image_shortest_edge(
    image: np.ndarray, shortest_edge: int, longest_edge: Optional[int] = None
):
    """Resize so the shortest side is ``shortest_edge`` (capped at ``longest_edge``).

    Returns ``(resized_image, scale)`` where ``scale`` maps original→resized
    coordinates (multiply original by ``scale`` to get resized). The default
    ``longest_edge`` keeps the detector's 1333/800 aspect cap.
    """
    from PIL import Image as PILImage

    height, width = image.shape[:2]
    if longest_edge is None:
        longest_edge = int(round(shortest_edge * 1333.0 / 800.0))

    scale = shortest_edge / float(min(height, width))
    if max(height, width) * scale > longest_edge:
        scale = longest_edge / float(max(height, width))

    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    resized = PILImage.fromarray(image.astype(np.uint8)).resize(
        (new_w, new_h), PILImage.BILINEAR
    )
    # Recompute the realised scale from the rounded sizes for an exact inverse.
    return np.asarray(resized), (new_w / float(width), new_h / float(height))


def rescale_prediction_result(result, scale):
    """Map boxes produced on a resized image back to original coordinates."""
    sx, sy = scale
    boxes, scores, texts = [], [], []
    for box, score, text in zip(
        result.get("boxes", []), result.get("scores", []), result.get("text", [])
    ):
        rescaled = _as_box_tensor(box)
        rescaled[0] = rescaled[0] / sx
        rescaled[2] = rescaled[2] / sx
        rescaled[1] = rescaled[1] / sy
        rescaled[3] = rescaled[3] / sy
        boxes.append(rescaled)
        scores.append(_as_score(score))
        texts.append(text)
    return {"boxes": boxes, "scores": scores, "text": texts}


# --------------------------------------------------------------------------- #
# Merge
# --------------------------------------------------------------------------- #
def merge_prediction_results(results: List[Dict[str, dict]]):
    """Concatenate a list of ``{prompt_type: result}`` dicts by prompt type."""
    merged: Dict[str, dict] = {}
    for result_by_prompt_type in results:
        for prompt_type, result in result_by_prompt_type.items():
            prompt_result = merged.setdefault(
                prompt_type, {"boxes": [], "scores": [], "text": []}
            )
            prompt_result["boxes"].extend(result.get("boxes", []))
            prompt_result["scores"].extend(result.get("scores", []))
            prompt_result["text"].extend(result.get("text", []))
    return merged


def _as_box_tensor(box):
    import torch

    if hasattr(box, "detach"):
        return box.detach().cpu().clone().to(dtype=torch.float32)
    return torch.tensor(box, dtype=torch.float32)


def _as_score(score) -> float:
    return float(score.item() if hasattr(score, "item") else score)
