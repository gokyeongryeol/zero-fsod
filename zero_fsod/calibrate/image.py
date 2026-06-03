"""Crop extraction / saving for classifier training (reuses zero_fsod.imaging)."""
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from zero_fsod.boxes import xyxy_to_xywh
from zero_fsod.imaging import crop_bboxes


def extract_crop(image: np.ndarray, box_xyxy: Sequence[float]) -> np.ndarray:
    crop = crop_bboxes(image, [xyxy_to_xywh(box_xyxy)])[0]
    if crop.size == 0:
        return np.zeros((8, 8, 3), dtype=np.uint8)
    return crop


def save_crop(image: np.ndarray, box_xyxy: Sequence[float], path: Path) -> None:
    crop = extract_crop(image, box_xyxy)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(crop).save(path)
