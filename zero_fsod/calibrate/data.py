"""COCO split loading for the calibration workflow.

Category ids are remapped to a dense 0-based index (``id2label``), matching the
detector's prompt-index convention. The original COCO ``id`` is assumed to be
1-based with 0 reserved for background.
"""
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

from zero_fsod.annotations import resolve_annotation_path
from zero_fsod.boxes import coco_xywh_to_xyxy


@dataclass
class CocoImage:
    id: int
    file_name: str
    width: int
    height: int


@dataclass
class CocoAnnotation:
    id: int
    image_id: int
    category_id: int
    bbox: List[float]
    area: float


@dataclass
class CocoSplit:
    name: str
    root: Path
    images: Dict[int, CocoImage]
    annotations_by_image: Dict[int, List[CocoAnnotation]]
    categories: List[Dict[str, Any]]
    id2label: Dict[int, str]
    label2id: Dict[str, int]


def load_coco_split(dataset_dir: Path, split_name: str, prefer_relabeled: bool = True) -> CocoSplit:
    split_dir = dataset_dir / split_name
    annotation_file = resolve_annotation_path(split_dir, prefer_relabeled)
    if not annotation_file.exists():
        raise FileNotFoundError(f"Missing annotation file: {annotation_file}")

    with annotation_file.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    raw_categories = sorted(payload["categories"], key=lambda item: int(item["id"]))
    categories = [c for c in raw_categories if c.get("supercategory") not in (None, "none", "")]
    id2label = {idx: category["name"] for idx, category in enumerate(categories)}
    label2id = {name: idx for idx, name in id2label.items()}

    images = {
        int(image["id"]): CocoImage(
            id=int(image["id"]),
            file_name=image["file_name"],
            width=int(image["width"]),
            height=int(image["height"]),
        )
        for image in payload["images"]
    }

    annotations_by_image: Dict[int, List[CocoAnnotation]] = defaultdict(list)
    for annotation in payload["annotations"]:
        coco_annotation = CocoAnnotation(
            id=int(annotation["id"]),
            image_id=int(annotation["image_id"]),
            category_id=int(annotation["category_id"]) - 1,
            bbox=[float(value) for value in annotation["bbox"]],
            area=float(annotation.get("area", annotation["bbox"][2] * annotation["bbox"][3])),
        )
        annotations_by_image[coco_annotation.image_id].append(coco_annotation)

    return CocoSplit(
        name=split_name,
        root=split_dir,
        images=images,
        annotations_by_image=dict(annotations_by_image),
        categories=categories,
        id2label=id2label,
        label2id=label2id,
    )


def convert_ground_truth(split: CocoSplit, image_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    annotations = split.annotations_by_image.get(image_id, [])
    boxes = coco_xywh_to_xyxy([annotation.bbox for annotation in annotations])
    labels = torch.tensor([annotation.category_id for annotation in annotations], dtype=torch.long)
    return boxes, labels
