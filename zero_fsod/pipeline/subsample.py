"""CLI: subsample a COCO annotation file into representative k-shot files.

Per category, annotation crops are embedded with a DINOv3 backbone and a
k-center-greedy selection keeps the ``k`` most representative exemplars. This is
data preparation only — it never calls the detector.
"""
import argparse
import copy
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, List

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from zero_fsod.imaging import crop_bboxes

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def kcenter_greedy(embeddings: torch.Tensor, k: int) -> List[int]:
    if len(embeddings) == 0:
        return []
    k = min(k, len(embeddings))
    center = int(
        torch.norm(embeddings - embeddings.mean(dim=0, keepdim=True), dim=1).argmin().item()
    )
    centers = [center]
    distances = torch.full((len(embeddings),), float("inf"), dtype=embeddings.dtype)
    for _ in range(1, k):
        current = torch.norm(embeddings - embeddings[centers[-1]], dim=1)
        distances = torch.minimum(distances, current)
        centers.append(int(distances.argmax().item()))
    return centers


class DINOv3CropEmbedder:
    def __init__(self, model_name: str, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).eval().to(self.device)

    def encode(self, crops: list[np.ndarray]) -> torch.Tensor:
        if not crops:
            return torch.zeros((0, 1), dtype=torch.float32)

        images = [Image.fromarray(crop.astype(np.uint8)).convert("RGB") for crop in crops]
        inputs = self.processor(images=images, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            outputs = self.model(**inputs)

        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            embeddings = outputs.pooler_output
        elif hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
            embeddings = outputs.last_hidden_state[:, 0]
        else:
            raise RuntimeError("DINOv3 model did not return pooler_output or last_hidden_state")

        embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return embeddings.detach().cpu()


class RepresentativeAnnotationSubsampler:
    def __init__(self, dino_model_name: str, device: str | None = None):
        self.embedder = DINOv3CropEmbedder(dino_model_name, device=device)

    def build(
        self,
        annotation_file: Path,
        image_root: Path,
        k_values: list[int],
        output_dir: Path | None = None,
    ) -> None:
        k_values = sorted(set(k_values))
        if not k_values:
            raise ValueError("At least one k value must be provided.")
        if any(k <= 0 for k in k_values):
            raise ValueError(f"k values must be positive integers: {k_values}")

        with annotation_file.open("r", encoding="utf-8") as handle:
            coco = json.load(handle)

        records_by_cat = self._build_records_by_category(coco, image_root)
        if not records_by_cat:
            raise ValueError(f"No valid annotation crops could be built from {annotation_file}")

        max_k = max(k_values)
        selected_by_k = self._select_representatives_by_k(records_by_cat, k_values, max_k)
        for k, selected_records in selected_by_k.items():
            output_path = get_output_path(annotation_file, k, output_dir)
            subset = build_coco_subset(coco, selected_records)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with output_path.open("w", encoding="utf-8") as handle:
                json.dump(subset, handle, indent=2)

            logger.info(
                "Saved %s-shot annotation file with %s images and %s annotations to %s",
                k, len(subset["images"]), len(subset["annotations"]), output_path,
            )

    def _build_records_by_category(self, coco: dict[str, Any], image_root: Path):
        images_by_id = {int(image["id"]): image for image in coco["images"]}
        image_cache: dict[int, np.ndarray] = {}
        records_by_cat: dict[int, list[dict[str, Any]]] = defaultdict(list)

        annotations = sorted(coco["annotations"], key=lambda a: int(a.get("id", -1)))
        for annotation in annotations:
            image_id = int(annotation["image_id"])
            image_info = images_by_id.get(image_id)
            if image_info is None:
                logger.warning(
                    "Skipping annotation %s because image %s is missing",
                    annotation.get("id"), annotation.get("image_id"),
                )
                continue

            bbox = annotation.get("bbox")
            if bbox is None:
                logger.warning("Skipping annotation %s because bbox is missing", annotation.get("id"))
                continue

            image = image_cache.get(image_id)
            if image is None:
                image_path = image_root / image_info["file_name"]
                if not image_path.exists():
                    logger.warning(
                        "Skipping annotation %s because image %s was not found",
                        annotation.get("id"), image_path,
                    )
                    continue
                image = np.array(Image.open(image_path).convert("RGB"))
                image_cache[image_id] = image

            crop = crop_bboxes(image, [bbox])[0]
            if crop.size == 0:
                logger.warning("Skipping annotation %s because crop is empty", annotation.get("id"))
                continue

            category_id = int(annotation["category_id"])
            records_by_cat[category_id].append({"annotation": annotation, "crop": crop})

        return dict(records_by_cat)

    def _select_representatives_by_k(self, records_by_cat, k_values, max_k):
        selected_by_k: dict[int, list[dict[str, Any]]] = {k: [] for k in k_values}

        for category_id in sorted(records_by_cat):
            records = records_by_cat[category_id]
            if len(records) < max_k:
                logger.warning(
                    "category_id=%s has only %s valid annotations; larger k values will use all of them",
                    category_id, len(records),
                )
            embeddings = self.embedder.encode([record["crop"] for record in records])
            selected_indices = kcenter_greedy(embeddings, max_k)
            for k in k_values:
                selected_by_k[k].extend(records[index] for index in selected_indices[:k])

        for k, selected_records in selected_by_k.items():
            if not selected_records:
                raise ValueError(f"No representative annotations selected for k={k}")
        return selected_by_k


def get_output_path(annotation_file: Path, k: int, output_dir: Path | None = None) -> Path:
    output_parent = output_dir or annotation_file.parent
    name = annotation_file.name
    if name.endswith(".coco.json"):
        base_name = name[: -len(".coco.json")]
        return output_parent / f"{base_name}_{k}_shot.coco.json"
    suffix = annotation_file.suffix or ".json"
    return output_parent / f"{annotation_file.stem}_{k}_shot{suffix}"


def build_coco_subset(coco: dict[str, Any], selected_records: list[dict[str, Any]]) -> dict[str, Any]:
    selected_annotations = [
        copy.deepcopy(record["annotation"])
        for record in sorted(selected_records, key=lambda r: int(r["annotation"].get("id", -1)))
    ]
    selected_image_ids = {int(a["image_id"]) for a in selected_annotations}
    selected_images = [
        copy.deepcopy(image) for image in coco["images"] if int(image["id"]) in selected_image_ids
    ]

    subset = {}
    for key, value in coco.items():
        if key == "images":
            subset[key] = selected_images
        elif key == "annotations":
            subset[key] = selected_annotations
        else:
            subset[key] = copy.deepcopy(value)
    return subset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Subsample a 10-shot COCO annotation file into representative "
            "category-wise k-shot annotation files."
        )
    )
    parser.add_argument(
        "--annotation_file", required=True,
        help="Path to a COCO annotation JSON file such as train/_annotations.coco.json.",
    )
    parser.add_argument(
        "--image_root", required=True,
        help="Directory containing the source images referenced by the annotation file.",
    )
    parser.add_argument(
        "--output_dir",
        help="Optional output directory. Defaults to the annotation file directory.",
    )
    parser.add_argument(
        "--dino_model_name", default="facebook/dinov3-vitl16-pretrain-lvd1689m",
        help="DINO checkpoint used to embed annotation crops for representative selection.",
    )
    parser.add_argument(
        "--device", default=None,
        help="Device used for DINO embedding. Defaults to cuda when available, otherwise cpu.",
    )
    parser.add_argument(
        "--k", nargs="+", type=int, default=[1, 3, 5, 10],
        help="Number of representative annotations to keep per category.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    builder = RepresentativeAnnotationSubsampler(
        dino_model_name=args.dino_model_name, device=args.device
    )
    builder.build(
        annotation_file=Path(args.annotation_file),
        image_root=Path(args.image_root),
        k_values=args.k,
        output_dir=Path(args.output_dir) if args.output_dir else None,
    )


if __name__ == "__main__":
    main()
