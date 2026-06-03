"""Optional local proposal re-classifier ("adapt" classifier).

This is a small, self-contained image classifier (ViT or SigLIP2 head) trained
to re-label detector proposals. It runs locally (no detector dependency). The
two builder functions are vendored so this package has no cross-repo imports.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset
from torchvision import transforms


def build_vit_classifier(num_classes: int) -> nn.Module:
    """ViT-B/16 with a fresh, trainable classification head (backbone frozen)."""
    from torchvision import models

    model = models.vit_b_16(weights="DEFAULT")
    in_features = model.heads.head.in_features
    model.heads.head = nn.Linear(in_features, num_classes)
    for param in model.parameters():
        param.requires_grad = False
    for param in model.heads.parameters():
        param.requires_grad = True
    return model


def build_siglip_classifier(
    num_classes: int,
    lora_r: int = 0,
    lora_alpha: int = 16,
    lora_target: str = "qv",
    model_name: str = "google/siglip2-base-patch16-224",
) -> nn.Module:
    """Pretrained SigLIP2 + classifier head (head-only, or LoRA when ``lora_r>0``)."""
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    image_processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForImageClassification.from_pretrained(
        model_name, num_labels=num_classes, ignore_mismatched_sizes=True
    )
    model.image_processor = image_processor

    if lora_r > 0:
        from peft import LoraConfig, get_peft_model

        target_map = {
            "qv": ["q_proj", "v_proj"],
            "qkv": ["q_proj", "k_proj", "v_proj"],
            "qkvo": ["q_proj", "k_proj", "v_proj", "out_proj"],
        }
        targets = target_map.get(lora_target, target_map["qv"])
        for p_ in model.parameters():
            p_.requires_grad = True
        proc_backup = image_processor
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            target_modules=targets,
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)
        for name, p_ in model.named_parameters():
            p_.requires_grad = "lora_" in name or "classifier" in name
        model.image_processor = proc_backup
    else:
        for p_ in model.parameters():
            p_.requires_grad = False
        for p_ in model.classifier.parameters():
            p_.requires_grad = True
    return model


class CropClassificationDataset(Dataset):
    """Dataset of cropped proposals for second-stage classifier training.

    Each record is ``{"crop_path": str, "label": int}`` (label 0 = background).
    Uses the backbone's HF ``image_processor`` when provided, else a plain
    resize+to-tensor transform.
    """

    def __init__(self, records: List[Dict[str, Any]], image_size: int, image_processor: Optional[Any] = None):
        self.records = records
        self.image_processor = image_processor
        self.transform = None
        if image_processor is None:
            self.transform = transforms.Compose(
                [transforms.Resize((image_size, image_size)), transforms.ToTensor()]
            )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        record = self.records[index]
        image = Image.open(record["crop_path"]).convert("RGB")
        label = torch.tensor(record["label"], dtype=torch.long)
        if self.image_processor is not None:
            pixel_values = self.image_processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)
            return pixel_values, label
        return self.transform(image), label


class AdaptClassifier:
    """Re-classify cropped detector proposals with a local image classifier.

    ``classifier.pt`` carries ``state_dict``, ``num_classes`` and
    ``classifier_model``; ``classifier_config.json`` carries class names, image
    size and the ``accept_threshold``. Label 0 is background.
    """

    def __init__(self, classifier_path, config_path, device="cuda", batch_size=64):
        import torch
        from torchvision import transforms

        if classifier_path is None or config_path is None:
            raise ValueError(
                "Adapt classifier requires classifier.pt and classifier_config.json paths."
            )

        self.classifier_path = classifier_path
        self.config_path = config_path
        self.device = device
        self.batch_size = max(int(batch_size), 1)

        with open(config_path, "r", encoding="utf-8") as handle:
            self.config = json.load(handle)

        checkpoint = torch.load(classifier_path, map_location="cpu")
        self.class_names = [str(name) for name in self.config.get("class_names", [])]
        num_classes = int(checkpoint.get("num_classes", len(self.class_names) + 1))
        model_type = str(
            checkpoint.get("classifier_model", self.config.get("classifier_model", "vit"))
        )

        if model_type == "siglip":
            self.model = build_siglip_classifier(
                num_classes=num_classes,
                lora_r=int(self.config.get("classifier_lora_r", 0)),
                lora_alpha=int(self.config.get("classifier_lora_alpha", 16)),
                lora_target=str(self.config.get("classifier_lora_target", "qv")),
                model_name=str(
                    self.config.get("classifier_model_name", "google/siglip2-base-patch16-224")
                ),
            )
        elif model_type == "vit":
            self.model = build_vit_classifier(num_classes=num_classes)
        else:
            raise ValueError(f"Unsupported adapt classifier_model: {model_type}")

        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(device)
        self.model.eval()

        self.image_processor = getattr(self.model, "image_processor", None)
        image_size = int(self.config.get("classifier_image_size", 224))
        self.transform = transforms.Compose(
            [transforms.Resize((image_size, image_size)), transforms.ToTensor()]
        )
        accept_threshold = self.config.get("accept_threshold", 0.0)
        self.accept_threshold = 0.0 if accept_threshold is None else float(accept_threshold)

    @staticmethod
    def _to_box_list(boxes):
        result = []
        for box in boxes:
            if hasattr(box, "detach"):
                box = box.detach().cpu().tolist()
            result.append([float(value) for value in box])
        return result

    @staticmethod
    def _crop_image(search_image, box):
        x1, y1, x2, y2 = box
        height, width = search_image.shape[:2]
        x1 = int(max(0, min(width, round(x1))))
        y1 = int(max(0, min(height, round(y1))))
        x2 = int(max(0, min(width, round(x2))))
        y2 = int(max(0, min(height, round(y2))))
        if x2 <= x1 or y2 <= y1:
            return Image.new("RGB", (1, 1))
        return Image.fromarray(search_image[y1:y2, x1:x2].astype(np.uint8)).convert("RGB")

    def predict_boxes(self, search_image, boxes):
        """Return ``(labels, scores)`` for each proposal box (label 0 = background)."""
        import torch

        box_list = self._to_box_list(boxes)
        if not box_list:
            return [], []

        crops = [self._crop_image(search_image, box) for box in box_list]
        labels: List[int] = []
        scores: List[float] = []
        with torch.inference_mode():
            for start in range(0, len(crops), self.batch_size):
                batch = crops[start : start + self.batch_size]
                if self.image_processor is not None:
                    tensor = self.image_processor(
                        images=batch,
                        return_tensors="pt",
                        input_data_format="channels_last",
                    )["pixel_values"].to(self.device)
                    outputs = self.model(pixel_values=tensor)
                else:
                    tensor = torch.stack([self.transform(crop) for crop in batch]).to(self.device)
                    outputs = self.model(tensor)
                logits = outputs.logits if hasattr(outputs, "logits") else outputs
                probs = torch.softmax(logits, dim=-1)
                top_label = probs.argmax(dim=-1)
                top_score = probs.gather(1, top_label.unsqueeze(1)).squeeze(1)
                labels.extend(int(label) for label in top_label.cpu().tolist())
                scores.extend(float(score) for score in top_score.cpu().tolist())
        return labels, scores
