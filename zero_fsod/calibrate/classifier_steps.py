"""Second-stage classifier: build crops, train, calibrate accept threshold, eval.

Ported from the adapt workflow. Positive crops come from GT boxes; background
crops from detector false positives that don't overlap any GT. No detector or
VLM is involved beyond the already-cached detections.
"""
import json
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms

from zero_fsod.calibrate.data import CocoSplit
from zero_fsod.boxes import coco_xywh_to_xyxy, match_category_predictions
from zero_fsod.calibrate.image import extract_crop, save_crop
from zero_fsod.calibrate.metrics import compute_metrics
from zero_fsod.calibrate.records import prediction_dict
from zero_fsod.classifier import (
    CropClassificationDataset,
    build_siglip_classifier,
    build_vit_classifier,
)

LOGGER = logging.getLogger(__name__)


def _build_stratified_train_sampler(records: List[Dict[str, Any]], seed: int) -> Optional[WeightedRandomSampler]:
    labels = [int(record["label"]) for record in records]
    label_counts = Counter(labels)
    if len(label_counts) <= 1:
        return None
    sample_weights = torch.as_tensor(
        [1.0 / label_counts[label] for label in labels], dtype=torch.double
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    return WeightedRandomSampler(
        weights=sample_weights, num_samples=len(sample_weights), replacement=True, generator=generator
    )


def _box_overlaps_any_gt(pred_box, gt_boxes, threshold: float = 0.7) -> bool:
    """True if pred_box is heavily contained in any GT or vice versa (drop as bg)."""
    if len(gt_boxes) == 0:
        return False
    pb = np.asarray(pred_box, dtype=np.float32)
    gts = np.asarray(gt_boxes, dtype=np.float32)
    if gts.ndim == 1:
        gts = gts[None, :]
    px1, py1, px2, py2 = pb
    pred_area = max(0.0, (px2 - px1) * (py2 - py1))
    if pred_area <= 0:
        return False
    inter_x1 = np.maximum(gts[:, 0], px1)
    inter_y1 = np.maximum(gts[:, 1], py1)
    inter_x2 = np.minimum(gts[:, 2], px2)
    inter_y2 = np.minimum(gts[:, 3], py2)
    inter = np.clip(inter_x2 - inter_x1, 0, None) * np.clip(inter_y2 - inter_y1, 0, None)
    gt_area = np.clip((gts[:, 2] - gts[:, 0]) * (gts[:, 3] - gts[:, 1]), 1e-6, None)
    smaller = np.minimum(pred_area, gt_area)
    containment = inter / np.clip(smaller, 1e-6, None)
    return bool(np.any(containment >= threshold))


class ClassifierStepsMixin:
    def build_classifier_manifest(
        self,
        split: CocoSplit,
        filtered_results: List[Dict[str, Any]],
        manifest_subdir: str,
    ) -> Tuple[Path, List[Dict[str, Any]]]:
        manifest_dir = self.output_dir / manifest_subdir
        manifest_path = manifest_dir / "manifest.jsonl"
        manifest_dir.mkdir(parents=True, exist_ok=True)

        records = []
        for result in filtered_results:
            image_id = result["image_id"]
            image_info = split.images[image_id]
            image = np.array(Image.open(split.root / image_info.file_name).convert("RGB"))
            prediction = result["prediction"]

            for annotation in split.annotations_by_image.get(image_id, []):
                crop_path = manifest_dir / "positive" / f"{annotation.id}.jpg"
                save_crop(image, coco_xywh_to_xyxy([annotation.bbox])[0].tolist(), crop_path)
                records.append(
                    {
                        "image_id": image_id,
                        "annotation_id": annotation.id,
                        "label": annotation.category_id + 1,
                        "type": "positive",
                        "crop_path": str(crop_path),
                    }
                )

            gt_boxes = coco_xywh_to_xyxy(
                [ann.bbox for ann in split.annotations_by_image.get(image_id, [])]
            )
            for category_id in split.id2label:
                pred_mask = prediction["labels"] == category_id
                _, false_positives, _ = match_category_predictions(
                    prediction["boxes"][pred_mask],
                    prediction["scores"][pred_mask],
                    gt_boxes,
                    self.config.iou_threshold,
                    allow_duplicate=True,
                )
                pred_boxes = prediction["boxes"][pred_mask]
                pred_scores = prediction["scores"][pred_mask]
                false_positives = [
                    fp_idx for fp_idx in false_positives
                    if not _box_overlaps_any_gt(
                        pred_boxes[fp_idx], gt_boxes, self.config.background_containment_threshold
                    )
                ]
                for fp_idx in false_positives:
                    crop_path = manifest_dir / "background" / f"{image_id}_{category_id}_{fp_idx}.jpg"
                    save_crop(image, pred_boxes[fp_idx].tolist(), crop_path)
                    records.append(
                        {
                            "image_id": image_id,
                            "annotation_id": None,
                            "label": 0,
                            "score": float(pred_scores[fp_idx].item()),
                            "type": "background",
                            "crop_path": str(crop_path),
                        }
                    )

        with manifest_path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")
        return manifest_path, records

    def _classifier_model_type(self) -> str:
        return str(getattr(self.config, "classifier_model", "vit"))

    def _build_classifier_model(self, num_classes: int, model_type: str) -> nn.Module:
        if model_type == "vit":
            return build_vit_classifier(num_classes=num_classes)
        elif model_type == "siglip":
            return build_siglip_classifier(
                num_classes=num_classes,
                lora_r=int(getattr(self.config, "classifier_lora_r", 0)),
                lora_alpha=int(getattr(self.config, "classifier_lora_alpha", 16)),
                lora_target=str(getattr(self.config, "classifier_lora_target", "qv")),
                model_name=str(getattr(self.config, "classifier_model_name", "google/siglip2-base-patch16-224")),
            )
        else:
            raise ValueError("invalid model_type")

    @staticmethod
    def _classifier_image_processor(model: nn.Module):
        return getattr(model, "image_processor", None)

    def _forward_classifier(
        self,
        model: nn.Module,
        images: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self._classifier_image_processor(model) is not None:
            outputs = model(pixel_values=images, labels=labels)
        else:
            outputs = model(images)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs
        loss = getattr(outputs, "loss", None)
        return logits, loss

    def train_classifier_model(self, records: List[Dict[str, Any]]) -> Optional[Path]:
        num_classes = len(self.train_split.id2label) + 1
        image_size = self.config.classifier_image_size

        val_fraction = float(getattr(self.config, "classifier_val_fraction", 0.2))
        patience = int(getattr(self.config, "classifier_patience", 3))
        use_val = len(records) >= 20 and val_fraction > 0
        if use_val:
            by_label: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
            for record in records:
                by_label[int(record["label"])].append(record)
            rng = random.Random(int(getattr(self.config, "seed", 42)))
            train_records: List[Dict[str, Any]] = []
            val_records: List[Dict[str, Any]] = []
            for label, items in by_label.items():
                shuffled = list(items)
                rng.shuffle(shuffled)
                n_val = max(1, int(round(len(shuffled) * val_fraction)))
                n_val = min(n_val, max(0, len(shuffled) - 1))
                val_records.extend(shuffled[:n_val])
                train_records.extend(shuffled[n_val:])
            if not val_records:
                use_val = False
        if not use_val:
            train_records = records
            val_records = []

        model_type = self._classifier_model_type()
        model = self._build_classifier_model(num_classes=num_classes, model_type=model_type).to(self.config.device)
        image_processor = self._classifier_image_processor(model)

        train_dataset = CropClassificationDataset(train_records, image_size, image_processor=image_processor)
        train_sampler = _build_stratified_train_sampler(train_records, self.config.seed)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.classifier_batch_size,
            shuffle=train_sampler is None,
            sampler=train_sampler,
            num_workers=4,
        )
        val_loader = None
        if val_records:
            val_dataset = CropClassificationDataset(val_records, image_size, image_processor=image_processor)
            val_loader = DataLoader(
                val_dataset,
                batch_size=max(self.config.classifier_batch_size, 1),
                shuffle=False,
                num_workers=4,
            )

        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=self.config.classifier_lr
        )
        criterion = nn.CrossEntropyLoss()

        best_val_acc = -1.0
        best_state: Optional[Dict[str, torch.Tensor]] = None
        stale_epochs = 0
        train_log: List[Dict[str, Any]] = []
        for epoch in range(self.config.classifier_epochs):
            model.train()
            for images, labels in train_loader:
                images = images.to(self.config.device)
                labels = labels.to(self.config.device)
                optimizer.zero_grad(set_to_none=True)
                logits, loss = self._forward_classifier(model, images, labels=labels)
                if loss is None:
                    loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
            if val_loader is None:
                train_log.append({"epoch": epoch + 1})
                continue
            model.eval()
            correct = total = 0
            with torch.inference_mode():
                for images, labels in val_loader:
                    images = images.to(self.config.device)
                    labels = labels.to(self.config.device)
                    logits, _ = self._forward_classifier(model, images)
                    preds = logits.argmax(dim=-1)
                    correct += int((preds == labels).sum().item())
                    total += labels.numel()
            val_acc = correct / max(total, 1)
            train_log.append({"epoch": epoch + 1, "val_acc": val_acc})
            LOGGER.info("  classifier epoch %d/%d: val_acc=%.3f", epoch + 1, self.config.classifier_epochs, val_acc)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= patience:
                    LOGGER.info(
                        "  early stopping at epoch %d/%d (best val_acc=%.3f, no improvement for %d epochs)",
                        epoch + 1, self.config.classifier_epochs, best_val_acc, patience,
                    )
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
            LOGGER.info("  restored best classifier weights (val_acc=%.3f)", best_val_acc)
        self.state["classifier_train_log"] = train_log
        self.state["classifier_best_val_acc"] = float(best_val_acc) if best_val_acc >= 0 else None

        checkpoint_path = self.output_dir / "classifier_train_dataset" / f"{model_type}_classifier.pt"
        torch.save(
            {"state_dict": model.state_dict(), "num_classes": num_classes, "classifier_model": model_type},
            checkpoint_path,
        )
        return checkpoint_path

    def load_classifier_model(self, checkpoint_path: str) -> nn.Module:
        checkpoint = torch.load(checkpoint_path, map_location=self.config.device)
        num_classes = int(checkpoint["num_classes"])
        model_type = str(checkpoint.get("classifier_model", "vit"))
        model = self._build_classifier_model(num_classes=num_classes, model_type=model_type).to(self.config.device)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        return model

    def classifier_transform(self, model: Optional[nn.Module] = None):
        if model is not None:
            image_processor = self._classifier_image_processor(model)
            if image_processor is not None:
                return image_processor
        return transforms.Compose(
            [
                transforms.Resize((self.config.classifier_image_size, self.config.classifier_image_size)),
                transforms.ToTensor(),
            ]
        )

    def evaluate_classifier_records(self, checkpoint_path: str, records: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not records:
            calibration = self.estimate_classifier_accept_threshold([], [], [])
            return {
                "accuracy": 0.0,
                "num_examples": 0,
                "per_class_accuracy": {},
                "accept_threshold": calibration["threshold"],
                "threshold_metrics": calibration,
            }

        model = self.load_classifier_model(checkpoint_path)
        dataset = CropClassificationDataset(
            records, self.config.classifier_image_size, image_processor=self._classifier_image_processor(model)
        )
        loader = DataLoader(
            dataset,
            batch_size=min(self.config.classifier_batch_size, max(len(dataset), 1)),
            shuffle=False,
            num_workers=4,
        )

        total = correct = 0
        correct_per_class: Dict[int, int] = defaultdict(int)
        total_per_class: Dict[int, int] = defaultdict(int)
        all_labels: List[int] = []
        all_predictions: List[int] = []
        all_scores: List[float] = []
        with torch.inference_mode():
            for images, labels in loader:
                images = images.to(self.config.device)
                labels = labels.to(self.config.device)
                logits, _ = self._forward_classifier(model, images)
                probabilities = torch.softmax(logits, dim=-1)
                predictions = probabilities.argmax(dim=-1)
                scores = probabilities.gather(1, predictions.unsqueeze(1)).squeeze(1)
                matches = predictions == labels
                total += labels.numel()
                correct += int(matches.sum().item())
                for label, matched in zip(labels.tolist(), matches.tolist()):
                    total_per_class[int(label)] += 1
                    if matched:
                        correct_per_class[int(label)] += 1
                all_labels.extend(int(label) for label in labels.tolist())
                all_predictions.extend(int(prediction) for prediction in predictions.tolist())
                all_scores.extend(float(score) for score in scores.tolist())

        per_class_accuracy = {}
        for label, count in sorted(total_per_class.items()):
            class_name = "background" if label == 0 else self.train_split.id2label[label - 1]
            per_class_accuracy[class_name] = correct_per_class[label] / max(count, 1)

        calibration = self.estimate_classifier_accept_threshold(all_labels, all_predictions, all_scores)
        return {
            "accuracy": correct / max(total, 1),
            "num_examples": total,
            "per_class_accuracy": per_class_accuracy,
            "accept_threshold": calibration["threshold"],
            "threshold_metrics": calibration,
        }

    def estimate_classifier_accept_threshold(
        self,
        labels: List[int],
        predictions: List[int],
        scores: List[float],
    ) -> Dict[str, Any]:
        empty = {
            "threshold": 1.0, "f1": 0.0, "precision": 0.0, "recall": 0.0,
            "tp": 0, "fp": 0, "fn": 0, "num_examples": len(labels),
            "num_calibration_examples": 0, "excluded_predicted_background": 0,
            "excluded_object_predicted_background": 0, "excluded_background_predicted_background": 0,
        }
        if not labels:
            return empty

        calibration_examples = [
            (label, prediction, score)
            for label, prediction, score in zip(labels, predictions, scores)
            if prediction != 0
        ]
        excluded_predicted_background = len(labels) - len(calibration_examples)
        excluded_object_predicted_background = sum(
            1 for label, prediction in zip(labels, predictions) if label != 0 and prediction == 0
        )
        excluded_background_predicted_background = sum(
            1 for label, prediction in zip(labels, predictions) if label == 0 and prediction == 0
        )
        meta = {
            "num_examples": len(labels),
            "num_calibration_examples": len(calibration_examples),
            "excluded_predicted_background": excluded_predicted_background,
            "excluded_object_predicted_background": excluded_object_predicted_background,
            "excluded_background_predicted_background": excluded_background_predicted_background,
        }
        if not calibration_examples:
            return {**empty, **meta}

        best = {"threshold": 0.0, "f1": -1.0, "precision": 0.0, "recall": 0.0, "tp": 0, "fp": 0, "fn": 0, **meta}
        calibration_scores = [score for _, _, score in calibration_examples]
        for threshold in sorted(set(calibration_scores + [0.0, 1.0])):
            tp = fp = fn = 0
            for label, prediction, score in calibration_examples:
                accepted = score >= threshold
                if label == 0:
                    pass
                elif accepted and prediction == label:
                    tp += 1
                else:
                    fn += 1
                    if accepted:
                        fp += 1
            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            f1 = 2 * precision * recall / max(precision + recall, 1e-12)
            if f1 > best["f1"]:
                best = {
                    "threshold": float(threshold), "f1": float(f1), "precision": float(precision),
                    "recall": float(recall), "tp": tp, "fp": fp, "fn": fn, **meta,
                }
        return best

    def action_train_classifier(self) -> None:
        LOGGER.info("Action: train_classifier")
        manifest_path, records = self.build_classifier_manifest(
            self.train_split, self.state["train_filtered_detections"], "classifier_train_dataset"
        )
        classifier_path = self.train_classifier_model(records)
        self.state["classifier_train_manifest"] = str(manifest_path)
        self.state["classifier_checkpoint"] = str(classifier_path)

    def action_evaluate_classifier(self):
        LOGGER.info("Action: evaluate_classifier")
        manifest_path, records = self.build_classifier_manifest(
            self.test_split, self.state["test_filtered_detections"], "classifier_eval_dataset"
        )
        metrics = self.evaluate_classifier_records(self.state["classifier_checkpoint"], records)
        self.state["classifier_eval_manifest"] = str(manifest_path)
        self.state["classifier_metrics"] = metrics
        self.state["classifier_accept_threshold"] = metrics["accept_threshold"]
        self.state["classifier_threshold_metrics"] = metrics["threshold_metrics"]

    def action_evaluate_two_stage_detector(self):
        LOGGER.info("Action: evaluate_two_stage_detector")
        model = self.load_classifier_model(self.state["classifier_checkpoint"])
        transform = self.classifier_transform(model)
        classifier_accept_threshold = self.state["classifier_accept_threshold"]
        batch_size = max(int(self.config.classifier_batch_size), 1) * 4
        device = self.config.device

        refined_predictions = []
        targets = []
        for result in self.state["test_filtered_detections"]:
            image_id = result["image_id"]
            image_info = self.test_split.images[image_id]
            prediction = result["prediction"]
            boxes = prediction["boxes"].tolist()
            scores_in = prediction["scores"].tolist()

            if not boxes:
                refined_predictions.append(prediction_dict(
                    torch.zeros((0, 4), dtype=torch.float32),
                    torch.zeros((0,), dtype=torch.long),
                    torch.zeros((0,), dtype=torch.float32),
                ))
                targets.append(result["target"])
                continue

            image = np.array(Image.open(self.test_split.root / image_info.file_name).convert("RGB"))
            crops = [Image.fromarray(extract_crop(image, b).astype(np.uint8)).convert("RGB") for b in boxes]
            if hasattr(transform, "preprocess"):
                tensor = transform(images=crops, return_tensors="pt")["pixel_values"].to(device)
            else:
                tensor = torch.stack([transform(c) for c in crops]).to(device)

            labels_pred: List[int] = []
            scores_pred: List[float] = []
            with torch.inference_mode():
                for i in range(0, tensor.shape[0], batch_size):
                    logits, _ = self._forward_classifier(model, tensor[i:i + batch_size])
                    probs = torch.softmax(logits, dim=-1)
                    top_label = probs.argmax(dim=-1)
                    top_score = probs.gather(1, top_label.unsqueeze(1)).squeeze(1)
                    labels_pred.extend(top_label.tolist())
                    scores_pred.extend(top_score.tolist())

            kept_boxes, kept_labels, kept_scores = [], [], []
            for box, det_score, cls_label, cls_score in zip(boxes, scores_in, labels_pred, scores_pred):
                if cls_label == 0 or cls_score < classifier_accept_threshold:
                    continue
                kept_boxes.append(box)
                kept_labels.append(cls_label - 1)
                kept_scores.append(float(det_score) * float(cls_score))

            refined_predictions.append(prediction_dict(
                torch.tensor(kept_boxes, dtype=torch.float32) if kept_boxes else torch.zeros((0, 4), dtype=torch.float32),
                torch.tensor(kept_labels, dtype=torch.long) if kept_labels else torch.zeros((0,), dtype=torch.long),
                torch.tensor(kept_scores, dtype=torch.float32) if kept_scores else torch.zeros((0,), dtype=torch.float32),
            ))
            targets.append(result["target"])

        self.state["two_stage_metrics"] = compute_metrics(refined_predictions, targets, class_metrics=True)
