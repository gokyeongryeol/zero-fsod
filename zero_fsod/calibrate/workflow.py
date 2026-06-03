"""Reduced calibration + classifier-training workflow (VLM-free).

Two detection rounds (baseline class names, then class names + phrases.json
aliases), F1 threshold calibration each round, then second-stage classifier
training. Writes the three artifacts the submission tools consume.
"""
import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Mapping

import numpy as np
import torch

from zero_fsod.calibrate.classifier_steps import ClassifierStepsMixin
from zero_fsod.calibrate.config import CalibrateConfig
from zero_fsod.calibrate.data import load_coco_split
from zero_fsod.calibrate.detection_steps import DetectionStepsMixin
from zero_fsod.calibrate.metrics import summarize_metrics
from zero_fsod.client import ZeroAPIClient

LOGGER = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _normalize_aliases(values: Any, class_name: str, limit: int) -> List[str]:
    if not isinstance(values, list):
        return []
    aliases: List[str] = []
    seen = {class_name}
    for value in values:
        if not isinstance(value, str):
            continue
        alias = value.strip()
        if not alias or alias in seen:
            continue
        aliases.append(alias)
        seen.add(alias)
        if limit and len(aliases) >= limit:
            break
    return aliases


class CalibrateWorkflow(DetectionStepsMixin, ClassifierStepsMixin):
    STAGES = [
        "run_inference",            # round 1: class names only
        "calibrate_threshold",
        "record_baseline_performance",
        "load_aliases",             # inject phrases.json aliases (replaces VLM prompt-gen)
        "run_inference",            # round 2: class names + aliases
        "calibrate_threshold",
        "train_classifier",
        "evaluate_classifier",
        "evaluate_two_stage_detector",
    ]

    ACTIONS = {
        "run_inference": "action_run_inference",
        "calibrate_threshold": "action_calibrate_threshold",
        "record_baseline_performance": "action_record_baseline_performance",
        "load_aliases": "action_load_aliases",
        "train_classifier": "action_train_classifier",
        "evaluate_classifier": "action_evaluate_classifier",
        "evaluate_two_stage_detector": "action_evaluate_two_stage_detector",
    }

    def __init__(self, config: CalibrateConfig):
        self.config = config
        self.dataset_dir = Path(config.dataset_dir)
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.train_split = load_coco_split(
            self.dataset_dir, config.train_split_name, config.prefer_relabeled
        )
        self.test_split = load_coco_split(
            self.dataset_dir, config.calibration_split_name, config.prefer_relabeled
        )
        if self.train_split.id2label != self.test_split.id2label:
            raise ValueError("train and calibration-split categories must match")

        self.zero_api = ZeroAPIClient(
            base_url=config.zero_api_base_url,
            api_path=config.zero_api_path,
            healthcheck_path=config.zero_api_healthcheck_path,
            timeout=config.zero_api_timeout,
        )
        self.state: Dict[str, Any] = {}
        self.phrases_domain = config.phrases_domain or self.dataset_dir.name

    def initialize_state(self) -> None:
        self.state = {
            "prompts": {cid: [label] for cid, label in self.train_split.id2label.items()},
            "thresholds": None,
            "train_raw_detections": [],
            "test_raw_detections": [],
            "train_filtered_detections": [],
            "test_filtered_detections": [],
            "baseline_one_stage_metrics": {},
            "one_stage_metrics": {},
            "two_stage_metrics": {},
            "classifier_metrics": {},
            "classifier_train_manifest": None,
            "classifier_eval_manifest": None,
            "classifier_checkpoint": None,
            "classifier_accept_threshold": None,
            "classifier_threshold_metrics": {},
        }

    def action_load_aliases(self) -> None:
        """Append per-class aliases from phrases.json (replaces VLM prompt-gen)."""
        LOGGER.info("Action: load_aliases (phrases.json domain=%s)", self.phrases_domain)
        phrases_path = Path(self.config.phrases_json)
        if not phrases_path.is_file():
            raise FileNotFoundError(f"phrases.json not found: {phrases_path}")
        with phrases_path.open("r", encoding="utf-8") as handle:
            phrases = json.load(handle)
        domain_phrases = phrases.get(self.phrases_domain, {})
        if not domain_phrases:
            LOGGER.warning("No phrases for domain %r in %s; keeping class names only",
                           self.phrases_domain, phrases_path)

        limit = int(self.config.max_aliases_per_category)
        total = 0
        for category_id, category_name in self.train_split.id2label.items():
            aliases = _normalize_aliases(domain_phrases.get(category_name, []), category_name, limit)
            if aliases:
                self.state["prompts"][category_id].extend(aliases)
                total += len(aliases)
        LOGGER.info("  added %d aliases across %d categories", total, len(self.train_split.id2label))

    def serialize_category_values(self, values: Mapping[int, Any]) -> Dict[str, Any]:
        return {self.train_split.id2label[cid]: values[cid] for cid in values}

    def execute(self, action: str) -> None:
        method_name = self.ACTIONS.get(action)
        if method_name is None:
            raise ValueError(f"Unknown action: {action}")
        getattr(self, method_name)()

    def save_outputs(self) -> None:
        report = {
            "config": self.config.__dict__,
            "final_metrics": {
                "baseline_one_stage": summarize_metrics(self.state["baseline_one_stage_metrics"], self.test_split.id2label),
                "one_stage": summarize_metrics(self.state["one_stage_metrics"], self.test_split.id2label),
                "two_stage": summarize_metrics(self.state["two_stage_metrics"], self.test_split.id2label),
                "classifier_metrics": self.state["classifier_metrics"],
            },
            "thresholds": self.serialize_category_values(self.state["thresholds"]),
            "prompts": self.serialize_category_values(self.state["prompts"]),
            "classifier_accept_threshold": self.state["classifier_accept_threshold"],
            "classifier_threshold_metrics": self.state["classifier_threshold_metrics"],
            "classifier_checkpoint": self.state["classifier_checkpoint"],
        }
        with (self.output_dir / "calibrate_report.json").open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, default=str)
        self._export_artifacts(report)

    def _export_artifacts(self, report: Dict[str, Any]) -> None:
        """Write prompts.json / classifier.pt / classifier_config.json."""
        prompts_payload = {"prompts": report["prompts"], "thresholds": report["thresholds"]}
        with (self.output_dir / "prompts.json").open("w", encoding="utf-8") as handle:
            json.dump(prompts_payload, handle, indent=2, ensure_ascii=False)

        cls_ckpt_src = report.get("classifier_checkpoint")
        if cls_ckpt_src:
            src = Path(cls_ckpt_src)
            dst = self.output_dir / "classifier.pt"
            if src.exists() and src.resolve() != dst.resolve():
                import shutil
                shutil.copy2(src, dst)

        cls_cfg = {
            "classifier_model": self.config.classifier_model,
            "classifier_model_name": self.config.classifier_model_name,
            "classifier_lora_r": self.config.classifier_lora_r,
            "classifier_lora_alpha": self.config.classifier_lora_alpha,
            "classifier_lora_target": self.config.classifier_lora_target,
            "classifier_image_size": self.config.classifier_image_size,
            "class_names": [self.train_split.id2label[i] for i in sorted(self.train_split.id2label)],
            "accept_threshold": report.get("classifier_accept_threshold"),
        }
        with (self.output_dir / "classifier_config.json").open("w", encoding="utf-8") as handle:
            json.dump(cls_cfg, handle, indent=2, ensure_ascii=False)

    def run(self) -> None:
        set_seed(self.config.seed)
        self.initialize_state()
        LOGGER.info("Running calibrate workflow (%d stages)", len(self.STAGES))
        for action in self.STAGES:
            self.execute(action)
        self.save_outputs()
        LOGGER.info("Artifacts written to %s", self.output_dir)


def run_calibrate_workflow(config: CalibrateConfig) -> None:
    return CalibrateWorkflow(config).run()
