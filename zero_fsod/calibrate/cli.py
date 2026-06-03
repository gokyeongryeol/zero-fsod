"""CLI: per-domain calibration + second-stage classifier training.

Calls a served detector to calibrate F1-optimal per-class thresholds (on the
calibration split — default ``valid``, no test leakage), augments class prompts
with aliases from ``phrases.json`` (instead of a VLM prompt generator), and
trains a small second-stage classifier. Writes ``prompts.json`` /
``classifier.pt`` / ``classifier_config.json`` into ``--output-dir`` — drop these
under an ``--adapt-artifact-root`` for ``get_submission`` / ``reclassify_submission``.
"""
from __future__ import annotations

import argparse
import logging
import os

from zero_fsod.calibrate.config import CalibrateConfig
from zero_fsod.calibrate.workflow import run_calibrate_workflow


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument("--dataset-dir", required=True, help="COCO dataset dir (train/ + calibration split).")
    parser.add_argument("--output-dir", required=True, help="Where prompts.json / classifier.pt / config are written.")

    # Detector service.
    parser.add_argument("--api-url", default=os.environ.get("ZERO_API_URL", "http://localhost:8080"))
    parser.add_argument("--api-path", default="/invocations")
    parser.add_argument("--healthcheck-path", default="/ping")
    parser.add_argument("--api-timeout", type=float, default=120.0)

    parser.add_argument("--device", default=None, help="Classifier device (default cuda if available, else cpu).")
    parser.add_argument("--train-split-name", default="train")
    parser.add_argument(
        "--calibration-split-name", default="valid",
        help="Split used for threshold calibration + classifier eval. Keep this off the test split.",
    )
    parser.add_argument(
        "--no-prefer-relabeled", dest="prefer_relabeled", action="store_false",
        help="Use raw _annotations.coco.json even when a densified "
             "merged_annotation_fuse.json is present (default: prefer the densified file).",
    )
    parser.set_defaults(prefer_relabeled=True)

    # Detection / calibration.
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--box-threshold", type=float, default=0.03)
    parser.add_argument("--multimodal-threshold", type=float, default=0.03)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--apply-topk", type=int, default=300)
    parser.add_argument("--nested-suppression-threshold", type=float, default=0.85)

    # Prompt aliases.
    parser.add_argument("--phrases-json", default="phrases.json")
    parser.add_argument("--phrases-domain", default="", help="Key into phrases.json. Defaults to basename(dataset-dir).")
    parser.add_argument("--max-aliases-per-category", type=int, default=0, help="0 = use all aliases.")

    # Classifier.
    parser.add_argument("--classifier-model", choices=["vit", "siglip"], default="vit")
    parser.add_argument("--classifier-epochs", type=int, default=3)
    parser.add_argument("--classifier-batch-size", type=int, default=8)
    parser.add_argument("--classifier-lr", type=float, default=3e-4)
    parser.add_argument("--classifier-image-size", type=int, default=224)
    parser.add_argument("--classifier-val-fraction", type=float, default=0.2)
    parser.add_argument("--classifier-patience", type=int, default=3)
    parser.add_argument("--classifier-lora-r", type=int, default=0)
    parser.add_argument("--classifier-lora-alpha", type=int, default=16)
    parser.add_argument("--classifier-lora-target", choices=["qv", "qkv", "qkvo"], default="qv")
    parser.add_argument("--classifier-model-name", default="google/siglip2-base-patch16-224")
    parser.add_argument("--background-containment-threshold", type=float, default=0.7)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    args = parse_args()

    device = args.device
    if device is None:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"

    config = CalibrateConfig(
        zero_api_base_url=args.api_url,
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        device=device,
        zero_api_path=args.api_path,
        zero_api_healthcheck_path=args.healthcheck_path,
        zero_api_timeout=args.api_timeout,
        train_split_name=args.train_split_name,
        calibration_split_name=args.calibration_split_name,
        prefer_relabeled=args.prefer_relabeled,
        seed=args.seed,
        box_threshold=args.box_threshold,
        multimodal_threshold=args.multimodal_threshold,
        iou_threshold=args.iou_threshold,
        apply_topk=args.apply_topk,
        nested_suppression_threshold=args.nested_suppression_threshold,
        phrases_json=args.phrases_json,
        phrases_domain=args.phrases_domain,
        max_aliases_per_category=args.max_aliases_per_category,
        classifier_model=args.classifier_model,
        classifier_epochs=args.classifier_epochs,
        classifier_batch_size=args.classifier_batch_size,
        classifier_lr=args.classifier_lr,
        classifier_image_size=args.classifier_image_size,
        classifier_val_fraction=args.classifier_val_fraction,
        classifier_patience=args.classifier_patience,
        classifier_lora_r=args.classifier_lora_r,
        classifier_lora_alpha=args.classifier_lora_alpha,
        classifier_lora_target=args.classifier_lora_target,
        classifier_model_name=args.classifier_model_name,
        background_containment_threshold=args.background_containment_threshold,
    )
    run_calibrate_workflow(config)


if __name__ == "__main__":
    main()
