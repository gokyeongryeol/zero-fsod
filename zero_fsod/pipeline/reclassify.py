"""CLI: re-classify saved submission .pkl predictions with the local adapt classifier.

This never calls the detector. It loads already-saved predictions under
``<input-root>/<identifier>/<prompt_type>/<shot>_shot/<domain>.pkl``, re-classifies
each box proposal exactly the way the submission tool's
``result_to_instances`` does, and writes new ``.pkl`` files under a separate output
identifier. Only ``classifier.pt`` is loaded onto the GPU, so it is much faster
than re-running detection.

Logic (mirrors detection.result_to_instances):
  - Each stored instance carries the detector score and detected category_id
    (0-based). Proposals below the calibrated per-category threshold pass through
    unchanged.
  - Remaining proposals are re-classified; background (label 0) or below the
    classifier accept_threshold are dropped (mode="drop"), others adopt the
    classifier category. mode="relabel" never drops.
  - batched_nms + topk is re-applied per image because categories may change.
"""
from __future__ import annotations

import argparse
import os
import pickle
import zipfile

from tqdm import tqdm

from zero_fsod.artifacts import resolve_adapt_artifact_path
from zero_fsod.classifier import AdaptClassifier
from zero_fsod.boxes import xyxy_to_xywh
from zero_fsod.imaging import read_image
from zero_fsod.prompts import DEFAULT_THRESHOLD, load_adapt_prompts


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-root", default="data", help="Root with <domain>/<split>/ images.")
    parser.add_argument("--input-root", default="submit", help="Root holding saved predictions.")
    parser.add_argument("--output-root", default=None, help="Output root. Defaults to --input-root.")
    parser.add_argument("--input-identifier", type=str, required=True)
    parser.add_argument(
        "--output-identifier", type=str, default=None,
        help="Defaults to <input-identifier>_reclassified.",
    )
    parser.add_argument("--k", nargs="+", type=int, default=[1, 3, 5, 10])
    parser.add_argument("--domains", nargs="+", default=None)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--prompt-types", nargs="+", choices=["text", "visual"], default=["text", "visual"])
    parser.add_argument("--topk", type=int, default=300)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--text-multimodal-threshold", type=float, default=None)
    parser.add_argument("--adapt-artifact-root", default=None)
    parser.add_argument("--use-adapt-prompts", action="store_true")
    parser.add_argument("--adapt-prompts-json", default=None)
    parser.add_argument("--adapt-classifier-path", default=None)
    parser.add_argument("--adapt-classifier-config", default=None)
    parser.add_argument("--classifier-batch-size", type=int, default=64)
    parser.add_argument("--classifier-device", default=None)
    parser.add_argument("--reclassify-mode", choices=["drop", "relabel"], default="drop")
    parser.add_argument("--no-zip", action="store_true")
    return parser.parse_args()


def detector_thresholds_by_category_id(coco_train, adapt_thresholds_by_name, text_multimodal_threshold):
    def category_threshold(cat_dict):
        if text_multimodal_threshold is not None:
            return float(text_multimodal_threshold)
        return float(adapt_thresholds_by_name.get(cat_dict["name"], DEFAULT_THRESHOLD))

    return {
        int(cat_dict["id"]) - 1: category_threshold(cat_dict)
        for cat_dict in coco_train.cats.values()
        if cat_dict.get("id") != 0
    }


def expected_class_names(coco_train):
    return [
        cat_dict["name"]
        for cat_dict in sorted(coco_train.cats.values(), key=lambda item: int(item["id"]))
        if cat_dict.get("id") != 0
    ]


def reclassify_image_instances(
    instances, image_id, search_image, classifier, detector_thresholds, iou_threshold, topk, mode="drop"
):
    import torch
    from torchvision.ops import batched_nms

    if not instances:
        return []

    kept_boxes, kept_scores, kept_category_ids = [], [], []
    candidate_boxes, candidate_scores, candidate_orig_category_ids = [], [], []

    for inst in instances:
        bbox = inst["bbox"]
        bbox = bbox.tolist() if hasattr(bbox, "tolist") else list(bbox)
        x, y, w, h = (float(v) for v in bbox)
        box_xyxy = [x, y, x + w, y + h]
        category_id = int(inst["category_id"])
        det_score = float(inst["score"])

        threshold = detector_thresholds.get(category_id)
        if threshold is None:
            raise KeyError(f"Missing calibrated detector threshold for category_id {category_id}.")

        if det_score < float(threshold):
            kept_boxes.append(box_xyxy)
            kept_scores.append(det_score)
            kept_category_ids.append(category_id)
            continue

        candidate_boxes.append(box_xyxy)
        candidate_scores.append(det_score)
        candidate_orig_category_ids.append(category_id)

    cls_labels, cls_scores = classifier.predict_boxes(search_image, candidate_boxes)
    for box_xyxy, det_score, orig_category_id, cls_label, cls_score in zip(
        candidate_boxes, candidate_scores, candidate_orig_category_ids, cls_labels, cls_scores
    ):
        if mode == "relabel":
            category_id = orig_category_id if cls_label == 0 else int(cls_label) - 1
        else:
            if cls_label == 0 or cls_score < classifier.accept_threshold:
                continue
            category_id = int(cls_label) - 1
        kept_boxes.append(box_xyxy)
        kept_scores.append(det_score)
        kept_category_ids.append(category_id)

    if not kept_boxes:
        return []

    boxes = torch.tensor(kept_boxes, dtype=torch.float32)
    scores = torch.tensor(kept_scores, dtype=torch.float32)
    category_ids = torch.tensor(kept_category_ids, dtype=torch.long)

    keep_indices = batched_nms(boxes, scores, category_ids, iou_threshold)
    if topk is not None and len(keep_indices) > topk:
        keep_indices = keep_indices[torch.topk(scores[keep_indices], topk).indices]

    out_instances = []
    for index in keep_indices:
        out_instances.append(
            {
                "image_id": image_id,
                "bbox": xyxy_to_xywh(boxes[index]).numpy(),
                "category_id": int(category_ids[index].item()),
                "score": float(scores[index].item()),
            }
        )
    return out_instances


def discover_domains(args, prompt_type, shot):
    if args.domains is not None:
        return args.domains
    src_dir = os.path.join(args.input_root, args.input_identifier, prompt_type, f"{shot}_shot")
    if not os.path.isdir(src_dir):
        return []
    return sorted(
        os.path.splitext(name)[0] for name in os.listdir(src_dir) if name.endswith(".pkl")
    )


def resolve_artifacts(args, data_name, shot):
    adapt_prompts_json = (
        resolve_adapt_artifact_path(
            args.adapt_artifact_root, args.adapt_prompts_json, data_name, shot, "prompts.json"
        )
        if (args.use_adapt_prompts or args.adapt_artifact_root or args.adapt_prompts_json)
        else None
    )
    adapt_classifier_path = resolve_adapt_artifact_path(
        args.adapt_artifact_root, args.adapt_classifier_path, data_name, shot, "classifier.pt"
    )
    adapt_classifier_config = resolve_adapt_artifact_path(
        args.adapt_artifact_root, args.adapt_classifier_config, data_name, shot, "classifier_config.json"
    )
    return adapt_prompts_json, adapt_classifier_path, adapt_classifier_config


def reclassify_domain(args, output_root, prompt_type, shot, data_name, device):
    from pycocotools.coco import COCO

    src_path = os.path.join(
        args.input_root, args.input_identifier, prompt_type, f"{shot}_shot", f"{data_name}.pkl"
    )
    if not os.path.exists(src_path):
        print(f"[skip] missing predictions: {src_path}", flush=True)
        return

    adapt_prompts_json, classifier_path, classifier_config = resolve_artifacts(args, data_name, shot)
    if classifier_path is None or classifier_config is None:
        raise ValueError(
            f"Could not resolve classifier.pt / classifier_config.json for domain {data_name!r}. "
            "Pass --adapt-artifact-root or --adapt-classifier-path/--adapt-classifier-config."
        )

    base_dir = os.path.join(args.base_root, data_name)
    coco_train = COCO(os.path.join(base_dir, "train", f"_annotations_{shot}_shot.coco.json"))
    _, adapt_thresholds_by_name = load_adapt_prompts(adapt_prompts_json)
    detector_thresholds = detector_thresholds_by_category_id(
        coco_train, adapt_thresholds_by_name, args.text_multimodal_threshold
    )

    coco = COCO(os.path.join(base_dir, args.split, "_annotations.coco.json"))
    file_name_by_image_id = {
        img_dict["id"]: img_dict["file_name"] for img_dict in coco.loadImgs(coco.getImgIds())
    }

    classifier = AdaptClassifier(
        classifier_path=classifier_path,
        config_path=classifier_config,
        device="cpu" if device == "cpu" else "cuda",
        batch_size=args.classifier_batch_size,
    )
    if classifier.class_names:
        expected = expected_class_names(coco_train)
        if classifier.class_names != expected:
            raise ValueError(
                "Adapt classifier class_names do not match train categories: "
                f"classifier={classifier.class_names}, train={expected}"
            )

    with open(src_path, "rb") as handle:
        submission = pickle.load(handle)

    out_submission = []
    for entry in tqdm(submission, desc=f"{data_name}/{prompt_type}/{shot}_shot"):
        image_id = entry["image_id"]
        instances = entry["instances"]
        if not instances:
            out_submission.append({"image_id": image_id, "instances": []})
            continue
        search_image = read_image(os.path.join(base_dir, args.split, file_name_by_image_id[image_id]))
        out_submission.append(
            {
                "image_id": image_id,
                "instances": reclassify_image_instances(
                    instances=instances,
                    image_id=image_id,
                    search_image=search_image,
                    classifier=classifier,
                    detector_thresholds=detector_thresholds,
                    iou_threshold=args.iou_threshold,
                    topk=args.topk,
                    mode=args.reclassify_mode,
                ),
            }
        )

    out_dir = os.path.join(output_root, args.output_identifier, prompt_type, f"{shot}_shot")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{data_name}.pkl")
    with open(out_path, "wb") as handle:
        pickle.dump(out_submission, handle)
    print(f"[done] {src_path} -> {out_path}", flush=True)


def create_aggregate_zips(args, output_root):
    for prompt_type in args.prompt_types:
        for shot in args.k:
            aggregate_dir = os.path.join(output_root, args.output_identifier, prompt_type, f"{shot}_shot")
            if not os.path.isdir(aggregate_dir):
                continue
            domains = args.domains or [
                os.path.splitext(name)[0]
                for name in os.listdir(aggregate_dir)
                if name.endswith(".pkl")
            ]
            zip_path = os.path.join(aggregate_dir, "aggregate.zip")
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as handle:
                for data_name in domains:
                    pickle_path = os.path.join(aggregate_dir, f"{data_name}.pkl")
                    if os.path.exists(pickle_path):
                        handle.write(pickle_path, f"{data_name}.pkl")


def validate_args(args):
    if args.classifier_batch_size < 1:
        raise ValueError("--classifier-batch-size must be >= 1")
    if not 0 <= args.iou_threshold <= 1:
        raise ValueError("--iou-threshold must be in [0, 1]")
    if args.text_multimodal_threshold is not None and args.text_multimodal_threshold < 0:
        raise ValueError("--text-multimodal-threshold must be >= 0")
    if args.adapt_artifact_root is None and (
        args.adapt_classifier_path is None or args.adapt_classifier_config is None
    ):
        raise ValueError(
            "Re-classification requires --adapt-artifact-root or both "
            "--adapt-classifier-path and --adapt-classifier-config."
        )
    if args.use_adapt_prompts and args.adapt_prompts_json is None and args.adapt_artifact_root is None:
        raise ValueError("--use-adapt-prompts requires --adapt-artifact-root or --adapt-prompts-json")


def main():
    args = parse_args()
    if args.output_identifier is None:
        args.output_identifier = f"{args.input_identifier}_reclassified"
    output_root = args.output_root or args.input_root
    validate_args(args)

    import torch

    device = args.classifier_device or ("cuda" if torch.cuda.is_available() else "cpu")

    for prompt_type in args.prompt_types:
        for shot in args.k:
            for data_name in discover_domains(args, prompt_type, shot):
                reclassify_domain(args, output_root, prompt_type, shot, data_name, device)

    if not args.no_zip:
        create_aggregate_zips(args, output_root)


if __name__ == "__main__":
    main()
