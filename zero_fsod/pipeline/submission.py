"""CLI: generate few-shot detection submissions by calling the detector API.

For each domain / shot / prompt type, build the prompt queries from the k-shot
train annotations, run the detector over every image of the chosen split (via
the HTTP API, fanned out across threads), turn the detections into COCO instances
and write ``<output-root>/<identifier>/<prompt_type>/<k>_shot/<domain>.pkl`` plus
an ``aggregate.zip``.

The detector is reached only over HTTP — there are no local detector weights.
The optional ``--use-adapt-classifier`` re-classifier is a small *local* model
(loaded on ``--classifier-device``); it does not touch the detector.

Test-time augmentation (``--tile-size`` / ``--tta-hflip`` / ``--tta-scales``) is
performed client-side: the image is tiled / flipped / resized before the API call
and the boxes are mapped back into original-image coordinates.
"""
from __future__ import annotations

import argparse
import os
import pickle
import zipfile

from tqdm import tqdm

from zero_fsod.artifacts import resolve_adapt_artifact_path
from zero_fsod.detection import predict_with_tta, result_to_instances
from zero_fsod.imaging import read_image
from zero_fsod.parallel import ThreadLocalClients, thread_map
from zero_fsod.prompts import (
    DEFAULT_THRESHOLD,
    build_label2id,
    build_text_queries,
    build_visual_queries,
    load_adapt_prompts,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-root", default="data")
    parser.add_argument("--output-root", default="submit")

    # Detector service.
    parser.add_argument(
        "--api-url", default=os.environ.get("ZERO_API_URL", "http://localhost:8080"),
        help="Base URL of the served detector (litserve). Default $ZERO_API_URL or localhost:8080.",
    )
    parser.add_argument("--api-path", default="/invocations")
    parser.add_argument("--healthcheck-path", default="/ping")
    parser.add_argument("--api-timeout", type=float, default=120.0)
    parser.add_argument(
        "--domain-api-url-template", default=None,
        help=(
            "Per-domain detector URL template. Supports {domain}, {data_name}, "
            "{identifier}, {shot}, {k}. Use this when a different checkpoint is served "
            "per domain (one server per checkpoint). Overrides --api-url per domain."
        ),
    )
    parser.add_argument(
        "--num-workers", type=int, default=8,
        help="Concurrent API requests (threads). The server handles batching.",
    )

    parser.add_argument("--identifier", type=str, required=True)
    parser.add_argument("--k", nargs="+", type=int, default=[1, 3, 5, 10])
    parser.add_argument(
        "--domains", nargs="+", default=None,
        help="Domain directory names to run. Defaults to every domain under --base-root.",
    )
    parser.add_argument(
        "--split", type=str, default="test",
        help="Dataset split to run inference on. Defaults to test.",
    )
    parser.add_argument(
        "--prompt-types", nargs="+", choices=["text", "visual"], default=["text", "visual"],
    )
    parser.add_argument("--topk", type=int, default=300)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--text-box-threshold", type=float, default=None)
    parser.add_argument("--text-multimodal-threshold", type=float, default=None)
    parser.add_argument("--visual-box-threshold", type=float, default=None)
    parser.add_argument("--visual-multimodal-threshold", type=float, default=None)

    # Test-time augmentation (all client-side).
    parser.add_argument("--tile-size", type=int, default=0)
    parser.add_argument("--tile-overlap", type=float, default=0.25)
    parser.add_argument("--tile-topk", type=int, default=None)
    parser.add_argument("--tile-include-full-image", action="store_true")
    parser.add_argument("--tta-hflip", action="store_true")
    parser.add_argument(
        "--tta-scales", type=int, nargs="+", default=None,
        help=(
            "Multi-scale TTA: shortest-edge sizes (e.g. 640 800 1024). The image is "
            "resized client-side and boxes are rescaled back. The longest edge keeps "
            "the 1333/800 aspect cap."
        ),
    )

    # Optional local adapt re-classifier / calibrated prompts.
    parser.add_argument("--adapt-artifact-root", default=None)
    parser.add_argument("--use-adapt-prompts", action="store_true")
    parser.add_argument("--adapt-prompts-json", default=None)
    parser.add_argument("--use-adapt-classifier", action="store_true")
    parser.add_argument("--adapt-classifier-path", default=None)
    parser.add_argument("--adapt-classifier-config", default=None)
    parser.add_argument("--classifier-batch-size", type=int, default=64)
    parser.add_argument(
        "--classifier-device", default=None,
        help="Device for the local re-classifier (default cuda if available, else cpu).",
    )
    return parser.parse_args()


def get_data_names(args):
    if args.domains is not None:
        return args.domains
    return [
        name for name in os.listdir(args.base_root)
        if os.path.isdir(os.path.join(args.base_root, name))
    ]


def resolve_domain_url(args, data_name, shot):
    if args.domain_api_url_template is None:
        return args.api_url
    return args.domain_api_url_template.format(
        domain=data_name, data_name=data_name, identifier=args.identifier, shot=shot, k=shot,
    )


def category_threshold_fn(args, adapt_thresholds_by_name):
    def threshold_for_category(cat_dict):
        if args.text_multimodal_threshold is not None:
            return float(args.text_multimodal_threshold)
        return adapt_thresholds_by_name.get(cat_dict["name"], DEFAULT_THRESHOLD)

    return threshold_for_category


def build_queries_by_prompt_type(args, coco_train, base_dir, adapt_prompts_by_name, adapt_thresholds_by_name):
    queries = {}
    if "text" in args.prompt_types:
        text_box = DEFAULT_THRESHOLD if args.text_box_threshold is None else float(args.text_box_threshold)
        queries["text"] = build_text_queries(
            coco_train,
            box_threshold=text_box,
            threshold_for_category=category_threshold_fn(args, adapt_thresholds_by_name),
            extra_prompts_by_name=adapt_prompts_by_name if args.use_adapt_prompts else None,
        )
    if "visual" in args.prompt_types:
        visual_box = DEFAULT_THRESHOLD if args.visual_box_threshold is None else float(args.visual_box_threshold)
        visual_mm = DEFAULT_THRESHOLD if args.visual_multimodal_threshold is None else float(args.visual_multimodal_threshold)
        queries["visual"] = build_visual_queries(
            coco_train,
            train_image_dir=os.path.join(base_dir, "train"),
            box_threshold=visual_box,
            multimodal_threshold=visual_mm,
        )
    return queries


def detector_thresholds_by_category_id(args, coco_train, adapt_thresholds_by_name):
    threshold_for_category = category_threshold_fn(args, adapt_thresholds_by_name)
    return {
        int(cat_dict["id"]) - 1: float(threshold_for_category(cat_dict))
        for cat_dict in coco_train.cats.values()
        if cat_dict.get("id") != 0
    }


def load_classifier(args):
    if not args.use_adapt_classifier:
        return None, None
    import torch
    from zero_fsod.classifier import AdaptClassifier

    device = args.classifier_device or ("cuda" if torch.cuda.is_available() else "cpu")
    return AdaptClassifier, device


def run_domain_shot(args, clients, data_name, shot):
    from pycocotools.coco import COCO

    base_dir = os.path.join(args.base_root, data_name)
    train_json = os.path.join(base_dir, "train", f"_annotations_{shot}_shot.coco.json")
    coco_train = COCO(train_json)
    gt_json = os.path.join(base_dir, args.split, "_annotations.coco.json")
    coco = COCO(gt_json)
    img_ids = coco.getImgIds()

    adapt_prompts_json = (
        resolve_adapt_artifact_path(
            args.adapt_artifact_root, args.adapt_prompts_json, data_name, shot, "prompts.json"
        )
        if (args.use_adapt_prompts or args.use_adapt_classifier)
        else None
    )
    adapt_prompts_by_name, adapt_thresholds_by_name = load_adapt_prompts(adapt_prompts_json)

    queries_by_prompt_type = build_queries_by_prompt_type(
        args, coco_train, base_dir, adapt_prompts_by_name, adapt_thresholds_by_name
    )
    extra_aliases = adapt_prompts_by_name if args.use_adapt_prompts else {}
    label2id = build_label2id(coco_train, extra_aliases)

    # Optional local re-classifier.
    classifier = None
    detector_thresholds = None
    if args.use_adapt_classifier:
        from zero_fsod.classifier import AdaptClassifier
        import torch

        classifier_device = args.classifier_device or ("cuda" if torch.cuda.is_available() else "cpu")
        classifier_path = resolve_adapt_artifact_path(
            args.adapt_artifact_root, args.adapt_classifier_path, data_name, shot, "classifier.pt"
        )
        classifier_config = resolve_adapt_artifact_path(
            args.adapt_artifact_root, args.adapt_classifier_config, data_name, shot, "classifier_config.json"
        )
        classifier = AdaptClassifier(
            classifier_path=classifier_path,
            config_path=classifier_config,
            device="cpu" if classifier_device == "cpu" else "cuda",
            batch_size=args.classifier_batch_size,
        )
        if classifier.class_names:
            expected = [
                cat_dict["name"]
                for cat_dict in sorted(coco_train.cats.values(), key=lambda c: int(c["id"]))
                if cat_dict.get("id") != 0
            ]
            if classifier.class_names != expected:
                raise ValueError(
                    "Adapt classifier class_names do not match train categories: "
                    f"classifier={classifier.class_names}, train={expected}"
                )
        detector_thresholds = detector_thresholds_by_category_id(args, coco_train, adapt_thresholds_by_name)

    # Phase 1: detection over the API (threaded).
    def detect(img_dict):
        img_id = img_dict["id"]
        path = os.path.join(base_dir, args.split, img_dict["file_name"])
        search_image = read_image(path)
        merged = predict_with_tta(
            clients.get(),
            search_image,
            queries_by_prompt_type,
            topk=args.topk,
            iou_threshold=args.iou_threshold,
            tile_size=args.tile_size,
            tile_overlap=args.tile_overlap,
            tile_topk=args.tile_topk,
            tile_include_full_image=args.tile_include_full_image,
            tta_hflip=args.tta_hflip,
            tta_scales=args.tta_scales,
        )
        return img_id, path, merged

    detections = thread_map(
        detect,
        coco.loadImgs(img_ids),
        num_workers=args.num_workers,
        desc=f"{data_name}/{shot}_shot/{args.split}",
    )

    # Phase 2: detections -> instances (+ optional local classifier on GPU).
    merged_by_prediction_name = {
        f"{args.identifier}/{prompt_type}/{shot}_shot": {} for prompt_type in args.prompt_types
    }
    for img_id, path, merged in tqdm(detections, desc=f"{data_name}/{shot}_shot/instances"):
        search_image = read_image(path) if classifier is not None else None
        for prompt_type, result in merged.items():
            prediction_name = f"{args.identifier}/{prompt_type}/{shot}_shot"
            merged_by_prediction_name[prediction_name][img_id] = result_to_instances(
                result=result,
                image_id=img_id,
                label2id=label2id,
                iou_threshold=args.iou_threshold,
                topk=args.topk,
                classifier=classifier,
                search_image=search_image,
                detector_thresholds_by_category_id=detector_thresholds,
            )

    for prediction_name, image_map in merged_by_prediction_name.items():
        submission = [
            {"image_id": img_id, "instances": image_map.get(img_id, [])} for img_id in img_ids
        ]
        out_dir = os.path.join(args.output_root, prediction_name)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"{data_name}.pkl"), "wb") as handle:
            pickle.dump(submission, handle)


def create_aggregate_zips(args):
    data_names = get_data_names(args)
    for prompt_type in args.prompt_types:
        for shot in args.k:
            aggregate_dir = os.path.join(
                args.output_root, args.identifier, prompt_type, f"{shot}_shot"
            )
            zip_path = os.path.join(aggregate_dir, "aggregate.zip")
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as handle:
                for data_name in data_names:
                    pickle_path = os.path.join(aggregate_dir, f"{data_name}.pkl")
                    handle.write(pickle_path, f"{data_name}.pkl")


def validate_args(args):
    if args.num_workers < 1:
        raise ValueError("--num-workers must be >= 1")
    if args.classifier_batch_size < 1:
        raise ValueError("--classifier-batch-size must be >= 1")
    if args.tile_size < 0:
        raise ValueError("--tile-size must be >= 0")
    if not 0 <= args.tile_overlap < 1:
        raise ValueError("--tile-overlap must be in [0, 1)")
    if args.tile_topk is not None and args.tile_topk < 1:
        raise ValueError("--tile-topk must be >= 1")
    for name in (
        "text_box_threshold", "text_multimodal_threshold",
        "visual_box_threshold", "visual_multimodal_threshold",
    ):
        value = getattr(args, name)
        if value is not None and value < 0:
            raise ValueError(f"--{name.replace('_', '-')} must be >= 0")
    if args.use_adapt_prompts and args.adapt_prompts_json is None and args.adapt_artifact_root is None:
        raise ValueError("--use-adapt-prompts requires --adapt-artifact-root or --adapt-prompts-json")
    if args.use_adapt_classifier and args.adapt_prompts_json is None and args.adapt_artifact_root is None:
        raise ValueError(
            "--use-adapt-classifier requires --adapt-artifact-root or --adapt-prompts-json "
            "for calibrated thresholds"
        )
    if args.use_adapt_classifier and (
        args.adapt_artifact_root is None
        and (args.adapt_classifier_path is None or args.adapt_classifier_config is None)
    ):
        raise ValueError(
            "--use-adapt-classifier requires --adapt-artifact-root or both "
            "--adapt-classifier-path and --adapt-classifier-config"
        )


def main():
    args = parse_args()
    validate_args(args)

    for data_name in get_data_names(args):
        for shot in args.k:
            url = resolve_domain_url(args, data_name, shot)
            clients = ThreadLocalClients(
                base_url=url,
                api_path=args.api_path,
                healthcheck_path=args.healthcheck_path,
                timeout=args.api_timeout,
            )
            run_domain_shot(args, clients, data_name, shot)

    create_aggregate_zips(args)


if __name__ == "__main__":
    main()
