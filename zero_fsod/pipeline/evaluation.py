"""COCO mAP evaluation of submission pickles / aggregate zips.

Pure post-hoc evaluation: it reads ground-truth COCO annotations and scored
predictions, and never touches the detector. Submitted ``category_id`` is
0-based (as written by the submission tool), so a +1 offset is applied before
COCO evaluation by default.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import pickle
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm import tqdm

# Re-exported for callers (and the repo-root evaluate_submission shim).
from zero_fsod.annotations import (  # noqa: F401
    ANNOTATION_FILE,
    RELABELED_ANNOTATION_FILE,
    resolve_annotation_path,
)

COCO_STAT_NAMES = [
    "AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
    "AR_1", "AR_10", "AR_100", "AR_small", "AR_medium", "AR_large",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate aggregate.zip or a directory of submission pickle files with COCO mAP."
    )
    parser.add_argument(
        "submission",
        type=Path,
        nargs="?",
        help="Path to aggregate.zip or a directory containing per-domain .pkl files.",
    )
    parser.add_argument(
        "--data-root", "--base-root", dest="data_root", type=Path, default=Path("data"),
        help="Root directory containing <domain>/<split>/_annotations.coco.json.",
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("submit"),
        help="Submission root used with --identifier and --k.",
    )
    parser.add_argument(
        "--identifier", nargs="+", default=None,
        help="Identifier(s) under output root.",
    )
    parser.add_argument(
        "--prompt-types", nargs="+", default=["text", "visual"], choices=["text", "visual"],
        help="Prompt types to evaluate in batch mode.",
    )
    parser.add_argument(
        "--k", nargs="+", type=int, default=None,
        help="Shot counts to evaluate in batch mode, such as --k 1 3 5 10.",
    )
    parser.add_argument(
        "--split", type=str, default="test",
        help="Dataset split to evaluate against. Defaults to test.",
    )
    parser.add_argument(
        "--output-json", type=Path, default=None,
        help="Where to save metrics JSON. Defaults to <submission-dir>/metrics.json.",
    )
    parser.add_argument(
        "--category-id-offset", type=int, default=1,
        help="Offset added to submitted category_id before COCO evaluation (default 1).",
    )
    parser.add_argument(
        "--recursive", action="store_true",
        help="When submission is a directory, recursively search for .pkl files.",
    )
    parser.add_argument("--verbose", action="store_true", help="Show COCOeval output.")
    return parser.parse_args()


def default_output_path(submission: Path) -> Path:
    if submission.is_dir():
        return submission / "metrics.json"
    return submission.with_name("metrics.json")


def load_submission_members(submission: Path, recursive: bool) -> dict[str, bytes | Path]:
    if submission.is_file() and zipfile.is_zipfile(submission):
        members: dict[str, bytes | Path] = {}
        with zipfile.ZipFile(submission) as archive:
            for name in archive.namelist():
                if name.endswith(".pkl") and not name.endswith("/"):
                    domain = Path(name).stem
                    if domain in members:
                        raise ValueError(
                            f"Duplicate submission pickle for domain '{domain}' in {submission}"
                        )
                    members[domain] = archive.read(name)
        return dict(sorted(members.items()))

    if submission.is_dir():
        pattern = "**/*.pkl" if recursive else "*.pkl"
        members = {}
        for path in sorted(submission.glob(pattern)):
            domain = path.stem
            if domain in members:
                raise ValueError(
                    f"Duplicate submission pickle for domain '{domain}'. "
                    "Use a directory with one .pkl per domain, or evaluate a single aggregate.zip."
                )
            members[domain] = path
        return members

    raise FileNotFoundError(
        f"Submission must be an aggregate.zip file or directory: {submission}"
    )


def load_pickle(member: bytes | Path) -> Any:
    if isinstance(member, bytes):
        return pickle.loads(member)
    with member.open("rb") as handle:
        return pickle.load(handle)


def to_float_list(value: Any) -> list[float]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    return [float(v) for v in value]


def flatten_predictions(
    submission_data: Any,
    valid_image_ids: set[int],
    valid_category_ids: set[int],
    category_id_offset: int,
) -> tuple[list[dict[str, Any]], int]:
    detections: list[dict[str, Any]] = []
    skipped = 0

    for record in submission_data:
        if not isinstance(record, dict):
            skipped += 1
            continue

        if "instances" in record:
            record_image_id = record.get("image_id")
            instances = record.get("instances") or []
        else:
            record_image_id = record.get("image_id")
            instances = [record]

        for instance in instances:
            if not isinstance(instance, dict):
                skipped += 1
                continue

            image_id = instance.get("image_id", record_image_id)
            bbox = instance.get("bbox")
            category_id = instance.get("category_id")
            if image_id is None or bbox is None or category_id is None:
                skipped += 1
                continue

            try:
                image_id = int(image_id)
                bbox = to_float_list(bbox)
                category_id = int(category_id) + category_id_offset
                score = float(instance.get("score", 1.0))
            except (TypeError, ValueError):
                skipped += 1
                continue

            if (
                image_id not in valid_image_ids
                or category_id not in valid_category_ids
                or len(bbox) != 4
                or bbox[2] <= 0
                or bbox[3] <= 0
            ):
                skipped += 1
                continue

            detections.append(
                {"image_id": image_id, "category_id": category_id, "bbox": bbox, "score": score}
            )

    return detections, skipped


def load_coco(annotation_path: Path, verbose: bool) -> COCO:
    output = None if verbose else io.StringIO()
    with contextlib.redirect_stdout(output):
        return COCO(str(annotation_path))


def coco_map(coco_gt: COCO, detections: list[dict[str, Any]], verbose: bool):
    foreground_cat_ids = [
        int(cat["id"])
        for cat in coco_gt.dataset.get("categories", [])
        if int(cat.get("id", -1)) != 0
    ]
    if not detections:
        return 0.0, [0.0] * 12

    output = None if verbose else io.StringIO()
    with contextlib.redirect_stdout(output):
        coco_dt = coco_gt.loadRes(detections)
        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        coco_eval.params.catIds = foreground_cat_ids
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

    stats = [float(v) if np.isfinite(v) else 0.0 for v in coco_eval.stats.tolist()]
    return stats[0], stats


def percent_or_none(value: float):
    if value < 0 or not np.isfinite(value):
        return None
    return value * 100.0


def labeled_coco_stats(stats: list[float]):
    return {name: percent_or_none(value) for name, value in zip(COCO_STAT_NAMES, stats)}


def evaluate_domain(
    domain: str,
    member: bytes | Path,
    data_root: Path,
    split: str,
    category_id_offset: int,
    verbose: bool,
) -> dict[str, Any]:
    annotation_path = resolve_annotation_path(data_root / domain / split)
    if not annotation_path.is_file():
        raise FileNotFoundError(f"Missing annotation file for {domain}: {annotation_path}")

    coco_gt = load_coco(annotation_path, verbose=verbose)
    valid_image_ids = {int(image_id) for image_id in coco_gt.getImgIds()}
    valid_category_ids = {
        int(cat["id"])
        for cat in coco_gt.dataset.get("categories", [])
        if int(cat.get("id", -1)) != 0
    }

    submission_data = load_pickle(member)
    detections, skipped = flatten_predictions(
        submission_data,
        valid_image_ids=valid_image_ids,
        valid_category_ids=valid_category_ids,
        category_id_offset=category_id_offset,
    )
    map_value, stats = coco_map(coco_gt, detections, verbose=verbose)

    return {
        "annotation": str(annotation_path),
        "num_images": len(valid_image_ids),
        "num_annotations": len(coco_gt.dataset.get("annotations", [])),
        "num_predictions": len(detections),
        "num_skipped_predictions": skipped,
        "mAP": map_value * 100.0,
        "coco_stats": labeled_coco_stats(stats),
    }


def evaluate_submission(submission: Path, output_json: Path, args: argparse.Namespace):
    members = load_submission_members(submission, recursive=args.recursive)
    if not members:
        raise ValueError(f"No .pkl files found in {submission}")

    domains: dict[str, dict[str, Any]] = {}
    metrics: dict[str, float] = {}

    for domain, member in tqdm(members.items(), desc="Evaluating domains"):
        result = evaluate_domain(
            domain=domain,
            member=member,
            data_root=args.data_root,
            split=args.split,
            category_id_offset=args.category_id_offset,
            verbose=args.verbose,
        )
        domains[domain] = result
        metrics[f"mAP_{domain}"] = result["mAP"]

    metrics["mAP"] = float(np.mean(list(metrics.values()))) if metrics else 0.0

    output = {
        "submission": str(submission),
        "data_root": str(args.data_root),
        "split": args.split,
        "category_id_offset": args.category_id_offset,
        "metrics": metrics,
        "domains": domains,
    }

    os.makedirs(output_json.parent, exist_ok=True)
    with output_json.open("w") as handle:
        json.dump(output, handle, indent=2, sort_keys=True)
        handle.write("\n")

    print(f"Saved metrics to {output_json}")
    print(f"mAP {metrics['mAP']:.4f}")
    return output


def batch_jobs(args: argparse.Namespace) -> list[tuple[Path, Path]]:
    if args.identifier is None:
        raise ValueError("Batch mode requires --identifier.")
    if args.k is None:
        raise ValueError("Batch mode requires --k, for example --k 1 3 5 10.")
    if args.output_json is not None:
        raise ValueError("--output-json is only supported when evaluating one submission path.")

    jobs = []
    for identifier in args.identifier:
        for prompt_type in args.prompt_types:
            for shot in args.k:
                aggregate_dir = args.output_root / identifier / prompt_type / f"{shot}_shot"
                jobs.append((aggregate_dir / "aggregate.zip", aggregate_dir / "metrics.json"))
    return jobs


def main() -> None:
    args = parse_args()
    if args.submission is not None:
        output_json = args.output_json or default_output_path(args.submission)
        evaluate_submission(args.submission, output_json, args)
        return
    for submission, output_json in batch_jobs(args):
        print(f"Evaluating {submission}")
        evaluate_submission(submission, output_json, args)


if __name__ == "__main__":
    main()
