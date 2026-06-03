#!/usr/bin/env python3
"""CLI: per-domain greedy search over text-prompt aliases.

Selecting aliases is a hyper-parameter search, so it runs on (and is scored
against) the **valid** split — never the held-out test split. The detector is
called *once* per domain with every alias candidate, with NMS/top-k disabled, and
the raw per-prompt detections are cached. Each alias subset is then evaluated
cheaply from that cache (filter prompts → category NMS → COCO mAP), and a greedy
loop keeps aliases that improve valid mAP.

Because the prompts are built directly from the candidate list, no annotation
staging is needed — the candidate aliases are sent straight to the API.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import pickle
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from zero_fsod.pipeline.evaluation import evaluate_domain
from zero_fsod.boxes import xyxy_to_xywh
from zero_fsod.imaging import read_image
from zero_fsod.parallel import ThreadLocalClients, thread_map
from zero_fsod.prompts import build_text_queries_from_candidates, merge_unique

ANNOTATION_SUFFIX = ".coco.json"
CACHE_VERSION = 2

# Alias selection scores against the VALID split (the re-labelled valid eval set),
# never the held-out test split.
SEARCH_SPLIT = "valid"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phrase-json", type=Path, default=Path("phrases.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--work-root", type=Path, default=Path("alias_search_runs"))
    parser.add_argument("--submission-root", type=Path, default=None)

    # Detector service.
    parser.add_argument("--api-url", default=os.environ.get("ZERO_API_URL", "http://localhost:8080"))
    parser.add_argument("--api-path", default="/invocations")
    parser.add_argument("--healthcheck-path", default="/ping")
    parser.add_argument("--api-timeout", type=float, default=120.0)
    parser.add_argument(
        "--domain-api-url-template", default=None,
        help="Per-domain detector URL template. Supports {domain},{data_name},{shot},{k}.",
    )
    parser.add_argument(
        "--model-tag", default=None,
        help="Stable tag identifying the served model in the cache key. Defaults to the URL.",
    )
    parser.add_argument("--num-workers", type=int, default=8)

    parser.add_argument("--identifier", default="zero2.2")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--domains", nargs="+", default=None)
    parser.add_argument("--topk", type=int, default=300)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--box-threshold", type=float, default=0.03)
    parser.add_argument("--multimodal-threshold", type=float, default=0.03)
    parser.add_argument(
        "--candidate-limit", type=int, default=None,
        help="Use at most this many alias candidates per category. Defaults to all.",
    )
    parser.add_argument(
        "--max-aliases-per-category", type=int, default=2,
        help="Maximum selected aliases for one category. Use 0 for unlimited.",
    )
    parser.add_argument(
        "--min-delta", type=float, default=0.0,
        help="Required mAP improvement to accept a candidate alias.",
    )
    parser.add_argument("--force", action="store_true", help="Rebuild inference cache and rerun evaluations.")
    parser.add_argument("--force-eval", action="store_true", help="Rerun cached evaluations, keep the cache.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned domains/cache paths only.")
    return parser.parse_args()


# --------------------------------------------------------------------------- #
# JSON / pickle helpers
# --------------------------------------------------------------------------- #
def load_json(path: Path) -> Any:
    with path.open() as handle:
        return json.load(handle)


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


def save_pickle(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(value, handle)


# --------------------------------------------------------------------------- #
# Candidate / category bookkeeping
# --------------------------------------------------------------------------- #
def normalize_aliases(values, candidate_limit, category_name, reserved_names):
    if not isinstance(values, list):
        return []
    aliases: list[str] = []
    seen = set(reserved_names)
    seen.add(category_name)
    for value in values:
        if not isinstance(value, str):
            continue
        alias = value.strip()
        if not alias or alias in seen:
            continue
        aliases.append(alias)
        seen.add(alias)
        if candidate_limit is not None and len(aliases) >= candidate_limit:
            break
    return aliases


def foreground_categories(annotation_path: Path) -> list[dict[str, Any]]:
    annotation = load_json(annotation_path)
    return [cat for cat in annotation.get("categories", []) if int(cat.get("id", -1)) != 0]


def resolve_domains(args, phrases) -> list[str]:
    if args.domains:
        domains = args.domains
    else:
        domains = sorted(
            path.name
            for path in args.data_root.iterdir()
            if path.is_dir() and path.name in phrases
        )
    missing = [d for d in domains if d not in phrases]
    if missing:
        raise KeyError(f"Missing domains in {args.phrase_json}: {missing}")
    missing_data = [d for d in domains if not (args.data_root / d).is_dir()]
    if missing_data:
        raise FileNotFoundError(f"Missing domain directories under {args.data_root}: {missing_data}")
    return domains


def stable_hash(payload: Any, length: int = 12) -> str:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:length]


def path_slug(value: str, max_length: int = 80) -> str:
    slug = "".join(ch if ch.isalnum() else "_" for ch in value).strip("_")
    return slug[:max_length] or "run"


def trial_identifier(prefix, domain, k, selection) -> str:
    slug = path_slug(domain, max_length=60)
    return f"{prefix}_{slug}_k{k}_{stable_hash({'domain': domain, 'k': k, 'selection': selection})}"


def model_tag(args, domain: str) -> str:
    if args.model_tag is not None:
        return args.model_tag
    return resolve_domain_url(args, domain)


def cache_identifier(args, domain, candidates) -> str:
    slug = path_slug(domain, max_length=60)
    payload = {
        "version": CACHE_VERSION,
        "domain": domain,
        "k": args.k,
        "model_tag": model_tag(args, domain),
        "candidate_limit": args.candidate_limit,
        "candidates": candidates,
        "box_threshold": args.box_threshold,
        "multimodal_threshold": args.multimodal_threshold,
    }
    return f"all_text_cache_{slug}_k{args.k}_{stable_hash(payload)}"


def resolve_domain_url(args, domain: str) -> str:
    if args.domain_api_url_template is None:
        return args.api_url
    return args.domain_api_url_template.format(
        domain=domain, data_name=domain, shot=args.k, k=args.k
    )


def build_candidates(args, phrases, domain) -> dict[str, list[str]]:
    train_json = args.data_root / domain / "train" / f"_annotations_{args.k}_shot.coco.json"
    categories = foreground_categories(train_json)
    category_names = {str(cat["name"]) for cat in categories}
    domain_phrases = phrases.get(domain, {})

    candidates = {}
    used_prompts = set(category_names)
    for cat in categories:
        category = str(cat["name"])
        aliases = normalize_aliases(
            domain_phrases.get(category, []),
            candidate_limit=args.candidate_limit,
            category_name=category,
            reserved_names=used_prompts,
        )
        candidates[category] = aliases
        used_prompts.update(aliases)
    return candidates


def category_id_maps(args, domain, candidates):
    train_json = args.data_root / domain / "train" / f"_annotations_{args.k}_shot.coco.json"
    prompt_to_cat_id, name_to_cat_id = {}, {}
    for cat in foreground_categories(train_json):
        cat_id = int(cat["id"])
        name = str(cat["name"])
        name_to_cat_id[name] = cat_id
        for prompt in [name, *candidates.get(name, [])]:
            existing = prompt_to_cat_id.get(prompt)
            if existing is not None and existing != cat_id:
                raise ValueError(f"Prompt {prompt!r} maps to both category {existing} and {cat_id}")
            prompt_to_cat_id[prompt] = cat_id
    return prompt_to_cat_id, name_to_cat_id


def selected_aliases(selection) -> set[str]:
    return {alias for aliases in selection.values() for alias in aliases}


def allowed_prompts(selection) -> set[str]:
    prompts = set(selection.keys())
    prompts.update(selected_aliases(selection))
    return prompts


# --------------------------------------------------------------------------- #
# Inference cache (one detector pass per domain over the valid split)
# --------------------------------------------------------------------------- #
def build_cache_records(args, clients, domain, candidates) -> list[dict[str, Any]]:
    from pycocotools.coco import COCO

    base_dir = args.data_root / domain
    queries = build_text_queries_from_candidates(
        candidates, box_threshold=args.box_threshold, multimodal_threshold=args.multimodal_threshold
    )
    coco = COCO(str(base_dir / SEARCH_SPLIT / "_annotations.coco.json"))
    img_ids = coco.getImgIds()

    def cache_one(img_dict):
        img_id = int(img_dict["id"])
        search_image = read_image(str(base_dir / SEARCH_SPLIT / img_dict["file_name"]))
        # No NMS/top-k: the cache holds every per-prompt detection so any alias
        # subset can be filtered from it later.
        pred = clients.get().predict_image(
            search_image=search_image,
            queries=queries,
            apply_nms=None,
            apply_topk=None,
            apply_area_filter=None,
        )[0]
        return {
            "image_id": img_id,
            "boxes": np.asarray(pred["boxes"], dtype=np.float32),
            "scores": np.asarray(pred["scores"], dtype=np.float32),
            "text": list(pred["text"]),
        }

    records = thread_map(cache_one, coco.loadImgs(img_ids), args.num_workers, desc=f"cache/{domain}")
    records.sort(key=lambda row: row["image_id"])
    return records


def ensure_domain_cache(args, clients, domain, candidates):
    cache_id = cache_identifier(args, domain, candidates)
    cache_dir = args.work_root / "cache" / cache_id
    cache_path = cache_dir / f"{domain}.pkl"
    manifest_path = cache_dir / "manifest.json"

    if cache_path.is_file() and manifest_path.is_file() and not args.force:
        print(f"[cache] Reusing inference cache: {cache_path}", flush=True)
        return cache_path, load_json(manifest_path)

    if args.dry_run:
        print(f"[dry-run] would build inference cache: {cache_path}", flush=True)
        return cache_path, {"cache_id": cache_id, "cache_path": str(cache_path)}

    records = build_cache_records(args, clients, domain, candidates)
    save_pickle(cache_path, records)

    manifest = {
        "cache_version": CACHE_VERSION,
        "cache_id": cache_id,
        "domain": domain,
        "k": args.k,
        "model_tag": model_tag(args, domain),
        "candidate_limit": args.candidate_limit,
        "box_threshold": args.box_threshold,
        "multimodal_threshold": args.multimodal_threshold,
        "cache_path": str(cache_path),
        "num_images": len(records),
        "candidate_counts": {category: len(values) for category, values in candidates.items()},
    }
    save_json(manifest_path, manifest)
    print(f"[cache] Saved inference cache: {cache_path}", flush=True)
    return cache_path, manifest


# --------------------------------------------------------------------------- #
# Evaluation of an alias selection from the cache
# --------------------------------------------------------------------------- #
def result_to_instances_from_cache(record, label2id, allowed, iou_threshold, topk):
    import torch
    from torchvision.ops import batched_nms

    boxes, scores, category_ids = [], [], []
    for box, score, text in zip(record["boxes"], record["scores"], record["text"]):
        if text not in allowed:
            continue
        if text not in label2id:
            raise KeyError(f"Prompt {text!r} is allowed but missing from label2id")
        boxes.append(torch.as_tensor(box, dtype=torch.float32))
        scores.append(float(score))
        category_ids.append(int(label2id[text]) - 1)

    if not boxes:
        return []

    boxes_tensor = torch.stack(boxes)
    scores_tensor = torch.tensor(scores, dtype=torch.float32)
    category_ids_tensor = torch.tensor(category_ids, dtype=torch.long)

    keep_indices = batched_nms(boxes_tensor, scores_tensor, category_ids_tensor, iou_threshold)
    if topk is not None and len(keep_indices) > topk:
        keep_indices = keep_indices[torch.topk(scores_tensor[keep_indices], topk).indices]

    instances = []
    image_id = int(record["image_id"])
    for index in keep_indices:
        instances.append(
            {
                "image_id": image_id,
                "bbox": xyxy_to_xywh(boxes_tensor[index]),
                "category_id": int(category_ids_tensor[index].item()),
                "score": float(scores_tensor[index].item()),
            }
        )
    return instances


def write_aggregate_zip(pickle_path: Path, zip_path: Path, domain: str) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(pickle_path, f"{domain}.pkl")


def evaluate_submission_pickle(args, domain, pickle_path: Path):
    return evaluate_domain(
        domain=domain,
        member=pickle_path,
        data_root=args.data_root,
        split=SEARCH_SPLIT,  # score on valid, never test
        category_id_offset=1,
        verbose=False,
    )


def metrics_payload(args, domain, zip_path, result):
    return {
        "submission": str(zip_path),
        "data_root": str(args.data_root),
        "split": SEARCH_SPLIT,
        "category_id_offset": 1,
        "metrics": {f"mAP_{domain}": result["mAP"], "mAP": result["mAP"]},
        "domains": {domain: result},
    }


def load_metric(metrics_path: Path, domain: str) -> float:
    metrics = load_json(metrics_path)
    if domain in metrics.get("domains", {}):
        return float(metrics["domains"][domain]["mAP"])
    key = f"mAP_{domain}"
    if key in metrics.get("metrics", {}):
        return float(metrics["metrics"][key])
    raise KeyError(f"Could not find mAP for {domain} in {metrics_path}")


def trial_manifest_path(args, domain, identifier) -> Path:
    return args.work_root / "trials" / args.identifier / domain / f"{identifier}.json"


def trial_manifest_payload(domain, args, identifier, selection, name_to_cat_id, zip_path, metrics_path):
    return {
        "domain": domain,
        "k": args.k,
        "identifier": identifier,
        "selection": selection,
        "selected_category_ids": name_to_cat_id,
        "aggregate_zip": str(zip_path),
        "metrics_path": str(metrics_path),
        "evaluation_source": "cached_text_predictions",
    }


def evaluate_selection_from_cache(args, domain, selection, cache_records, candidates):
    submission_root = args.submission_root or (args.work_root / "submit")
    identifier = trial_identifier(args.identifier, domain, args.k, selection)
    aggregate_dir = submission_root / identifier / "text" / f"{args.k}_shot"
    pickle_path = aggregate_dir / f"{domain}.pkl"
    zip_path = aggregate_dir / "aggregate.zip"
    metrics_path = aggregate_dir / "metrics.json"
    manifest_path = trial_manifest_path(args, domain, identifier)

    if metrics_path.is_file() and not args.force and not args.force_eval:
        if not manifest_path.is_file() and not args.dry_run:
            _, name_to_cat_id = category_id_maps(args, domain, candidates)
            save_json(
                manifest_path,
                trial_manifest_payload(domain, args, identifier, selection, name_to_cat_id, zip_path, metrics_path),
            )
        score = load_metric(metrics_path, domain)
        print(f"[eval-cache] {domain} {identifier} mAP={score:.4f}", flush=True)
        return score, identifier, metrics_path

    if args.dry_run:
        print(f"[dry-run] would evaluate cached selection: {identifier}", flush=True)
        return math.nan, identifier, metrics_path

    allowed = allowed_prompts(selection)
    prompt_to_cat_id, name_to_cat_id = category_id_maps(args, domain, candidates)
    label2id = {prompt: prompt_to_cat_id[prompt] for prompt in allowed}

    submission = [
        {
            "image_id": int(record["image_id"]),
            "instances": result_to_instances_from_cache(
                record=record, label2id=label2id, allowed=allowed,
                iou_threshold=args.iou_threshold, topk=args.topk,
            ),
        }
        for record in cache_records
    ]

    save_pickle(pickle_path, submission)
    write_aggregate_zip(pickle_path, zip_path, domain)
    result = evaluate_submission_pickle(args, domain, pickle_path)
    save_json(metrics_path, metrics_payload(args, domain, zip_path, result))
    save_json(
        manifest_path,
        trial_manifest_payload(domain, args, identifier, selection, name_to_cat_id, zip_path, metrics_path),
    )

    score = float(result["mAP"])
    print(f"[trial] {domain} {identifier} mAP={score:.4f}", flush=True)
    return score, identifier, metrics_path


# --------------------------------------------------------------------------- #
# Greedy search
# --------------------------------------------------------------------------- #
def search_domain(args, clients, phrases, domain) -> dict[str, Any]:
    candidates = build_candidates(args, phrases, domain)
    selection = {category: [] for category in candidates}
    max_per_category = None if args.max_aliases_per_category <= 0 else args.max_aliases_per_category

    print(f"\n=== {domain} / {args.k}_shot ===", flush=True)
    cache_path, cache_manifest = ensure_domain_cache(args, clients, domain, candidates)
    cache_records = [] if args.dry_run else load_pickle(cache_path)

    baseline_score, baseline_id, baseline_metrics = evaluate_selection_from_cache(
        args, domain, selection, cache_records, candidates
    )
    best_score, best_identifier, best_metrics = baseline_score, baseline_id, baseline_metrics
    accepted: list[dict[str, Any]] = []
    evaluated: list[dict[str, Any]] = [
        {
            "step": 0, "accepted": True, "category": None, "alias": None,
            "mAP": baseline_score, "identifier": baseline_id, "metrics_path": str(baseline_metrics),
        }
    ]

    step = 0
    while True:
        step += 1
        best_trial = None
        best_trial_score = best_score
        best_trial_selection = None
        num_trial_candidates = 0
        already_selected = selected_aliases(selection)

        for category, aliases in candidates.items():
            if max_per_category is not None and len(selection[category]) >= max_per_category:
                continue
            for alias in aliases:
                if alias in selection[category] or alias in already_selected:
                    continue

                num_trial_candidates += 1
                trial_selection = copy.deepcopy(selection)
                trial_selection[category].append(alias)
                score, identifier, metrics_path = evaluate_selection_from_cache(
                    args, domain, trial_selection, cache_records, candidates
                )
                record = {
                    "step": step, "accepted": False, "category": category, "alias": alias,
                    "mAP": score, "identifier": identifier, "metrics_path": str(metrics_path),
                }
                evaluated.append(record)

                if math.isnan(score):
                    continue
                if score > best_trial_score + args.min_delta:
                    best_trial_score = score
                    best_trial = record
                    best_trial_selection = trial_selection

        if num_trial_candidates == 0:
            print(f"[stop] {domain}: no remaining aliases under per-category caps", flush=True)
            break
        if best_trial is None or best_trial_selection is None:
            print(f"[stop] {domain}: no alias improved mAP over {best_score:.4f}", flush=True)
            break

        selection = best_trial_selection
        best_score = best_trial_score
        best_identifier = best_trial["identifier"]
        best_metrics = Path(best_trial["metrics_path"])
        best_trial["accepted"] = True
        accepted.append(best_trial)
        print(
            f"[accept] step={step} {domain} {best_trial['category']} += {best_trial['alias']!r} "
            f"mAP={best_score:.4f}",
            flush=True,
        )

    result = {
        "search_identifier": args.identifier,
        "domain": domain,
        "k": args.k,
        "best_mAP": best_score,
        "best_identifier": best_identifier,
        "best_metrics_path": str(best_metrics),
        "selected_aliases": selection,
        "accepted": accepted,
        "evaluated": evaluated,
        "candidate_counts": {category: len(values) for category, values in candidates.items()},
        "inference_cache": cache_manifest,
    }
    result_path = args.work_root / "results" / path_slug(args.identifier) / f"{domain}_k{args.k}.json"
    save_json(result_path, result)
    return result


def main() -> None:
    args = parse_args()
    if args.num_workers < 1:
        raise ValueError("--num-workers must be >= 1")

    args.data_root = args.data_root.resolve()
    args.work_root = args.work_root.resolve()
    args.phrase_json = args.phrase_json.resolve()
    if args.submission_root is not None:
        args.submission_root = args.submission_root.resolve()

    phrases = load_json(args.phrase_json)
    domains = resolve_domains(args, phrases)
    args.work_root.mkdir(parents=True, exist_ok=True)

    results = []
    for domain in domains:
        clients = ThreadLocalClients(
            base_url=resolve_domain_url(args, domain),
            api_path=args.api_path,
            healthcheck_path=args.healthcheck_path,
            timeout=args.api_timeout,
        )
        results.append(search_domain(args, clients, phrases, domain))

    summary = {
        "search_identifier": args.identifier,
        "k": args.k,
        "search_mode": "cached_text_predictions",
        "domains": {
            result["domain"]: {
                "best_mAP": result["best_mAP"],
                "best_identifier": result["best_identifier"],
                "best_metrics_path": result["best_metrics_path"],
                "selected_aliases": result["selected_aliases"],
                "inference_cache": result["inference_cache"].get("cache_path"),
            }
            for result in results
        },
    }
    summary_path = args.work_root / f"summary_{path_slug(args.identifier)}_k{args.k}.json"
    save_json(summary_path, summary)
    print(f"Saved summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
