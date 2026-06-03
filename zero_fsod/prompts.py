"""Build detector queries and prompt→category maps from COCO categories.

The detector API takes a list of *queries*. For **text** prompting each prompt
carries a class name and empty box; for **visual** prompting each prompt carries
an exemplar box on a ``prompt_image``. These builders turn a COCO train split
(plus optional aliases / calibrated thresholds) into those query payloads.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Mapping, Optional

from zero_fsod.boxes import xywh_to_xyxy

# COCO category fields that may carry extra text aliases for a class.
ALIAS_FIELDS = ("aliases",)
DEFAULT_THRESHOLD = 0.03


def merge_unique(items) -> List[str]:
    unique_items: List[str] = []
    seen = set()
    for item in items:
        if not item or item in seen:
            continue
        unique_items.append(item)
        seen.add(item)
    return unique_items


def get_category_prompt_names(cat_dict: Mapping[str, Any]) -> List[str]:
    """Class name plus any aliases stored on the category, de-duplicated."""
    names = [cat_dict["name"]]
    for field in ALIAS_FIELDS:
        aliases = cat_dict.get(field, [])
        if isinstance(aliases, str):
            aliases = [aliases]
        names.extend(aliases)
    return merge_unique(names)


def build_label2id(coco, extra_aliases_by_name: Optional[Mapping[str, List[str]]] = None):
    """Map every prompt string (name + aliases) to its 1-based category id."""
    extra_aliases_by_name = extra_aliases_by_name or {}
    label2id: Dict[str, int] = {}
    for cat_dict in coco.cats.values():
        cat_id = cat_dict.get("id")
        if cat_id == 0:
            continue
        prompt_names = get_category_prompt_names(cat_dict)
        prompt_names.extend(extra_aliases_by_name.get(cat_dict["name"], []))
        for name in merge_unique(prompt_names):
            existing_id = label2id.get(name)
            if existing_id is not None and existing_id != cat_id:
                raise ValueError(
                    f"Category prompt name {name!r} maps to both category_id "
                    f"{existing_id} and {cat_id}."
                )
            label2id[name] = cat_id
    return label2id


def load_adapt_prompts(prompts_json_path: Optional[str]):
    """Load ``prompts.json`` → (prompts_by_name, calibrated_thresholds_by_name)."""
    if prompts_json_path is None:
        return {}, {}
    with open(prompts_json_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    prompts_payload = payload.get("prompts", payload)
    thresholds_payload = payload.get("thresholds", {})

    prompts_by_name: Dict[str, List[str]] = {}
    for category_name, prompts in prompts_payload.items():
        if isinstance(prompts, str):
            prompts = [prompts]
        prompts_by_name[str(category_name)] = merge_unique([str(p) for p in prompts])

    thresholds_by_name: Dict[str, float] = {}
    for category_name, threshold in thresholds_payload.items():
        if threshold is None:
            continue
        thresholds_by_name[str(category_name)] = float(threshold)

    return prompts_by_name, thresholds_by_name


def build_text_queries(
    coco_train,
    box_threshold: float = DEFAULT_THRESHOLD,
    threshold_for_category=None,
    extra_prompts_by_name: Optional[Mapping[str, List[str]]] = None,
) -> List[Dict[str, Any]]:
    """One text query holding a prompt per (category name + alias).

    ``threshold_for_category(cat_dict) -> float`` supplies the per-class
    multimodal threshold (defaults to :data:`DEFAULT_THRESHOLD`).
    ``extra_prompts_by_name`` adds calibrated aliases (e.g. from ``prompts.json``).
    """
    extra_prompts_by_name = extra_prompts_by_name or {}

    def category_threshold(cat_dict):
        if threshold_for_category is not None:
            return float(threshold_for_category(cat_dict))
        return DEFAULT_THRESHOLD

    prompts = []
    for cat_dict in coco_train.cats.values():
        if cat_dict.get("id") == 0:
            continue
        names = get_category_prompt_names(cat_dict)
        names.extend(extra_prompts_by_name.get(cat_dict["name"], []))
        for name in merge_unique(names):
            prompts.append(
                {
                    "text": name,
                    "box": [],
                    "box_threshold": box_threshold,
                    "multimodal_threshold": category_threshold(cat_dict),
                }
            )
    return [{"prompt_image": "", "prompts": prompts}]


def build_text_queries_from_candidates(
    candidates: Mapping[str, List[str]],
    box_threshold: float = DEFAULT_THRESHOLD,
    multimodal_threshold: float = DEFAULT_THRESHOLD,
) -> List[Dict[str, Any]]:
    """Text query for an alias search: class name + every candidate alias."""
    prompts = []
    for category, aliases in candidates.items():
        for name in merge_unique([category, *aliases]):
            prompts.append(
                {
                    "text": name,
                    "box": [],
                    "box_threshold": box_threshold,
                    "multimodal_threshold": multimodal_threshold,
                }
            )
    return [{"prompt_image": "", "prompts": prompts}]


def build_visual_queries(
    coco_train,
    train_image_dir: str,
    box_threshold: float = DEFAULT_THRESHOLD,
    multimodal_threshold: float = DEFAULT_THRESHOLD,
) -> List[Dict[str, Any]]:
    """One query per train image carrying its annotated exemplar boxes.

    ``prompt_image`` is the local path; the client encodes it before sending.
    """
    queries: List[Dict[str, Any]] = []
    for img_id in coco_train.getImgIds():
        img_dict = coco_train.loadImgs(img_id)[0]
        ann_dicts = coco_train.loadAnns(coco_train.getAnnIds(img_id))

        prompts = []
        for ann_dict in ann_dicts:
            cat_dict = coco_train.cats[ann_dict["category_id"]]
            prompts.append(
                {
                    "text": cat_dict["name"],
                    "box": xywh_to_xyxy(ann_dict["bbox"]),
                    "box_threshold": box_threshold,
                    "multimodal_threshold": multimodal_threshold,
                }
            )
        if prompts:
            queries.append(
                {
                    "prompt_image": os.path.join(train_image_dir, img_dict["file_name"]),
                    "prompts": prompts,
                }
            )
    return queries
