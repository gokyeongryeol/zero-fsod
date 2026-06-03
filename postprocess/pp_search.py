"""Shared search/scoring helpers for the post-processing CLIs.

Extracted so the search entrypoints (``select_best``, ``select_per_category``,
``percat_fuse``, ``fuse_search``, ``relabel_train``) reuse ONE implementation instead of
importing helpers from one another. This module is a plain library: no argparse, no
``__main__``. GT access goes through ``pp_eval``; predictions through ``pp_lib``.

All scoring is done against whatever split the caller passes (the pipeline defaults to
``valid`` — the re-labelled valid eval set — never the held-out test split).
"""

from __future__ import annotations

import json
from pathlib import Path

import pp_lib as pp
import pp_eval

RUN_ROOT = pp.CVPR_ROOT / "postprocess" / "runs"
SCORES_CACHE = RUN_ROOT / "scores_cache.json"
PERCAT_CACHE = RUN_ROOT / "percat_ap_cache.json"

# Cap on boxes per source per category fed into WBF. COCO only scores the top-100
# detections per category per image, so dropping the dense low-score tail before the
# O(n*clusters) pure-Python WBF is mAP-neutral but makes dense-box domains (e.g.
# gwhd2021: ~43 boxes/image GT, 300 dense proposals) tractable.
WBF_MAX_PER_SOURCE = 120


# --------------------------------------------------------------------------- #
# Single-source mAP cache  (scores_cache.json: {split: {domain: {label: mAP}}})
# --------------------------------------------------------------------------- #
def load_cache() -> dict:
    if SCORES_CACHE.exists():
        return json.loads(SCORES_CACHE.read_text())
    return {}


def save_cache(cache: dict) -> None:
    SCORES_CACHE.parent.mkdir(parents=True, exist_ok=True)
    SCORES_CACHE.write_text(json.dumps(cache, indent=2, sort_keys=True) + "\n")


def score_all_sources(split: str, refresh: bool = False) -> dict[str, dict[str, float]]:
    """Return {domain: {source_label: mAP}} for one split, cached to scores_cache.json."""
    cache = load_cache()
    cache.setdefault(split, {})
    sources = pp.discover_sources()
    total = sum(len(v) for v in sources.values())
    done = 0
    for domain, label_to_path in sources.items():
        cache[split].setdefault(domain, {})
        for label, path in label_to_path.items():
            done += 1
            if not refresh and label in cache[split][domain]:
                continue
            by_image = pp.load_records(path)
            mp = pp_eval.eval_records(domain, by_image, split=split)
            cache[split][domain][label] = mp
            print(f"[{done}/{total}] {domain[:28]:28s} {label:55s} {mp:6.2f}", flush=True)
            save_cache(cache)
    return cache[split]


# --------------------------------------------------------------------------- #
# Per-category AP cache  (percat_ap_cache.json: {split: {domain: {label: {cat: AP}}}})
# --------------------------------------------------------------------------- #
def load_percat_cache() -> dict:
    if PERCAT_CACHE.exists():
        return json.loads(PERCAT_CACHE.read_text())
    return {}


def ranked_candidates(domain: str, scores: dict, sources: dict, topk: int):
    """Top-`topk` source labels for a domain by single-source mAP, filtered to labels
    actually present in the current pool. Returns ``(labels, ranked_pairs)``."""
    avail = sources.get(domain, {})
    ranked = sorted(((l, s) for l, s in scores[domain].items() if l in avail),
                    key=lambda kv: -kv[1])[:topk]
    return [l for l, _ in ranked], ranked


def build_src_caps(domain: str, labels: list[str], sources: dict, split: str,
                   cache: dict) -> dict[str, dict[int, float]]:
    """Per-category AP for each candidate label, with read-through to PERCAT_CACHE.

    ``cache`` is the in-memory percat cache (from ``load_percat_cache``); new entries are
    merged in AND persisted atomically. Returns {label: {cat_id (0-based): AP}}.
    """
    cache.setdefault(split, {}).setdefault(domain, {})
    src_caps: dict[str, dict[int, float]] = {}
    for label in labels:
        if label in cache[split][domain]:
            src_caps[label] = {int(k): v for k, v in cache[split][domain][label].items()}
            continue
        caps = pp_eval.per_category_ap(domain, pp.load_records(sources[domain][label]), split=split)
        src_caps[label] = caps
        entry = {str(k): v for k, v in caps.items()}
        cache[split][domain][label] = entry
        pp_eval.atomic_cache_put(PERCAT_CACHE, split, domain, label, entry)
    return src_caps


def assemble_percat(domain, labels, src_caps, sources, fuse_n, iou):
    """Assemble predictions where each category's boxes come from a WBF of its top-`fuse_n`
    sources (by per-category AP). fuse_n=1 == hard selection."""
    cats = sorted({c for caps in src_caps.values() for c in caps})
    # rank sources per category
    cat_sources = {c: sorted(labels, key=lambda l: -src_caps[l].get(c, 0.0))[:fuse_n] for c in cats}
    needed = {l for srcs in cat_sources.values() for l in srcs}
    loaded = {l: pp.load_records(sources[domain][l]) for l in needed}
    all_imgs = sorted({img for r in loaded.values() for img in r})

    assembled = {}
    for img in all_imgs:
        inst = []
        for c in cats:
            srcs = cat_sources[c]
            if fuse_n == 1 or len(srcs) == 1:
                src_recs = loaded[srcs[0]]
                inst.extend(i for i in src_recs.get(img, []) if int(i["category_id"]) == c)
            else:
                # WBF only this category's boxes from each chosen source
                per_src = []
                aps = []
                for l in srcs:
                    aps.append(src_caps[l].get(c, 0.0))
                    cat_inst = [i for i in loaded[l].get(img, []) if int(i["category_id"]) == c]
                    if len(cat_inst) > WBF_MAX_PER_SOURCE:
                        cat_inst = sorted(cat_inst, key=lambda x: -float(x["score"]))[:WBF_MAX_PER_SOURCE]
                    per_src.append(cat_inst)
                w = [a / max(aps) if max(aps) > 0 else 1.0 for a in aps]
                fused = pp.weighted_box_fusion(per_src, w, iou, conf_type="avg")
                inst.extend(fused)
        assembled[img] = inst
    return assembled
