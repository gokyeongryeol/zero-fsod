"""Per-domain multi-source fusion search.

For each domain, take the top-K candidate sources (ranked by single-source mAP from
the shared score cache) and search over fusion strategies, keeping the best config
*per domain* (evaluated on the valid split — the re-labelled valid eval set). Strategies:

  * single        : best single source (baseline, always included)
  * wbf           : Weighted Boxes Fusion across N sources
  * nms_merge     : concatenate sources with per-rank score decay, then class NMS
  * softnms_merge : concatenate sources, then soft-NMS

Usage:
    cd /workspace/cvpr && python postprocess/fuse_search.py --name fuse_v1 --topk 4
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

import pp_lib as pp
import pp_eval
from pp_search import RUN_ROOT, score_all_sources


def fuse_wbf(srcs_by_image: list[dict[int, list[dict]]], weights, iou_thr, conf_type):
    image_ids = sorted({img for s in srcs_by_image for img in s})
    out = {}
    for img in image_ids:
        sources = [s.get(img, []) for s in srcs_by_image]
        out[img] = pp.weighted_box_fusion(sources, weights, iou_thr, conf_type=conf_type)
    return out


def fuse_nms_merge(srcs_by_image, decay, iou_thr, pre_top):
    image_ids = sorted({img for s in srcs_by_image for img in s})
    out = {}
    for img in image_ids:
        merged = []
        for si, s in enumerate(srcs_by_image):
            inst = sorted(s.get(img, []), key=lambda x: -float(x["score"]))
            if pre_top > 0:
                inst = inst[:pre_top]
            mult = decay ** si
            for i in inst:
                j = dict(i)
                j["score"] = float(i["score"]) * mult
                merged.append(j)
        out[img] = pp.nms(merged, iou_thr)
    return out


def fuse_softnms_merge(srcs_by_image, sigma, iou_thr, pre_top):
    image_ids = sorted({img for s in srcs_by_image for img in s})
    out = {}
    for img in image_ids:
        merged = []
        for s in srcs_by_image:
            inst = sorted(s.get(img, []), key=lambda x: -float(x["score"]))
            if pre_top > 0:
                inst = inst[:pre_top]
            merged.extend(dict(i) for i in inst)
        out[img] = pp.soft_nms(merged, iou_thr, sigma, score_thr=0.001)
    return out


def domain_configs(n_avail: int):
    """Yield (name, fn) fusion trials given how many candidate sources exist."""
    cfgs = []
    # WBF over top-2 and top-3
    for n in (2, 3):
        if n_avail < n:
            continue
        for iou in (0.5, 0.55, 0.6, 0.7):
            for wname, wfn in (("equal", "equal"), ("bymap", "bymap")):
                for conf in ("avg", "max"):
                    cfgs.append(("wbf", dict(n=n, iou=iou, weights=wfn, conf=conf)))
    # NMS merge over top-2/3
    for n in (2, 3):
        if n_avail < n:
            continue
        for decay in (0.4, 0.55, 0.7, 0.85):
            for iou in (0.55, 0.7, 0.85):
                cfgs.append(("nms_merge", dict(n=n, decay=decay, iou=iou, pre_top=200)))
    # soft-nms merge over top-2
    if n_avail >= 2:
        for sigma in (0.5, 0.3):
            cfgs.append(("softnms_merge", dict(n=2, sigma=sigma, iou=0.3, pre_top=200)))
    return cfgs


def build_weights(kind, maps):
    if kind == "bymap":
        w = np.array(maps, dtype=float)
        w = w / w.max() if w.max() > 0 else np.ones_like(w)
        return w.tolist()
    return [1.0] * len(maps)


def run_trial(method, params, src_records, src_maps):
    n = params["n"]
    srcs = src_records[:n]
    maps = src_maps[:n]
    if method == "wbf":
        w = build_weights(params["weights"], maps)
        return fuse_wbf(srcs, w, params["iou"], params["conf"])
    if method == "nms_merge":
        return fuse_nms_merge(srcs, params["decay"], params["iou"], params["pre_top"])
    if method == "softnms_merge":
        return fuse_softnms_merge(srcs, params["sigma"], params["iou"], params["pre_top"])
    raise ValueError(method)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="fuse_v1")
    # Score the fusion search on VALID (re-labelled valid eval set), never test.
    ap.add_argument("--split", default="valid")
    ap.add_argument("--topk", type=int, default=4, help="candidate sources per domain")
    ap.add_argument("--domains", nargs="+", default=None)
    args = ap.parse_args()

    scores = score_all_sources(args.split)
    sources = pp.discover_sources()
    out_dir = RUN_ROOT / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    domains = args.domains or pp.all_domains()
    selection = {}
    domain_records = {}
    for domain in domains:
        if domain not in scores or not scores[domain]:
            continue
        ranked = sorted(scores[domain].items(), key=lambda kv: -kv[1])[:args.topk]
        labels = [l for l, _ in ranked]
        src_maps = [m for _, m in ranked]
        src_records = [pp.load_records(sources[domain][l]) for l in labels]

        # baseline = best single
        best = {"method": "single", "params": {"source": labels[0]},
                "mAP": src_maps[0], "records": src_records[0]}
        trials = [{"method": "single", "mAP": src_maps[0], "params": {"source": labels[0]}}]

        for method, params in domain_configs(len(labels)):
            fused = run_trial(method, params, src_records, src_maps)
            mp = pp_eval.eval_records(domain, fused, split=args.split)
            trials.append({"method": method, "mAP": mp, "params": params})
            if mp > best["mAP"]:
                best = {"method": method, "params": params, "mAP": mp, "records": fused}

        domain_records[domain] = best["records"]
        selection[domain] = {
            "best_method": best["method"],
            "best_params": best["params"],
            "best_mAP": best["mAP"],
            "single_mAP": src_maps[0],
            "gain": best["mAP"] - src_maps[0],
            "candidates": labels,
            "top_trials": sorted(trials, key=lambda t: -t["mAP"])[:6],
        }
        print(f"{domain[:30]:30s} single={src_maps[0]:6.2f} -> best={best['mAP']:6.2f} "
              f"(+{best['mAP']-src_maps[0]:5.2f}) [{best['method']}]", flush=True)
        (out_dir / "selection.json").write_text(json.dumps(selection, indent=2, sort_keys=True) + "\n")

    zip_path = pp.write_aggregate(out_dir, domain_records)
    metrics = pp_eval.evaluate_aggregate(zip_path, out_dir / "metrics.json", split=args.split)
    print(f"\nFused aggregate mAP = {metrics['metrics']['mAP']:.4f}  -> {out_dir}")


if __name__ == "__main__":
    main()
