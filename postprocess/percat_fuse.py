"""Per-category fusion: WBF the top-N sources *for each category*.

Refinement of select_per_category. Instead of hard-selecting the single best source
per (domain, category), we WBF the top-N sources for that category (ranked by per-category
AP). When one source dominates a category this reduces to selection; when two are
comparable, fusing can improve localization/recall. We search the fusion IoU and N per
domain and keep whichever (including N=1 hard-select) is best on the valid split (the
re-labelled valid eval set); the frozen recipe is applied to the test pool by apply_config.

Reuses the per-category AP cache produced by select_per_category.py.

Usage:
    cd /workspace/cvpr && python postprocess/percat_fuse.py --name percat_fuse --topk 8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pp_lib as pp
import pp_eval
# assemble_percat is re-exported here for back-compat (relabel_train / _t24 import it).
from pp_search import (RUN_ROOT, PERCAT_CACHE, WBF_MAX_PER_SOURCE, score_all_sources,
                       load_percat_cache, ranked_candidates, build_src_caps, assemble_percat)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="percat_fuse")
    # Score the search on VALID (the re-labelled valid eval set), never test. The final
    # submission is built from the frozen config on the test pool via apply_config.py.
    ap.add_argument("--split", default="valid")
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--wide", action="store_true",
                    help="search a wider fusion grid (more sources N, higher IoU).")
    ap.add_argument("--domains", nargs="+", default=None, help="restrict to these domains")
    args = ap.parse_args()

    scores = score_all_sources(args.split)
    sources = pp.discover_sources()
    cache = load_percat_cache()
    cache.setdefault(args.split, {})

    out_dir = RUN_ROOT / args.name
    selection = {}
    domain_records = {}

    if args.wide:
        configs = [(1, 0.0)] + [(n, iou) for n in (2, 3, 4, 5)
                                for iou in (0.5, 0.55, 0.6, 0.65, 0.7)]
    else:
        configs = [(1, 0.0)] + [(n, iou) for n in (2, 3) for iou in (0.5, 0.55, 0.6)]

    target_domains = args.domains or pp.all_domains()
    for domain in target_domains:
        if domain not in scores or not scores[domain]:
            continue
        # top-K candidates (filtered to the current pool) + their per-category AP (cached)
        labels, ranked = ranked_candidates(domain, scores, sources, args.topk)
        src_caps = build_src_caps(domain, labels, sources, args.split, cache)

        best = None
        trials = []
        for fuse_n, iou in configs:
            if fuse_n > len(labels):
                continue
            assembled = assemble_percat(domain, labels, src_caps, sources, fuse_n, iou)
            mp = pp_eval.eval_records(domain, assembled, split=args.split)
            trials.append({"fuse_n": fuse_n, "iou": iou, "mAP": mp})
            if best is None or mp > best["mAP"]:
                best = {"fuse_n": fuse_n, "iou": iou, "mAP": mp, "records": assembled}

        domain_records[domain] = best["records"]
        selection[domain] = {
            "best_mAP": best["mAP"], "best_fuse_n": best["fuse_n"], "best_iou": best["iou"],
            "single_best_mAP": ranked[0][1], "gain": best["mAP"] - ranked[0][1],
            "trials": sorted(trials, key=lambda t: -t["mAP"]),
        }
        print(f"{domain[:30]:30s} single={ranked[0][1]:6.2f} -> percat_fuse={best['mAP']:6.2f} "
              f"(+{best['mAP']-ranked[0][1]:5.2f}) [n={best['fuse_n']},iou={best['iou']}]", flush=True)
        (out_dir / "selection.json").parent.mkdir(parents=True, exist_ok=True)
        (out_dir / "selection.json").write_text(json.dumps(selection, indent=2, sort_keys=True) + "\n")

    zip_path = pp.write_aggregate(out_dir, domain_records)
    metrics = pp_eval.evaluate_aggregate(zip_path, out_dir / "metrics.json", split=args.split)
    print(f"\nPer-category-fuse aggregate mAP = {metrics['metrics']['mAP']:.4f}  -> {out_dir}")


if __name__ == "__main__":
    main()
