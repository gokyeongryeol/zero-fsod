"""Per-(domain, category) best-source selection.

COCO mAP is the mean of per-category AP, and each category's AP is independent of the
others. So instead of choosing one source for the whole domain, we can choose the best
source *for each category* and concatenate the per-category detections. This is a
strictly finer-grained selection than per-domain and can only match-or-beat it on the
metric it is tuned against (the valid split).

The selection is tuned on the VALID split (the re-labelled valid eval set), never the
held-out test set. Freeze the result with export_config.py and apply it to the test pool
with apply_config.py to produce the final submission.

Usage:
    cd /workspace/cvpr && python postprocess/select_per_category.py --name percat_best --topk 8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pp_lib as pp
import pp_eval
from pp_search import (RUN_ROOT, PERCAT_CACHE, score_all_sources,
                       load_percat_cache, ranked_candidates, build_src_caps)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="percat_best")
    # Score selection on VALID (re-labelled valid eval set), never test.
    ap.add_argument("--split", default="valid")
    ap.add_argument("--topk", type=int, default=8, help="candidate sources per domain (by domain mAP)")
    ap.add_argument("--domains", nargs="+", default=None, help="restrict to these domains")
    args = ap.parse_args()

    scores = score_all_sources(args.split)  # {domain: {label: mAP}}
    sources = pp.discover_sources()
    cache = load_percat_cache()
    cache.setdefault(args.split, {})

    out_dir = RUN_ROOT / args.name
    selection = {}
    domain_records = {}

    target_domains = args.domains or pp.all_domains()
    for domain in target_domains:
        if domain not in scores or not scores[domain]:
            continue
        # top-K candidates (filtered to the current pool) + their per-category AP (cached)
        labels, ranked = ranked_candidates(domain, scores, sources, args.topk)
        src_caps = build_src_caps(domain, labels, sources, args.split, cache)

        cats = sorted({c for caps in src_caps.values() for c in caps})
        # best source per category
        best_src_for_cat = {}
        for c in cats:
            best_src_for_cat[c] = max(labels, key=lambda l: src_caps[l].get(c, 0.0))

        # load needed source records once
        loaded = {l: pp.load_records(sources[domain][l]) for l in set(best_src_for_cat.values())}
        # assemble: per image, take each category's instances from that category's best source
        all_imgs = sorted({img for r in loaded.values() for img in r})
        assembled = {}
        for img in all_imgs:
            inst = []
            for c in cats:
                src_recs = loaded[best_src_for_cat[c]]
                for i in src_recs.get(img, []):
                    if int(i["category_id"]) == c:
                        inst.append(i)
            assembled[img] = inst
        domain_records[domain] = assembled

        domain_map = pp_eval.eval_records(domain, assembled, split=args.split)
        selection[domain] = {
            "domain_mAP_percat": domain_map,
            "single_best_mAP": ranked[0][1],
            "gain_vs_single": domain_map - ranked[0][1],
            "best_source_per_category": {str(c): best_src_for_cat[c] for c in cats},
            "per_category_ap_best": {str(c): src_caps[best_src_for_cat[c]].get(c, 0.0) for c in cats},
        }
        print(f"{domain[:30]:30s} single={ranked[0][1]:6.2f} -> percat={domain_map:6.2f} "
              f"(+{domain_map - ranked[0][1]:5.2f})", flush=True)
        (out_dir / "selection.json").parent.mkdir(parents=True, exist_ok=True)
        (out_dir / "selection.json").write_text(json.dumps(selection, indent=2, sort_keys=True) + "\n")

    zip_path = pp.write_aggregate(out_dir, domain_records)
    metrics = pp_eval.evaluate_aggregate(zip_path, out_dir / "metrics.json", split=args.split)
    print(f"\nPer-category aggregate mAP = {metrics['metrics']['mAP']:.4f}  -> {out_dir}")


if __name__ == "__main__":
    main()
