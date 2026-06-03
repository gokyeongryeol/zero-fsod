"""Per-domain best single-source selection.

For every domain, evaluate every available source prediction set (read from the pool)
on the valid split (the re-labelled valid eval set), pick the best, and assemble a
domain-wise best aggregate. Caches per-(domain,source) mAP to scores_cache.json for reuse.

Usage:
    cd /workspace/cvpr && python postprocess/select_best.py --name perdomain_best
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pp_lib as pp
import pp_eval
from pp_search import RUN_ROOT, score_all_sources


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="perdomain_best")
    # Score selection on VALID (re-labelled valid eval set), never test.
    ap.add_argument("--split", default="valid")
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    scores = score_all_sources(args.split, refresh=args.refresh)
    sources = pp.discover_sources()

    out_dir = RUN_ROOT / args.name
    selection = {}
    domain_records = {}
    for domain in pp.all_domains():
        if domain not in scores or not scores[domain]:
            continue
        # defensive: only consider cached labels present in the current pool's sources
        avail = sources.get(domain, {})
        cand = {l: s for l, s in scores[domain].items() if l in avail}
        if not cand:
            continue
        best_label = max(cand, key=lambda k: cand[k])
        best_map = cand[best_label]
        selection[domain] = {"source": best_label, "mAP": best_map,
                             "all_sources": dict(sorted(cand.items(),
                                                        key=lambda kv: -kv[1]))}
        domain_records[domain] = pp.load_records(sources[domain][best_label])

    zip_path = pp.write_aggregate(out_dir, domain_records)
    metrics = pp_eval.evaluate_aggregate(zip_path, out_dir / "metrics.json", split=args.split)
    (out_dir / "selection.json").write_text(json.dumps(selection, indent=2, sort_keys=True) + "\n")

    print("\n=== Per-domain best source ===")
    for dom, info in sorted(selection.items()):
        print(f"  {info['mAP']:6.2f}  {dom:45s} {info['source']}")
    print(f"\nAssembled aggregate mAP = {metrics['metrics']['mAP']:.4f}  -> {out_dir}")


if __name__ == "__main__":
    main()
