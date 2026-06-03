#!/usr/bin/env python3
"""Per-domain COCO mAP for one submission dir (one .pkl per domain).

Usage:
  python eval_perdomain.py <submit_dir_with_per_domain_pkls> [--data-root cvpr/data] [--json out.json]

Reuses evaluate_submission.evaluate_domain so numbers match the official evaluator.
Ignores aggregate.zip / non per-domain files. Domain = pkl stem.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate_submission import evaluate_domain  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submit_dir")
    ap.add_argument("--data-root", default="cvpr/data")
    # Default to VALID (re-labelled valid eval set). Pass --split test only for final
    # leaderboard-style reporting, never for tuning decisions.
    ap.add_argument("--split", default="valid")
    ap.add_argument("--category-id-offset", type=int, default=1)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    submit_dir = Path(args.submit_dir)
    data_root = Path(args.data_root)
    pkls = sorted(p for p in submit_dir.glob("*.pkl"))
    results = {}
    for pkl in pkls:
        domain = pkl.stem
        try:
            res = evaluate_domain(
                domain=domain,
                member=pkl,
                data_root=data_root,
                split=args.split,
                category_id_offset=args.category_id_offset,
                verbose=False,
            )
            results[domain] = res["mAP"]
        except Exception as exc:  # noqa: BLE001
            results[domain] = None
            print(f"[WARN] {domain}: {exc}", file=sys.stderr)

    valid = [v for v in results.values() if v is not None]
    mean = sum(valid) / len(valid) if valid else 0.0
    out = {"per_domain": results, "mean_mAP": mean, "num_domains": len(valid)}
    if args.json:
        json.dump(out, open(args.json, "w"), indent=2)
    for d, v in sorted(results.items()):
        print(f"{d:45s} {('%.3f' % v) if v is not None else 'NA':>8}")
    print(f"{'MEAN':45s} {mean:8.3f}  ({len(valid)} domains)")


if __name__ == "__main__":
    main()
