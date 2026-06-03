"""OFFLINE: freeze a finished percat_fuse search run into an apply_config.py config.

Reads the run's selection.json (best_fuse_n / best_iou per domain) plus the test-GT-
derived caches (scores_cache.json for domain ranking, percat_ap_cache.json for the
per-category AP that drives source ranking + WBF weights), and resolves them into a
fully self-contained config (per-category sources + weights + IoU). The resulting
config carries no GT itself and is consumed by the committed apply_config.py.

This script is part of the OFFLINE search (it depends on the GT-derived caches), so it
is intentionally NOT part of the committed apply path.

Usage::

    PP_SUBMIT_ROOT=$PWD/postprocess/runs/submit_tta_pool \
      python postprocess/export_config.py \
        --run runs/submit_tta_percat_fuse --topk 8 \
        --out configs/percat_fuse.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pp_lib as pp

RUN_ROOT = pp.CVPR_ROOT / "postprocess" / "runs"
SCORES_CACHE = RUN_ROOT / "scores_cache.json"
PERCAT_CACHE = RUN_ROOT / "percat_ap_cache.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="finished percat_fuse run dir (has selection.json)")
    ap.add_argument("--out", required=True, help="output config path")
    # Must match the split the search ran on (default valid) — reads scores_cache[split]
    # / percat_ap_cache[split]. The frozen config is split-agnostic and applied to the
    # test pool by apply_config.py.
    ap.add_argument("--split", default="valid")
    ap.add_argument("--topk", type=int, default=8, help="candidate sources per domain (must match the run)")
    ap.add_argument("--pool", default=None, help="pool dir (overrides PP_SUBMIT_ROOT)")
    args = ap.parse_args()

    if args.pool:
        pp.SUBMIT_ROOT = Path(args.pool)

    run = Path(args.run)
    if not run.is_absolute():
        run = pp.CVPR_ROOT / "postprocess" / run
    selection = json.loads((run / "selection.json").read_text())
    scores = json.loads(SCORES_CACHE.read_text()).get(args.split, {})
    percat = json.loads(PERCAT_CACHE.read_text()).get(args.split, {})
    sources = pp.discover_sources()

    out_domains = {}
    for domain, sel in selection.items():
        avail = sources.get(domain, {})
        if not avail or domain not in scores:
            print(f"  skip {domain}: missing from pool/scores", flush=True)
            continue
        ranked = sorted(((l, s) for l, s in scores[domain].items() if l in avail),
                        key=lambda kv: -kv[1])[:args.topk]
        labels = [l for l, _ in ranked]
        caps = {l: {int(k): v for k, v in percat.get(domain, {}).get(l, {}).items()} for l in labels}
        labels = [l for l in labels if caps.get(l)]   # only sources with a cached per-cat AP
        if not labels:
            print(f"  skip {domain}: no per-category AP cached", flush=True)
            continue

        fuse_n = int(sel["best_fuse_n"])
        iou = float(sel["best_iou"])
        cats = sorted({c for l in labels for c in caps[l]})
        cat_cfg = {}
        for c in cats:
            srcs = sorted(labels, key=lambda l: -caps[l].get(c, 0.0))[:fuse_n]
            if fuse_n == 1 or len(srcs) == 1:
                cat_cfg[str(c)] = {"sources": [srcs[0]], "weights": [1.0]}
            else:
                aps = [caps[l].get(c, 0.0) for l in srcs]
                mx = max(aps)
                w = [a / mx if mx > 0 else 1.0 for a in aps]
                cat_cfg[str(c)] = {"sources": srcs, "weights": w}
        out_domains[domain] = {"fuse_iou": iou, "categories": cat_cfg}
        print(f"  {domain[:34]:34s} fuse_n={fuse_n} iou={iou} cats={len(cats)}", flush=True)

    config = {
        "schema": "percat_fuse_v1",
        "source_run": str(run.relative_to(pp.CVPR_ROOT / "postprocess")),
        "pool": str(pp.SUBMIT_ROOT.relative_to(pp.CVPR_ROOT / "postprocess"))
                if str(pp.SUBMIT_ROOT).startswith(str(pp.CVPR_ROOT / "postprocess")) else str(pp.SUBMIT_ROOT),
        "topk": args.topk,
        "domains": out_domains,
    }
    out = Path(args.out)
    if not out.is_absolute():
        out = pp.CVPR_ROOT / "postprocess" / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    print(f"\nWrote config for {len(out_domains)} domains -> {out}")


if __name__ == "__main__":
    main()
