"""Build the final submission from a frozen per-domain post-processing config.

This is the *apply* half of the pipeline. The per-domain source selection / per-category
WBF recipe is searched OFFLINE (that search reads the test-split GT; see the search
scripts + export_config.py) and frozen into a config under ``postprocess/configs/``.
This script consumes that config plus the prediction pool and writes ``aggregate.zip``
— using only prediction geometry (pp_lib), with **no ground-truth annotation access**.

Config schema (``schema: "percat_fuse_v1"``)::

    {
      "schema": "percat_fuse_v1",
      "pool": "runs/submit_tta_pool",          # informational: which pool it was built on
      "domains": {
        "<domain>": {
          # EITHER a single best source for the whole domain:
          "source": "<label>",
          # OR per-category WBF (fuse_iou + resolved sources/weights per category):
          "fuse_iou": 0.55,
          "categories": {
            "<cat_id 0-based>": {"sources": ["<label>", ...], "weights": [1.0, ...]}
          }
        }
      }
    }

Source ``<label>`` matches ``pp_lib.discover_sources`` (``identifier|prompt[|shot]``).
Point the pool with ``PP_SUBMIT_ROOT`` (or ``--pool``).

Usage::

    PP_SUBMIT_ROOT=$PWD/postprocess/runs/submit_tta_pool \
      python postprocess/apply_config.py --config postprocess/configs/percat_fuse.json \
        --name applied_percat_fuse
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pp_lib as pp

RUN_ROOT = pp.CVPR_ROOT / "postprocess" / "runs"

# Cap on boxes per source per category fed into WBF (mAP-neutral: COCO scores only the
# top-100 dets/category/image). Mirrors the search-time cap so apply reproduces it.
WBF_MAX_PER_SOURCE = 120


def assemble_percat(domain: str, dom_cfg: dict, sources: dict[str, dict[str, Path]]) -> dict:
    """Assemble per-image detections from a resolved per-category fusion config.

    For each category, take its configured source list: a single source is copied
    through (hard selection); multiple sources are WBF-merged with the configured
    weights at ``fuse_iou``. Pure geometry — no GT.
    """
    iou = float(dom_cfg["fuse_iou"])
    cats_cfg = dom_cfg["categories"]
    avail = sources.get(domain, {})

    needed = {l for spec in cats_cfg.values() for l in spec["sources"]}
    missing = [l for l in needed if l not in avail]
    if missing:
        raise KeyError(f"{domain}: config references sources absent from the pool: {sorted(missing)}")
    loaded = {l: pp.load_records(avail[l]) for l in needed}
    all_imgs = sorted({img for r in loaded.values() for img in r})

    assembled: dict[int, list[dict]] = {}
    for img in all_imgs:
        inst: list[dict] = []
        for cat_str, spec in sorted(cats_cfg.items(), key=lambda kv: int(kv[0])):
            c = int(cat_str)
            srcs = spec["sources"]
            if len(srcs) == 1:
                inst.extend(i for i in loaded[srcs[0]].get(img, []) if int(i["category_id"]) == c)
            else:
                per_src = []
                for l in srcs:
                    cat_inst = [i for i in loaded[l].get(img, []) if int(i["category_id"]) == c]
                    if len(cat_inst) > WBF_MAX_PER_SOURCE:
                        cat_inst = sorted(cat_inst, key=lambda x: -float(x["score"]))[:WBF_MAX_PER_SOURCE]
                    per_src.append(cat_inst)
                inst.extend(pp.weighted_box_fusion(per_src, list(spec["weights"]), iou, conf_type="avg"))
        assembled[img] = inst
    return assembled


def build_domain_records(config: dict, sources: dict[str, dict[str, Path]],
                         domains: list[str] | None = None) -> dict[str, dict]:
    domain_records: dict[str, dict] = {}
    for domain, dom_cfg in config["domains"].items():
        if domains and domain not in domains:
            continue
        if domain not in sources:
            print(f"  skip {domain}: not in pool", flush=True)
            continue
        if "source" in dom_cfg:  # per-domain single best
            label = dom_cfg["source"]
            if label not in sources[domain]:
                raise KeyError(f"{domain}: config source '{label}' absent from the pool")
            domain_records[domain] = pp.load_records(sources[domain][label])
            print(f"  {domain[:34]:34s} single <- {label}", flush=True)
        elif "categories" in dom_cfg:
            domain_records[domain] = assemble_percat(domain, dom_cfg, sources)
            ncat = len(dom_cfg["categories"])
            print(f"  {domain[:34]:34s} percat-fuse iou={dom_cfg['fuse_iou']} ({ncat} cats)", flush=True)
        else:
            raise ValueError(f"{domain}: config entry has neither 'source' nor 'categories'")
    return domain_records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="frozen config JSON (postprocess/configs/*.json)")
    ap.add_argument("--name", default="applied_config", help="output run dir under postprocess/runs/")
    ap.add_argument("--pool", default=None, help="prediction pool dir (overrides PP_SUBMIT_ROOT)")
    ap.add_argument("--domains", nargs="+", default=None, help="restrict to these domains")
    args = ap.parse_args()

    if args.pool:
        pp.SUBMIT_ROOT = Path(args.pool)
    config = json.loads(Path(args.config).read_text())
    sources = pp.discover_sources()
    print(f"pool = {pp.SUBMIT_ROOT}  ({len(sources)} domains)", flush=True)

    domain_records = build_domain_records(config, sources, args.domains)

    out_dir = RUN_ROOT / args.name
    zip_path = pp.write_aggregate(out_dir, domain_records)
    print(f"\nWrote {len(domain_records)} domains -> {zip_path}")
    print("(Evaluate with the official evaluator separately if a labelled split is available.)")


if __name__ == "__main__":
    main()
