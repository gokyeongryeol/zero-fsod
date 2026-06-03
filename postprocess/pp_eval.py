"""Metric-evaluation helpers split out of pp_lib.

These functions read a split's ground-truth annotations
(``cvpr/data/<domain>/<split>/_annotations.coco.json``) and run COCO eval, so they
are used ONLY by the OFFLINE search/scoring scripts (select_best, select_per_category,
percat_fuse, fuse_search, eval_perdomain, relabel_train). Keeping them here — out of
pp_lib — is what lets the committed pp_lib + apply_config stay free of any GT reference.

The search produces a frozen config (postprocess/configs/*.json); apply_config.py then
builds the final submission from that config without ever touching GT.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import pp_lib as pp

if str(pp.CVPR_ROOT) not in sys.path:
    sys.path.insert(0, str(pp.CVPR_ROOT))

from evaluate_submission import evaluate_domain, evaluate_submission  # noqa: E402

DATA_ROOT = pp.DATA_ROOT


def eval_records(domain: str, by_image: dict[int, list[dict]], split: str = "test") -> float:
    payload = pickle.dumps(pp.records_to_list(by_image))
    res = evaluate_domain(domain, payload, DATA_ROOT, split, 1, False)
    return float(res["mAP"])


def eval_records_full(domain: str, by_image: dict[int, list[dict]], split: str = "test") -> dict:
    payload = pickle.dumps(pp.records_to_list(by_image))
    return evaluate_domain(domain, payload, DATA_ROOT, split, 1, False)


def atomic_cache_put(path: Path, split: str, domain: str, label: str, value: dict) -> None:
    """Atomically merge {split: {domain: {label: value}}} into a shared JSON cache.

    Re-reads the on-disk cache, merges this one entry, and writes via a temp file +
    os.replace so concurrent writers cannot lose entries or leave a torn file. This
    fixes the race that previously corrupted percat_ap_cache.json.
    """
    import os
    import tempfile

    path = Path(path)
    cur = {}
    if path.exists():
        try:
            cur = json.loads(path.read_text())
        except json.JSONDecodeError:
            cur = {}
    cur.setdefault(split, {}).setdefault(domain, {})[label] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    with os.fdopen(fd, "w") as fh:
        json.dump(cur, fh, indent=2, sort_keys=True)
    os.replace(tmp, path)


def per_category_ap(domain: str, by_image: dict[int, list[dict]], split: str = "test") -> dict[int, float]:
    """Return {category_id (0-based): COCO AP} for one source on one domain.

    Used by per-category source selection. AP is the standard COCO AP@[.5:.95],
    area=all, maxDet=100, per category.
    """
    import contextlib
    import io

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    # Prefer the re-labelled (densified) eval set when present — see
    # evaluate_submission.resolve_annotation_path. Train+valid are re-labelled to densify
    # their sparse GT; test is never re-labelled (no-op there).
    from evaluate_submission import resolve_annotation_path
    ann = resolve_annotation_path(DATA_ROOT / domain / split)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        coco_gt = COCO(str(ann))
    fg_cat_ids = [int(c["id"]) for c in coco_gt.dataset.get("categories", []) if int(c.get("id", -1)) != 0]
    valid_img = {int(i) for i in coco_gt.getImgIds()}

    dets = []
    for img, inst in by_image.items():
        if int(img) not in valid_img:
            continue
        for i in inst:
            b = [float(x) for x in i["bbox"]]
            if b[2] <= 0 or b[3] <= 0:
                continue
            dets.append({"image_id": int(img), "category_id": int(i["category_id"]) + 1,
                         "bbox": b, "score": float(i["score"])})
    if not dets:
        return {c - 1: 0.0 for c in fg_cat_ids}
    with contextlib.redirect_stdout(buf):
        coco_dt = coco_gt.loadRes(dets)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.params.catIds = fg_cat_ids
        ev.evaluate()
        ev.accumulate()
    precision = ev.eval["precision"]  # [T,R,K,A,M]
    out = {}
    for k, cat in enumerate(fg_cat_ids):
        pr = precision[:, :, k, 0, -1]
        valid = pr[pr > -1]
        out[cat - 1] = float(valid.mean() * 100.0) if valid.size else 0.0
    return out


def evaluate_aggregate(zip_path: Path, out_json: Path, split: str = "test") -> dict:
    return evaluate_submission(
        zip_path,
        out_json,
        SimpleNamespace(data_root=DATA_ROOT, split=split, category_id_offset=1,
                        recursive=False, verbose=False),
    )
