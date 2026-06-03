# Post-processing

These tools improve submissions **without retraining and without calling the
detector**. They operate purely on already-generated prediction pickles in a
*pool*, so the whole pipeline runs offline (the only GPU-free, detector-free part
of the repo).

**Split policy (no test leakage):** all source selection / fusion search is
scored on the **valid** split. The chosen recipe is frozen with
`export_config.py` and applied to the **test** pool by `apply_config.py` to
produce the final submission.

## Module map

| File | Role |
|---|---|
| `pp_lib.py` | pure prediction ops (discover, NMS / soft-NMS / WBF, aggregate I/O) — no GT |
| `pp_eval.py` | GT-reading metric helpers (COCO mAP / per-category AP); prefers the re-labelled eval set |
| `pp_search.py` | shared search helpers (score cache, candidate ranking, per-cat AP cache, `assemble_percat`) |
| `select_best.py` | per-domain single best source |
| `select_per_category.py` | per-(domain, category) best source |
| `percat_fuse.py` | per-category WBF fusion search (best results) |
| `fuse_search.py` | per-domain multi-strategy fusion search |
| `eval_perdomain.py` | per-domain COCO mAP for a directory of per-domain pickles |
| `export_config.py` → `apply_config.py` | freeze the valid-derived recipe → apply to the test pool (GT-free) |

`pp_eval` / `eval_perdomain` import `evaluate_submission` from the repo root,
which is a shim re-exporting `zero_fsod.evaluation` (so `pip install -e .` must be
done first, or the repo root must be on `PYTHONPATH`).

## Building a pool

A *pool* is a directory tree of prediction pickles to fuse — typically several
models' / prompt-types' submissions for the same domains, e.g.:

```
postprocess/runs/<pool>/<source-name>/<domain>.pkl
```

Generate the per-model submissions with `scripts/submit.sh` (one per served
checkpoint), then arrange them under a pool directory. `PP_SUBMIT_ROOT` points
the scripts at the pool to score.

## How to run

Run from the repo root. Steps share caches, so later ones are cheap.

```bash
export PP_SUBMIT_ROOT=$PWD/postprocess/runs/all20_pool_valid   # the (valid) pool

# 1. Score every source on every domain + per-domain best single source.
python postprocess/select_best.py --name perdomain_best

# 2. Per-category best-source routing.
python postprocess/select_per_category.py --name percat_best --topk 8

# 3. Per-category WBF fusion (best).
python postprocess/percat_fuse.py --name percat_fuse --topk 8
python postprocess/percat_fuse.py --name percat_fuse_wide --topk 8 --wide

# 4. Freeze the valid-derived recipe and apply it to the TEST pool (GT-free).
python postprocess/export_config.py --run runs/percat_fuse --topk 8 \
  --out configs/percat_fuse.json
PP_SUBMIT_ROOT=$PWD/postprocess/runs/<test_pool> \
  python postprocess/apply_config.py --config configs/percat_fuse.json \
    --name applied_percat_fuse        # -> runs/applied_percat_fuse/aggregate.zip
```

Each run writes `runs/<name>/aggregate.zip`, `metrics.json` and `selection.json`.
Caches (`runs/scores_cache.json`, `runs/percat_ap_cache.json`) make re-runs
instant; pass `--refresh` to `select_best.py` after adding new sources.
