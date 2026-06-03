# zero-fsod

A few-shot object detection (FSOD) **submission pipeline** that treats the
detector as an HTTP service. Given a handful of annotated examples per
class, it builds text / visual prompts, calls a served zero-shot detector to
detect those classes on new images, and turns the detections into COCO
submissions — then optionally calibrates, re-classifies, alias-searches and
ensembles them into a final result.

This is the code used for the **Foundational FSOD challenge at CVPR 2026**,
run on the **rf20-vl-fsod** benchmark (20 detection domains).

The detector (referred to as **ZERO**) is **not** part of this repository. No
model weights or model source are included; the detector is reached only over
HTTP via a small client.

```
            this repo (public)                              infra (private)
┌───────────────────────────────────────────┐         ┌────────────────────────┐
│  prompts  ──▶  ZeroAPIClient.predict_image│ ─-HTTP─▶│                        │
│                                           │         │  ZERO detector server  │
│  COCO submission   ◀──────   detections   │ ◀────── │                        │
│  (evaluate / search / reclassify / fuse)  │         └────────────────────────┘
└───────────────────────────────────────────┘
```

## The detector service contract

The pipeline expects an HTTP detector exposing a single prediction endpoint
(the reference deployment uses [litserve](https://github.com/Lightning-AI/litserve)):

```
POST {base_url}/invocations
GET  {base_url}/ping            # health
```

Request body:

```jsonc
{
  "search_image": "<URL | data:image/...;base64,... | server-side path>",
  "queries": [
    {
      "prompt_image": "<image>",        // omit/"" for text prompts
      "prompts": [
        {"text": "person", "box": [],   // empty box => text prompt
         "box_threshold": 0.03, "multimodal_threshold": 0.03},
        {"text": "person", "box": [x1,y1,x2,y2],  // box => visual/semantic prompt
         "box_threshold": 0.03, "multimodal_threshold": 0.03}
      ]
    }
  ],
  "apply_nms": "batched_nms",   // or null
  "apply_topk": 300,            // or null
  "apply_area_filter": null,
  "iou_threshold": 0.5
}
```

Response body:

```jsonc
{
  "output": [
    {"frame_index": null,
     "scores": [0.91, ...],
     "labels": [0, ...],
     "boxes":  [[x1,y1,x2,y2], ...],
     "text":   ["person", ...]}
  ]
}
```

Any detector that honours this contract works. See
[`zero_fsod/client.py`](zero_fsod/client.py) for the exact client.

## Install

```bash
pip install -e .
```

`torch` / `torchvision` (box ops + the optional local re-classifier) and
`transformers` / `peft` (the optional re-classifier and the DINO subsampler) are
heavy; install the build that matches your CUDA/CPU setup first if needed.

## Data layout

Download the **rf20-vl-fsod** dataset (the challenge's 20-domain benchmark) and
lay it out under `data/`, one directory per domain. Everything is run from a
project root holding `data/` (and, after running, `submit/`). Each domain
follows the COCO few-shot convention:

```
data/<domain>/
  train/_annotations.coco.json            # full train annotations
  train/_annotations_{1,3,5,10}_shot.coco.json   # produced by subsample
  valid/_annotations.coco.json            # used for tuning / alias search
  test/_annotations.coco.json             # used only for the final submission
  train|valid|test/<images...>
```

Class aliases live in each category's `aliases` field; extra alias candidates for
the search live in `phrases.json` (`{domain: {class: [alias, ...]}}`).

## Pipeline

Point `API_URL` at your running detector. Each step has a thin wrapper in
`scripts/` and a module CLI (`python -m zero_fsod.cli.<tool>`).

```bash
# 0) representative k-shot annotation files (DINO k-center; no detector)
bash scripts/subsample.sh

# 1) submissions for a served checkpoint
API_URL=http://localhost:8080 IDENTIFIER=zero2.2 bash scripts/submit.sh
#    -> submit/zero2.2/<text|visual>/<k>_shot/<domain>.pkl + aggregate.zip

# 2) COCO mAP
IDENTIFIERS=zero2.2 bash scripts/evaluate.sh

# 3) per-domain text-alias search (scored on VALID)
API_URL=http://localhost:8080 IDENTIFIER=zero2.2 K=1 bash scripts/search.sh
IDENTIFIER_SLUG=zero2_2 bash scripts/collect.sh

# 4) (optional) calibrate per-class thresholds + train a second-stage classifier
#    -> writes prompts.json / classifier.pt / classifier_config.json per domain
python -m zero_fsod.cli.calibrate --api-url http://localhost:8080 \
  --dataset-dir data/<domain> --output-dir artifacts/zero2.2/<domain> \
  --phrases-json phrases.json
#    then feed them back into submission:
API_URL=http://localhost:8080 IDENTIFIER=zero2.2_adapt \
  bash scripts/submit.sh --adapt-artifact-root artifacts/zero2.2 \
    --use-adapt-prompts --use-adapt-classifier

# 5) (optional) re-classify saved proposals with a local classifier (GPU, no detector)
INPUT_IDENTIFIER=zero2.2 ADAPT_ARTIFACT_ROOT=artifacts/zero2.2 \
  bash scripts/reclassify.sh

# 6) (optional) fuse several models' prediction pools into a final submission
#    see postprocess/README.md
```

### Serving multiple checkpoints

The detector serves one model per URL. To run several checkpoints
(`tiny` / `base` / `large`, named `zero1.2` / `zero2.1` / `zero2.2`), serve each
separately and rerun with a different `API_URL` + `IDENTIFIER`, or pass
`--domain-api-url-template 'http://host:{port}/...'` when a different checkpoint
is served per domain.

## Tools

| CLI module | Wrapper | What it does |
|---|---|---|
| `zero_fsod.cli.subsample_shots` | `scripts/subsample.sh` | Pick representative k-shot exemplars per class (DINOv3 + k-center). No detector. |
| `zero_fsod.cli.calibrate` | — | Per-domain: calibrate F1-optimal per-class thresholds (on valid), add `phrases.json` aliases, train a second-stage classifier. Writes `prompts.json` / `classifier.pt` / `classifier_config.json`. |
| `zero_fsod.cli.get_submission` | `scripts/submit.sh` | Detect every image via the API; write COCO submission pickles + `aggregate.zip`. Supports tiling / hflip / multi-scale TTA (client-side) and an optional local re-classifier. |
| `zero_fsod.cli.search_text_aliases` | `scripts/search.sh` | Greedy per-domain alias search on VALID, from a one-pass detection cache. |
| `zero_fsod.cli.collect_alias_search_submission` | `scripts/collect.sh` | Gather the best per-domain alias pickles into one `aggregate.zip`. No detector. |
| `zero_fsod.cli.reclassify_submission` | `scripts/reclassify.sh` | Re-classify saved proposals with a local classifier. No detector. |
| `zero_fsod.cli.evaluate_submission` | `scripts/evaluate.sh` | COCO mAP for a submission. No detector. |
| `postprocess/` | — | Train-free fusion of several models' prediction pools. No detector. |

## Test-time augmentation

`--tile-size`, `--tta-hflip` and `--tta-scales` are performed **client-side**:
the image is tiled / flipped / resized before the API call and the returned
boxes are mapped back to original coordinates, so the detector API stays a plain
`predict_image(image, queries)` call. Multi-scale resizing keeps the detector's
default 1333/800 longest-edge aspect cap.

## Calibration & second-stage classifier

`zero_fsod.cli.calibrate` adapts the detector to one domain without touching its
weights. It runs two detection rounds over the API — class names, then class
names plus aliases read from `phrases.json` (this replaces the original
VLM-based prompt generator) — calibrates F1-optimal per-class score thresholds
on the **valid** split, and trains a small second-stage classifier (ViT or
SigLIP head) on detector proposals (GT boxes as positives, unmatched detections
as background). It writes `prompts.json`, `classifier.pt` and
`classifier_config.json`, which `get_submission` / `reclassify_submission`
consume via `--adapt-artifact-root` + `--use-adapt-prompts` /
`--use-adapt-classifier`.

For both the train and calibration splits it prefers a densified
`merged_annotation_fuse.json` when present (same convention as the evaluator) —
this gives cleaner classifier negatives, since sparse ground truth otherwise
mislabels real objects the detector found as background. Pass
`--no-prefer-relabeled` to force the raw `_annotations.coco.json`.

## Evaluation policy

All tuning — alias search, threshold calibration and the post-processing fusion
search — is scored on the **valid** split. The held-out **test** split is used
only to produce the final submission.

If a split directory contains a densified `merged_annotation_fuse.json` — a
re-labelled annotation file produced by an external relabeling pipeline (not
included in this repo) — the evaluator prefers it as the ground truth; otherwise
it falls back to the standard `_annotations.coco.json`.

## Library use

```python
from zero_fsod import ZeroAPIClient

client = ZeroAPIClient("http://localhost:8080")
out = client.predict_image(
    "image.jpg",
    queries=[{"prompts": [
        {"text": "forklift", "box": [], "box_threshold": 0.03, "multimodal_threshold": 0.03},
    ]}],
)
print(out[0]["boxes"], out[0]["scores"], out[0]["text"])
```

## Scope

Detector **training** is intentionally out of scope: it requires the detector's
internals and cannot run through the API. This repository covers everything that
treats the detector as a service — prompting, inference, threshold calibration,
the (small, local) second-stage classifier, search and ensembling.
