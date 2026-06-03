#!/bin/bash
# Evaluate submissions with COCO mAP (offline; no detector).
#
#   OUTPUT_ROOT=submit IDENTIFIERS="zero1.2 zero2.1 zero2.2" \
#     K="1 3 5 10" PROMPT_TYPES="text visual" SPLIT=test \
#     bash scripts/evaluate.sh
set -e

DATA_ROOT="${DATA_ROOT:-data}"
OUTPUT_ROOT="${OUTPUT_ROOT:-submit}"
IDENTIFIERS="${IDENTIFIERS:?set IDENTIFIERS, e.g. zero2.2}"
K="${K:-1 3 5 10}"
PROMPT_TYPES="${PROMPT_TYPES:-text visual}"
SPLIT="${SPLIT:-test}"

python -m zero_fsod.cli.evaluate_submission \
    --data-root "${DATA_ROOT}" \
    --output-root "${OUTPUT_ROOT}" \
    --identifier ${IDENTIFIERS} \
    --prompt-types ${PROMPT_TYPES} \
    --k ${K} \
    --split "${SPLIT}"
