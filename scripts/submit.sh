#!/bin/bash
# Generate submissions by calling a served detector.
#
# One served model per run. Point API_URL at the running detector server and set
# IDENTIFIER to name the output. To use a different checkpoint, serve it and
# rerun with a new API_URL / IDENTIFIER (or use --domain-api-url-template for a
# per-domain server map).
#
#   API_URL=http://localhost:8080 IDENTIFIER=zero2.2 \
#     K="1 3 5 10" PROMPT_TYPES="text visual" NUM_WORKERS=8 \
#     bash scripts/submit.sh
set -e

API_URL="${API_URL:-http://localhost:8080}"
IDENTIFIER="${IDENTIFIER:?set IDENTIFIER, e.g. zero2.2}"
DATA_ROOT="${DATA_ROOT:-data}"
OUTPUT_ROOT="${OUTPUT_ROOT:-submit}"
K="${K:-1 3 5 10}"
PROMPT_TYPES="${PROMPT_TYPES:-text visual}"
NUM_WORKERS="${NUM_WORKERS:-8}"

PYTHONUNBUFFERED=1 python -m zero_fsod.cli.get_submission \
    --api-url "${API_URL}" \
    --base-root "${DATA_ROOT}" \
    --output-root "${OUTPUT_ROOT}" \
    --identifier "${IDENTIFIER}" \
    --num-workers "${NUM_WORKERS}" \
    --k ${K} \
    --prompt-types ${PROMPT_TYPES} \
    "$@"
