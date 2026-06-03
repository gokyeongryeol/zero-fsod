#!/bin/bash
# Re-classify saved submission pickles with the local adapt classifier.
# Loads only classifier.pt on the GPU (no detector call).
#
#   INPUT_IDENTIFIER=zero2.2 ADAPT_ARTIFACT_ROOT=output/zero2.2 \
#     K="1 3 5 10" PROMPT_TYPES="text visual" \
#     bash scripts/reclassify.sh
set -e

DATA_ROOT="${DATA_ROOT:-data}"
INPUT_ROOT="${INPUT_ROOT:-submit}"
INPUT_IDENTIFIER="${INPUT_IDENTIFIER:?set INPUT_IDENTIFIER}"
OUTPUT_IDENTIFIER="${OUTPUT_IDENTIFIER:-${INPUT_IDENTIFIER}_reclassified}"
ADAPT_ARTIFACT_ROOT="${ADAPT_ARTIFACT_ROOT:?set ADAPT_ARTIFACT_ROOT (holds <domain>/classifier.pt etc.)}"
K="${K:-1 3 5 10}"
PROMPT_TYPES="${PROMPT_TYPES:-text visual}"

python -m zero_fsod.cli.reclassify_submission \
    --base-root "${DATA_ROOT}" \
    --input-root "${INPUT_ROOT}" \
    --input-identifier "${INPUT_IDENTIFIER}" \
    --output-identifier "${OUTPUT_IDENTIFIER}" \
    --adapt-artifact-root "${ADAPT_ARTIFACT_ROOT}" \
    --k ${K} \
    --prompt-types ${PROMPT_TYPES} \
    "$@"
