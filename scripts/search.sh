#!/bin/bash
# Per-domain text-prompt alias search (scored on the VALID split).
#
#   API_URL=http://localhost:8080 IDENTIFIER=zero2.2 K=1 \
#     MAX_ALIASES_PER_CATEGORY=3 NUM_WORKERS=8 \
#     bash scripts/search.sh
set -e

API_URL="${API_URL:-http://localhost:8080}"
IDENTIFIER="${IDENTIFIER:?set IDENTIFIER, e.g. zero2.2}"
DATA_ROOT="${DATA_ROOT:-data}"
WORK_ROOT="${WORK_ROOT:-alias_search_runs}"
PHRASE_JSON="${PHRASE_JSON:-phrases.json}"
K="${K:-1}"
MAX_ALIASES_PER_CATEGORY="${MAX_ALIASES_PER_CATEGORY:-3}"
NUM_WORKERS="${NUM_WORKERS:-8}"

PYTHONUNBUFFERED=1 python -m zero_fsod.cli.search_text_aliases \
    --api-url "${API_URL}" \
    --phrase-json "${PHRASE_JSON}" \
    --data-root "${DATA_ROOT}" \
    --work-root "${WORK_ROOT}" \
    --identifier "${IDENTIFIER}" \
    --k "${K}" \
    --num-workers "${NUM_WORKERS}" \
    --max-aliases-per-category "${MAX_ALIASES_PER_CATEGORY}" \
    "$@"
