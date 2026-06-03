#!/bin/bash
# Collect the best per-domain alias-search pickles into one aggregate.zip.
#
#   IDENTIFIER_SLUG=zero2_2 bash scripts/collect.sh
set -e

WORK_ROOT="${WORK_ROOT:-alias_search_runs}"
OUTPUT_ROOT="${OUTPUT_ROOT:-submit}"
IDENTIFIER_SLUG="${IDENTIFIER_SLUG:?set IDENTIFIER_SLUG (slugified identifier), e.g. zero2_2}"

python -m zero_fsod.cli.collect_alias_search_submission \
    --search-path "${WORK_ROOT}/results/${IDENTIFIER_SLUG}" \
    --collect-path "${OUTPUT_ROOT}/${IDENTIFIER_SLUG}/text_with_alias_search" \
    --clean
