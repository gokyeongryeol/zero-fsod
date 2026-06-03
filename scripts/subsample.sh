#!/bin/bash
# Build representative 1/3/5/10-shot annotation files for every domain.
# Data prep only — does not call the detector.
#
#   DATA_ROOT=data K="1 3 5 10" bash scripts/subsample.sh
set -e

DATA_ROOT="${DATA_ROOT:-data}"
K="${K:-1 3 5 10}"

for data_path in "${DATA_ROOT}"/*; do
    [ -d "$data_path" ] || continue
    data_name=$(basename "$data_path")
    echo "== ${data_name} =="
    python -m zero_fsod.cli.subsample_shots \
        --annotation_file "${DATA_ROOT}/${data_name}/train/_annotations.coco.json" \
        --image_root "${DATA_ROOT}/${data_name}/train/" \
        --k ${K}
done
