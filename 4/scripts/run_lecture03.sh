#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
failed=0
for dataset in oxford-pet coco; do
  if [[ "$dataset" == coco ]]; then
    if ! .venv/bin/python scripts/prepare_coco_subset.py --train 256 --validation 32 --seed 42 \
        > logs/lecture03-coco-preparation.log 2>&1; then
      printf 'COCO data preparation failed. See logs/lecture03-coco-preparation.log.\n'
      failed=1
      continue
    fi
  fi
  for mode in smoke full; do
    name="$dataset-lora-$mode"
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$name"
    if ! scripts/run_experiment.sh "configs/lecture_03/$name.yaml" "experiments/lecture_03/$name"; then
      printf 'Failed %s\n' "$name"
      failed=1
      break
    fi
  done
done
for mode in smoke full; do
  name="denoising-space-$mode"
  printf '%s %s\n' "$(date -u +%FT%TZ)" "$name"
  if ! scripts/run_experiment.sh "configs/lecture_03/$name.yaml" "experiments/lecture_03/$name"; then
    failed=1
    break
  fi
done
exit "$failed"
