#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
failed=0
for variant in feature_extraction fine_tuning random_initialization; do
  for mode in smoke full; do
    name="transfer-$variant-$mode"
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$name"
    if ! scripts/run_experiment.sh "configs/lecture_01/$name.yaml" "experiments/lecture_01/$name"; then
      printf 'Failed %s\n' "$name"
      failed=1
      break
    fi
  done
done
exit "$failed"
