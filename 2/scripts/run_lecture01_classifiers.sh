#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
failed=0
for dataset in mnist cifar10; do
  for seed in 42 123 2026; do
    for mode in smoke full; do
      name="$dataset-$mode-$seed"
      out="experiments/lecture_01/$name"
      printf '%s %s\n' "$(date -u +%FT%TZ)" "$name"
      if ! scripts/run_experiment.sh "configs/lecture_01/$name.yaml" "$out"; then
        printf 'Failed %s\n' "$name"
        failed=1
        break
      fi
    done
  done
done
exit "$failed"
