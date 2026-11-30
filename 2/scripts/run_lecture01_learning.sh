#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
failed=0
for experiment in cartpole embeddings; do
  for seed in 42 123 2026; do
    for mode in smoke full; do
      name="$experiment-$mode-$seed"
      printf '%s %s\n' "$(date -u +%FT%TZ)" "$name"
      if ! scripts/run_experiment.sh "configs/lecture_01/$name.yaml" "experiments/lecture_01/$name"; then
        printf 'Failed %s\n' "$name"
        failed=1
        break
      fi
    done
  done
done
exit "$failed"
