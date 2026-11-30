#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
failed=0
for schedule in linear squaredcos_cap_v2; do
  for mode in smoke full; do
    name="ddpm-$schedule-$mode"
    if ! scripts/run_experiment.sh "configs/lecture_01/$name.yaml" "experiments/lecture_01/$name"; then
      printf 'Failed %s\n' "$name"
      failed=1
      break
    fi
  done
done
exit "$failed"
