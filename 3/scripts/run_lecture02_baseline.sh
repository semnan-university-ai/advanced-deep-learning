#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
failed=0
for schedule in linear squaredcos_cap_v2; do
  for mode in smoke full; do
    name="cifar-ddpm-$schedule-$mode"
    run="experiments/lecture_02/$name"
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$name"
    if ! scripts/run_experiment.sh "configs/lecture_02/$name.yaml" "$run"; then
      printf 'Failed %s\n' "$name"
      failed=1
      break
    fi
  done
done
for family in cifar-vae cifar-latent-cfg cifar-distill cifar-score_sde cifar-consistency; do
for mode in smoke full; do
  name="$family-$mode"
  printf '%s %s\n' "$(date -u +%FT%TZ)" "$name"
  if ! scripts/run_experiment.sh "configs/lecture_02/$name.yaml" "experiments/lecture_02/$name"; then
    printf 'Failed %s\n' "$name"
    failed=1
    break
  fi
done
done
exit "$failed"
