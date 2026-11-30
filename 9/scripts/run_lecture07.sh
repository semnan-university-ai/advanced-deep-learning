#!/usr/bin/env bash
set -euo pipefail
cd /srv/advanced-deep-learning
failed=0
run_pair() {
  local family="$1" mode name
  for mode in smoke full; do
    name="$family-$mode"
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$name"
    if ! scripts/run_experiment.sh "configs/lecture_07/$name.yaml" "experiments/lecture_07/$name"; then
      failed=1
      break
    fi
  done
}
run_pair clip-classification
run_pair clip-pet-classification
if .venv/bin/python scripts/prepare_coco_subset.py --train 256 --validation 128 --seed 42 > logs/lecture07-coco-preparation.log 2>&1; then
  .venv/bin/python - <<'EXTRACT'
from pathlib import Path
from zipfile import ZipFile
root = Path("datasets/coco2017")
with ZipFile(root / "annotations_trainval2017.zip") as archive:
    name = "annotations/instances_val2017.json"
    (root / name).write_bytes(archive.read(name))
EXTRACT
  for family in clip-retrieval masked-language masked-image blip-captioning coco-regions; do run_pair "$family"; done
  observations=experiments/lecture_07/blip-captioning-full/base-fp16-predictions.json
  if [[ -s "$observations" ]]; then
    review="$(mktemp -d "$PWD/logs/lecture07-caption-review.XXXXXXXX")"
    if .venv/bin/python scripts/review_caption_predictions.py "$observations" "$review"; then
      printf '%s\n' "$review" > logs/lecture07-caption-review.path
    fi
  fi
else
  printf 'COCO preparation failed. See logs/lecture07-coco-preparation.log.\n'
  failed=1
fi
if [[ -f datasets/vqa-v2/train-subset-42.json && -f datasets/vqa-v2/val-subset-42.json ]]; then
  run_pair blip-vqa
else
  printf 'VQA subset unavailable. Review publisher terms and prepare the subset.\n' | tee logs/lecture07-vqa-unavailable.log
  failed=1
fi
exit "$failed"
