#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
root="$PWD"
out="$root/artifacts/advanced-deep-learning-final.tar.gz"
[[ ! -e "$out" && ! -e "$out.sha256" ]]
audit="$root/reports/final-audit"
mkdir -p "$audit"
.venv/bin/python scripts/audit_run_coverage.py --root "$root" --output "$audit"
.venv/bin/python scripts/master_results.py --root "$root" --output "$audit" --require-seven-lectures
.venv/bin/python scripts/audit_metric_pairs.py --root "$root" --output "$audit/metric-pairs.json"
.venv/bin/python scripts/audit_classifier_metrics.py experiments/lecture_01 "$audit/lecture01-classifier-recalculation.json"
.venv/bin/python scripts/audit_vision_predictions.py experiments/lecture_07 "$audit/vision-prediction-audit.json"
.venv/bin/python scripts/audit_smoke_evidence.py --output "$audit"
.venv/bin/python scripts/check_lecture_inventory.py --root "$PWD" --output "$audit/lecture-evidence.json"
for lecture in 01 02 03 04 05 06 07; do
  for file in report.md report.docx report.pdf ste_compliance_report.md terminology_dictionary.csv; do
    test -s "reports/lecture_$lecture/$file"
  done
  (
    cd artifacts
    sha256sum -c "lecture_$lecture.tar.gz.sha256"
  )
done
for file in FINAL_REPORT.md FINAL_REPORT.docx FINAL_REPORT.pdf FINAL_STE_COMPLIANCE_REPORT.md \
    FINAL_TERMINOLOGY_DICTIONARY.csv REPRODUCTION_GUIDE.md DOWNLOAD_INSTRUCTIONS.md; do
  test -s "$file"
done
.venv/bin/python scripts/record_render_review.py verify --root "$root" --record "$audit/render-review.json"
stage="$(mktemp -d "$root/logs/final-package.XXXXXXXX")"
pkg="$stage/package"
mkdir "$pkg"
git archive HEAD | tar -xf - -C "$pkg"
branch="$(git symbolic-ref HEAD)"
git bundle create "$pkg/project-history.bundle" "$branch"
git bundle verify "$pkg/project-history.bundle" > "$stage/git-bundle-verification.log"

for file in FINAL_REPORT.md FINAL_REPORT.docx FINAL_REPORT.pdf FINAL_STE_COMPLIANCE_REPORT.md \
    FINAL_TERMINOLOGY_DICTIONARY.csv REPRODUCTION_GUIDE.md DOWNLOAD_INSTRUCTIONS.md; do
  install -m 644 "$file" "$pkg/$file"
done
for lecture in 01 02 03 04 05 06 07; do
  cp -R "reports/lecture_$lecture" "$pkg/reports/"
done
install -m 644 reports/SETUP_STE_COMPLIANCE_REPORT.md "$pkg/reports/"
install -d "$pkg/reports/final-audit"
cp -R "$audit/." "$pkg/reports/final-audit/"
mkdir -p "$pkg/logs"
cp -R logs/setup-validation.HvEprTKy "$pkg/logs/"
for name in server-inspection.log server-post-restart.log install-system.log install-python.log \
    python-compatibility.log driver-restart.log fix-driver.log lecture01-classifiers.attempt1.log \
    lecture03-coco-preparation.log lecture03-prefetch.log lecture07-coco-preparation.log \
    lecture03-oxford-preparation.log lecture03-oxford-preparation.exit lecture07-prefetch.log lecture07-prefetch.exit lecture07-metrics-install.log \
    lecture07-vqa-unavailable.log dataset-agreement-status.tsv; do
  if [[ -f "logs/$name" ]]; then cp "logs/$name" "$pkg/logs/"; fi
done
accepted="$(cat logs/accepted-dataset-runs.path 2>/dev/null || true)"
if [[ "$accepted" == "$root/logs/accepted-dataset-runs."* && -d "$accepted" ]]; then
  for log in queue.log celeba-integrity.log vqa-preparation.log celeba.exit vqa.exit \
      disentanglement.log disentanglement.exit celeba-ddpm-recovery.log celeba-ddpm-recovery.exit; do
    install -m 644 "$accepted/$log" "$pkg/logs/accepted-datasets-$log"
  done
  grep -F 'Run the smoke test on the current commit.' "$accepted/celeba.log" > "$pkg/logs/celeba-ddpm-initial-launch.log"
fi
recovery="$(cat logs/lecture02-recovery.path 2>/dev/null || true)"
if [[ "$recovery" == "$root/logs/lecture02-recovery."* && -d "$recovery" ]]; then
  install -m 644 "$recovery/prior-queue.log" "$pkg/logs/lecture02-initial-queue.log"
  install -m 644 "$recovery/queue.log" "$pkg/logs/lecture02-recovery-queue.log"
  install -m 644 "$recovery/downstream.log" "$pkg/logs/lecture03-to-07-queue.log"
fi
contracts="$(cat logs/staged-model-contracts.path 2>/dev/null || true)"
if [[ "$contracts" == "$root/logs/staged-model-contracts."* && -f "$contracts/exit" ]]; then
  install -m 644 "$contracts/check.log" "$pkg/logs/lecture07-cpu-model-contracts.log"
fi
gradient_check="$(cat logs/guidance-numerical-contract.path 2>/dev/null || true)"
if [[ "$gradient_check" == "$root/logs/guidance-numerical-contract."* && -s "$gradient_check/check.json" ]]; then
  install -m 644 "$gradient_check/check.json" "$pkg/reports/final-audit/lecture02-guidance-cpu-check.json"
fi
distillation_check="$(cat logs/distillation-metric-check.path 2>/dev/null || true)"
if [[ "$distillation_check" == "$root/logs/distillation-metric-check."* && -s "$distillation_check/recomputed.json" ]]; then
  install -m 644 "$distillation_check/recomputed.json" "$pkg/reports/final-audit/lecture02-distillation-recalculation.json"
fi
oxford_check="$(cat logs/lecture03-oxford-paired-audit.path 2>/dev/null || true)"
if [[ "$oxford_check" == "$root/logs/lecture03-paired-audit."* && -s "$oxford_check/audit.json" ]]; then
  install -m 644 "$oxford_check/audit.json" "$pkg/reports/final-audit/lecture03-oxford-matched-observations.json"
fi
if [[ -f datasets/coco2017/subset-42.json ]]; then
  cp datasets/coco2017/subset-42.json "$pkg/environment/coco2017-subset-42.json"
fi
test -s "$audit/lecture02-sampler-recalculation.json"
for revision in boot-id-before-driver-restart.txt boot-id-after-driver-restart.txt; do
  if [[ -f "environment/$revision" ]]; then cp "environment/$revision" "$pkg/environment/"; fi
done
for name in apt-requested.txt apt-driver-fix.txt dpkg-before.tsv dpkg-after.tsv \
    dpkg-changes.diff python-installed.txt python-version.txt uv-wheel.sha256; do
  if [[ -f "environment/$name" ]]; then cp "environment/$name" "$pkg/environment/"; fi
done
find experiments -type f \( -name '*.json' -o -name '*.csv' -o -name '*.log' -o -name '*.png' \
    -o -name '*.yaml' -o -name '*.npz' -o -name 'packages.txt' -o -name '*source.pt' -o -name '*images.pt' \
    -o -name '*features.pt' -o -name '*embeddings.pt' -o -name '*similarities.pt' -o -name 'guidance-*.pt' \
    -o -name 'adapter.safetensors' -o -name 'events.out.tfevents.*' \) \
    ! -path 'experiments/lecture_02/celeba-*/*images*' -exec cp --parents -t "$pkg" -- {} +
for checkpoint in     experiments/lecture_01/{mnist-full-42,cifar10-full-42,ddpm-squaredcos_cap_v2-full}/latest.pt     experiments/lecture_02/{cifar-latent-cfg-full,cifar-vae-smoke,cifar-vae-full,cifar-ddpm-squaredcos_cap_v2-smoke,cifar-ddpm-squaredcos_cap_v2-full}/latest.pt; do
  test -s "$checkpoint"
  cp --parents -t "$pkg" -- "$checkpoint"
done
if find "$pkg" \( -name '.env*' -o -name '*.key' -o -name '*.pem' -o -name 'id_rsa*' \
    -o -name 'id_ed25519*' -o -name '*.tmp' -o -name '.runtime' -o -name '.venv' \) \
    -print -quit | grep -q .; then
  printf 'Unexpected private or temporary file in the package.\n' >&2
  exit 1
fi
.venv/bin/python scripts/filter_dataset_material.py "$pkg"
.venv/bin/python scripts/validate_report_sources.py --root "$pkg"   "$pkg/reports/SETUP_REPORT.md" "$pkg"/reports/lecture_*/report.md "$pkg/FINAL_REPORT.md"
.venv/bin/python - "$pkg" <<'EVIDENCE'
import csv
import sys
from pathlib import Path

package = Path(sys.argv[1]).resolve()
tables = ("master-results.csv", "failed-runs.csv")
for table in tables:
    with (package / "reports/final-audit" / table).open(newline="") as stream:
        field = "raw_result_path" if table == "master-results.csv" else "execution_log"
        paths = {row[field] for row in csv.DictReader(stream)}
    missing = []
    for relative in sorted(paths):
        target = (package / relative).resolve()
        if not relative or not target.is_relative_to(package) or not target.is_file():
            missing.append(relative)
    if missing:
        raise SystemExit(f"Missing packaged evidence for {table}: {missing}")
    print(f"{table}: {len(paths)} packaged evidence files")
EVIDENCE
.venv/bin/python scripts/check_package_credentials.py "$pkg"
scripts/package_results.sh "$pkg" "$out"
cp "$pkg/FINAL_MANIFEST.json" FINAL_MANIFEST.json
(
  cd artifacts
  sha256sum -c advanced-deep-learning-final.tar.gz.sha256
)
printf 'Package evidence: %s\n' "$stage"
