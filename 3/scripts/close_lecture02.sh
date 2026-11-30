#!/usr/bin/env bash
set -euo pipefail
cd /srv/advanced-deep-learning
report_only=false
archive="$PWD/artifacts/lecture_02.tar.gz"
if [[ ${1:-} == --report-only ]]; then
  report_only=true
  archive="${2:-$archive}"
  stage="$(mktemp -d "$PWD/logs/lecture02-report-refresh.XXXXXXXX")"
else
  stage="$(cat logs/lecture02-baseline-stage.path)"
fi
if [[ -e "$archive" || -e "$archive.sha256" ]]; then
  printf 'Choose a new archive path. The previous archive still exists.\n' >&2
  exit 1
fi
report="$PWD/reports/lecture_02"
fix_file=logs/lecture02-guidance-fix.path
if ! "$report_only" && [[ -s "$fix_file" ]]; then
  fix="$(cat "$fix_file")"
  install -m 644 "$fix/src/lecture02_ddpm.py" src/
  install -m 644 "$fix"/recovery/configs/lecture_02/*.yaml configs/lecture_02/
  git add -- src/lecture02_ddpm.py configs/lecture_02/cifar-latent-cfg-stable-{smoke,full}.yaml
  git -c user.name='Advanced Deep Learning Project' -c user.email='project@localhost' commit     -m 'Recover classifier guidance from the trained CIFAR-10 checkpoint'
  for mode in smoke full; do
    name="cifar-latent-cfg-stable-$mode"
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$name"
    if ! scripts/run_experiment.sh "configs/lecture_02/$name.yaml" "experiments/lecture_02/$name"; then
      printf 'Failed %s. See the run log.\n' "$name"
      break
    fi
  done
fi
.venv/bin/python scripts/report_lecture02.py --output "$report"
cp reports/terminology_dictionary.csv "$report/terminology_dictionary.csv"
cat >> "$report/terminology_dictionary.csv" <<'CSV'
DDPM,Denoising diffusion probabilistic model,preferred,
DDIM,Denoising diffusion implicit model,preferred,
VAE,Variational autoencoder,preferred,
CFG,Classifier-free guidance,preferred,
FID,Fréchet Inception Distance,preferred,
KID,Kernel Inception Distance,preferred,
LPIPS,Learned Perceptual Image Patch Similarity,preferred,
MSE,Mean squared error,preferred,
CIFAR-10,Ten-class image data set,preferred,
CIFAR,Identifier in CIFAR-10,preferred,
CSV
.venv/bin/python scripts/check_ste_document.py "$report/report.md" --dictionary "$report/terminology_dictionary.csv" > "$report/ste-findings.json"
.venv/bin/python - "$report" <<'PY'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
findings = json.loads((root / "ste-findings.json").read_text())["findings"]
lines = ["# Lecture 02 language pre-check", "",
         "A qualified human reviewer must complete the final compliance assessment.", ""]
for finding in findings:
    lines.append(f"- Line {finding['line']}. {finding['rule']}. {finding['evidence']}")
(root / "ste_compliance_report.md").write_text("\n".join(lines) + "\n")
PY
(
  cd "$report"
  pandoc --from gfm --standalone report.md --output report.docx
  libreoffice "-env:UserInstallation=file://$stage/lo-profile" --headless --convert-to pdf --outdir "$report" "$report/report.docx"
  unzip -tq report.docx
  pdfinfo report.pdf
  pdftoppm -r 100 -png report.pdf "$stage/report-page"
)
pkg="$(mktemp -d "$stage/package.XXXXXXXX")"
mkdir -p "$pkg/reports" "$pkg/configs" "$pkg/src" "$pkg/logs" "$pkg/environment"
cp environment/celeba-acquisition.json "$pkg/environment/"
cp -r "$report" "$pkg/reports/"
cp -r configs/lecture_02 "$pkg/configs/"
cp src/lecture02_*.py "$pkg/src/"
mkdir -p "$pkg/scripts"
cp scripts/{report_lecture02,plot_sampler_comparison,audit_sampler_metrics,collect_results,report_lecture01}.py "$pkg/scripts/"
if [[ -f logs/lecture02-recovery.path ]]; then
  queue="$(cat logs/lecture02-recovery.path)"
  cp "$queue/prior-queue.log" "$pkg/logs/initial-queue.log"
fi
find experiments/lecture_02 -type f \( -name '*.json' -o -name '*.csv' -o -name '*.log' -o -name '*.png' -o -name '*images.pt' -o -name '*features.pt' -o -name '*.yaml' -o -name 'packages.txt' \) \
    ! -path 'experiments/lecture_02/celeba-*/*images*' -exec cp --parents -t "$pkg" -- {} +
.venv/bin/python scripts/filter_dataset_material.py "$pkg"
scripts/package_results.sh "$pkg" "$archive"
printf '%s\n' "$stage" > logs/lecture02-report-render.path
if "$report_only"; then exit 0; fi
python3 - <<'STATUS'
from pathlib import Path
status = Path("STATUS.md")
text = status.read_text().replace("Phase 2 — Lecture 02.", "Phase 3 — Lecture 03.")
text += "- **Lecture 02:** Generated the reports and validated the lecture archive. See the run results and failure inventory.\n"
status.write_text(text)
STATUS
git add -- STATUS.md
git -c user.name='Advanced Deep Learning Project' -c user.email='project@localhost' commit -m 'Record the Lecture 02 report and archive' -- STATUS.md
stage03="$(cat logs/lecture03-stage.path)"
cp -R "$stage03/src" "$stage03/configs" "$stage03/scripts" .
chmod 750 scripts/run_lecture03.sh
git add -- src/lecture03_lora.py src/lecture03_space.py configs/lecture_03 scripts/{prepare_coco_subset.py,prefetch_lecture03.py,run_lecture03.sh}
git -c user.name='Advanced Deep Learning Project' -c user.email='project@localhost' commit -m 'Add Lecture 03 Stable Diffusion adapter comparisons'
scripts/run_lecture03.sh
