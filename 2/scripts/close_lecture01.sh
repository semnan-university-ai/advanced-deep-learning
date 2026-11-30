#!/usr/bin/env bash
set -euo pipefail
cd /srv/advanced-deep-learning
stage="$1"
while [[ ! -f logs/lecture01-transfer-retry.exit ]]; do
  if [[ ! -r /proc/9948/cmdline ]] || ! grep -azq lecture01-transfer-retry /proc/9948/cmdline; then
    printf 'Transfer retry ended without an exit record.\n' >&2
    exit 1
  fi
  sleep 10
done
cp "$stage/status/STATUS.md" "$stage/status/TODO.md" .
cp -R "$stage/src" "$stage/scripts" "$stage/configs" .
git add STATUS.md TODO.md src/lecture01_guidance.py scripts/report_lecture01.py scripts/close_lecture01.sh configs/lecture_01/guidance-*.yaml
git -c user.name='Advanced Deep Learning Project' -c user.email='project@localhost' commit -m 'Add a variational bound and classifier guidance demonstration'
for mode in smoke full; do
  if ! scripts/run_experiment.sh "configs/lecture_01/guidance-$mode.yaml" "experiments/lecture_01/guidance-$mode"; then
    printf 'Guidance %s failed.\n' "$mode"
    break
  fi
done
report="$PWD/reports/lecture_01"
.venv/bin/python scripts/report_lecture01.py --output "$report"
cp reports/terminology_dictionary.csv "$report/terminology_dictionary.csv"
cat >> "$report/terminology_dictionary.csv" <<'EOF'
CNN,Convolutional neural network,preferred,
DQN,Deep Q-network,preferred,
DDPM,Denoising diffusion probabilistic model,preferred,
DDIM,Denoising diffusion implicit model,preferred,
DPM-Solver,Diffusion sampling solver,preferred,
NMI,Normalized mutual information,preferred,
ARI,Adjusted Rand index,preferred,
MNIST,Handwritten digit data set,preferred,
CIFAR-10,Ten-class image data set,preferred,
EOF
.venv/bin/python scripts/check_ste_document.py "$report/report.md" --dictionary "$report/terminology_dictionary.csv" > "$report/ste-findings.json"
.venv/bin/python - "$report" <<'PY'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
findings = json.loads((root / "ste-findings.json").read_text())["findings"]
lines = ["# Lecture 01 language pre-check", "",
         "This automated check identifies possible issues.", "",
         "A qualified human reviewer must complete the final compliance assessment.", ""]
if findings:
    lines += ["## Findings for review", ""]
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
mkdir -p "$pkg/reports" "$pkg/experiments/lecture_01" "$pkg/configs" "$pkg/src" "$pkg/logs"
cp -r "$report" "$pkg/reports/"
cp -r configs/lecture_01 "$pkg/configs/"
cp src/lecture01_*.py "$pkg/src/"
cp logs/lecture01-*.log "$pkg/logs/"
find experiments/lecture_01 -type f \( -name '*.json' -o -name '*.csv' -o -name '*.log' -o -name '*.png' -o -name '*images.pt' -o -name 'guidance-*.pt' -o -name '*.yaml' -o -name '*.npz' -o -name 'packages.txt' \) -exec cp --parents -t "$pkg" -- {} +
scripts/package_results.sh "$pkg" "$PWD/artifacts/lecture_01.tar.gz"
stage02="$(cat logs/lecture02-baseline-stage.path)"
cp -R "$stage02/src" "$stage02/scripts" "$stage02/configs" .
chmod 750 scripts/run_lecture02_baseline.sh
git add scripts/report_lecture02.py scripts/close_lecture02.sh src/lecture02_ddpm.py src/lecture02_score.py src/lecture02_distill.py src/lecture02_autoencoder.py scripts/run_lecture02_baseline.sh configs/lecture_02
git -c user.name='Advanced Deep Learning Project' -c user.email='project@localhost' commit -m 'Add Lecture 02 CIFAR-10 diffusion baseline'
scripts/run_lecture02_baseline.sh || printf 'Lecture 02 recorded failed runs. See the run logs.
'
scripts/close_lecture02.sh
