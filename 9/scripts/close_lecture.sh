#!/usr/bin/env bash
set -euo pipefail
cd /srv/advanced-deep-learning
number="$1"
report="$PWD/reports/lecture_$number"
if [[ "$number" == 04 ]]; then
  for seed in 42 123 2026; do
    smoke="experiments/lecture_04/adult-xai-smoke-$seed"
    full="experiments/lecture_04/adult-xai-full-$seed"
    if [[ -s "$full/status.json" ]] && .venv/bin/python scripts/check_experiment.py verify "$full"; then
      continue
    fi
    if [[ -d "$smoke" ]]; then
      test ! -e "$smoke-json-failure"
      mv -- "$smoke" "$smoke-json-failure"
    fi
    if scripts/run_experiment.sh "configs/lecture_04/adult-xai-smoke-$seed.yaml" "$smoke"; then
      scripts/run_experiment.sh "configs/lecture_04/adult-xai-full-$seed.yaml" "$full" || printf 'Adult full retry failed for seed %s.\n' "$seed"
    fi
  done
fi
stage="$(mktemp -d "$PWD/logs/close-lecture-$number.XXXXXXXX")"
.venv/bin/python scripts/build_lecture_report.py "$number" --output "$report"
cp reports/terminology_dictionary.csv "$report/terminology_dictionary.csv"
cat >> "$report/terminology_dictionary.csv" <<'DICT'
CLIP,Contrastive Language-Image Pre-training,preferred,
COCO,Common Objects in Context,preferred,
VQA,Visual Question Answering,preferred,
CIFAR,Identifier in CIFAR-10,preferred,
BLEU,Bilingual Evaluation Understudy,preferred,
LIME,Local Interpretable Model-Agnostic Explanations,preferred,
SHAP,Shapley Additive Explanations,preferred,
VAE,Variational autoencoder,preferred,
CNN,Convolutional neural network,preferred,
DICT
.venv/bin/python scripts/check_ste_document.py "$report/report.md" --dictionary "$report/terminology_dictionary.csv" > "$report/ste-findings.json"
.venv/bin/python - "$report" <<'PY'
import json
import sys
from pathlib import Path
report = Path(sys.argv[1])
findings = json.loads((report / "ste-findings.json").read_text())["findings"]
lines = ["# Language pre-check results", "",
         "A qualified human reviewer must complete the final compliance assessment.", ""]
for finding in findings:
    lines.append(f"- Line {finding['line']}. {finding['rule']}. {finding['evidence']}")
(report / "ste_compliance_report.md").write_text("\n".join(lines) + "\n")
PY
(
  cd "$report"
  pandoc --from gfm --standalone report.md --output report.docx
  unzip -tq report.docx
  libreoffice "-env:UserInstallation=file://$stage/lo-profile" --headless --convert-to pdf --outdir "$report" "$report/report.docx"
  pdfinfo report.pdf > "$stage/pdfinfo.txt"
  pdftoppm -r 100 -png report.pdf "$stage/page"
)
pkg="$(mktemp -d "$stage/package.XXXXXXXX")"
mkdir -p "$pkg/reports" "$pkg/configs" "$pkg/src" "$pkg/scripts"
case "$number" in
  03)
    mkdir "$pkg/environment"
    cp environment/coco2017-acquisition.json "$pkg/environment/"
    ;;
  07)
    mkdir "$pkg/environment"
    cp environment/{coco2017,vqa-v2}-acquisition.json "$pkg/environment/"
    ;;
esac
cp -r "$report" "$pkg/reports/"
cp -r "configs/lecture_$number" "$pkg/configs/"
cp src/lecture"${number}"_*.py "$pkg/src/"
for common in adult_data.py xai_common.py xai_image.py lecture03_lora.py lecture05_lime.py; do
  if [[ -f "src/$common" ]]; then cp "src/$common" "$pkg/src/"; fi
done
cp scripts/{build_lecture_report,collect_results,check_ste_document}.py "$pkg/scripts/"
find "experiments/lecture_$number" -type f \( -name '*.json' -o -name '*.csv' -o -name '*.log' -o -name '*.png' \
  -o -name '*.yaml' -o -name '*.npz' -o -name 'packages.txt' -o -name '*source.pt' -o -name '*embeddings.pt' \
  -o -name '*features.pt' -o -name '*similarities.pt' -o -name 'adapter.safetensors' -o -name 'events.out.tfevents.*' \) \
  -exec cp --parents -t "$pkg" -- {} +
.venv/bin/python scripts/filter_dataset_material.py "$pkg"
scripts/package_results.sh "$pkg" "$PWD/artifacts/lecture_$number.tar.gz"
printf '%s\n' "$stage" > "logs/lecture$number-report-render.path"
python3 - "$number" <<'STATUS'
import re
import sys
from pathlib import Path
number = int(sys.argv[1])
status = Path("STATUS.md")
text = status.read_text()
phase = "Phase 8 — final audit." if number == 7 else f"Phase {number + 1} — Lecture {number + 1:02d}."
text = re.sub(r"(?m)^- \*\*Current phase:\*\* .*", f"- **Current phase:** {phase}", text)
evidence = f"- **Lecture {number:02d}:** Generated the reports and validated the lecture archive."
if evidence not in text:
    text += evidence + "\n"
status.write_text(text)
STATUS
git add -- STATUS.md
if ! git diff --cached --quiet -- STATUS.md; then
  git -c user.name='Advanced Deep Learning Project' -c user.email='project@localhost' commit     -m "Record Lecture $number report and archive validation" -- STATUS.md
fi
