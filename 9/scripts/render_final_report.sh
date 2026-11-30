#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
audit="$PWD/reports/final-audit"
stage="$(mktemp -d "$PWD/logs/final-report.XXXXXXXX")"
.venv/bin/python scripts/audit_run_coverage.py --output "$audit" || printf "Some full configurations still require evidence. See the run coverage audit.\n"
.venv/bin/python scripts/master_results.py --output "$audit" --require-seven-lectures
.venv/bin/python scripts/audit_metric_pairs.py --output "$audit/metric-pairs.json"
.venv/bin/python scripts/audit_classifier_metrics.py experiments/lecture_01 "$audit/lecture01-classifier-recalculation.json"
.venv/bin/python scripts/audit_vision_predictions.py experiments/lecture_07 "$audit/vision-prediction-audit.json"
.venv/bin/python scripts/audit_smoke_evidence.py --output "$audit"
.venv/bin/python scripts/audit_sampler_metrics.py experiments/lecture_02 "$audit/lecture02-sampler-recalculation.json"
.venv/bin/python scripts/check_lecture_inventory.py --root "$PWD" --output "$audit/lecture-evidence.json"
for lecture in 01 02 03 04 05 06 07; do
  test -s "reports/lecture_$lecture/report.md"
  test -s "reports/lecture_$lecture/report.docx"
  test -s "reports/lecture_$lecture/report.pdf"
done
.venv/bin/python scripts/final_report.py "$audit" FINAL_REPORT.md
.venv/bin/python scripts/check_all_ste_reports.py
.venv/bin/python scripts/validate_report_sources.py reports/SETUP_REPORT.md reports/lecture_*/report.md FINAL_REPORT.md
pandoc --from gfm --standalone FINAL_REPORT.md --output FINAL_REPORT.docx
unzip -tq FINAL_REPORT.docx
libreoffice "-env:UserInstallation=file://$stage/lo-profile" --headless --convert-to pdf --outdir "$PWD" FINAL_REPORT.docx
pdfinfo FINAL_REPORT.pdf
pdftoppm -r 120 -png FINAL_REPORT.pdf "$stage/page"
printf 'Review the report page images in %s before final packaging.\n' "$stage"
