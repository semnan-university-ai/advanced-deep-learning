#!/usr/bin/env bash
set -euo pipefail
cd /srv/advanced-deep-learning
integration="$(cat logs/integration-stage.path)"
install -m 644 "$integration/scripts/build_lecture_report.py" scripts/
git add -- scripts/build_lecture_report.py
if ! git diff --cached --quiet -- scripts/build_lecture_report.py; then
  git -c user.name='Advanced Deep Learning Project' -c user.email='project@localhost' commit -m 'Connect lecture report figures to source data' -- scripts/build_lecture_report.py
fi
if [[ ! -f artifacts/lecture_03.tar.gz.sha256 ]]; then
  bash scripts/close_lecture.sh 03 || printf 'Could not close Lecture 03. See the lecture queue log.\n'
fi
for lecture in 04 05 06; do
  failed=0
  case "$lecture" in
    04) families=(adult-xai cifar-xai cifar-vit);;
    05) families=(adult-lime cifar-lime);;
    06) families=(adult-shap wdbc-shap);;
  esac
  for family in "${families[@]}"; do
    for seed in 42 123 2026; do
      for mode in smoke full; do
        name="$family-$mode-$seed"
        folder="experiments/lecture_$lecture/$name"
        if [[ -r "$folder/status.json" ]] && .venv/bin/python scripts/check_experiment.py verify "$folder"; then
          continue
        fi
        printf '%s lecture_%s %s\n' "$(date -u +%FT%TZ)" "$lecture" "$name"
        if ! scripts/run_experiment.sh "configs/lecture_$lecture/$name.yaml" "$folder"; then
          failed=1
          break
        fi
      done
    done
  done
  printf '%s\n' "$failed" > "logs/lecture$lecture-experiments.exit"
  bash scripts/close_lecture.sh "$lecture" || printf 'Could not close Lecture %s. See the lecture queue log.\n' "$lecture"
done

stage07="$(cat logs/lecture07-stage.path)"
install -m 644 "$stage07"/environment/lecture07-{metrics.lock,wordnet.sha256} environment/
.runtime/bin/uv pip install --python .venv/bin/python --no-deps -r environment/lecture07-metrics.lock > logs/lecture07-metrics-install.log 2>&1
sha256sum -c environment/lecture07-wordnet.sha256 >> logs/lecture07-metrics-install.log
cp -R "$stage07/src" "$stage07/configs" "$stage07/scripts" .
git add -- src/lecture07_*.py configs/lecture_07 scripts/{run_lecture07.sh,prepare_vqa_subset.py,prefetch_lecture07.py,review_caption_predictions.py} environment/lecture07-{metrics.lock,wordnet.sha256}
git -c user.name='Advanced Deep Learning Project' -c user.email='project@localhost' commit -m 'Add Lecture 07 vision-language benchmarks'
bash scripts/run_lecture07.sh || printf 'Lecture 07 recorded failures or missing prerequisites.\n'
bash scripts/close_lecture.sh 07

for file in audit_classifier_metrics.py check_all_ste_reports.py record_render_review.py audit_smoke_evidence.py check_lecture_inventory.py audit_metric_pairs.py master_results.py audit_run_coverage.py validate_report_sources.py final_report.py render_final_report.sh build_final_package.sh; do
  install -m 750 "$integration/scripts/$file" "scripts/$file"
done
cp "$integration"/{DOWNLOAD_INSTRUCTIONS,REPRODUCTION_GUIDE}.md .
git add -- scripts/{audit_classifier_metrics.py,check_all_ste_reports.py,record_render_review.py,audit_smoke_evidence.py,check_lecture_inventory.py,audit_metric_pairs.py,master_results.py,audit_run_coverage.py,validate_report_sources.py,final_report.py,render_final_report.sh,build_final_package.sh} {DOWNLOAD_INSTRUCTIONS,REPRODUCTION_GUIDE}.md
git -c user.name='Advanced Deep Learning Project' -c user.email='project@localhost' commit -m 'Add final integration and evidence gates'
bash scripts/render_final_report.sh
