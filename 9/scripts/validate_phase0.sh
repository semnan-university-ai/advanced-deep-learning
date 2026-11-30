#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export HF_HUB_DISABLE_TELEMETRY=1 CUDA_VISIBLE_DEVICES=0
mkdir -p logs
run_dir="$(mktemp -d logs/setup-validation.XXXXXXXX)"
trap 'printf "Validation evidence: %s\n" "$run_dir"' EXIT
inspect_status=0
driver_status=0
imports_status=0
gpu_status=0
sudo -n scripts/check_system.sh > "$run_dir/system.log" 2>&1 || inspect_status=$?
nvidia-smi --id=0 --query-gpu=index,name,driver_version,memory.total --format=csv \
  > "$run_dir/gpus.csv" 2> "$run_dir/driver.stderr" || driver_status=$?
.venv/bin/python scripts/validate_setup.py \
  > "$run_dir/imports-and-document-generation.log" 2>&1 || imports_status=$?
.venv/bin/python scripts/verify_gpu.py > "$run_dir/single-gpu.json" \
  2> "$run_dir/single-gpu.stderr" || gpu_status=$?
printf '{"inspection_exit":%s,"driver_exit":%s,"imports_and_documents_exit":%s,"single_gpu_exit":%s}\n' \
  "$inspect_status" "$driver_status" "$imports_status" "$gpu_status" | tee "$run_dir/status.json"
(( inspect_status == 0 && driver_status == 0 && imports_status == 0 && gpu_status == 0 ))
