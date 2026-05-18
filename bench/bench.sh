#!/usr/bin/env bash
# CerebrasHLO benchmark harness (DESIGN.md §12 — C).
#
# Runs each kernel example through its full pipeline and captures the CSL
# simulator's cycle count from sim_stats.json (the simulator writes it to the
# cwd after each run). Produces bench/results/summary.csv and per-kernel
# sim_stats snapshots.
set -uo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${REPO}"
mkdir -p bench/results
SUMMARY=bench/results/summary.csv
echo "kernel,cycle_count,simulated_tiles,fabric" > "${SUMMARY}"

# run_one <name> <orchestrator> [args...]
run_one() {
  local name="$1"
  shift
  echo "[bench] === ${name} ==="
  rm -f sim_stats.json
  if ! "$@" >/dev/null 2>&1; then
    echo "[bench] ${name}: FAILED"
    return
  fi
  if [ ! -f sim_stats.json ]; then
    echo "[bench] ${name}: no sim_stats.json produced"
    return
  fi
  cp sim_stats.json "bench/results/${name}.sim_stats.json"
  local cyc tiles fx
  cyc=$(python3 -c "import json;print(json.load(open('sim_stats.json'))['cycle_count'])")
  tiles=$(python3 -c "import json;print(json.load(open('sim_stats.json'))['simulated_tile_count'])")
  fx=$(python3 -c "import json;d=json.load(open('sim_stats.json'));print(f\"{d['fabric_x']}x{d['fabric_y']}\")")
  echo "[bench] ${name}: ${cyc} cycles  (${tiles} simulated tiles, fabric ${fx})"
  echo "${name},${cyc},${tiles},${fx}" >> "${SUMMARY}"
}

run_one gemm_single_pe        examples/p1_gemm/p1.sh gemm
run_one gemm_spatial_16pe     examples/p3_gemm/p3.sh
run_one attention_single_pe   examples/p3_attention/p3_attn.sh
run_one attention_spatial_16pe examples/p3_spatial_attention/p3_spatial_attn.sh
run_one flash_attention_16pe  examples/p3_flash_attention/p3_flash.sh
run_one rmsnorm_single_pe     examples/p3_rmsnorm/p3_rmsnorm.sh
run_one pipeline_gemm_rmsnorm      examples/p5_pipeline/p5_pipeline.sh
run_one pipeline_attention_rmsnorm examples/p5_attn_pipeline/run.sh

echo
echo "[bench] ===== cycle-count summary ====="
column -t -s, "${SUMMARY}"
