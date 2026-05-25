#!/usr/bin/env bash
# CerebrasHLO slice-3 stays-distributed bench (DESIGN.md §17.5 slice 3).
#
# Refreshes bench/results/slice3.csv by re-running the slice-2 and
# slice-3 emitter paths on the same xern.mlir inputs and recording
# cycle / tile / parity in a single CSV row per (case, path).
#
# Currently bench/results/slice3.csv is hand-curated from the runs
# captured in commits c74d8c7 and earlier. Rerun this script when
# the emitter or kernels change to refresh; it produces identical
# data (up to a few-cycle simulator non-determinism).

set -uo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${REPO}"

OUT=bench/results/slice3.csv
TMP=$(mktemp)

read_stats() {
  python3 -c "import json; d=json.load(open('sim_stats.json')); print(f\"{d['cycle_count']},{d['hwtile_count']}\")"
}

# Run one (xern, --prefer-distributed?) pair, captures cycles+parity.
# Args: label kind_string xern_path translate_extra_flags
run_one() {
  local label="$1" path="$2" xern="$3" extra_translate="$4" extra_xernopt="${5:-}"
  local work=examples/p2_spatial_distributed/_bench_${label}_${path}
  local fabric=${work}.fabric.mlir
  rm -rf "${work}" "${fabric}"
  ./build/bin/cerebras-hlo-opt --xern-to-fabric${extra_xernopt:+="${extra_xernopt}"} "${xern}" -o "${fabric}" >>"${TMP}" 2>&1 || return 1
  ./build/bin/cerebras-hlo-translate ${extra_translate} "${fabric}" -o "${work}" >>"${TMP}" 2>&1 || return 1
  local params fdims
  params=$(python3 -c "import json;print(json.load(open('${work}/manifest.json'))['cslc_params'])")
  fdims=$(python3 -c "import json;print(json.load(open('${work}/manifest.json'))['fabric_dims'])" | tr -d '[] ')
  limactl shell cs_sdk -- bash -lc "cd '${REPO}' && python3 runtime/cerebrashlo/cslc_driver.py \
    --source-dir '${work}' --top layout.csl --out out \
    --arch wse3 --fabric-dims ${fdims} --fabric-offsets 4,1 --params ${params} --channels 1" >>"${TMP}" 2>&1 || return 1
  rm -f sim_stats.json
  if [ "${path}" = "slice3" ]; then
    limactl shell cs_sdk -- bash -lc "cd '${REPO}' && cs_python examples/p2_spatial_distributed/run_distributed_generic.py \
      --artifact '${work}/out' --manifest '${work}/manifest.json'" >>"${TMP}" 2>&1 || return 1
  else
    # slice 2 — use the example's own runner if it exists, otherwise skip.
    case "${label}" in
      gemm_add)     run_py=examples/p2_spatial_then_add/run_spatial_then_add.py ;;
      gemm_gelu)    run_py=examples/p2_spatial_then_gelu/run_spatial_then_gelu.py ;;
      gemm_rmsnorm) run_py=examples/p2_spatial_then_rmsnorm/run_spatial_then_rmsnorm.py ;;
      chain_add_add) run_py=examples/p2_two_gemms_chained/run_chained.py ;;
      *) echo "  (no slice2 runner for ${label}, skipping)" >>"${TMP}"; return 0 ;;
    esac
    limactl shell cs_sdk -- bash -lc "cd '${REPO}' && cs_python ${run_py} \
      --artifact '${work}/out' --manifest '${work}/manifest.json'" >>"${TMP}" 2>&1 || return 1
  fi
  local parity
  parity=$(tail -50 "${TMP}" | grep -E "parity OK — max abs error" | tail -1 | sed -E 's/.*error ([0-9.e+-]+).*/\1/')
  echo "${label},${path}: $(read_stats) parity=${parity}"
  rm -rf "${work}" "${fabric}"
}

# Headline cases.
echo "running headline cases (M=64) — see ${OUT} for the full curated table"
run_one gemm_add slice2 examples/p2_spatial_then_add/spatial_then_add.xern.mlir ""
run_one gemm_add slice3 examples/p2_spatial_then_add/spatial_then_add.xern.mlir "--prefer-distributed"
run_one gemm_gelu slice2 examples/p2_spatial_then_gelu/spatial_then_gelu.xern.mlir ""
run_one gemm_gelu slice3 examples/p2_spatial_then_gelu/spatial_then_gelu.xern.mlir "--prefer-distributed"
run_one gemm_rmsnorm slice2 examples/p2_spatial_then_rmsnorm/spatial_then_rmsnorm.xern.mlir ""
run_one gemm_rmsnorm slice3 examples/p2_spatial_then_rmsnorm/spatial_then_rmsnorm.xern.mlir "--prefer-distributed"
run_one chain_add_add slice2 examples/p2_two_gemms_chained/chained_64.xern.mlir ""
run_one chain_add_add slice3 examples/p2_two_gemms_chained/chained_64.xern.mlir "--prefer-distributed"

# Slice-3-only transformer sub-blocks — no slice-2 dispatch supports
# these (softmax, attention fusion, pre-norm chains).
run_one gemm_softmax      slice3 examples/p2_spatial_then_softmax/spatial_then_softmax.xern.mlir "--prefer-distributed" "gemm-grid=4"
run_one attention_fused   slice3 examples/p2_attention_fused/attention_fused.xern.mlir          "--prefer-distributed" "gemm-grid=4"
run_one prenorm_ffn       slice3 examples/p2_prenorm_ffn/prenorm_ffn.xern.mlir                  "--prefer-distributed" "gemm-grid=4"
run_one prenorm_attention slice3 examples/p2_prenorm_attention/prenorm_attention.xern.mlir     "--prefer-distributed" "gemm-grid=4"

echo
echo "=== bench/results/slice3.csv (curated headline numbers) ==="
column -t -s, "${OUT}"
rm -f "${TMP}"
