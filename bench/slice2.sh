#!/usr/bin/env bash
# CerebrasHLO slice-2 head-to-head bench (DESIGN.md §17.5).
#
# Quantifies what the slice-2 spatial composer buys on two patterns:
#   1. Standalone GEMM at M=K=N=56.
#      single-PE (examples/p1_gemm/gemm_56.mlir)
#        vs
#      16-PE SUMMA via the sub-rect template (examples/p3_gemm_subrect/run.sh).
#
#   2. Composed gemm+add at M=K=N=32.
#      single-PE-per-op (examples/p2_spatial_then_add/run_baseline.sh)
#        vs
#      slice-2d spatial (examples/p2_spatial_then_add/run.sh).
#
# Writes the cycle counts into bench/results/slice2.csv and prints a
# table. Single-PE-per-op above M=32 (composed) and M=56 (standalone)
# does not fit into PE memory — the graph composer's per-cell buffer
# is 4*M*N, and the standalone P1 emitter's A/B/C totals 3*M*N. The
# spatial path scales further because the work distributes.
set -uo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${REPO}"

mkdir -p bench/results
OUT=bench/results/slice2.csv
echo "case,kernel,m,cycles,fabric,tiles" > "${OUT}"

# Returns cycle_count after a fresh sim_stats.json lands.
read_stats() {
  python3 -c "import json,sys;d=json.load(open('sim_stats.json'));print(f\"{d['cycle_count']},{d['fabric_x']}x{d['fabric_y']},{d['hwtile_count']}\")"
}

# 1a. Standalone GEMM, single-PE M=56.
rm -f sim_stats.json
bash examples/p1_gemm/p1.sh gemm_56 >/dev/null 2>&1 || true
echo "standalone_gemm,single_pe,56,$(read_stats)" >> "${OUT}"

# 1b. Standalone GEMM, 16-PE SUMMA (sub-rect template) M=56.
rm -f sim_stats.json
bash examples/p3_gemm_subrect/run.sh >/dev/null 2>&1 || true
echo "standalone_gemm,spatial_16pe,56,$(read_stats)" >> "${OUT}"

# Reset the spatial-then-add example to M=32 for the composed bench
# (the single-PE baseline doesn't fit at M>32).
python3 - <<'PY'
import re, pathlib
p = pathlib.Path("examples/p2_spatial_then_add/spatial_then_add.xern.mlir")
txt = p.read_text()
txt = re.sub(r'", \d+>', '", 32>', txt)
txt = re.sub(r'", \d+>],', '", 32>],', txt)
p.write_text(txt)
PY

# 2a. Composed gemm+add, single-PE-per-op M=32.
rm -f sim_stats.json
bash examples/p2_spatial_then_add/run_baseline.sh >/dev/null 2>&1 || true
echo "composed_gemm_add,single_pe_per_op,32,$(read_stats)" >> "${OUT}"

# 2b. Composed gemm+add, slice-2d spatial (P=2 sub-block) M=32.
rm -f sim_stats.json
bash examples/p2_spatial_then_add/run.sh >/dev/null 2>&1 || true
echo "composed_gemm_add,slice2d_spatial,32,$(read_stats)" >> "${OUT}"

# Restore the spatial-then-add example to M=64 so other harnesses see
# the current ceiling, not the benchmarking size.
python3 - <<'PY'
import re, pathlib
p = pathlib.Path("examples/p2_spatial_then_add/spatial_then_add.xern.mlir")
txt = p.read_text()
txt = re.sub(r'", \d+>', '", 64>', txt)
txt = re.sub(r'", \d+>],', '", 64>],', txt)
p.write_text(txt)
PY

echo
echo "==== slice-2 head-to-head ===="
python3 - <<'PY'
import csv
rows = list(csv.DictReader(open("bench/results/slice2.csv")))
def fmt(c): return f"{int(c):>10,}"
print(f"{'case':22s} {'kernel':22s} {'M':>4s} {'cycles':>12s} {'fabric':>8s} {'tiles':>6s}")
print("-" * 80)
for r in rows:
    print(f"{r['case']:22s} {r['kernel']:22s} {r['m']:>4s} {fmt(r['cycles'])} {r['fabric']:>8s} {r['tiles']:>6s}")

# Speedups
def by(case, kernel):
    for r in rows:
        if r['case'] == case and r['kernel'] == kernel:
            return int(r['cycles'])
print()
sa, sb = by('standalone_gemm', 'single_pe'), by('standalone_gemm', 'spatial_16pe')
ca, cb = by('composed_gemm_add', 'single_pe_per_op'), by('composed_gemm_add', 'slice2d_spatial')
if sa and sb: print(f"standalone GEMM    @ M=56:  {sa/sb:.1f}x faster with spatial 16-PE SUMMA")
if ca and cb: print(f"composed gemm+add  @ M=32:  {ca/cb:.2f}x faster with slice-2d spatial")
PY
