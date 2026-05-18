#!/usr/bin/env python3
"""Property fuzzer for the CerebrasHLO composer + P4 passes (DESIGN.md §12.5).

Generates random multi-rectangle Fabric programs (linear chains, fan-outs,
stacked residual blocks) and runs cerebras-hlo-translate on each, asserting
the §12.5 property: the composer produces valid composed CSL **or** a typed
error — never a crash, never a silently-conflicting routing.

Checked per program:
  * the process does not crash (no signal / abort);
  * exit 0  => layout.csl / pe.csl / manifest.json / sourcemap.json exist,
               manifest.json is valid JSON, every @set_color_config (PE,color)
               is unique (no silent routing conflict), and no color exceeds
               the 24-color WSE budget;
  * exit !0 => a diagnostic is printed (a typed error, not a silent failure).

Run:  python3 test/fuzz/fuzz_composer.py [iterations] [seed]
"""
import json
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TRANSLATE = REPO / "build" / "bin" / "cerebras-hlo-translate"

DT2 = "!fabric.dtensor<f32, [16, 16]>"
DT1 = "!fabric.dtensor<f32, [16]>"


def _gemm_rect(rid, last, collect=None):
    """A rect with a @gemm of two fresh dist inputs."""
    head = (f"  %r{rid} = fabric.rect shape [1, 1] {{" if not last
            else "  fabric.rect shape [1, 1] {")
    body = [head,
            f'    %a{rid} = fabric.dist "A{rid}" : {DT2}',
            f'    %b{rid} = fabric.dist "B{rid}" : {DT2}',
            f"    %k{rid} = fabric.kernel @gemm(%a{rid}, %b{rid}) "
            f": ({DT2}, {DT2}) -> {DT2}"]
    return body, f"%k{rid}"


def _norm_rect(rid, src, last, collect=None):
    """A rect with a @rmsnorm of `src` (an SSA value) and a fresh gamma."""
    head = (f"  %r{rid} = fabric.rect shape [1, 1] {{" if not last
            else "  fabric.rect shape [1, 1] {")
    body = [head,
            f'    %g{rid} = fabric.dist "G{rid}" : {DT1}',
            f"    %k{rid} = fabric.kernel @rmsnorm({src}, %g{rid}) "
            f": ({DT2}, {DT1}) -> {DT2}"]
    return body, f"%k{rid}"


def _add_rect(rid, x, y, last):
    head = (f"  %r{rid} = fabric.rect shape [1, 1] {{" if not last
            else "  fabric.rect shape [1, 1] {")
    body = [head,
            f"    %k{rid} = fabric.kernel @add({x}, {y}) "
            f": ({DT2}, {DT2}) -> {DT2}"]
    return body, f"%k{rid}"


def _close(body, kval, last, collect=None):
    if last:
        body.append(f'    fabric.collect "{collect}", {kval} : {DT2}')
        body.append("    fabric.yield")
        body.append("  }")
    else:
        body.append(f"    fabric.yield {kval} : {DT2}")
        body.append(f"  }} -> {DT2}")


def gen_linear(rng):
    """gemm -> rmsnorm -> ... -> rmsnorm."""
    n = rng.randint(2, 30)
    L = ["fabric.program dims [40, 4] {"]
    body, prev = _gemm_rect(0, n == 1)
    _close(body, prev, n == 1, "Y")
    L += body
    prevr = "%r0"
    for i in range(1, n):
        last = i == n - 1
        body, kv = _norm_rect(i, prevr, last)
        _close(body, kv, last, "Y")
        L += body
        prevr = f"%r{i}"
    L.append("}")
    return "linear", n, "\n".join(L)


def gen_fanout(rng):
    """gemm root broadcast to K rmsnorm leaves."""
    k = rng.randint(2, 24)
    L = ["fabric.program dims [40, 4] {"]
    body, _ = _gemm_rect(0, False)
    _close(body, "%k0", False, "Y")
    L += body
    for i in range(1, k + 1):
        last = i == k
        body, kv = _norm_rect(i, "%r0", last)
        _close(body, kv, last, f"Y{i}")
        L += body
    L.append("}")
    return "fanout", k + 1, "\n".join(L)


def gen_residual(rng):
    """gemm root, then D stacked residual blocks  b(z) = z + rmsnorm(z)."""
    d = rng.randint(1, 26)
    L = ["fabric.program dims [60, 4] {"]
    body, _ = _gemm_rect(0, False)
    _close(body, "%k0", False, "Y")
    L += body
    prevr, rid = "%r0", 1
    for _ in range(d):
        body, kv = _norm_rect(rid, prevr, False)
        _close(body, kv, False, "Y")
        L += body
        normr = f"%r{rid}"
        rid += 1
        last = rid == 1 + 2 * d
        body, kv = _add_rect(rid, prevr, normr, last)
        _close(body, kv, last, "Y")
        L += body
        prevr = f"%r{rid}"
        rid += 1
    L.append("}")
    return "residual", 1 + 2 * d, "\n".join(L)


GENERATORS = [gen_linear, gen_fanout, gen_residual]


def check(kind, nrect, mlir):
    """Run translate; return None on success or a failure string."""
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "prog.mlir"
        src.write_text(mlir)
        out = Path(td) / "csl"
        try:
            p = subprocess.run([str(TRANSLATE), str(src), "-o", str(out)],
                               capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            return "translate timed out"
        if p.returncode < 0 or p.returncode >= 128:
            return f"crashed (signal, rc={p.returncode})"
        if p.returncode != 0:
            if not (p.stderr.strip() or p.stdout.strip()):
                return "non-zero exit with no diagnostic"
            return None  # a typed error — acceptable
        for f in ("layout.csl", "pe.csl", "manifest.json", "sourcemap.json"):
            if not (out / f).exists():
                return f"exit 0 but {f} missing"
        try:
            json.loads((out / "manifest.json").read_text())
        except json.JSONDecodeError as e:
            return f"manifest.json is not valid JSON: {e}"
        layout = (out / "layout.csl").read_text()
        seen = set()
        for m in re.finditer(r"@set_color_config\((\d+),\s*(\d+),\s*c(\d+)",
                             layout):
            pe_col, pe_row, color = m.groups()
            if int(color) > 23:
                return f"color {color} exceeds the 24-color WSE budget"
            key = (pe_col, pe_row, color)
            if key in seen:
                return (f"silent routing conflict: PE ({pe_col},{pe_row}) "
                        f"color c{color} configured twice")
            seen.add(key)
    return None


def main() -> int:
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 240
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1234
    if not TRANSLATE.exists():
        print(f"[fuzz] error: {TRANSLATE} not found — build first")
        return 1
    rng = random.Random(seed)
    failures = []
    by_kind = {}
    for i in range(iters):
        kind, nrect, mlir = rng.choice(GENERATORS)(rng)
        by_kind[kind] = by_kind.get(kind, 0) + 1
        fail = check(kind, nrect, mlir)
        if fail:
            failures.append((i, kind, nrect, fail, mlir))
    print(f"[fuzz] {iters} programs (seed {seed}): " +
          ", ".join(f"{k}={v}" for k, v in sorted(by_kind.items())))
    if failures:
        print(f"[fuzz] {len(failures)} FAILURE(S):")
        for i, kind, nrect, fail, mlir in failures[:5]:
            print(f"[fuzz]   #{i} {kind} ({nrect} rects): {fail}")
            print("\n".join("    " + ln for ln in mlir.splitlines()[:6]))
        return 1
    print(f"[fuzz] PASS — all {iters} programs composed cleanly or failed "
          "with a typed error; no crash, no silent routing conflict")
    return 0


if __name__ == "__main__":
    sys.exit(main())
