#!/usr/bin/env cs_python
"""N=3 chained debug runner — nonblock launch + per-PE state probe."""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "runtime"))

import numpy as np  # noqa: E402
from cerebras.sdk.runtime.sdkruntimepybind import (  # noqa: E402
    SdkRuntime, MemcpyDataType, MemcpyOrder,
    SimfabConfig, get_simulator)


def log(*args):
    print(*args, flush=True)


def snake(k, P):
    r, w = k // P, k % P
    return (w if r % 2 == 0 else P - 1 - w), r


def to_cliff(mat, P, Q, slab_size):
    out = np.zeros(mat.size, dtype=mat.dtype)
    M, N = mat.shape
    Mt, Nt = M // P, N // Q
    for r in range(P):
        for c in range(Q):
            slab = mat[r * Mt:(r + 1) * Mt, c * Nt:(c + 1) * Nt]
            base = (r * Q + c) * slab_size
            out[base:base + slab_size] = slab.T.ravel()
    return out


def to_snake(mat, P, Mt, Nt):
    flat = np.zeros(mat.size, dtype=mat.dtype)
    for k in range(P * P):
        col, row = snake(k, P)
        slab = mat[row * Mt:(row + 1) * Mt, col * Nt:(col + 1) * Nt]
        flat[k * Mt * Nt:(k + 1) * Mt * Nt] = slab.T.ravel()
    return flat


def probe(rt, P, M, Mt, Kt, Nt, block_origins, consumers, num_blocks):
    """Read per-PE A_tile and report nonzero status across the grid."""
    log("\n[probe] === per-PE A_tile status ===")
    for bi in range(num_blocks):
        cx, cy = block_origins[bi]
        log(f"[probe] block {bi} origin ({cx},{cy}):")
        for py in range(P):
            row = []
            for px in range(P):
                try:
                    a = rt.read_symbol(cx + px, cy + py, "A", dtype="float32")
                    nz = int(np.count_nonzero(a))
                    row.append(f"{nz:3d}")
                except Exception as e:
                    row.append("ERR")
            log(f"[probe]   row {py}: " + " ".join(row))
    log("[probe] === per-consumer D status ===")
    for ci in range(num_blocks):
        cx, cy = consumers[ci]
        try:
            d = rt.read_symbol(cx, cy, "C_in", dtype="float32")
            nz = int(np.count_nonzero(d))
            log(f"[probe]   cons{ci} ({cx},{cy}): C_in nonzero count = {nz}")
        except Exception as e:
            log(f"[probe]   cons{ci} ({cx},{cy}): {e}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--core-dir", required=True)
    ap.add_argument("--timeout", type=float, default=60.0)
    args = ap.parse_args()

    m = json.loads(Path(args.manifest).read_text())
    P = m["P"]
    Mt = m["Mt"]; Kt = m["Kt"]; Nt = m["Nt"]
    N = m["num_chained_blocks"]
    M = Mt * P
    block_origins = m["block_origins"]
    consumers = m["consumers"]
    log(f"[debug] P={P} M=K=N={M} N_blocks={N}")
    log(f"[debug] block_origins={block_origins}")
    log(f"[debug] consumers={consumers}")

    rng = np.random.default_rng(0)
    A1 = rng.random((M, M), dtype=np.float32)
    Bs = [rng.random((M, M), dtype=np.float32) for _ in range(N)]
    Ds = [rng.random((M, M), dtype=np.float32) for _ in range(N)]

    # Plain artifact-path SdkRuntime. We rely on nonblock launch + d2h
    # to read Y back without throwing on kernel stalls.
    rt = SdkRuntime(args.artifact)
    rt.load()
    rt.run()
    log("[debug] runtime running; staging h2d")

    rt.memcpy_h2d(
        rt.get_id("A"), to_cliff(A1, P, P, Mt * Kt),
        block_origins[0][0], block_origins[0][1], P, P, Mt * Kt,
        streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
        order=MemcpyOrder.ROW_MAJOR, nonblock=True)
    for i in range(N):
        rt.memcpy_h2d(
            rt.get_id("B"), to_cliff(Bs[i], P, P, Kt * Nt),
            block_origins[i][0], block_origins[i][1], P, P, Kt * Nt,
            streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
            order=MemcpyOrder.ROW_MAJOR, nonblock=True)
        rt.memcpy_h2d(
            rt.get_id("D"), to_snake(Ds[i], P, Mt, Nt),
            consumers[i][0], consumers[i][1], 1, 1, M * M,
            streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
            order=MemcpyOrder.ROW_MAJOR, nonblock=True)
    log("[debug] h2d queued; launching nonblock")

    task = rt.launch("main", nonblock=True)
    log("[debug] launch returned task; polling")

    deadline = time.time() + args.timeout
    while time.time() < deadline:
        try:
            if rt.is_task_done(task):
                log("[debug] task done!")
                break
        except Exception as e:
            log(f"[debug] is_task_done raised: {e}")
            break
        time.sleep(2.0)
    else:
        log(f"[debug] TIMEOUT after {args.timeout}s — task NOT done; probing")
        try:
            probe(rt, P, M, Mt, Kt, Nt, block_origins, consumers, N)
        except Exception as e:
            log(f"[debug] probe raised: {e}")
            traceback.print_exc()
        try:
            log(f"[debug] dumping core to {args.core_dir}")
            rt.dump_core(args.core_dir)
            rt.dump_elf_core(args.core_dir)
        except Exception as e:
            log(f"[debug] dump_core raised: {e}")
        try:
            rt.stop()
        except Exception:
            pass
        return 1

    # Task said done — try a non-blocking d2h to see what came back.
    M2 = M * M
    out = np.zeros(M2, dtype=np.float32)
    cx, cy = consumers[-1]
    try:
        rt.memcpy_d2h(
            out, rt.get_id("Y"), cx, cy, 1, 1, M2,
            streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
            order=MemcpyOrder.ROW_MAJOR, nonblock=False)
        log(f"[debug] d2h success; Y nonzero count: {int(np.count_nonzero(out))}")
        log(f"[debug] Y first 8: {out[:8]}")
        log(f"[debug] Y last 8:  {out[-8:]}")
    except Exception as e:
        log(f"[debug] d2h raised: {e}")
        traceback.print_exc()

    try:
        rt.stop()
    except Exception:
        pass

    # Also d2h each intermediate consumer's C_in to localize where the chain broke.
    for ci in range(N):
        cx, cy = consumers[ci]
        try:
            buf = np.zeros(M2, dtype=np.float32)
            rt.memcpy_d2h(
                buf, rt.get_id("C_in"), cx, cy, 1, 1, M2,
                streaming=False, data_type=MemcpyDataType.MEMCPY_32BIT,
                order=MemcpyOrder.ROW_MAJOR, nonblock=False)
            log(f"[debug] cons{ci}({cx},{cy}) C_in nonzero={int(np.count_nonzero(buf))} first8={buf[:8]}")
        except Exception as e:
            log(f"[debug] cons{ci} C_in d2h raised: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
