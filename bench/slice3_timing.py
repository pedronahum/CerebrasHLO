#!/usr/bin/env python3
"""
slice3_timing.py — per-region cycle decomposition for a slice-3 chain.

Reads the timer buffer that pe_distributed.csl writes when launched with
enable_timing:1, picks PE (Cb, Rb), reconstructs 48-bit timestamps, and
prints a table of per-stage and per-phase cycle deltas:

  Setup     : MAIN_START -> stage 0 entry
  SUMMA k   : stage k entry -> SUMMA done
  Post-op k : SUMMA done -> post-op done
  Promote k : post-op done -> next-stage entry (C->A promote / widen_d)
  Unblock   : last post-op done -> UNBLOCK (final narrow + sys.unblock)
  TOTAL     : MAIN_START -> UNBLOCK

Slot layout (3 u16 words per stamp, 222 u16 total):
  STAGE_BASE = 0
  stamps[3*k + 0] = stage k start
  stamps[3*k + 1] = stage k SUMMA done
  stamps[3*k + 2] = stage k post-op done
  stamps[72]      = MAIN_START
  stamps[73]      = UNBLOCK_AT

Usage:
    cs_python bench/slice3_timing.py --artifact <csl/out> \\
                                     --manifest <csl/manifest.json>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

THIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(THIS))
from runtime.cerebrashlo.sdk_runtime import CerebrasRuntime  # noqa: E402

TIMER_SLOTS = 222  # 74 stamps × 3 u16


def decode_stamps(words: np.ndarray) -> np.ndarray:
    """Each timestamp is 3 u16 little-endian words; combine into u64."""
    assert words.dtype == np.uint16 and words.size == TIMER_SLOTS
    stamps = np.empty(TIMER_SLOTS // 3, dtype=np.uint64)
    for k in range(TIMER_SLOTS // 3):
        w0, w1, w2 = words[3 * k], words[3 * k + 1], words[3 * k + 2]
        stamps[k] = np.uint64(w0) | (np.uint64(w1) << np.uint64(16)) | (
            np.uint64(w2) << np.uint64(32)
        )
    return stamps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--manifest", required=True)
    args = ap.parse_args()

    m = json.loads(Path(args.manifest).read_text())
    P = m["P"]
    Cb, Rb = m["origin"]
    num_stages = m.get("num_stages", 1)

    with CerebrasRuntime(args.artifact) as rt:
        # NB the kernel was launched by the prior runner. We just d2h
        # the timer buffer here — the simulator state is preserved.
        # Actually CerebrasRuntime spins a fresh runtime, so this
        # script is meant to be wrapped: caller launches the kernel
        # (with enable_timing:1), then calls this script with the same
        # artifact. The runner_with_timing.sh does both in one process.
        raw = rt.d2h_u16("timer", 1, 1, TIMER_SLOTS, x=Cb, y=Rb)

    words = raw.reshape(TIMER_SLOTS).astype(np.uint16)
    stamps = decode_stamps(words)

    STAGE_BASE = 0
    MAIN_START = 3 * 24
    UNBLOCK_AT = 3 * 24 + 1
    main_start = int(stamps[MAIN_START])
    unblock = int(stamps[UNBLOCK_AT])
    total = unblock - main_start

    rows = []
    if num_stages > 0:
        first_stage_start = int(stamps[STAGE_BASE + 0])
        rows.append(("Setup (pre-stage 0)", first_stage_start - main_start))

    last_postop = main_start
    for k in range(num_stages):
        ss = int(stamps[STAGE_BASE + 3 * k + 0])
        sd = int(stamps[STAGE_BASE + 3 * k + 1])
        pd = int(stamps[STAGE_BASE + 3 * k + 2])
        promote = ss - last_postop if k > 0 else None
        if promote is not None:
            rows.append((f"Promote/widen -> stage {k}", promote))
        rows.append((f"SUMMA stage {k}", sd - ss))
        rows.append((f"Post-op stage {k}", pd - sd))
        last_postop = pd
    rows.append(("Final unblock", unblock - last_postop))
    rows.append(("TOTAL", total))

    # Format
    print(f"Per-region timing — PE ({Cb}, {Rb}), N={num_stages} stages")
    print(f"{'Region':<32} {'Cycles':>10}  {'% Total':>8}")
    print("-" * 56)
    for name, cyc in rows:
        pct = (100.0 * cyc / total) if total > 0 else 0
        marker = " <==" if name == "TOTAL" else ""
        print(f"{name:<32} {cyc:>10}  {pct:>7.1f}%{marker}")

    # Aggregated rollup
    summa = sum(cyc for name, cyc in rows if name.startswith("SUMMA stage"))
    postop = sum(cyc for name, cyc in rows if name.startswith("Post-op stage"))
    promote = sum(cyc for name, cyc in rows if name.startswith("Promote"))
    setup = next((cyc for name, cyc in rows if name.startswith("Setup")), 0)
    final = next((cyc for name, cyc in rows if name == "Final unblock"), 0)
    print()
    print(f"Rollup    SUMMA={summa} ({100*summa/total:.1f}%)  "
          f"Post-op={postop} ({100*postop/total:.1f}%)  "
          f"Promote={promote} ({100*promote/total:.1f}%)  "
          f"Setup={setup}  Unblock={final}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
