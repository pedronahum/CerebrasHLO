#!/usr/bin/env python3
"""CerebrasHLO cslc driver — compiles CSL programs with the Cerebras toolchain.

The `cslc` toolchain only runs inside the `cs_sdk` Lima VM (it execs
`singularity` against the SDK `.sif`). This driver works from either side:

  * Inside the cs_sdk VM  -> calls `cslc` directly.
  * On the macOS host     -> re-runs itself inside the VM via `limactl`.

It caches place-and-route results: a recompile is skipped when every `.csl`
source file and every flag is byte-identical to the previous build (`cslc`
place-and-route is slow — DESIGN.md §8).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

VM_NAME = os.environ.get("CEREBRAS_VM", "cs_sdk")


def _have_cslc() -> bool:
    """True when `cslc` is directly callable (i.e. we are inside the VM)."""
    return shutil.which("cslc") is not None


def _cache_key(source_dir: Path, flags: list) -> str:
    """A digest of every `.csl` source plus the exact flag list."""
    h = hashlib.sha256()
    for csl in sorted(source_dir.glob("*.csl")):
        h.update(csl.name.encode())
        h.update(csl.read_bytes())
    h.update("\0".join(flags).encode())
    return h.hexdigest()


def compile_csl(source_dir, top="layout.csl", out="out", arch="wse3",
                fabric_dims=None, fabric_offsets=None, params=None,
                channels=1, memcpy=True, extra=None, force=False) -> Path:
    """Compile `source_dir/top` to the artifact directory `source_dir/out`."""
    source_dir = Path(source_dir).resolve()
    if not (source_dir / top).is_file():
        raise FileNotFoundError(f"top source not found: {source_dir / top}")
    if fabric_dims is None or fabric_offsets is None:
        raise ValueError("fabric_dims and fabric_offsets are required")

    flags = [f"--arch={arch}", f"./{top}",
             f"--fabric-dims={fabric_dims}",
             f"--fabric-offsets={fabric_offsets}"]
    if params:
        flags.append(f"--params={params}")
    if memcpy:
        flags.append("--memcpy")
    flags += [f"--channels={channels}", "-o", out]
    if extra:
        flags += list(extra)

    out_dir = source_dir / out
    key = _cache_key(source_dir, flags)
    marker = out_dir / ".cerebrashlo_cache.json"
    if (not force and (out_dir / "out.json").is_file() and marker.is_file()
            and json.loads(marker.read_text()).get("key") == key):
        print(f"[cslc-driver] cache hit — skipping recompile ({out_dir})")
        return out_dir

    cmd = ["cslc", *flags]
    print(f"[cslc-driver] compiling: {' '.join(cmd)}  (cwd={source_dir})")
    subprocess.run(cmd, cwd=source_dir, check=True)
    marker.write_text(json.dumps({"key": key, "flags": flags}, indent=2))
    print(f"[cslc-driver] artifact ready: {out_dir}")
    return out_dir


def _reexec_in_vm(argv: list) -> None:
    """Re-run this driver inside the cs_sdk VM, preserving cwd and arguments."""
    inner = "cd {} && python3 {} {}".format(
        shlex.quote(os.getcwd()),
        shlex.quote(str(Path(__file__).resolve())),
        " ".join(shlex.quote(a) for a in argv))
    print(f"[cslc-driver] host -> VM ({VM_NAME})")
    proc = subprocess.run(["limactl", "shell", VM_NAME, "--",
                           "bash", "-lc", inner])
    raise SystemExit(proc.returncode)


def main() -> None:
    ap = argparse.ArgumentParser(description="CerebrasHLO cslc driver")
    ap.add_argument("--source-dir", required=True)
    ap.add_argument("--top", default="layout.csl")
    ap.add_argument("--out", default="out")
    ap.add_argument("--arch", default="wse3")
    ap.add_argument("--fabric-dims", required=True)
    ap.add_argument("--fabric-offsets", required=True)
    ap.add_argument("--params", default=None)
    ap.add_argument("--channels", type=int, default=1)
    ap.add_argument("--no-memcpy", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="recompile even on a cache hit")
    ap.add_argument("extra", nargs="*", help="extra cslc flags")
    args = ap.parse_args()

    if not _have_cslc():
        if shutil.which("limactl"):
            _reexec_in_vm(sys.argv[1:])
        sys.exit("[cslc-driver] error: `cslc` not found and no `limactl` to "
                 "reach the cs_sdk VM. Run inside the VM or install Lima.")

    compile_csl(args.source_dir, args.top, args.out, args.arch,
                args.fabric_dims, args.fabric_offsets, args.params,
                args.channels, not args.no_memcpy, args.extra, args.force)


if __name__ == "__main__":
    main()
