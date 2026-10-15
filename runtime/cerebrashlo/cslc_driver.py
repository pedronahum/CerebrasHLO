#!/usr/bin/env python3
"""CerebrasHLO cslc driver — compiles CSL programs with the Cerebras toolchain.

The `cslc` toolchain only runs inside the `cs_sdk` Lima VM (it execs
`singularity` against the SDK `.sif`). This driver works from either side:

  * Inside the cs_sdk VM  -> calls `cslc` directly.
  * On the macOS host     -> re-runs itself inside the VM via `limactl`.

It caches place-and-route results: a recompile is skipped when every `.csl`
source file and every flag is byte-identical to the previous build (`cslc`
place-and-route is slow — DESIGN.md §8).

It retries a hung compile. About once an hour of compiling, `cslc` stops in
`futex_wait` and never returns, using no CPU. The driver runs `cslc` in its
own session and watches the CPU time of every process under it; when that
CPU time has not moved for `--idle-timeout` seconds (or the compile has run
`--timeout` seconds in all), it kills the whole tree and compiles again, up
to `--retries` more times. Each kill is logged on stderr and appended to the
retry log (`CSLC_DRIVER_RETRY_LOG`). A compile that fails on its own (a
non-zero exit) is not retried.

  cslc_driver.py --source-dir DIR --fabric-dims X,Y --fabric-offsets X,Y
  cslc_driver.py watch -- cslc ...     # any command, same watchdog, cwd kept
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

VM_NAME = os.environ.get("CEREBRAS_VM", "cs_sdk")

# Watchdog defaults; flags or the environment override them.
IDLE_TIMEOUT = float(os.environ.get("CSLC_DRIVER_IDLE_TIMEOUT", "180"))
TOTAL_TIMEOUT = float(os.environ.get("CSLC_DRIVER_TIMEOUT", "7200"))
RETRIES = int(os.environ.get("CSLC_DRIVER_RETRIES", "2"))
POLL = float(os.environ.get("CSLC_DRIVER_POLL", "5"))


def _retry_log_path() -> Path:
    """Where hang kills are recorded across runs."""
    env = os.environ.get("CSLC_DRIVER_RETRY_LOG")
    if env:
        return Path(env)
    # In the VM the macOS home is mounted at the same path; prefer it so the
    # log is readable from the host.
    user = os.environ.get("USER", "")
    mac_home = Path("/Users") / user
    base = mac_home if user and mac_home.is_dir() else Path.home()
    return base / ".cache" / "cerebrashlo" / "cslc_retries.log"


def _log_retry(msg: str) -> None:
    line = f"[cslc-driver] {msg}"
    print(line, file=sys.stderr, flush=True)
    try:
        path = _retry_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')} "
                    f"host={os.uname().nodename} {msg}\n")
    except OSError:
        pass


def _proc_table() -> dict:
    """pid -> (ppid, sid, cpu ticks incl. reaped children) for every process."""
    table = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as f:
                stat = f.read()
        except OSError:
            continue
        # Fields after "(comm)"; comm may contain spaces or parentheses.
        rest = stat[stat.rfind(")") + 2:].split()
        try:
            ppid, sid = int(rest[1]), int(rest[3])
            ticks = sum(int(x) for x in rest[11:15])  # utime stime cutime cstime
        except (IndexError, ValueError):
            continue
        table[int(d)] = (ppid, sid, ticks)
    return table


def _tree(root: int, table: dict) -> set:
    """`root`, its descendants, and anything still in its session."""
    pids = {root} | {p for p, (_, sid, _) in table.items() if sid == root}
    kids = {}
    for p, (pp, _, _) in table.items():
        kids.setdefault(pp, []).append(p)
    todo = list(pids)
    while todo:
        for c in kids.get(todo.pop(), []):
            if c not in pids:
                pids.add(c)
                todo.append(c)
    return {p for p in pids if p in table}


def _kill_tree(root: int) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        pids = _tree(root, _proc_table())
        try:
            os.killpg(root, sig)
        except OSError:
            pass
        for p in pids:
            try:
                os.kill(p, sig)
            except OSError:
                pass
        if sig == signal.SIGTERM:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and _tree(root, _proc_table()) - {root}:
                time.sleep(0.5)


def _run_once(cmd: list, cwd, idle_timeout: float, total_timeout: float):
    """Runs `cmd`; returns its exit code, or None when it was killed as hung."""
    proc = subprocess.Popen(cmd, cwd=cwd, start_new_session=True)
    have_proc = os.path.isdir("/proc/self")
    start = last_move = time.monotonic()
    best = -1
    while True:
        try:
            return proc.wait(timeout=POLL)
        except subprocess.TimeoutExpired:
            pass
        now = time.monotonic()
        if have_proc:
            table = _proc_table()
            ticks = sum(table[p][2] for p in _tree(proc.pid, table))
            if ticks > best:
                best, last_move = ticks, now
        else:
            last_move = now  # no /proc: only the total timeout applies
        why = None
        if idle_timeout > 0 and now - last_move >= idle_timeout:
            why = f"no CPU progress for {now - last_move:.0f} s"
        elif total_timeout > 0 and now - start >= total_timeout:
            why = f"still running after {now - start:.0f} s"
        if why:
            break
    _kill_tree(proc.pid)
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass
    return why


def run_watched(cmd: list, cwd=None, idle_timeout: float = IDLE_TIMEOUT,
                total_timeout: float = TOTAL_TIMEOUT,
                retries: int = RETRIES) -> int:
    """Runs `cmd`, killing and rerunning it when it hangs; returns its exit
    code (124 when every attempt hung)."""
    attempts = 1 + max(0, retries)
    for attempt in range(1, attempts + 1):
        rc = _run_once(cmd, cwd, idle_timeout, total_timeout)
        if isinstance(rc, int):
            if attempt > 1:
                _log_retry(f"attempt {attempt}/{attempts} finished (exit {rc}): "
                           f"{' '.join(cmd)}")
            return rc
        last = "retrying" if attempt < attempts else "giving up"
        _log_retry(f"hang: {rc} (attempt {attempt}/{attempts}), killed, "
                   f"{last}: {' '.join(cmd)}  (cwd={cwd or os.getcwd()})")
    return 124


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
                channels=1, memcpy=True, extra=None, force=False,
                idle_timeout=IDLE_TIMEOUT, total_timeout=TOTAL_TIMEOUT,
                retries=RETRIES) -> Path:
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
        print(f"[cslc-driver] cache hit — skipping recompile ({out_dir})", flush=True)
        return out_dir

    cmd = ["cslc", *flags]
    print(f"[cslc-driver] compiling: {' '.join(cmd)}  (cwd={source_dir})", flush=True)
    rc = run_watched(cmd, source_dir, idle_timeout, total_timeout, retries)
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    marker.write_text(json.dumps({"key": key, "flags": flags}, indent=2))
    print(f"[cslc-driver] artifact ready: {out_dir}", flush=True)
    return out_dir


def _reexec_in_vm(argv: list) -> None:
    """Re-run this driver inside the cs_sdk VM, preserving cwd and arguments."""
    # The watchdog settings set on the host apply inside the VM too.
    env = " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(os.environ.items())
                   if k.startswith("CSLC_DRIVER_"))
    inner = "cd {} && {} python3 {} {}".format(
        shlex.quote(os.getcwd()), env,
        shlex.quote(str(Path(__file__).resolve())),
        " ".join(shlex.quote(a) for a in argv))
    print(f"[cslc-driver] host -> VM ({VM_NAME})", flush=True)
    proc = subprocess.run(["limactl", "shell", VM_NAME, "--",
                           "bash", "-lc", inner])
    raise SystemExit(proc.returncode)


def _watch_main(argv: list) -> None:
    """`watch [--idle-timeout S] [--timeout S] [--retries N] -- cmd...`"""
    ap = argparse.ArgumentParser(prog="cslc_driver.py watch")
    _watch_flags(ap)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    if not cmd:
        ap.error("no command given")
    raise SystemExit(run_watched(cmd, None, args.idle_timeout, args.timeout,
                                 args.retries))


def _watch_flags(ap) -> None:
    ap.add_argument("--idle-timeout", type=float, default=IDLE_TIMEOUT,
                    help="kill and retry after this many seconds without CPU "
                         "progress (0: off; env CSLC_DRIVER_IDLE_TIMEOUT)")
    ap.add_argument("--timeout", type=float, default=TOTAL_TIMEOUT,
                    help="kill and retry after this many seconds in all "
                         "(0: off; env CSLC_DRIVER_TIMEOUT)")
    ap.add_argument("--retries", type=int, default=RETRIES,
                    help="reruns after a hang (env CSLC_DRIVER_RETRIES)")


def main() -> None:
    if sys.argv[1:2] == ["watch"]:
        if not _have_cslc() and shutil.which("limactl"):
            _reexec_in_vm(sys.argv[1:])
        _watch_main(sys.argv[2:])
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
    _watch_flags(ap)
    ap.add_argument("extra", nargs="*", help="extra cslc flags")
    args = ap.parse_args()

    if not _have_cslc():
        if shutil.which("limactl"):
            _reexec_in_vm(sys.argv[1:])
        sys.exit("[cslc-driver] error: `cslc` not found and no `limactl` to "
                 "reach the cs_sdk VM. Run inside the VM or install Lima.")

    try:
        compile_csl(args.source_dir, args.top, args.out, args.arch,
                    args.fabric_dims, args.fabric_offsets, args.params,
                    args.channels, not args.no_memcpy, args.extra, args.force,
                    args.idle_timeout, args.timeout, args.retries)
    except subprocess.CalledProcessError as e:
        why = " (hung on every attempt)" if e.returncode == 124 else ""
        print(f"[cslc-driver] cslc failed (exit {e.returncode}){why}",
              file=sys.stderr, flush=True)
        raise SystemExit(e.returncode)


if __name__ == "__main__":
    main()
