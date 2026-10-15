#!/usr/bin/env bash
# Checks cslc_driver.py's hang watchdog against a fake `cslc` that hangs in
# a futex wait (no CPU, in a child of its own session) for its first N calls.
#
#   runtime/test/cslc_driver_watchdog_test.sh
#
# Runs inside the cs_sdk VM (re-runs itself there from macOS). Needs no SDK:
# the fake cslc shadows the real one on PATH. About a minute.
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DRIVER=$(cd "$HERE/../cerebrashlo" && pwd)/cslc_driver.py
VM=${CEREBRAS_VM:-cs_sdk}

if [[ "$(uname)" == Darwin ]]; then
  exec limactl shell "$VM" -- bash -lc "'$HERE/cslc_driver_watchdog_test.sh'"
fi

# The work directory must be visible in the VM: under the (mounted) home.
W=$(mktemp -d "/Users/${USER}/.cache/cslc_watchdog_test.XXXXXX" 2>/dev/null ||
    mktemp -d)
trap 'rm -rf "$W"' EXIT
mkdir -p "$W/bin" "$W/src"
echo "// fake" > "$W/src/layout.csl"
cat > "$W/bin/cslc" <<'EOF'
#!/usr/bin/env bash
n=$(cat "$FAKE_COUNTER" 2>/dev/null || echo 0); n=$((n+1)); echo $n > "$FAKE_COUNTER"
if [ "$n" -le "${FAKE_HANGS:-0}" ]; then
  setsid python3 -c 'import threading; threading.Event().wait()' &
  echo $! >> "$FAKE_COUNTER.pids"
  wait
fi
if [ -n "${FAKE_BUSY:-}" ]; then timeout "$FAKE_BUSY" sh -c 'while :; do :; done'; fi
if [ -n "${FAKE_FAIL:-}" ]; then echo "fake cslc: error"; exit 3; fi
mkdir -p out && echo '{}' > out/out.json
EOF
chmod +x "$W/bin/cslc"
export PATH="$W/bin:$PATH" FAKE_COUNTER="$W/cnt" CSLC_DRIVER_POLL=1 \
       CSLC_DRIVER_RETRY_LOG="$W/retries.log"

bad=0
check() {  # name want_rc want_calls [driver flags...]
  local name=$1 want_rc=$2 want_calls=$3; shift 3
  rm -f "$W/cnt" "$W/cnt.pids"; rm -rf "$W/src/out"
  python3 "$DRIVER" --source-dir "$W/src" --fabric-dims 8,3 \
    --fabric-offsets 4,1 "$@" > "$W/out.log" 2>&1
  local rc=$? calls; calls=$(cat "$W/cnt" 2>/dev/null || echo 0)
  local left=""
  for p in $(cat "$W/cnt.pids" 2>/dev/null); do [ -d "/proc/$p" ] && left+=" $p"; done
  if [[ $rc == "$want_rc" && $calls == "$want_calls" && -z $left ]]; then
    echo "  OK  $name (exit $rc, $calls calls)"
  else
    echo "  BAD $name: exit $rc (want $want_rc), $calls calls (want $want_calls)," \
         "leftover:${left:- none}"; sed 's/^/      /' "$W/out.log"; bad=1
  fi
}

FAKE_HANGS=1 check "hang once, retried"         0   2 --idle-timeout 4
FAKE_HANGS=2 check "hang twice, retried twice"  0   3 --idle-timeout 4 --retries 2
FAKE_HANGS=9 check "hangs every time, gives up" 124 2 --idle-timeout 4 --retries 1
FAKE_FAIL=1 check "compile error, no retry" 3 1 --idle-timeout 4
FAKE_BUSY=8 check "busy 8 s, idle 4 s: not killed" 0 1 --idle-timeout 4
FAKE_BUSY=60 check "total timeout on a busy compile" 124 1 --idle-timeout 0 --timeout 4 --retries 0

rm -f "$W/cnt"
(cd "$W/src" && FAKE_HANGS=1 python3 "$DRIVER" watch --idle-timeout 4 -- cslc x \
   > "$W/out.log" 2>&1)
rc=$?
if [[ $rc == 0 && $(cat "$W/cnt") == 2 ]]; then echo "  OK  watch: hang once, retried"
else echo "  BAD watch: exit $rc, $(cat "$W/cnt") calls"; bad=1; fi

n=$(grep -c "hang:" "$W/retries.log")
if [[ $n == 7 ]]; then echo "  OK  retry log: $n hang lines"
else echo "  BAD retry log: $n hang lines (want 7)"; cat "$W/retries.log"; bad=1; fi

[[ $bad == 0 ]] && echo "ALL OK" || echo "FAILED"
exit $bad
