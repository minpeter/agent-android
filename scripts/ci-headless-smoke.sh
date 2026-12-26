#!/usr/bin/env bash
set -euo pipefail

# Local Tier-0 headless Linux CI smoke script for agent-android.
# Runs completely offline & clean-room (zero physical phones, zero Apple/GPL deps).

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SKIP_BUILD=0
PROBE_CUTTLEFISH=0
TEAR_RUNS="${TEAR_RUNS:-100}"

for arg in "$@"; do
  case "$arg" in
    --skip-build) SKIP_BUILD=1 ;;
    --probe-cuttlefish) PROBE_CUTTLEFISH=1 ;;
    *) echo "Unknown argument: $arg" >&2; exit 2 ;;
  esac
done

cd "$REPO_ROOT"

echo "[1/5] Architecture DAG, unsafe & deny.toml supply-chain audit..."
python3 scripts/check-layers.py

if [ "$SKIP_BUILD" -eq 0 ]; then
  echo "[2/5] Building agent-android CLI, MCP & Tear harness..."
  cargo build -p agent-android --bins
  cargo build -p agent-android-core --example tear_state_harness
else
  echo "[2/5] Skipping cargo build (--skip-build)."
fi

TMP_RT="$(mktemp -d)"
trap 'rm -rf "$TMP_RT"' EXIT

BIN="$REPO_ROOT/target/debug/agent-android"
MCP_BIN="$REPO_ROOT/target/debug/agent-android-mcp"

echo "[3/5] Running headless multi-device --canvas CLI smoke..."
# Verify default LockPolicy::Strict fails closed when no lock is held
"$BIN" --mock --no-daemon --runtime-dir "$TMP_RT" observe --canvas \
  --devices "pixel=android:emulator-5554,galaxy=android:192.168.1.20:5555" \
  --layout horizontal \
  --emit-events > "$TMP_RT/canvas-unheld.json" || true

python3 - "$TMP_RT/canvas-unheld.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
assert data["ok"] is False, data
assert data["error"] == "CONTROL_LOCK_NOT_HELD", data
print("  OK: canvas observe default strict fail-closed verified (CONTROL_LOCK_NOT_HELD)")
PY

# Verify read-only multi-device observe with explicit advisory lock policy
"$BIN" --mock --no-daemon --lock-policy advisory --runtime-dir "$TMP_RT" observe --canvas \
  --devices "pixel=android:emulator-5554,galaxy=android:192.168.1.20:5555" \
  --layout horizontal \
  --emit-events > "$TMP_RT/canvas-obs.json"

python3 - "$TMP_RT/canvas-obs.json" <<'PY'
import json, os, sys
data = json.load(open(sys.argv[1]))
assert data["schema"] == "agent-canvas/v1", data
assert data["ok"] is True and data["all_ok"] is True, data
assert data["succeeded_count"] == 2, data
assert len(data["tiles"]) == 2, data
assert data["element_count"] > 0, data
assert os.path.isfile(data["screenshot_path"]), data["screenshot_path"]
assert data["lucy_vd_events"][0]["schema"] == "lucy-vd/canvas-event/v1", data
print(f"  OK: canvas observe ({data['succeeded_count']} tiles, {data['element_count']} unified elements)")
PY

# Verify read-only default fails closed on canvas act
"$BIN" --mock --no-daemon --runtime-dir "$TMP_RT" canvas act \
  --devices "pixel=android:emulator-5554" \
  --actions '[{"action":"home","target":"pixel"}]' > "$TMP_RT/canvas-ro.json" || true

python3 - "$TMP_RT/canvas-ro.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
assert data["ok"] is False, data
assert data["outcome"] == "not_sent", data
assert data["results"][0]["error_code"] == "CONTROL_DISABLED", data
print("  OK: canvas act read-only fail-closed verified (CONTROL_DISABLED)")
PY

# Verify --allow-control strict-lock acquire -> observe + concurrent multi-device act -> release
"$BIN" --mock --no-daemon --allow-control --runtime-dir "$TMP_RT" --session ci-smoke \
  lock acquire --reason "ci headless canvas smoke" > "$TMP_RT/canvas-lock.json"

python3 - "$TMP_RT/canvas-lock.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
assert data["ok"] is True and data["control_lock"] is not None, data
PY

"$BIN" --mock --no-daemon --allow-control --runtime-dir "$TMP_RT" --session ci-smoke canvas act \
  --devices "pixel=android:emulator-5554,galaxy=android:R58M12345" \
  --actions '[{"action":"home","target":"pixel"},{"action":"home","target":"galaxy"}]' \
  --emit-events > "$TMP_RT/canvas-rw.json"

"$BIN" --mock --no-daemon --allow-control --runtime-dir "$TMP_RT" --session ci-smoke \
  lock release > "$TMP_RT/canvas-unlock.json"

python3 - "$TMP_RT/canvas-rw.json" "$TMP_RT/canvas-unlock.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
assert data["ok"] is True and data["outcome"] == "done", data
assert data["succeeded"] == 2 and data["failed"] == 0, data
assert len(data["lucy_vd_events"]) == 2, data
unlock = json.load(open(sys.argv[2]))
assert unlock["ok"] is True and unlock["control_lock"] is None, unlock
print("  OK: canvas act --allow-control verified under strict lock (2/2 succeeded)")
PY

echo "[4/5] Running headless MCP stdio JSON-RPC 2.0 smoke (android_canvas)..."
python3 - "$MCP_BIN" "$TMP_RT" <<'PY'
import json, subprocess, sys
mcp_bin, tmp_rt = sys.argv[1], sys.argv[2]

def start_mcp(extra_args):
    p = subprocess.Popen(
        [mcp_bin, "--mock", "--no-daemon", "--runtime-dir", tmp_rt, *extra_args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    def rpc(msg):
        p.stdin.write(json.dumps(msg) + "\n")
        p.stdin.flush()
        if "id" in msg:
            return json.loads(p.stdout.readline())
        return None
    init_resp = rpc({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "ci-smoke", "version": "1.0"},
        },
    })
    assert init_resp.get("id") == 1 and "result" in init_resp, init_resp
    rpc({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
    return p, rpc

# 1. Default strict mode fails closed without an active lock
p, rpc = start_mcp([])
unheld = rpc({
    "jsonrpc": "2.0",
    "id": 2,
    "method": "tools/call",
    "params": {
        "name": "android_canvas",
        "arguments": {
            "op": "observe",
            "devices": ["pixel=android:emulator-5554", "galaxy=android:R58M12345"],
            "include_image": False,
            "elements_mode": "ax",
        },
    },
})["result"]
assert unheld["isError"] is True, unheld
unheld_body = json.loads(unheld["content"][0]["text"])
assert unheld_body["error"] == "CONTROL_LOCK_NOT_HELD", unheld_body
p.stdin.close()
p.wait(timeout=10)

# 2. Strict lock lifecycle: acquire -> android_canvas observe -> release
p, rpc = start_mcp(["--allow-control"])
lock_res = rpc({
    "jsonrpc": "2.0",
    "id": 2,
    "method": "tools/call",
    "params": {
        "name": "android_control_lock",
        "arguments": {
            "operation": "acquire",
            "reason": "ci headless canvas smoke",
        },
    },
})["result"]
assert lock_res["isError"] is False, lock_res

call_resp = rpc({
    "jsonrpc": "2.0",
    "id": 3,
    "method": "tools/call",
    "params": {
        "name": "android_canvas",
        "arguments": {
            "op": "observe",
            "devices": ["pixel=android:emulator-5554", "galaxy=android:R58M12345"],
            "include_image": False,
            "elements_mode": "ax",
        },
    },
})["result"]
assert call_resp["isError"] is False, call_resp
body = json.loads(call_resp["content"][0]["text"])
assert body["schema"] == "agent-canvas/v1" and body["succeeded_count"] == 2, body

rel_res = rpc({
    "jsonrpc": "2.0",
    "id": 4,
    "method": "tools/call",
    "params": {
        "name": "android_control_lock",
        "arguments": {"operation": "release"},
    },
})["result"]
assert rel_res["isError"] is False, rel_res
p.stdin.close()
p.wait(timeout=10)
print("  OK: MCP android_canvas strict-lock fail-closed + acquire/observe/release verified over stdio JSON-RPC 2.0")
PY

echo "[5/5] Running anomalyco/tear deterministic PBT & MBT suites (runs=$TEAR_RUNS)..."
if command -v bun >/dev/null 2>&1; then
  (
    cd "$REPO_ROOT/tests/tear"
    if [ ! -d node_modules ]; then
      bun install --frozen-lockfile || bun install
    fi
    bun test canvas_reqid_pbt.test.ts
    bunx tear test control_lock_epoch.tear.ts --runs "$TEAR_RUNS" --schedule pct
    bunx tear test safety_reqid_canvas.tear.ts --runs "$TEAR_RUNS" --schedule pct
  )
else
  echo "  ERROR: bun not found on PATH" >&2
  exit 1
fi

if [ "$PROBE_CUTTLEFISH" -eq 1 ]; then
  echo "[Optional] Probing Linux KVM + Cuttlefish host readiness..."
  echo "  /dev/kvm: $( [ -e /dev/kvm ] && ls -l /dev/kvm || echo missing )"
  echo "  adb:      $( command -v adb || echo missing )"
  echo "  launch_cvd: $( command -v launch_cvd || echo 'not installed (install google/android-cuttlefish host pkg)' )"
fi

echo "PASS: agent-android headless Tier-0 CI smoke complete."
