# `agent-phone` — Unified Cross-Platform Meta-CLI & MCP Router

`agent-phone` is a thin cross-platform entrypoint that routes mobile automation commands and MCP tool invocations across **`agent-iphone`** (iOS) and **`agent-android`** (Android) while keeping both underlying Rust repositories decoupled, independently publishable, and strict about their own safety invariants.

---

## 1. Design Goals & Non-Goals

- **Zero cross-repo build coupling**: `agent-iphone` and `agent-android` keep separate Rust workspaces, crate DAGs, release pipelines, and `crates.io` packages. `agent-phone` dispatches at runtime to the installed `agent-iphone` / `agent-android` binaries.
- **Shared UX & safety contract**: Both platforms preserve identical defaults and guardrails:
  - **Read-only by default**: Mutating actions require `--allow-control`.
  - **Single human halt latch**: `stop` and `resume` (`OPERATOR_ONLY`) are never bypassed by the wrapper or MCP router.
  - **Fail-closed transport uncertainty**: Never auto-retry when `outcome == "unknown"`.
  - **Exit code parity**:
    - `0` (`EXIT_OK`): success (`outcome: "done"`)
    - `1` (`EXIT_FAILED`): deterministic failure (`outcome: "not_sent"`)
    - `2` (`EXIT_POLICY`): policy / safety / halt / approval refusal
    - `3` (`EXIT_UNKNOWN`): ambiguous transport outcome (`outcome: "unknown"`)
    - `4` (`EXIT_WAIT_TIMEOUT`): wait/assertion timeout
  - **Compact single-line MCP responses**: `tools/call` outputs remain compact single-line JSON (`serde_json::to_string`, zero unescaped newlines).
- **Non-goal**: Merging `agent-iphone` and `agent-android` into a single monolithic Rust workspace or introducing C-FFI/Python runtime dependencies.

---

## 2. Target Selection & Dispatch Precedence

The thin wrapper ([`packaging/agent-phone/agent-phone.sh`](../packaging/agent-phone/agent-phone.sh)) resolves the target platform in strict precedence order:

1. **Explicit flag**: `--platform <ios|android>` or `-p <ios|android>`
2. **Positional target selector**:
   - `agent-phone ios <subcommand...>` → `agent-iphone <subcommand...>`
   - `agent-phone android <subcommand...>` → `agent-android <subcommand...>`
   - `agent-phone ios:<udid> <subcommand...>` → `agent-iphone --udid <udid> <subcommand...>`
   - `agent-phone android:<serial> <subcommand...>` → `agent-android --serial <serial> <subcommand...>`
3. **Environment variable**: `AGENT_PHONE_PLATFORM=ios|android`
4. **Built-in multi-platform fan-out** (when no platform is pinned):
   - `agent-phone devices` probes whichever of `agent-iphone` and `agent-android` are installed on `PATH` and returns a unified JSON inventory.
   - `agent-phone --version` prints the wrapper version plus installed `agent-iphone` / `agent-android` versions.

If a command requires a single platform and none is selected, `agent-phone` fails closed with exit code `2` and actionable usage hints rather than guessing a device.

---

## 3. Shared Command Surface

| Verb | `agent-phone` invocation | Dispatched target |
| :--- | :--- | :--- |
| Inventory | `agent-phone devices` | Both `agent-iphone devices` & `agent-android devices` |
| Observe | `agent-phone android observe --som` | `agent-android observe --som` |
| Tap / Type | `agent-phone ios:<udid> --allow-control tap --text "Continue"` | `agent-iphone --udid <udid> --allow-control tap --text "Continue"` |
| Flow + Self-Heal | `agent-phone android --allow-control flow run login.yaml --heal` | `agent-android --allow-control flow run login.yaml --heal` |
| Trajectory Compile | `agent-phone android trajectory compile latest --format maestro` | `agent-android trajectory compile latest --format maestro` |
| Session Replay HTML | `agent-phone android trajectory replay-html latest -o replay.html` | `agent-android trajectory replay-html latest -o replay.html` |
| Offline Eval Suites | `agent-phone android eval --suite androidworld` | `agent-android eval --suite androidworld` |
| Cooperative Lock | `agent-phone android lock acquire --reason "checkout"` | `agent-android lock acquire --reason "checkout"` |
| Human Halt / Resume | `agent-phone android stop` / `agent-phone android resume` | `agent-android stop` / `agent-android resume` (`OPERATOR_ONLY`) |
| MCP Server | `agent-phone android mcp --profile compact` | `agent-android mcp --profile compact` |

---

## 4. Unified MCP Router Architecture

When orchestrating mixed iOS + Android device fleets from a single coding agent host (Claude Code, Codex CLI, Antigravity, Cursor), `agent-phone` supports two deployment patterns:

### Pattern A: Per-Platform Native MCP Servers (Zero-Hop Default)
Register both native MCP servers directly so the client sees `iphone_*` and `android_*` tools with zero extra process hop:

```json
{
  "mcpServers": {
    "agent-iphone": { "command": "agent-iphone-mcp" },
    "agent-android": { "command": "agent-android-mcp" }
  }
}
```

### Pattern B: Multiplexing MCP Router (`agent-phone mcp`)
For clients that prefer a single unified server entry or shared multi-device canvas routing:

```
MCP Client (stdio / Streamable HTTP)
        │
        ▼
  agent-phone MCP Router
   ├── tools/list  ──► merges `iphone_*` + `android_*` + `phone_canvas_*` schemas
   ├── tools/call
   │    ├── `iphone_*`   ──► forwards to `agent-iphone-mcp` (isolated process & lock)
   │    ├── `android_*`  ──► forwards to `agent-android-mcp` (isolated process & lock)
   │    └── `phone_*`    ──► resolves `platform` / `device_id` (`ios:*` vs `android:*`)
   └── Safety boundary:
        • Never forwards `resume` (`OPERATOR_ONLY`)
        • Preserves per-platform `control_epoch` and `taint` latches independently
        • Never merges or shares secret providers across platforms
```

---

## 5. Installing & Using the POSIX Wrapper

Copy or symlink `packaging/agent-phone/agent-phone.sh` onto your `PATH`:

```sh
install -m 0755 packaging/agent-phone/agent-phone.sh ~/.local/bin/agent-phone
```

Optional environment overrides (useful for testing or pinned installs):

- `AGENT_PHONE_PLATFORM`: default platform (`ios` or `android`)
- `AGENT_IPHONE_BIN`: path/name of iOS binary (default: `agent-iphone`)
- `AGENT_ANDROID_BIN`: path/name of Android binary (default: `agent-android`)

Examples:

```sh
# Cross-platform device summary
agent-phone devices

# Explicit platform routing
agent-phone android observe --elements ax
agent-phone ios observe --elements ax

# Device-pinned prefix routing
agent-phone android:emulator-5554 eval --suite androidworld
agent-phone ios:00008130-0011223344556677 status

# Session replay & trajectory compilation
agent-phone android trajectory compile ./session-01 --format maestro --save-flow flow.yaml
agent-phone android trajectory replay-html ./session-01 --output replay.html
```
