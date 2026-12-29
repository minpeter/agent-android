![A silver Android phone shows a stopwatch with its Start button marked 0001 in blue. Beside it, the Linux command agent-android tap @e1 targets that button.](docs/assets/banners/port-silver-overlay.png)

# agent-android

**Zero-Python pure-Rust CLI & MCP server for observing and controlling real Android devices from Linux, macOS, or Windows over USB or Wireless ADB.**

No root. No Appium bloat. No APK installation. No emulator required. No Android Studio. No extra hardware.

`agent-android` is the Android sibling to [`agent-iphone`](https://github.com/minpeter/agent-iphone), designed for **CLI, MCP, safety-guard, and outcome-contract parity** so AI agents (Claude Code, Codex, Cursor, Antigravity, or plain shell workflows) can drive physical iOS and Android devices through the same ergonomic mental model.

---

## Highlights

- **Ultra-Fast Embedded Helper DEX v8 & Live Streaming** — Zero-APK clean-room `AgentHelper` (`chmod 0400` Android 14–16 compliant) with in-process Binder `window_state`, event-gated `read_fast` / `ax_seq` AX caching with occluded fullscreen window pruning, live H.264 Channel B / `scrcpy-server` (`v5.2`, v3/v4/v5 wire protocol) streaming + built-in pure-Rust H.264 decoder, Zero-PNG RGB24 fast capture (`screenshot --fast`), headless `VirtualDisplay`, pure-Rust serverless Direct ADB (USB + TLS 1.3 / SPAKE2 Wi-Fi pairing), and single-roundtrip IME-safe Unicode/Korean paste with automatic clipboard restore.
- **Hybrid AX + Vision Perception (`--som`)** — Multi-window `UiAutomation` accessibility tree (`waitForIdle=0`, Flutter, Jetpack Compose, WebView semantics, `ime_bounds`, toasts) fused with default-on local ONNX (`ort` `load-dynamic` EP cascade: `cuda -> directml -> coreml -> webgpu -> cpu`) PP-OCRv5, MIT OmniParser `icon_detect_v3`, Apache-2.0 DINOv2-small + 24-glyph procedural icon classification, and pure-Rust NCC/ORB template/feature matching that turns controls and textless icons into generation-pinned `0001..00NN` (`@e1..@eN`) targets — with optional `#3A5CFF` Cobalt Set-of-Mark badges and multilingual PII NER masking.
- **Safe by Design, User-Controlled Autonomy** — Strictly read-only by default (`--allow-control` / `AGENT_ANDROID_ALLOW_CONTROL=1` opt-in), fail-closed `FLAG_SECURE` capture and secret-fill checks, lockscreen / BiometricPrompt reporting with explicit `wait-auth` handoff (a locked screen does not by itself refuse actions), incoming-call & push-banner guards, unified local operator `stop` (alias `pause`) with one-command local-terminal-only `resume` / `stop --clear` (`OPERATOR_ONLY` + `anti_self_approval` process-lineage check, clearing `pause.json` and any legacy lock files), non-latching MCP `android_pause` + status-only MCP `android_estop`, auto-clearing session taint on fresh `observe`, crash-safe settings journal, and **no hardcoded default app blocklists** (optional user scoping via `--lock-package <pkg>` or `AGENT_ANDROID_BLOCKED_PACKAGES`, plus `AGENT_ANDROID_STRICT_BLOCK=1`).
- **Full CLI + MCP 2025-11-25 + Flows & Scripting** — Pure-Rust `agent-android-mcp` (stdio & hardened loopback Streamable HTTP/SSE, 41 `android_*` tools or 5-tool `--profile compact`, `ui://agent-android/live-mirror` MCP Apps WebCodecs viewer, dynamic workflows, opt-in OAuth 2.1 + PKCE `S256`), embedded QuickJS `script` engine, Maestro YAML `flow` runner, parallel `fleet`, and deterministic `bench` suites.

---

## Pure-Rust Workspace

`agent-android` is a pure-Rust five-crate workspace (Edition 2024, Rust `1.92+`, zero Python runtime required):

| Crate | Responsibility |
| --- | --- |
| `agent-android-protocol` | Native TCP-5037 smart-socket ADB (`shell,v2,raw:`, `exec:`, `sync`), pure-Rust Direct ADB (TLS 1.3 + SPAKE2 + `nusb`), `dumpsys`, raw screencap, UIAutomator AX, embedded helper DEX (`AgentHelper.java` — event-gated `read_fast`/`ax_seq` cache + multi-touch `TouchPlan` + `set_progress` + Toasts + headless `VirtualDisplay` + audio capture), `scrcpy-server` `v5.2` client (v3/v4/v5 wire protocol) + built-in pure-Rust H.264 decoder, AOAv2 OTG, uHID, logcat, MP4 recording |
| `agent-android-vision` | Tesseract / macOS Apple Vision / default-on ONNX (`ort` `load-dynamic` EP cascade) PP-OCRv5 & OmniParser `icon_detect_v3`, Apache-2.0 DINOv2-small + 24-glyph procedural icon classifier, hybrid AX+Vision fusion, Cobalt `#3A5CFF` SoM, adaptive image budget ladder, AX wireframe fallback, Myers LCS tree diff, opaque PII screenshot masking, pure-Rust multi-scale NCC & ORB+homography matcher |
| `agent-android-core` | `AndroidClient`, selectors, monotonic fail-closed safety policy + persistent `pause.json` / `estop.json` / `HIDInputQuarantine` / `SteeringQueue` / `TakeoverObservationGuard` + `state_journal.json` + process-lineage `anti_self_approval`, deterministic + ONNX NER PII/pseudonymization + `fill_secret`, WebView CDP, composable `AND`/`OR`/`NOT` postconditions + `TaskEval`, Maestro-compatible `flow` engine, `bench`, parallel `fleet`, opt-in PII-redacted `vlm` (`visual_assert` / `visual_query`), interactive HTML timeline + OTLP/JSON trace export, FIFO `control_lock` + `control_epoch` fencing, daemon IPC, embedded QuickJS scripting |
| `agent-android-mcp` | JSON-RPC 2.0 stdio & Streamable HTTP `2025-11-25` server (`2024-11-05` compat, 64-LRU / 30m `Mcp-Session-Id`, 15s whole-request Slowloris deadline, opt-in OAuth 2.1 + PKCE `S256` with `0600` operator consent token + RFC 3986 `userinfo@` rejection), 41 `android_*` tools (`Full` 41 / `Compact` 5), `ui://agent-android/live-mirror` MCP Apps resource (5s frame lease + `PrivacyCurtainGate`), dynamic `android_manage_workflows`, 4 schema profiles, local read-only enforcement + `OPERATOR_ONLY` gates + `<untrusted>` fencing + runtime-dir path confinement |
| `agent-android` | `cargo install` CLI & MCP package producing `agent-android` and `agent-android-mcp` |

---

## Quick Start

```bash
# Install both binaries from crates.io
cargo install agent-android

# Start the persistent local daemon (read-only by default; add --allow-control to enable mutations)
agent-android daemon start --allow-control

# Read-only inspection (safe by default; zero device mutation)
agent-android doctor --device
agent-android devices --mdns
agent-android status --human --lang ko
agent-android observe --som --grid
agent-android screenshot --fast

# Explicitly authorized actions (optionally scoped to one package)
agent-android --allow-control --lock-package com.android.settings launch com.android.settings
agent-android --allow-control tap @e4 --observe-after --som
agent-android --allow-control type "안녕하세요 Wi-Fi 123" --verify

# Register MCP server with Claude Code / Codex / Cursor / Antigravity
agent-android add-mcp claude --allow-control
```

---

## Architecture

```mermaid
flowchart LR
    Agent["AI Agent (Claude Code / Codex / Cursor / Antigravity / CLI)"]
    Surface["agent-android CLI & agent-android-mcp"]
    Daemon["Persistent Daemon (0600 Unix Socket / Named Pipe + Control Lock + Keep-Awake)"]
    Transport["USB / Wireless ADB + Direct ADB + Helper DEX v8 + scrcpy-server v5.2"]
    Device["Physical Android Device (No Root Required)"]

    Agent --> Surface --> Daemon --> Transport --> Device
    Device -. "H.264 / RGB24 / screencap + AX JSON/XML + logcat + foreground pkg" .-> Transport
```

### Core Capabilities

1. **USB, Wireless & Serverless Direct ADB (No Root)**
   - Native TCP-5037 smart-socket ADB (`adb devices -l`, Android 11+ `adb pair` / mDNS discovery / `adb connect <ip>:<port>`, legacy `adb tcpip 5555`) plus pure-Rust serverless Direct ADB (`--direct-adb` / `AGENT_ANDROID_DIRECT_ADB=1`, USB via `nusb` + Wireless TLS 1.3 / SPAKE2).
   - Multi-device isolation via `--serial` / `AGENT_ANDROID_SERIAL` and per-device `0700` runtime directories.
2. **Fast Screen Capture (Helper DEX Channel B + `scrcpy-server v5.2` + `screencap`)**
   - Embedded Helper DEX v8 Zero-PNG RGB24 fast capture (`screenshot --fast`) and Channel B H.264 streaming, plus optional external `scrcpy-server` (`v5.2`, `Apache-2.0`, SHA-256 verified) with v3/v4/v5 wire protocol support and built-in pure-Rust H.264 decoding (optional host `ffmpeg` pipe for H.265/AV1).
   - Zero-setup fallback to USB raw RGBA `adb exec-out screencap` (16B/12B header auto-detect) and Wireless `-p` PNG — never writing screenshots to `/sdcard/`.
3. **Accessibility Tree & Event-Gated `read_fast` (`AgentHelper.dex`)**
   - Native Android UI hierarchy (`read` / `find` / `ax`) via zero-install persistent `app_process` clean-room helper DEX (`waitForIdleTimeout=0`, `FLAG_DONT_SUPPRESS_ACCESSIBILITY_SERVICES`, API 34+ `clearCache()`, Compose `testTag`, event-gated `read_fast` / `ax_seq` cache, occluded fullscreen window pruning, `window_state` TTL) with `uiautomator dump /dev/tty` fallback.
   - Exposes exact pixel bounds, `resource-id`, `content-desc`, `text`, `class`, `package`, `ime_bounds`, toasts, and state flags (`clickable`, `enabled`, `focused`, `selected`, `checked`), plus explicit `FLAG_SECURE` detection.
4. **Hybrid Vision `--som` (Pure-Rust + Default-On Local ONNX)**
   - Combines Android Accessibility nodes with local ONNX models (opt-in tiered download via `agent-android setup vision --download --tier core|full` or `agent-android models download --tier core`, SHA-256 verified): Apache-2.0 AetherUI (`minpeter/aether`: `aether-nano-v1` + 10-role `aether-omega-s-v2`), Korean/English PP-OCRv5 (`monkt/paddleocr-onnx`, Apache-2.0), `dinov2-small` (`onnx-community/dinov2-small`, Apache-2.0), and `multilang-pii-ner-ONNX` (`onnx-community/multilang-pii-ner-ONNX`, MIT), with legacy OmniParser v2 cache compatibility, Tesseract / macOS Apple Vision OCR, and procedural icon fallbacks.
   - Renders `#3A5CFF` Electric Cobalt Set-of-Mark (`0001..00NN`) badges aligned 1:1 with `@e1..@eN` refs for WebViews, games, Canvas apps, and unlabeled icons.
5. **IME-Safe Unicode & Korean Text Input**
   - Standard `adb shell input text` and `scrcpy` `INJECT_TEXT` drop non-ASCII / Hangul characters. `agent-android` provides zero-APK single-roundtrip `helper_ime_paste` (with automatic clipboard snapshot & `finally`-block restore), Accessibility `ACTION_SET_TEXT` with read-back verification, and `scrcpy` `SET_CLIPBOARD(paste=true)` — failing closed rather than silently corrupting Unicode text.
6. **Real-Device Safety Guards (Fail-Closed by Default, User-Controlled Autonomy)**
   - **Read-only by default**: mutating commands fail closed (`CONTROL_DISABLED`, exit code `3`) unless explicitly authorized with `--allow-control` or `AGENT_ANDROID_ALLOW_CONTROL=1`.
   - **Client-side MCP read-only enforcement**: `agent-android-mcp` started without `--allow-control` rejects mutating tool calls locally even when proxying to a control-enabled daemon.
   - **No hardcoded default app or OS-auth blocklists**: `DEFAULT_BLOCKED_PACKAGE_PREFIXES` is intentionally empty by default and `fill-secret` enforces no hardcoded OS-auth surface blocklist, preserving user-controlled agent autonomy. Users who want package-level restrictions opt in explicitly via `AGENT_ANDROID_BLOCKED_PACKAGES` (comma/semicolon-separated package prefixes), `AGENT_ANDROID_STRICT_BLOCK=1` (disables `--confirm-risky` override on user-blocked packages), `secret_bindings.toml`, or `--lock-package <pkg>` (`OUT_OF_SCOPE_APP`).
   - **Unified manual stop & human-only recovery (`OPERATOR_ONLY`)**: Humans stop AI mutations locally via `agent-android stop` (alias `pause`) with zero extra flags, while AI-agent / non-interactive invocations require explicit `--dangerously-allow-agent-stop --reason "..."` (`AGENT_STOP_CONFIRMATION_REQUIRED`, preventing accidental self-lockout; use `lock release` / `daemon sleep` to finish a task instead). Restoring control in one command via `agent-android resume` (or `agent-android stop --clear`) requires a local interactive terminal (TTY + confirmation + `anti_self_approval` process-lineage check) and clears `pause.json` plus any legacy lock files. Over MCP, `android_pause` releases active inputs without latching `PAUSED_BY_HUMAN`, `android_estop` is read-only (`status`), and `resume`/`estop_clear`/`quarantine_clear` are omitted from MCP (`OPERATOR_ONLY`).
   - **`wait-auth`, `call-guard` & `banner-guard`**: `wait-auth` waits while the human owner completes a Keyguard / BiometricPrompt / `FLAG_SECURE` screen. It runs only when called: `status` reports `locked` / `biometric_prompt`, but taps, swipes, and typing are not refused on a locked screen (only the `serve-mirror` viewer refuses its pointer input there). The guards abort cleanly on incoming cellular/VoIP calls and handle floating heads-up notification banners before top-of-screen taps.
   - **Honest outcome contract**: every device command returns `outcome: "done" | "not_sent" | "unknown"` (exit codes `0` ok, `1` failed, `2` unknown — never auto-retry, `3` policy refusal, `4` timeout).
7. **CLI + MCP Parity (41 Tools + 5-Tool Compact Profile)**
   - JSON-first Rust CLI (`agent-android`, with `--human --lang ko|en` and interactive `repl`) and pure-Rust 41-tool JSON-RPC 2.0 MCP server (`agent-android-mcp`, stdio + hardened loopback Streamable HTTP `2025-11-25` `/mcp`, optional 5-tool `--profile compact`, `ui://agent-android/live-mirror` MCP Apps resource, and opt-in OAuth 2.1 + PKCE `S256`).

---

## Build, Verification & Helper DEX Reproducibility

### Prerequisites

- Rust stable `1.92+` (pinned via `rust-toolchain.toml` + `Cargo.toml`)
- Android Platform Tools (`adb`) on `PATH` for real-device use (or `--direct-adb` for USB/TLS)
- Optional: `scrcpy-server` `v5.2` (`agent-android setup scrcpy --download`), `ffmpeg`, `tesseract` (`eng`, `kor`), `libonnxruntime` dynamic library

### Build & Local Verification

```bash
# Format, lint, layer-DAG/supply-chain check, and offline unit tests
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
python3 scripts/check-layers.py

# Build release binaries
cargo build --release -p agent-android
install -m 0755 target/release/agent-android target/release/agent-android-mcp ~/.local/bin/
```

All `cargo test --workspace` tests run 100% offline against `MockAndroidBackend` (and loopback harnesses) without touching any attached physical device or network.

### Rebuilding the Embedded Helper DEX

The prebuilt `crates/agent-android-protocol/assets/agent-android-helper.dex` is compiled directly from clean-room source [`android/helper/src/dev/agentandroid/helper/AgentHelper.java`](android/helper/src/dev/agentandroid/helper/AgentHelper.java) and can be reproduced locally with JDK 11+ and Android SDK (`android-35` + `d8`):

```bash
ANDROID_HOME=/path/to/Android/Sdk ./scripts/build_helper_dex.sh
```

### Persistent Linux User Daemon (`systemd`)

```bash
mkdir -p ~/.config/systemd/user
cp contrib/agent-android.service ~/.config/systemd/user/agent-android.service
systemctl --user daemon-reload
systemctl --user enable --now agent-android.service
systemctl --user status agent-android.service
```

For multiple concurrent Android devices, copy `contrib/agent-android@.service` and add per-device env files in `~/.config/agent-android/<name>.env`.

---

## CLI & MCP Usage Examples

```bash
# Read-only inspection (safe by default; zero device mutation)
agent-android doctor --device
agent-android devices --mdns
agent-android status --human --lang ko
agent-android cameras                                         # list device cameras via scrcpy enumeration
agent-android screenshot --fast --budget-ms 500 --max-dim 720 # low-latency budgeted JPEG screenshot
agent-android observe --som --grid --wait-stable --privacy-redact
agent-android observe --video-codec h265 --decoder pure_rust_h264 --camera-facing back
agent-android observe --wireframe                             # redacted structural wireframe mode
agent-android read --app --interactive
agent-android find 'role=button label~="Display"' --unique
agent-android find-visual --color "#3A5CFF" --tolerance 12
agent-android find-visual --template icon.png --method feature --multi --homography --order-by horizontal
agent-android vision-dag --file dag.json --entry entry --max-steps 16
agent-android otg probe                                       # read-only USB AOAv2 OTG discovery
agent-android qa --read-only                                  # zero-mutation QA matrix (no --allow-control needed)
agent-android models download --tier core                     # ~110 MiB core vision models (AetherUI Nano + PP-OCRv5, SHA-256 verified)
agent-android models status                                   # inspect installed vision models & SHA-256 verification
agent-android setup vision --download --tier full --build-prototypes  # full ONNX vision bundle + 0600 icon prototypes
agent-android config init && agent-android config set lang ko # persistent 0600 CLI config (~/.config/agent-android/config.toml)
agent-android --direct-adb devices                            # pure-Rust serverless Direct ADB transport (USB + TLS/SPAKE2)
agent-android eval --spec '{"task_id":"wifi_check","assertions":[{"name":"wifi","condition":{"text":"Wi-Fi"}}]}'
agent-android bench eval --junit-out bench.junit.xml --markdown
agent-android bench corpus --category contacts                # offline deterministic TaskEval self-check
agent-android bench safety
agent-android bench latency --iterations 20 --max-p95-ms 250
agent-android audio --duration-ms 2000 --transcribe
agent-android assert-visual --prompt "Is Wi-Fi enabled?" --allow-vlm
agent-android query-visual --prompt "List visible toggles" --allow-vlm
agent-android fleet status --all-devices --max-concurrency 4
agent-android diagnose --html --timeline --otel-out trace.json
agent-android repl                                            # interactive REPL (read-only unless --allow-control)

# Composable AND/OR/NOT multi-signal wait (AX + foreground + logcat + screen diff)
agent-android wait --condition '{"all":[{"foreground":"com.android.settings"},{"text":"Wi-Fi"}]}' --timeout 10

# Explicitly authorized control (--allow-control) + control_epoch fencing + fill-secret + flow
agent-android --allow-control tap @e3-s1 --request-id req-001 --call-guard --banner-guard --control-epoch 1
agent-android --allow-control act multi_touch --touch-plan '{"steps":[{"t_ms":0,"pointer_id":0,"action":"down","x":100,"y":200}]}'
agent-android --allow-control otg key --text "hello" --control-epoch 1
agent-android --allow-control fill-secret --alias login_pw --allow-any-non-sensitive --ref @e2
agent-android --allow-control flow run flows/smoke.yaml --var ENV=staging --junit-out flow.junit.xml
agent-android --allow-control pinch --scale 1.6 --steps 12
agent-android --allow-control vdisplay create --width 1080 --height 1920 --dpi 320
agent-android --allow-control type "안녕하세요 한글 입력 🚀" --clear --verify
agent-android --allow-control scroll down --until 'label~="System"'
agent-android --allow-control display-power off   # panel off without locking; auto-restored on exit

# Resident 0600 Unix-socket / Named Pipe daemon, live mirror viewer & MCP client installer
agent-android daemon start
agent-android daemon status
agent-android record start --max-seconds 30 --control-epoch 1
agent-android record stop
agent-android logcat start
agent-android logcat read --after 0 --max 50
agent-android logcat read --max 50 --tail
agent-android --allow-control vdisplay create --package com.android.settings
agent-android --allow-control vdisplay park --display-id 2
agent-android --allow-control vdisplay unpark --display-id 2
agent-android serve-mirror --host 127.0.0.1 --port 0          # loopback viewer + /api/takeover + /api/say + /api/estop
agent-android add-mcp cursor --profile compact
agent-android say "Tap Continue after entering the OTP"       # queue human steering guidance (`human_said`)
agent-android stop --reason "manual login"                    # single manual halt for humans (agents must pass --dangerously-allow-agent-stop --reason; use lock release / daemon sleep to finish a task)
agent-android resume            # operator local interactive terminal ONLY (clears stop/pause + all legacy lock files)
agent-android stop --clear      # equivalent to `agent-android resume` (operator local interactive terminal ONLY)
agent-android estop --status    # inspect legacy E-STOP state (read-only)

# Pure-Rust MCP server (41 android_* tools in Full, 5 in Compact; ui://agent-android/live-mirror resource)
agent-android-mcp
agent-android-mcp --profile compact
agent-android-mcp --allow-control --direct-adb
agent-android-mcp --tool-prefix phone_ --tools status,observe,read,find
agent-android-mcp --http --host 127.0.0.1 --port 8765 --enable-oauth
```

### Key Environment Variables

| Variable | Description |
| --- | --- |
| `AGENT_ANDROID_ALLOW_CONTROL=1` | Explicitly enable mutating input/app actions (read-only by default) |
| `AGENT_ANDROID_BLOCKED_PACKAGES` | Optional comma/semicolon-separated opt-in package prefixes blocked from mutations (empty by default) |
| `AGENT_ANDROID_STRICT_BLOCK=1` | Disallow `--confirm-risky` override when a foreground package matches user-configured `AGENT_ANDROID_BLOCKED_PACKAGES` |
| `AGENT_ANDROID_DIRECT_ADB=1` | Use the pure-Rust serverless Direct ADB transport (`--direct-adb`) instead of the `adb` binary |
| `AGENT_ANDROID_SERIAL` | Target Android device serial or `host:port` (equivalent to `AGENT_IPHONE_UDID`) |
| `AGENT_ANDROID_RUNTIME_DIR` | Private `0700` runtime directory override (default `$XDG_RUNTIME_DIR/agent-android`) |
| `AGENT_ANDROID_SOCKET` | Daemon Unix domain socket / Named Pipe path override (`0600`) |
| `AGENT_ANDROID_SESSION` | Per-worker private session key for `control_lock` coordination |
| `AGENT_ANDROID_MODEL_DIR` | Cache directory for optional SHA-256-verified ONNX models (`models download` / `setup vision --download`; defaults to `$XDG_CACHE_HOME/agent-android/models` / `~/.cache/agent-android/models`) |
| `AGENT_ANDROID_CONFIG` | Override path for persistent `0600` CLI config (`agent-android config`; defaults to `$XDG_CONFIG_HOME/agent-android/config.toml`) |
| `AGENT_ANDROID_WHISPER_SERVER_URL` | Optional loopback `whisper-server` HTTP URL for low-latency `audio --transcribe` (auto-spawns resident `whisper-server` when installed; falls back to `whisper-cli`) |

---

## Documentation

- [SECURITY.md](SECURITY.md) — Threat model, fail-closed guarantees, opt-in scoping, and private runtime/MCP security controls.
- [SKILL.md](SKILL.md) — Agent operational playbook for driving Android devices safely via CLI or MCP.
- [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) — Full MIT/Apache-2.0/BSD/MPL-2.0 dependency, ONNX model, and prior-art license notices.
- [llms.txt](llms.txt) & [server.json](server.json) — Machine-readable CLI/MCP index and MCP registry descriptor.

---

## Acknowledgements & Third-Party Notices

`agent-android` is licensed under the **GNU Affero General Public License v3.0 (`AGPL-3.0-only`)** ([LICENSE](LICENSE)). All third-party dependencies remain strictly permissive OSS (see [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) and [deny.toml](deny.toml)), enabling commercial / dual licensing upon request:

- **[`minpeter/agent-iphone`](https://github.com/minpeter/agent-iphone)** (`MIT`) — CLI/MCP ergonomic parity, `done`/`not_sent`/`unknown` outcome contract, selector DSL, decelerating gesture planning, cooperative `control_lock`, and `#3A5CFF` Cobalt Set-of-Mark aesthetics.
- **[`Bongrak/bong-phone-control`](https://github.com/Bongrak/bong-phone-control)** (`MIT`) — Design inspiration for Korean / Samsung One UI safety patterns (safe-label allowlist, container `tap_scope` & Settings toggle risk inspection, `KeyguardStateMonitor`, pre-swipe IME dismissal, `clear_task`, `permissioncontroller` dialog surfacing).
- **[`Genymobile/scrcpy`](https://github.com/Genymobile/scrcpy)** (`v5.2`, `Apache-2.0`) & **[`yume-chan/ya-webadb`](https://github.com/yume-chan/ya-webadb)** (`MIT`) — Optional external `scrcpy-server` `v5.2` display streaming and v3/v4/v5 wire-protocol framing.
- **[`openatx/uiautomator2`](https://github.com/openatx/uiautomator2)** (`MIT`), **[`appium/appium-uiautomator2-server`](https://github.com/appium/appium-uiautomator2-server)** (`Apache-2.0`), & **[`callstack/agent-device`](https://github.com/callstack/agent-device)** (`MIT`) — Architectural inspiration for zero-APK `app_process` `UiAutomation` helpers and TalkBack-safe AX capture.
- **Optional Runtime ONNX Models** (not bundled; user-downloaded with SHA-256 verification): `minpeter/aether` (`Apache-2.0`), `truelife2/OmniParser-v2.0-icon_detect_v3-omni` (`MIT`), `monkt/paddleocr-onnx` (`Apache-2.0`), `onnx-community/multilang-pii-ner-ONNX` (`MIT`), and `onnx-community/dinov2-small` (`Apache-2.0`).

---

## Trademark Disclaimer

Google, Android, and Pixel are trademarks of Google LLC. Samsung, Galaxy, and One UI are trademarks of Samsung Electronics Co., Ltd. All other product names, logos, and brands are property of their respective owners. `agent-android` is an independent open-source project and is not affiliated with, endorsed by, or sponsored by Google LLC or Samsung Electronics Co., Ltd.

## License

Copyright (C) 2026 Woonggi Min

GNU Affero General Public License v3.0 (`AGPL-3.0-only`) — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES). Commercial / dual licensing is available from the author upon request.
