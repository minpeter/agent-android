# AGENTS.md — `agent-android`

Instructions for coding agents working in this repository.

## Architecture & Hard Invariants

- **5-crate strict DAG** (`agent-android-protocol` -> `agent-android-vision` -> `agent-android-core` -> `agent-android-mcp` -> `agent-android` CLI). Verify every change with `python3 scripts/check-layers.py`.
- **Pure Rust & `#![forbid(unsafe_code)]`**: Never add banned C-FFI sys crates (`ring`, `aws-lc-sys`, `libusb1-sys`, `rusb`, `libsqlite3-sys`, `openssl-sys`, `ffmpeg-sys-next`) or `git =` dependencies (`deny.toml` + `check-layers.py` enforce this).
- **Clean-room helper**: Keep the embedded `app_process` DEX (`crates/agent-android-protocol/assets/agent-android-helper.dex`, rebuilt via `./scripts/build_helper_dex.sh`) — never ship APK helpers. Keep all 6 `THIRD_PARTY_NOTICES` files byte-identical when updating pinned external artifacts (`scrcpy-server`, ONNX models).
- **Safety invariants**: Read-only by default (`--allow-control` required for mutations), unified `agent-android stop` / `agent-android resume` (`OPERATOR_ONLY`) halt latch, zero `--allow-flag-secure` bypasses (report `FLAG_SECURE` accurately only), and never auto-retry on `outcome: "unknown"`.
- **No hardcoded app/OS-auth blocklists**: Never hardcode default financial/sensitive-app or OS authentication surface blocklists (e.g. refusing `com.android.systemui`, `com.android.keyguard`, `com.android.biometrics`, `com.samsung.android.biometrics`, or `com.android.settings.biometrics` in `fill_secret`, or emitting a hardcoded sensitive-app refusal error code). Keep package restrictions strictly opt-in via user config (`--lock-package`, `AGENT_ANDROID_BLOCKED_PACKAGES`, `secret_bindings.toml`) while preserving real secret hygiene (`ZeroizingSecret`, zero plaintext in logs/MCP outputs, `FLAG_SECURE` accurate reporting). `scripts/check-layers.py` enforces this statically.
- **MCP & QuickJS contracts**: Keep `agent-android-mcp` `tools/call` responses compact single-line JSON (`serde_json::to_string`, zero newlines). Route `agent-android script` through the live daemon's Helper DEX connection with monotonic read-only `allow_control` clamping, and reject `async`/Promise scripts with `SCRIPT_ASYNC_UNSUPPORTED`.
- **Secret-scanner-safe test fixtures**: In unit/integration tests (especially password masking, error scrubbing, and `fill_secret` tests), never pair password/secret keywords (`"Password"`, `TEST_SECRET`, etc.) with leetspeak or high-entropy-looking dummy strings. Use obviously non-sensitive placeholders (e.g. `"Mismatch"`, `"abcd1239"`, `"example-test-placeholder"`) to avoid GitGuardian false-positive alerts.

## Local Verification Gates

Run these locally before committing or releasing:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test -p agent-android-vision --features onnx
python3 scripts/check-layers.py
```

## Full Release Checklist (Always Run as a Complete Set)

When asked to release a new version `vX.Y.Z`, execute **every step below as one complete set** (do not stop halfway after a PR merge or tag):

1. **Version Bump**:
   - Update `X.Y.Z` in root `Cargo.toml` (`[workspace.package].version` and all 4 `[workspace.dependencies]` member entries), `Cargo.lock`, and `server.json` (both `"version"` fields).
2. **Local Verification & Dry-Run Packaging**:
   - Run all local verification gates above (plus `cargo publish --dry-run --workspace` when modifying crate manifests/packaging).
3. **Merge to `main`**:
   - Open or update the PR, squash-merge into `main`, and `git fetch origin main --tags`.
4. **Git Tag & GitHub Release**:
   - Create and push an annotated tag on the merged `origin/main` commit:
     ```bash
     git tag -a vX.Y.Z origin/main -m "agent-android vX.Y.Z"
     git push origin vX.Y.Z
     ```
   - Create the GitHub Release immediately with curated release notes:
     ```bash
     gh release create vX.Y.Z --repo minpeter/agent-android --title "agent-android vX.Y.Z" --notes-file <notes.md>
     ```
5. **`crates.io` Workspace Publish** *(Mandatory part of every release)*:
   - Publish all 5 workspace crates in topological order (`agent-android-protocol`, `agent-android-vision`, `agent-android-core`, `agent-android-mcp`, `agent-android`) from a clean tree:
     ```bash
     cargo publish --workspace --dry-run
     cargo publish --workspace --no-verify
     ```
   - If `~/.cargo/credentials.toml` returns `403 Forbidden`, refresh credentials with a token scoped to `agent-android*` (and `agent-iphone*`) with `publish-new` + `publish-update` permissions (`chmod 0600 ~/.cargo/credentials.toml`) — never print or commit tokens.
6. **Local Host Binary Update & Smoke Verification** *(when releasing from a host running daemons)*:
   - Build and atomically install release binaries into `~/.local/bin/`:
     ```bash
     cargo build --release -p agent-android
     install -m 0755 target/release/agent-android ~/.local/bin/agent-android.new
     install -m 0755 target/release/agent-android-mcp ~/.local/bin/agent-android-mcp.new
     mv -f ~/.local/bin/agent-android.new ~/.local/bin/agent-android
     mv -f ~/.local/bin/agent-android-mcp.new ~/.local/bin/agent-android-mcp
     ```
   - Restart `agent-android.service`, verify `agent-android --version` and `agent-android daemon status`, and run a read-only smoke test (`qa --read-only`, `script`, `observe`) against an attached device if available.
