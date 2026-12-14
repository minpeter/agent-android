# Deterministic Simulation & Property Testing with `anomalyco/tear`

This repository integrates [`anomalyco/tear`](https://github.com/anomalyco/tear) (MIT) to run **model-based deterministic simulation tests (MBT)** and **property-based tests (PBT)** directly against our real Rust state machines while keeping `Cargo.toml` 100% crates.io-clean (`deny.toml` `unknown-git = "deny"`).

## Architecture

1. **Real Rust State-Machine Harness** (zero new Cargo dependencies, `#![forbid(unsafe_code)]`):
   - [`crates/agent-android-core/examples/tear_state_harness.rs`](../crates/agent-android-core/examples/tear_state_harness.rs): exercises live `ControlLock` (`acquire`, `renew`, `preempt`, `release`, `control_epoch` & `EPOCH_MISMATCH`), `TaintTracker` (with lock-free `abort_flag` & disk persistence), `HIDInputQuarantine` (cross-process persistence & corrupt-file fail-closed), `ControlPolicy` 3-state `request_id` machine (`InFlight` → `Done` | `NotSent` | `UnknownRecorded`), `AndroidClient`, and `CanvasOrchestrator`.
2. **Tear MBT & PBT Suites (`tests/tear/`)**:
   - `control_lock_epoch.tear.ts`: concurrent (`concurrency: 2`) exclusive lease, renew, preempt, release, monotonic `control_epoch`, and `EPOCH_MISMATCH` fencing (`--plant-bug` enables `lock-double-acquire`).
   - `safety_reqid_canvas.tear.ts`: concurrent (`concurrency: 2`) session taint + `abort_flag` sync, corrupt `taint.json` fail-closed, cross-process HID quarantine isolation, `request_id` replay prevention (`InFlight` / `Done` / `UnknownRecorded` reject with `DUPLICATE_REQUEST_ID`, `NotSent` releases for safe retry), and multi-device `--canvas` observe/act (`--plant-bug` enables `reqid-allow-replay`).
   - `canvas_reqid_pbt.test.ts`: `@anomaly/tear/pbt/bun` property tests verifying `CanvasRef` wireless `host:port` + cross-platform `ios:`/`android:` round-trips, traversal rejection, and non-overlapping tile layout / clamped element coordinate projection.

## Quickstart

```bash
# 1. Build real Rust harness
cargo build -p agent-android-core --example tear_state_harness

# 2. Install @anomaly/tear (MIT) in tests/tear/
cd tests/tear && bun install

# 3. Run PBT + MBT suites
bun test canvas_reqid_pbt.test.ts
bunx tear test control_lock_epoch.tear.ts --runs 200 --schedule pct
bunx tear test safety_reqid_canvas.tear.ts --runs 200 --schedule pct

# 4. Prove bug detection via planted bug + deterministic replay
bunx tear test safety_reqid_canvas.tear.ts --plant-bug --runs 50
```
