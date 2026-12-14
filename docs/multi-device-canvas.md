# Multi-Device `--canvas` Architecture (`agent-canvas/v1`)

> **Why a shared schema instead of a merged Rust crate?**
> `agent-iphone` (~146k LOC) and `agent-android` (~155k LOC) have **< 3% actual code overlap** (CoreDevice/RemotePairing/DTX/usbmuxd vs. ADB/scrcpy/DEX helper/UIAutomator). Merging them into one monolithic Rust workspace would couple unrelated protocol stacks, `deny.toml` supply-chain rules, and release cadences. Instead, both binaries implement the **exact same `agent-canvas/v1` wire schema, namespaced ref grammar, auto-tiling geometry contract, and failure-isolated multi-device orchestration layer**.

---

## 1. Goals & Differentiation

Multi-device agent workflows (e.g., iPhone + iPad + Galaxy side-by-side chat, cross-device auth handoff, responsive UI parity QA) require:

1. **Single observation frame**: capture N heterogeneous devices (`ios`, `ios_simulator`, `android`, `android_emulator`) in parallel, composite them into one auto-tiled PNG/JPEG with deterministic tile rects, and merge their UI elements into one flat JSON tree.
2. **Unambiguous namespaced refs**:
   - Canonical: `<platform>:<device_id>:<ref>` (e.g. `ios:00008140-AAAA:e5`, `android:emulator-5554:e2`, `android:192.168.1.10:5555:e2`)
   - Short alias: `<alias>:<ref>` (e.g. `iphone:e5`, `ipad:e1`, `android:e2`, `galaxy:@e3`)
3. **Concurrent batch actions with per-device ordering**:
   - Actions targeting **different devices** run concurrently in parallel.
   - Actions targeting the **same device** preserve strict sequential order.
   - Target device is automatically inferred from namespaced `ref` (`"ref": "android:e2"`) or explicit `target`.
4. **Strict failure isolation**:
   - Each device runs behind an independent `tokio::time::timeout` and `JoinSet` task.
   - A hung or timed-out device renders an explicit crimson placeholder tile (`status: "timeout" | "error"`) while healthy devices complete without head-of-line blocking.
5. **Zero safety regressions**:
   - Read-only by default (`CONTROL_DISABLED`, exit code `3`).
   - Per-device `control_lock`, `quarantine`, `taint`, `estop`, `pause`, and opt-in `AGENT_ANDROID_BLOCKED_PACKAGES` remain enforced on every tile.
   - Honest `outcome: "done" | "not_sent" | "unknown"` contract: if ANY device action returns `unknown`, the canvas action report fails closed with `outcome: "unknown"` so agents never blindly retry.

---

## 2. Device Target & Namespaced Ref Grammar

### 2.1 Target Spec (`--devices` / `devices[]`)

```text
device_spec := [ alias "=" ] [ platform ":" ] device_id
platform    := "ios" | "ios_simulator" | "android" | "android_emulator"
alias       := [A-Za-z0-9_-]{1,32}
device_id   := [A-Za-z0-9._:-]{3,64}   (forbids "..", "/", "\", leading ".")
```

Examples:
- `pixel=android:emulator-5554` -> alias `pixel`, platform `android_emulator`, device_id `emulator-5554`
- `galaxy=android:192.168.1.10:5555` -> alias `galaxy`, platform `android`, device_id `192.168.1.10:5555` (splits on **first** `:` so wireless `host:port` serials stay intact)
- `iphone=ios:00008140-AAAA` -> alias `iphone`, platform `ios`, device_id `00008140-AAAA`
- `android:emu-1,android:emu-2` -> auto-assigned deterministic aliases `android`, `android-2`

### 2.2 Namespaced Element Ref (`CanvasRef`)

```text
canvas_ref   := canonical_ref | alias_ref
canonical_ref:= platform ":" device_id ":" [ "@" ] "e" [1-9][0-9]*
alias_ref    := alias ":" [ "@" ] "e" [1-9][0-9]*
```

Parsing splits on the **last `:`** to extract `eN` / `@eN`, then inspects the prefix:
- If the prefix starts with `<known_platform>:`, it resolves as `Canonical { platform, device_id }`.
- Otherwise, it resolves as `Alias(prefix)` (matching alias case-insensitively, with exact `device_id` fallback if unambiguous).
- Malformed or ambiguous refs fail closed with `INVALID_CANVAS_REF`, `UNKNOWN_CANVAS_DEVICE`, or `AMBIGUOUS_CANVAS_REF`.

---

## 3. Auto-Tiling Layout & Coordinate Projection

Supported layout modes (`--layout`):
- `auto`: horizontal strip (`cols = N, rows = 1`) for `N <= 3`; balanced grid (`cols = ceil(sqrt(N))`) for `N >= 4`.
- `horizontal`: single row (`cols = N, rows = 1`).
- `vertical`: single column (`cols = 1, rows = N`).
- `grid`: explicit `--columns C` (or `ceil(sqrt(N))`).

Each tile scales proportionally so `max(w, h) <= tile_max_dim` (default `720px`) inside a bordered slot with `padding = 16px` and `header_height = 36px`. Every element exposes **both** `device_bounds` (device-native coordinates) and `canvas_bounds` (exact pixel rect on the composite PNG).

Invariant: every `canvas_bounds` rectangle lies strictly inside its tile's `[content_x..content_x+content_width, content_y..content_y+content_height]`.

---

## 4. `lucy-vd` Spatial Canvas Event Protocol (`lucy-vd/canvas-event/v1`)

To synchronize multi-device canvas tiles onto a spatial virtual desktop (such as `lucy-vd`) over WebSocket (`ws://127.0.0.1:<port>/canvas/events`) or NDJSON stdio streams, both repos emit identical lightweight event envelopes:

| Event `type` | Purpose | Key Payload Fields |
|---|---|---|
| `canvas.snapshot` | Full layout + tiles + unified elements after `canvas observe` | `canvas_id`, `layout`, `tiles[]`, `element_count`, `screenshot_path`, `screenshot_sha256` |
| `tile.frame` | Incremental single-tile frame update (live mirror / frame lease) | `alias`, `platform`, `device_id`, `observation_id`, `frame_sha256`, `tile_rect`, `lease_uri` |
| `tile.status` | Device health / safety state change | `alias`, `platform`, `device_id`, `status`, `tainted`, `quarantined`, `estopped`, `lock_owner` |
| `tile.action` | Action / gesture overlay highlight on the spatial canvas | `alias`, `platform`, `device_id`, `action`, `canvas_ref`, `ok`, `outcome`, `duration_ms` |
| `canvas.layout_changed` | Bidirectional spatial window reposition/resize sync | `canvas_id`, `tiles: [{ alias, x, y, width, height, z_index }]` |

- **Transport security**: WebSocket endpoints MUST bind to loopback (`127.0.0.1` / `[::1]`) with Bearer token + `Origin` validation, and NEVER emit raw typed secrets or unredacted `FLAG_SECURE` pixels.

---

## 5. CLI & MCP Quick Reference

### `agent-android`
- `agent-android canvas observe --devices pixel=android:emu-1,galaxy=android:emu-2 --layout auto`
- `agent-android observe --canvas --devices pixel=android:emu-1,galaxy=android:emu-2`
- `agent-android --allow-control canvas act --devices pixel=android:emu-1,galaxy=android:emu-2 --actions '[{"action":"tap","ref":"pixel:e1"},{"action":"home","target":"galaxy"}]'`
- `agent-android canvas status --devices pixel=android:emu-1,galaxy=android:emu-2`
- MCP tool: `android_canvas` (`op: "observe" | "act" | "status"`)

### `agent-iphone`
- `agent-iphone canvas observe --devices iphone=ios:SIM-1,ipad=ios:SIM-2 --layout auto`
- `agent-iphone observe --canvas --devices iphone=ios:SIM-1,ipad=ios:SIM-2`
- `agent-iphone --allow-control canvas act --devices iphone=ios:SIM-1,ipad=ios:SIM-2 --actions '[{"action":"tap","ref":"iphone:e1"},{"action":"home","target":"ipad"}]'`
- `agent-iphone canvas status --devices iphone=ios:SIM-1,ipad=ios:SIM-2`
- MCP tool: `phone_canvas` (`op: "observe" | "act" | "status"`)
