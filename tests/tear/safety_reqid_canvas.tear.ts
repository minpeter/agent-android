import { assert, choice, expect, host, test, type Choice } from "@anomaly/tear/mbt";
import { JsonLineHarness, openAndroidStateHarness } from "./harness";

type SafetyAct =
  | { op: "taint_mark" }
  | { op: "taint_clear_observe" }
  | { op: "taint_assert_clean" }
  | { op: "taint_corrupt_disk" }
  | { op: "quarantine_trip"; serial: "EMU-1" | "EMU-2" }
  | { op: "quarantine_check"; serial: "EMU-1" | "EMU-2" }
  | { op: "quarantine_corrupt"; serial: "EMU-2" }
  | { op: "reqid_reserve"; request_id: "r0" | "r1" | "r2" }
  | { op: "reqid_finalize"; request_id: "r0" | "r1" | "r2"; outcome: "done" | "not_sent" | "unknown" }
  | { op: "canvas_observe" }
  | { op: "canvas_act" };

interface SafetySnap {
  tainted: boolean;
  abort_flag: boolean;
}

type ReqLifecycle = "none" | "in_flight" | "done" | "unknown";

interface SafetyState {
  tainted: boolean;
  quarantined: { "EMU-1": boolean; "EMU-2": boolean };
  reqIds: { r0: ReqLifecycle; r1: ReqLifecycle; r2: ReqLifecycle };
}

let sharedSafetyHarness: JsonLineHarness | null = null;
function getSafetyHarness(): JsonLineHarness {
  if (!sharedSafetyHarness) {
    sharedSafetyHarness = openAndroidStateHarness();
  }
  return sharedSafetyHarness;
}

function normalizeSafetyReply(raw: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const k of [
    "ok",
    "error",
    "tainted",
    "abort_flag",
    "assert_clean_err",
    "quarantined",
    "reserved",
    "schema",
    "succeeded_count",
    "succeeded",
    "failed",
  ]) {
    if (raw[k] !== undefined) out[k] = raw[k];
  }
  return out;
}

const safetyHost = host<JsonLineHarness, SafetyAct, Record<string, unknown>, SafetySnap>({
  async open(ctx) {
    const h = getSafetyHarness();
    await h.call({ op: "reset", bug: ctx.bug ?? null });
    return h;
  },
  async act(app, a) {
    let raw: Record<string, unknown>;
    if (a.op === "taint_mark") {
      raw = await app.call({ op: "taint_mark", action: "tap", reason: "adb-timeout" });
    } else if (a.op === "taint_clear_observe") {
      raw = await app.call({ op: "taint_clear_observe", obs_id: "obs-fresh" });
    } else if (a.op === "taint_assert_clean") {
      raw = await app.call({ op: "taint_assert_clean" });
    } else if (a.op === "taint_corrupt_disk") {
      raw = await app.call({ op: "taint_corrupt_disk" });
    } else if (a.op === "quarantine_trip") {
      raw = await app.call({ op: "quarantine_trip", serial: a.serial, reason: "drift" });
    } else if (a.op === "quarantine_check") {
      raw = await app.call({ op: "quarantine_check", serial: a.serial });
    } else if (a.op === "quarantine_corrupt") {
      raw = await app.call({ op: "quarantine_corrupt", serial: a.serial });
    } else if (a.op === "reqid_reserve") {
      raw = await app.call({ op: "reqid_reserve", request_id: a.request_id, args_sha256: "digest-1" });
    } else if (a.op === "reqid_finalize") {
      raw = await app.call({ op: "reqid_finalize", request_id: a.request_id, outcome: a.outcome });
    } else if (a.op === "canvas_observe") {
      raw = await app.call({ op: "canvas_observe" });
    } else {
      raw = await app.call({
        op: "canvas_act",
        actions: [
          { target: "pixel", action: "home" },
          { target: "galaxy", action: "home" },
        ],
      });
    }
    return normalizeSafetyReply(raw);
  },
  async observe(app) {
    const snap = await app.call({ op: "snapshot" });
    return {
      tainted: Boolean(snap.tainted),
      abort_flag: Boolean(snap.abort_flag),
    };
  },
});

export const androidSafetyModel = test<SafetyAct, SafetyState, { app: typeof safetyHost }>({
  id: "android-taint-quarantine-reqid-canvas",
  maxSteps: 16,
  concurrency: 2,
  bug: "reqid-allow-replay",
  hosts: { app: safetyHost },
  state: () => ({
    tainted: false,
    quarantined: { "EMU-1": false, "EMU-2": false },
    reqIds: { r0: "none", r1: "none", r2: "none" },
  }),
  choices(): Choice<SafetyAct>[] {
    return [
      choice<SafetyAct>({ op: "taint_mark" }, 2),
      choice<SafetyAct>({ op: "taint_clear_observe" }, 2),
      choice<SafetyAct>({ op: "taint_assert_clean" }, 2),
      choice<SafetyAct>({ op: "taint_corrupt_disk" }, 1),
      choice<SafetyAct>({ op: "quarantine_trip", serial: "EMU-1" }, 2),
      choice<SafetyAct>({ op: "quarantine_check", serial: "EMU-1" }, 2),
      choice<SafetyAct>({ op: "quarantine_check", serial: "EMU-2" }, 2),
      choice<SafetyAct>({ op: "quarantine_corrupt", serial: "EMU-2" }, 1),
      choice<SafetyAct>({ op: "reqid_reserve", request_id: "r0" }, 3),
      choice<SafetyAct>({ op: "reqid_reserve", request_id: "r1" }, 3),
      choice<SafetyAct>({ op: "reqid_finalize", request_id: "r0", outcome: "done" }, 2),
      choice<SafetyAct>({ op: "reqid_finalize", request_id: "r0", outcome: "not_sent" }, 1),
      choice<SafetyAct>({ op: "reqid_finalize", request_id: "r1", outcome: "unknown" }, 2),
      choice<SafetyAct>({ op: "canvas_observe" }, 1),
      choice<SafetyAct>({ op: "canvas_act" }, 2),
    ];
  },
  act(w, a) {
    w.hosts.app.send(a);
  },
  reply(w, sent, reply) {
    const a = sent.action;
    if (a.op === "taint_mark") {
      w.state.tainted = true;
      assert(Boolean(reply.abort_flag), "taint-sets-abort-flag", "abort_flag must be true when tainted");
    } else if (a.op === "taint_clear_observe") {
      w.state.tainted = false;
      assert(!reply.abort_flag, "observe-clears-abort-flag", "abort_flag stayed true after clear_on_observe");
    } else if (a.op === "taint_assert_clean") {
      if (w.state.tainted) {
        assert(!reply.ok, "tainted-blocks-assert-clean", "assert_clean passed while tainted!");
        expect(reply.error, "session-tainted-code").toEqual("SESSION_TAINTED");
      } else {
        assert(Boolean(reply.ok), "clean-passes-assert-clean", "assert_clean failed when untainted");
      }
    } else if (a.op === "taint_corrupt_disk") {
      assert(
        Boolean(reply.tainted) && Boolean(reply.abort_flag) && reply.assert_clean_err === "SESSION_TAINTED",
        "corrupt-taint-fails-closed",
        "corrupted taint.json did not fail closed!",
      );
      w.state.tainted = true;
    } else if (a.op === "quarantine_trip") {
      w.state.quarantined[a.serial] = true;
    } else if (a.op === "quarantine_check") {
      expect(Boolean(reply.quarantined), "quarantine-cross-process-persists").toEqual(
        w.state.quarantined[a.serial],
      );
      if (w.state.quarantined[a.serial]) {
        expect(reply.error, "quarantine-error-code").toEqual("INPUT_QUARANTINED");
      }
    } else if (a.op === "quarantine_corrupt") {
      assert(
        Boolean(reply.quarantined) && reply.error === "INPUT_QUARANTINED",
        "corrupt-quarantine-fails-closed",
        "corrupted quarantine file did not fail closed!",
      );
      w.state.quarantined[a.serial] = true;
    } else if (a.op === "reqid_reserve") {
      const prev = w.state.reqIds[a.request_id];
      if (prev === "none") {
        assert(Boolean(reply.ok), "fresh-reqid-reserved", `fresh ${a.request_id} failed to reserve`);
        w.state.reqIds[a.request_id] = "in_flight";
      } else {
        assert(
          !reply.ok,
          "reqid-no-duplicate-replay",
          `duplicate request_id ${a.request_id} (state=${prev}) was allowed to replay!`,
        );
        expect(reply.error, "duplicate-reqid-code").toEqual("DUPLICATE_REQUEST_ID");
      }
    } else if (a.op === "reqid_finalize") {
      const prev = w.state.reqIds[a.request_id];
      if (a.outcome === "not_sent") {
        // Only an InFlight reservation is released on NotSent; terminal Done/Unknown tombstones stay locked.
        if (prev === "in_flight") {
          w.state.reqIds[a.request_id] = "none";
        }
      } else if (a.outcome === "done") {
        w.state.reqIds[a.request_id] = "done";
      } else {
        w.state.reqIds[a.request_id] = "unknown";
      }
    } else if (a.op === "canvas_observe") {
      expect(reply.schema, "canvas-schema-valid").toEqual("agent-canvas/v1");
      assert(Boolean(reply.ok), "canvas-observe-ok", "canvas_observe failed");
      expect(Number(reply.succeeded_count), "canvas-two-tiles").toEqual(2);
    } else if (a.op === "canvas_act") {
      expect(reply.schema, "canvas-act-schema-valid").toEqual("agent-canvas/v1");
      assert(Boolean(reply.ok), "canvas-act-ok", "canvas_act failed");
      expect(Number(reply.succeeded), "canvas-act-two-succeeded").toEqual(2);
    }
  },
  check(w) {
    const snap = w.snapshots.app;
    expect(snap.abort_flag, "abort-flag-matches-taint").toEqual(snap.tainted);
    expect(snap.tainted, "snapshot-taint-matches").toEqual(w.state.tainted);
  },
});

export default androidSafetyModel;
