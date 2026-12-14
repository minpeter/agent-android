import { assert, choice, expect, host, test, type Choice } from "@anomaly/tear/mbt";
import { JsonLineHarness, openAndroidStateHarness } from "./harness";

type LockAct =
  | { op: "lock_acquire"; session: "s1" | "s2"; owner: "w1" | "w2" }
  | { op: "lock_renew"; session: "s1" | "s2" }
  | { op: "lock_preempt"; session: "s1" | "s2"; owner: "w1" | "w2" }
  | { op: "lock_release"; session: "s1" | "s2" }
  | { op: "lock_validate_epoch"; session: "s1" | "s2"; epoch: number };

interface LockSnap {
  epoch: number;
  lock: { owner: string; reason: string; epoch: number } | null;
}

interface LockState {
  holder: "s1" | "s2" | null;
  maxEpoch: number;
}

let sharedHarness: JsonLineHarness | null = null;
function getHarness(): JsonLineHarness {
  if (!sharedHarness) {
    sharedHarness = openAndroidStateHarness();
  }
  return sharedHarness;
}

function normalizeLockReply(raw: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = { ok: Boolean(raw.ok) };
  if (raw.epoch !== undefined) out.epoch = Number(raw.epoch);
  if (raw.current_epoch !== undefined) out.current_epoch = Number(raw.current_epoch);
  if (raw.error !== undefined) out.error = raw.error;
  if (raw.control_lock && typeof raw.control_lock === "object") {
    const cl = raw.control_lock as Record<string, unknown>;
    out.control_lock = { owner: cl.owner ?? null, mine: Boolean(cl.mine) };
  }
  return out;
}

const lockHost = host<JsonLineHarness, LockAct, Record<string, unknown>, LockSnap>({
  async open(ctx) {
    const h = getHarness();
    await h.call({ op: "reset", bug: ctx.bug ?? null });
    return h;
  },
  async act(app, a) {
    let raw: Record<string, unknown>;
    if (a.op === "lock_acquire") {
      raw = await app.call({
        op: "lock_acquire",
        session: a.session,
        owner: a.owner,
        reason: "tear-trial",
        ttl: 60,
      });
    } else if (a.op === "lock_renew") {
      raw = await app.call({ op: "lock_renew", session: a.session, ttl: 60 });
    } else if (a.op === "lock_preempt") {
      raw = await app.call({
        op: "lock_preempt",
        session: a.session,
        owner: a.owner,
        reason: "preempt",
        ttl: 60,
      });
    } else if (a.op === "lock_release") {
      raw = await app.call({ op: "lock_release", session: a.session });
    } else {
      raw = await app.call({ op: "lock_validate_epoch", session: a.session, epoch: a.epoch });
    }
    return normalizeLockReply(raw);
  },
  async observe(app) {
    const snap = await app.call({ op: "snapshot" });
    const rawLock = (snap.lock as Record<string, unknown> | null) ?? null;
    return {
      epoch: Number(snap.epoch ?? 0),
      lock: rawLock
        ? {
            owner: (rawLock.owner as string | null) ?? null,
            mine: Boolean(rawLock.mine),
          }
        : null,
    };
  },
});

export const androidLockModel = test<LockAct, LockState, { lock: typeof lockHost }>({
  id: "android-control-lock-epoch-fencing",
  maxSteps: 16,
  concurrency: 2,
  bug: "lock-double-acquire",
  hosts: { lock: lockHost },
  state: () => ({ holder: null, maxEpoch: 0 }),
  choices(w): Choice<LockAct>[] {
    const staleEpoch = w.state.maxEpoch > 0 ? w.state.maxEpoch - 1 : 0;
    return [
      choice<LockAct>({ op: "lock_acquire", session: "s1", owner: "w1" }, 3),
      choice<LockAct>({ op: "lock_acquire", session: "s2", owner: "w2" }, 3),
      choice<LockAct>({ op: "lock_renew", session: "s1" }, 1),
      choice<LockAct>({ op: "lock_renew", session: "s2" }, 1),
      choice<LockAct>({ op: "lock_preempt", session: "s1", owner: "w1" }, 1),
      choice<LockAct>({ op: "lock_preempt", session: "s2", owner: "w2" }, 1),
      choice<LockAct>({ op: "lock_release", session: "s1" }, 2),
      choice<LockAct>({ op: "lock_release", session: "s2" }, 2),
      choice<LockAct>({ op: "lock_validate_epoch", session: "s1", epoch: staleEpoch }, 2),
    ];
  },
  act(w, a) {
    w.hosts.lock.send(a);
  },
  reply(w, sent, reply) {
    const a = sent.action;
    const ok = Boolean(reply.ok);
    const epoch = Number(reply.epoch ?? reply.current_epoch ?? w.state.maxEpoch);

    assert(
      epoch >= w.state.maxEpoch,
      "epoch-monotonic",
      `epoch regressed from ${w.state.maxEpoch} to ${epoch}`,
    );
    w.state.maxEpoch = Math.max(w.state.maxEpoch, epoch);

    if (a.op === "lock_acquire") {
      if (w.state.holder !== null && w.state.holder !== a.session) {
        assert(
          !ok,
          "mutual-exclusion",
          `session ${a.session} acquired lock while held by ${w.state.holder}`,
        );
      } else if (ok) {
        w.state.holder = a.session;
      }
    } else if (a.op === "lock_renew") {
      if (w.state.holder !== a.session) {
        assert(
          !ok,
          "non-owner-cannot-renew",
          `session ${a.session} renewed lock held by ${w.state.holder}`,
        );
      }
    } else if (a.op === "lock_preempt") {
      if (ok) {
        w.state.holder = a.session;
      }
    } else if (a.op === "lock_release") {
      if (w.state.holder !== null && w.state.holder !== a.session) {
        assert(
          !ok,
          "only-owner-can-release",
          `non-owner ${a.session} released lock held by ${w.state.holder}`,
        );
      } else if (ok) {
        w.state.holder = null;
      }
    } else if (a.op === "lock_validate_epoch") {
      const cur = Number(reply.current_epoch ?? 0);
      if (a.epoch > 0 && a.epoch < cur) {
        assert(
          !ok,
          "stale-epoch-rejected",
          `stale epoch ${a.epoch} accepted at current epoch ${cur}`,
        );
        expect(reply.error, "epoch-mismatch-code").toEqual("EPOCH_MISMATCH");
      }
    }
  },
  check(w) {
    const snap = w.snapshots.lock;
    assert(snap.epoch >= w.state.maxEpoch, "snapshot-epoch-monotonic", "epoch regressed");
    if (w.state.holder === null) {
      expect(snap.lock, "snapshot-unlocked").toEqual(null);
    } else {
      assert(snap.lock !== null, "snapshot-locked", "expected active lock");
    }
  },
});

export default androidLockModel;
