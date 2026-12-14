import { expect } from "bun:test";
import { gen, property } from "@anomaly/tear/pbt";
import { propTest } from "@anomaly/tear/pbt/bun";
import { openAndroidStateHarness } from "./harness";

const stateHarness = openAndroidStateHarness();

propTest(
  "Android CanvasRef canonical + wireless host:port + cross-platform iOS refs round-trip",
  property(
    gen.constantFrom("android", "android_emulator", "ios", "ios_simulator"),
    gen.int({ min: 1, max: 500 }),
    gen.bool(),
    gen.int({ min: 5550, max: 5600 }),
    async (platform, elemNum, useAt, port) => {
      const at = useAt ? "@" : "";
      const devId =
        platform === "android"
          ? `192.168.1.20:${port}`
          : platform === "android_emulator"
            ? `emulator-${port}`
            : `00008140-DEV${port}`;
      const raw = `${platform}:${devId}:${at}e${elemNum}`;
      const res = await stateHarness.call({ op: "canvas_parse_ref", raw });
      expect(res.ok).toBe(true);
      expect(res.element_index).toBe(elemNum);
      expect(res.device_ref).toBe(`@e${elemNum}`);
    },
  ),
);

propTest(
  "Android CanvasRef rejects malformed and traversal refs fail-closed",
  property(
    gen.constantFrom(
      "e2",
      "android:e0",
      "pixel:notaref",
      "../escape:e1",
      "android:../escape:e1",
      ":e1",
      "pixel:",
      "android:a\\b:e1",
    ),
    async (bad) => {
      const res = await stateHarness.call({ op: "canvas_parse_ref", raw: bad });
      expect(res.ok).toBe(false);
      expect(res.error).toBe("INVALID_CANVAS_REF");
    },
  ),
);

propTest(
  "Android Canvas layout has non-overlapping tiles and clamped projected element bounds",
  property(
    gen.int({ min: 1, max: 5 }),
    gen.constantFrom("auto", "horizontal", "vertical", "grid"),
    gen.int({ min: -50, max: 1200 }),
    gen.int({ min: -50, max: 2500 }),
    gen.int({ min: 1, max: 400 }),
    gen.int({ min: 1, max: 300 }),
    async (deviceCount, mode, bx, by, bw, bh) => {
      const sizes = Array.from({ length: deviceCount }, (_, i) => [1080 + i * 20, 2400 + i * 30]);
      const res = await stateHarness.call({
        op: "canvas_project_bounds",
        tile_sizes: sizes,
        mode,
        max_dim: 480,
        x: bx,
        y: by,
        w: bw,
        h: bh,
      });
      expect(res.ok).toBe(true);
      const rects = res.rects as Array<{
        x: number;
        y: number;
        width: number;
        height: number;
        content_x: number;
        content_y: number;
        content_width: number;
        content_height: number;
      }>;
      expect(rects.length).toBe(deviceCount);

      for (let i = 0; i < rects.length; i++) {
        for (let j = i + 1; j < rects.length; j++) {
          const a = rects[i];
          const b = rects[j];
          const separated =
            a.x + a.width <= b.x ||
            b.x + b.width <= a.x ||
            a.y + a.height <= b.y ||
            b.y + b.height <= a.y;
          expect(separated).toBe(true);
        }
      }

      const proj = res.projected as { x: number; y: number; width: number; height: number };
      const t0 = rects[0];
      expect(proj.x).toBeGreaterThanOrEqual(t0.content_x);
      expect(proj.y).toBeGreaterThanOrEqual(t0.content_y);
      expect(proj.x + proj.width).toBeLessThanOrEqual(t0.content_x + t0.content_width);
      expect(proj.y + proj.height).toBeLessThanOrEqual(t0.content_y + t0.content_height);
    },
  ),
);
