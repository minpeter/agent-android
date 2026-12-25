#!/usr/bin/env node
"use strict";

const { spawnSync } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");

const PLATFORM_PACKAGES = {
  "darwin:arm64": "@agent-android/cli-darwin-arm64",
  "linux:x64": "@agent-android/cli-linux-x64-gnu",
  "linux:arm64": "@agent-android/cli-linux-arm64-gnu",
  "win32:x64": "@agent-android/cli-win32-x64-msvc",
  "win32:arm64": "@agent-android/cli-win32-arm64-msvc",
};

function resolveBinaryName() {
  const invoked = path.basename(process.argv[1] || "agent-android");
  const isMcp = invoked.includes("agent-android-mcp");
  const ext = process.platform === "win32" ? ".exe" : "";
  return (isMcp ? "agent-android-mcp" : "agent-android") + ext;
}

function findBinary(binName) {
  const envOverride = process.env.AGENT_ANDROID_BIN;
  if (envOverride && fs.existsSync(envOverride)) {
    return envOverride;
  }

  const key = `${process.platform}:${process.arch}`;
  const pkgName = PLATFORM_PACKAGES[key];
  if (pkgName) {
    try {
      const pkgJsonPath = require.resolve(`${pkgName}/package.json`);
      const candidate = path.join(path.dirname(pkgJsonPath), "bin", binName);
      if (fs.existsSync(candidate)) {
        return candidate;
      }
    } catch (_) {
      // Optional dependency not installed for this platform; fall through.
    }
  }

  // Fallback to a pre-installed binary on PATH (excluding this JS shim).
  const pathDirs = (process.env.PATH || "").split(path.delimiter).filter(Boolean);
  const selfReal = (() => {
    try {
      return fs.realpathSync(__filename);
    } catch (_) {
      return path.resolve(__filename);
    }
  })();

  for (const dir of pathDirs) {
    const candidate = path.join(dir, binName);
    if (!fs.existsSync(candidate)) continue;
    try {
      const real = fs.realpathSync(candidate);
      if (real === selfReal) continue;
      return candidate;
    } catch (_) {
      // Ignore unreadable entries.
    }
  }

  return null;
}

function main() {
  const binName = resolveBinaryName();
  const resolved = findBinary(binName);

  if (!resolved) {
    const key = `${process.platform}:${process.arch}`;
    const pkgName = PLATFORM_PACKAGES[key] || "(unsupported platform)";
    console.error(
      `agent-android: native binary '${binName}' not found for ${key} (${pkgName}).\n` +
        "Install prebuilt binaries via:\n" +
        "  curl -LsSf https://raw.githubusercontent.com/minpeter/agent-android/main/scripts/install.sh | bash\n" +
        "  cargo binstall agent-android\n" +
        "  brew install minpeter/tap/agent-android"
    );
    process.exit(1);
  }

  const child = spawnSync(resolved, process.argv.slice(2), {
    stdio: "inherit",
    windowsHide: false,
  });

  if (child.error) {
    console.error(`agent-android: failed to launch ${resolved}: ${child.error.message}`);
    process.exit(1);
  }
  if (typeof child.status === "number") {
    process.exit(child.status);
  }
  process.exit(1);
}

main();
