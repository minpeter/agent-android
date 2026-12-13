#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SDK="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/Android/Sdk}}"
ANDROID_JAR="${SDK}/platforms/android-35/android.jar"
D8_BIN="$(command -v d8 || echo "${SDK}/cmdline-tools/latest/bin/d8")"

if [[ ! -f "$ANDROID_JAR" ]]; then
  echo "android.jar not found at $ANDROID_JAR" >&2
  exit 1
fi
if [[ ! -x "$D8_BIN" ]]; then
  echo "d8 not found at $D8_BIN" >&2
  exit 1
fi

TMP_BUILD="$(mktemp -d)"
trap 'rm -rf "$TMP_BUILD"' EXIT

mkdir -p "$TMP_BUILD/classes" "$TMP_BUILD/dex" "$ROOT/crates/agent-android-protocol/assets"

javac \
  --release 11 \
  -cp "$ANDROID_JAR" \
  -d "$TMP_BUILD/classes" \
  "$ROOT/android/helper/src/dev/agentandroid/helper/AgentHelper.java"

"$D8_BIN" \
  --min-api 26 \
  --lib "$ANDROID_JAR" \
  --output "$TMP_BUILD/dex" \
  "$TMP_BUILD/classes/dev/agentandroid/helper/"*.class

cp "$TMP_BUILD/dex/classes.dex" "$ROOT/crates/agent-android-protocol/assets/agent-android-helper.dex"
sha256sum "$ROOT/crates/agent-android-protocol/assets/agent-android-helper.dex"
ls -lh "$ROOT/crates/agent-android-protocol/assets/agent-android-helper.dex"
