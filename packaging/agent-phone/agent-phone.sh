#!/bin/sh
# agent-phone — thin POSIX meta-CLI dispatcher for agent-iphone (iOS) & agent-android (Android).
# Routes `ios` / `android` targets cleanly while preserving all arguments, exit codes, and safety flags.

set -eu

AGENT_PHONE_VERSION="0.1.0"
IPHONE_BIN="${AGENT_IPHONE_BIN:-agent-iphone}"
ANDROID_BIN="${AGENT_ANDROID_BIN:-agent-android}"

print_usage() {
  cat <<'EOF'
agent-phone — unified cross-platform dispatcher for agent-iphone & agent-android

USAGE:
  agent-phone [--platform ios|android] <command> [args...]
  agent-phone <ios|android> <command> [args...]
  agent-phone ios:<udid> <command> [args...]
  agent-phone android:<serial> <command> [args...]
  agent-phone devices
  agent-phone --version
  agent-phone --help

ENVIRONMENT:
  AGENT_PHONE_PLATFORM   Default platform when not specified (`ios` or `android`)
  AGENT_IPHONE_BIN       Override iOS CLI binary (default: `agent-iphone`)
  AGENT_ANDROID_BIN      Override Android CLI binary (default: `agent-android`)
EOF
}

bin_available() {
  command -v "$1" >/dev/null 2>&1
}

print_versions() {
  ios_ver="not-installed"
  android_ver="not-installed"
  if bin_available "$IPHONE_BIN"; then
    ios_ver="$("$IPHONE_BIN" --version 2>/dev/null | head -n 1 || printf 'unknown')"
  fi
  if bin_available "$ANDROID_BIN"; then
    android_ver="$("$ANDROID_BIN" --version 2>/dev/null | head -n 1 || printf 'unknown')"
  fi
  printf 'agent-phone %s (ios: %s | android: %s)\n' "$AGENT_PHONE_VERSION" "$ios_ver" "$android_ver"
}

run_combined_devices() {
  ios_json="null"
  android_json="null"
  if bin_available "$IPHONE_BIN"; then
    ios_json="$("$IPHONE_BIN" devices 2>/dev/null || printf '{"ok":false,"error":"agent-iphone devices failed"}')"
  fi
  if bin_available "$ANDROID_BIN"; then
    android_json="$("$ANDROID_BIN" devices 2>/dev/null || printf '{"ok":false,"error":"agent-android devices failed"}')"
  fi
  printf '{"ok":true,"platform":"all","ios":%s,"android":%s}\n' "$ios_json" "$android_json"
}

dispatch_platform() {
  target_platform="$1"
  target_device="$2"
  shift 2

  case "$target_platform" in
    ios)
      if ! bin_available "$IPHONE_BIN"; then
        printf 'agent-phone: binary "%s" not found on PATH.\n' "$IPHONE_BIN" >&2
        exit 127
      fi
      if [ -n "$target_device" ]; then
        exec "$IPHONE_BIN" --udid "$target_device" "$@"
      else
        exec "$IPHONE_BIN" "$@"
      fi
      ;;
    android)
      if ! bin_available "$ANDROID_BIN"; then
        printf 'agent-phone: binary "%s" not found on PATH.\n' "$ANDROID_BIN" >&2
        exit 127
      fi
      if [ -n "$target_device" ]; then
        exec "$ANDROID_BIN" --serial "$target_device" "$@"
      else
        exec "$ANDROID_BIN" "$@"
      fi
      ;;
    *)
      printf 'agent-phone: unsupported platform "%s" (expected ios or android).\n' "$target_platform" >&2
      exit 2
      ;;
  esac
}

if [ "$#" -eq 0 ]; then
  print_usage >&2
  exit 2
fi

PLATFORM="${AGENT_PHONE_PLATFORM:-}"
DEVICE_ID=""

case "$1" in
  -h|--help|help)
    print_usage
    exit 0
    ;;
  -V|--version)
    print_versions
    exit 0
    ;;
  -p|--platform)
    if [ "$#" -lt 2 ]; then
      printf 'agent-phone: %s requires an argument (ios|android).\n' "$1" >&2
      exit 2
    fi
    PLATFORM="$2"
    shift 2
    ;;
  --platform=*)
    PLATFORM="${1#--platform=}"
    shift 1
    ;;
  ios|android)
    PLATFORM="$1"
    shift 1
    ;;
  ios:*)
    PLATFORM="ios"
    DEVICE_ID="${1#ios:}"
    shift 1
    ;;
  android:*)
    PLATFORM="android"
    DEVICE_ID="${1#android:}"
    shift 1
    ;;
  devices)
    if [ -z "$PLATFORM" ]; then
      run_combined_devices
      exit 0
    fi
    ;;
esac

if [ -z "$PLATFORM" ]; then
  printf 'agent-phone: no target platform specified. Pass `ios`, `android`, `--platform <ios|android>`, or set AGENT_PHONE_PLATFORM.\n' >&2
  exit 2
fi

dispatch_platform "$PLATFORM" "$DEVICE_ID" "$@"
