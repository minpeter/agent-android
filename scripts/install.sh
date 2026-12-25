#!/usr/bin/env bash
set -euo pipefail

# Verified binary installer for agent-android & agent-android-mcp.
# Usage:
#   curl -LsSf https://raw.githubusercontent.com/minpeter/agent-android/main/scripts/install.sh | bash
#   AGENT_ANDROID_VERSION=v0.10.12 AGENT_ANDROID_INSTALL_DIR=~/.local/bin bash scripts/install.sh

REPO="${AGENT_ANDROID_REPO:-minpeter/agent-android}"
VERSION="${AGENT_ANDROID_VERSION:-latest}"
INSTALL_DIR="${AGENT_ANDROID_INSTALL_DIR:-$HOME/.local/bin}"
DRY_RUN=0

usage() {
  cat <<'EOF'
agent-android installer

Options:
  --version <vX.Y.Z|latest>   Release tag to install (default: latest)
  --dir <path>                Destination directory (default: ~/.local/bin)
  --dry-run                   Print resolved URLs and destination without downloading
  -h, --help                  Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version)
      VERSION="${2:-}"
      shift 2
      ;;
    --dir)
      INSTALL_DIR="${2:-}"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

detect_platform() {
  local os arch
  os="$(uname -s)"
  arch="$(uname -m)"

  case "${os}" in
    Darwin)
      case "${arch}" in
        arm64|aarch64) echo "darwin-arm64" ;;
        *)
          echo "ERROR: Unsupported macOS architecture '${arch}' (expected arm64)." >&2
          exit 1
          ;;
      esac
      ;;
    Linux)
      case "${arch}" in
        x86_64|amd64) echo "linux-x86_64" ;;
        aarch64|arm64) echo "linux-arm64" ;;
        *)
          echo "ERROR: Unsupported Linux architecture '${arch}' (expected x86_64 or arm64)." >&2
          exit 1
          ;;
      esac
      ;;
    *)
      echo "ERROR: Unsupported OS '${os}'. Download Windows archives from https://github.com/${REPO}/releases." >&2
      exit 1
      ;;
  esac
}

resolve_version() {
  local requested="$1"
  if [[ "${requested}" != "latest" ]]; then
    if [[ "${requested}" == v* ]]; then
      echo "${requested}"
    else
      echo "v${requested}"
    fi
    return
  fi

  local api_url="https://api.github.com/repos/${REPO}/releases/latest"
  local tag
  tag="$(curl -fsSL -H 'Accept: application/vnd.github+json' "${api_url}" \
    | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' \
    | head -n 1)"
  if [[ -z "${tag}" ]]; then
    echo "ERROR: Failed to resolve latest release tag from ${api_url}" >&2
    exit 1
  fi
  echo "${tag}"
}

verify_sha256() {
  local expected_file="$1"
  local archive_name="$2"
  local archive_path="$3"

  local expected_hash
  expected_hash="$(awk -v target="${archive_name}" '$2 == target || $2 == ("*" target) { print $1; exit }' "${expected_file}")"
  if [[ -z "${expected_hash}" ]]; then
    echo "ERROR: Checksum entry for '${archive_name}' not found in SHA256SUMS" >&2
    exit 1
  fi

  local actual_hash
  if command -v sha256sum >/dev/null 2>&1; then
    actual_hash="$(sha256sum "${archive_path}" | awk '{print $1}')"
  elif command -v shasum >/dev/null 2>&1; then
    actual_hash="$(shasum -a 256 "${archive_path}" | awk '{print $1}')"
  else
    echo "ERROR: Neither sha256sum nor shasum is installed; refusing unverified download." >&2
    exit 1
  fi

  if [[ "${actual_hash}" != "${expected_hash}" ]]; then
    echo "ERROR: SHA256 mismatch for ${archive_name}!" >&2
    echo "  expected: ${expected_hash}" >&2
    echo "  actual:   ${actual_hash}" >&2
    exit 1
  fi
}

PLATFORM="$(detect_platform)"
if [[ "${DRY_RUN}" -eq 1 && "${VERSION}" == "latest" ]]; then
  TAG="latest"
  BASE_URL="https://github.com/${REPO}/releases/latest/download"
  ARCHIVE="agent-android-<tag>-${PLATFORM}.tar.gz"
  echo "dry-run: platform=${PLATFORM}"
  echo "dry-run: install_dir=${INSTALL_DIR}"
  echo "dry-run: release_base=${BASE_URL}"
  echo "dry-run: archive_pattern=${ARCHIVE}"
  exit 0
fi

TAG="$(resolve_version "${VERSION}")"
ARCHIVE="agent-android-${TAG}-${PLATFORM}.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
ARCHIVE_URL="${BASE_URL}/${ARCHIVE}"
SUMS_URL="${BASE_URL}/SHA256SUMS"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "dry-run: tag=${TAG}"
  echo "dry-run: platform=${PLATFORM}"
  echo "dry-run: archive_url=${ARCHIVE_URL}"
  echo "dry-run: checksums_url=${SUMS_URL}"
  echo "dry-run: install_dir=${INSTALL_DIR}"
  exit 0
fi

for cmd in curl tar; do
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "ERROR: Required command '${cmd}' is not installed." >&2
    exit 1
  fi
done

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

echo "Downloading ${ARCHIVE_URL} ..."
curl -fsSL --proto '=https' --tlsv1.2 -o "${TMP_DIR}/${ARCHIVE}" "${ARCHIVE_URL}"
echo "Downloading ${SUMS_URL} ..."
curl -fsSL --proto '=https' --tlsv1.2 -o "${TMP_DIR}/SHA256SUMS" "${SUMS_URL}"

echo "Verifying SHA256 checksum ..."
verify_sha256 "${TMP_DIR}/SHA256SUMS" "${ARCHIVE}" "${TMP_DIR}/${ARCHIVE}"

tar -xzf "${TMP_DIR}/${ARCHIVE}" -C "${TMP_DIR}"
EXTRACTED_DIR="${TMP_DIR}/agent-android-${TAG}-${PLATFORM}"

mkdir -p "${INSTALL_DIR}"
for bin in agent-android agent-android-mcp; do
  if [[ ! -f "${EXTRACTED_DIR}/${bin}" ]]; then
    echo "ERROR: Expected binary '${bin}' missing from archive." >&2
    exit 1
  fi
  install -m 0755 "${EXTRACTED_DIR}/${bin}" "${INSTALL_DIR}/${bin}.new"
  mv -f "${INSTALL_DIR}/${bin}.new" "${INSTALL_DIR}/${bin}"
done

echo "Installed agent-android and agent-android-mcp (${TAG}) to ${INSTALL_DIR}"
if [[ ":${PATH}:" != *":${INSTALL_DIR}:"* ]]; then
  echo "Note: add ${INSTALL_DIR} to your PATH:"
  echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
fi
"${INSTALL_DIR}/agent-android" --version || true
