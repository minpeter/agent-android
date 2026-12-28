#!/usr/bin/env python3
"""Workspace dependency DAG, source-layer, and supply-chain safety checker.

Uses only Python 3 standard library + `cargo metadata` / `cargo tree` / `deny.toml`.
"""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parent.parent

# Strict 5-crate acyclic layer DAG:
#   Layer 0: agent-android-protocol, agent-android-vision (no workspace deps)
#   Layer 1: agent-android-core (may depend on protocol, vision)
#   Layer 2: agent-android-mcp (may depend on protocol, vision, core)
#   Layer 3: agent-android (crates/agent-android-cli; may depend on 0..2)
LAYER_BY_CRATE: dict[str, int] = {
    "agent-android-protocol": 0,
    "agent-android-vision": 0,
    "agent-android-core": 1,
    "agent-android-mcp": 2,
    "agent-android": 3,
}

ALLOWED_WORKSPACE_DEPS: dict[str, set[str]] = {
    "agent-android-protocol": set(),
    "agent-android-vision": set(),
    "agent-android-core": {"agent-android-protocol", "agent-android-vision"},
    "agent-android-mcp": {
        "agent-android-protocol",
        "agent-android-vision",
        "agent-android-core",
    },
    "agent-android": {
        "agent-android-protocol",
        "agent-android-vision",
        "agent-android-core",
        "agent-android-mcp",
    },
}

DEFAULT_BANNED_CRATES: set[str] = {
    "libusb1-sys",
    "rusb",
    "libsqlite3-sys",
    "ring",
    "aws-lc-sys",
    "openssl-sys",
    "ffmpeg-sys-next",
}

FORBIDDEN_COPYLEFT_SUBSTRINGS = ("GPL", "LGPL", "AGPL", "SSPL", "BSL")

FORBIDDEN_BLOCKLIST_RE = re.compile(
    r"\bALWAYS_BLOCKED_" + r"AUTH_PACKAGES\b|\"BLOCKED_" + r"SENSITIVE_APP\""
)


@dataclass(frozen=True)
class ActivePackage:
    name: str
    version: str
    license_expr: str


def run_cmd(args: list[str]) -> str:
    proc = subprocess.run(
        args,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"command {' '.join(args)} failed (exit {proc.returncode}): {proc.stderr.strip()}"
        )
    return proc.stdout


def strip_rust_comments(source: str) -> str:
    """Remove // line comments and /* ... */ block comments while preserving line count."""
    out: list[str] = []
    i = 0
    n = len(source)
    block_depth = 0
    in_string = False
    escape = False

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if block_depth > 0:
            if ch == "/" and nxt == "*":
                block_depth += 1
                i += 2
                continue
            if ch == "*" and nxt == "/":
                block_depth -= 1
                i += 2
                continue
            if ch == "\n":
                out.append("\n")
            i += 1
            continue

        if in_string:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue

        if ch == "/" and nxt == "/":
            while i < n and source[i] != "\n":
                i += 1
            continue

        if ch == "/" and nxt == "*":
            block_depth = 1
            i += 2
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def check_workspace_dag() -> tuple[list[str], dict[str, pathlib.Path]]:
    """Verify the 5-crate acyclic layer DAG via `cargo metadata --no-deps --format-version 1`."""
    violations: list[str] = []
    raw = run_cmd(["cargo", "metadata", "--no-deps", "--format-version", "1"])
    meta = json.loads(raw)

    packages = meta.get("packages", [])
    by_name = {pkg["name"]: pkg for pkg in packages}
    crate_dirs: dict[str, pathlib.Path] = {}

    missing = sorted(set(LAYER_BY_CRATE) - set(by_name))
    extra = sorted(set(by_name) - set(LAYER_BY_CRATE))
    if missing:
        violations.append(f"Missing expected workspace crates: {', '.join(missing)}")
    if extra:
        violations.append(f"Unexpected workspace crates outside 5-layer DAG: {', '.join(extra)}")

    adj: dict[str, set[str]] = {}
    for name, pkg in sorted(by_name.items()):
        manifest = pathlib.Path(pkg["manifest_path"]).resolve()
        crate_dirs[name] = manifest.parent
        allowed = ALLOWED_WORKSPACE_DEPS.get(name, set())
        ws_deps: set[str] = set()
        for dep in pkg.get("dependencies", []):
            dep_name = dep["name"]
            if dep_name in by_name:
                ws_deps.add(dep_name)
                if dep_name not in allowed:
                    src_layer = LAYER_BY_CRATE.get(name, "?")
                    dst_layer = LAYER_BY_CRATE.get(dep_name, "?")
                    kind = dep.get("kind") or "normal"
                    violations.append(
                        f"Layer violation ({kind}): {name} (L{src_layer}) -> {dep_name} (L{dst_layer})"
                    )
        adj[name] = ws_deps

    # Explicit DFS cycle check
    state: dict[str, int] = {}  # 0/absent=unvisited, 1=visiting, 2=done

    def dfs(node: str, trail: list[str]) -> None:
        state[node] = 1
        for nxt in sorted(adj.get(node, set())):
            if state.get(nxt, 0) == 1:
                cycle = " -> ".join([*trail, nxt])
                violations.append(f"Dependency cycle detected: {cycle}")
            elif state.get(nxt, 0) == 0:
                dfs(nxt, [*trail, nxt])
        state[node] = 2

    for node in sorted(adj):
        if state.get(node, 0) == 0:
            dfs(node, [node])

    return violations, crate_dirs


def check_source_layers(crate_dirs: dict[str, pathlib.Path]) -> list[str]:
    """Inspect crate Rust sources for cross-layer imports and Layer-0 unsafe policy."""
    violations: list[str] = []
    all_ws_ident_to_pkg = {
        "agent_android_protocol": "agent-android-protocol",
        "agent_android_vision": "agent-android-vision",
        "agent_android_core": "agent-android-core",
        "agent_android_mcp": "agent-android-mcp",
        "agent_android": "agent-android",
        "agent_android_cli": "agent-android",
    }
    import_re = re.compile(
        r"\b(agent_android_(?:protocol|vision|core|mcp|cli)|agent_android)\s*::|"
        r"extern\s+crate\s+(agent_android_(?:protocol|vision|core|mcp|cli)|agent_android)\b"
    )

    for crate_name, crate_dir in sorted(crate_dirs.items()):
        allowed = ALLOWED_WORKSPACE_DEPS.get(crate_name, set())
        src_dir = crate_dir / "src"
        if not src_dir.is_dir():
            continue

        if crate_name in ("agent-android-protocol", "agent-android-core", "agent-android-mcp"):
            lib_rs = src_dir / "lib.rs"
            if not lib_rs.is_file() or "#![forbid(unsafe_code)]" not in lib_rs.read_text(
                encoding="utf-8"
            ):
                violations.append(
                    f"{lib_rs.relative_to(ROOT)} is missing `#![forbid(unsafe_code)]`"
                )
        elif crate_name == "agent-android":
            for bin_file in (src_dir / "main.rs", src_dir / "bin" / "agent-android-mcp.rs"):
                if not bin_file.is_file() or "#![forbid(unsafe_code)]" not in bin_file.read_text(
                    encoding="utf-8"
                ):
                    violations.append(
                        f"{bin_file.relative_to(ROOT)} is missing `#![forbid(unsafe_code)]`"
                    )
        elif crate_name == "agent-android-vision":
            lib_rs = src_dir / "lib.rs"
            if not lib_rs.is_file() or "forbid(unsafe_code)" not in lib_rs.read_text(
                encoding="utf-8"
            ):
                violations.append(
                    f"{lib_rs.relative_to(ROOT)} is missing non-macOS `forbid(unsafe_code)` guard"
                )

        for rs_file in sorted(src_dir.rglob("*.rs")):
            raw_source = rs_file.read_text(encoding="utf-8")
            cleaned = strip_rust_comments(raw_source)
            for lineno, line in enumerate(cleaned.splitlines(), start=1):
                if FORBIDDEN_BLOCKLIST_RE.search(line):
                    violations.append(
                        f"{rs_file.relative_to(ROOT)}:{lineno}: forbidden hardcoded sensitive-app/OS-auth blocklist symbol"
                    )
                for match in import_re.finditer(line):
                    ident = match.group(1) or match.group(2)
                    target_pkg = all_ws_ident_to_pkg.get(ident)
                    if target_pkg and target_pkg != crate_name and target_pkg not in allowed:
                        rel = rs_file.relative_to(ROOT)
                        violations.append(
                            f"Source layer violation in {rel}:{lineno}: "
                            f"{crate_name} references forbidden crate {target_pkg} (`{ident}`)"
                        )

    return violations


def tokenize_spdx(expr: str) -> list[str]:
    # Normalize legacy `/` separators (e.g. `MIT/Apache-2.0`) into SPDX `OR`.
    normalized = expr.replace("/", " OR ")
    tokens: list[str] = []
    i = 0
    while i < len(normalized):
        ch = normalized[i]
        if ch.isspace():
            i += 1
            continue
        if ch in ("(", ")"):
            tokens.append(ch)
            i += 1
            continue
        j = i
        while j < len(normalized) and not normalized[j].isspace() and normalized[j] not in ("(", ")"):
            j += 1
        tokens.append(normalized[i:j])
        i = j
    return tokens


def spdx_expr_allowed(expr: str, allowed_licenses: set[str]) -> bool:
    """Evaluate an SPDX license expression against an allowlist."""
    tokens = tokenize_spdx(expr)
    if not tokens:
        return False
    pos = 0

    def parse_or() -> bool:
        val = parse_and()
        nonlocal pos
        while pos < len(tokens) and tokens[pos] == "OR":
            pos += 1
            rhs = parse_and()
            val = val or rhs
        return val

    def parse_and() -> bool:
        val = parse_atom()
        nonlocal pos
        while pos < len(tokens) and tokens[pos] == "AND":
            pos += 1
            rhs = parse_atom()
            val = val and rhs
        return val

    def parse_atom() -> bool:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError(f"unexpected end of SPDX expression: {expr!r}")
        tok = tokens[pos]
        if tok == "(":
            pos += 1
            val = parse_or()
            if pos >= len(tokens) or tokens[pos] != ")":
                raise ValueError(f"unclosed '(' in SPDX expression: {expr!r}")
            pos += 1
            return val
        lic = tok
        pos += 1
        if pos + 1 < len(tokens) and tokens[pos] == "WITH":
            exc = tokens[pos + 1]
            pos += 2
            lic = f"{lic} WITH {exc}"
        return lic in allowed_licenses

    result = parse_or()
    if pos != len(tokens):
        raise ValueError(f"trailing tokens in SPDX expression: {expr!r}")
    return result


ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def collect_active_packages() -> list[ActivePackage]:
    """Collect active resolved packages across all targets and features via `cargo tree`."""
    out = run_cmd(
        [
            "cargo",
            "tree",
            "--color",
            "never",
            "--target",
            "all",
            "--all-features",
            "--prefix",
            "none",
            "--format",
            "{p}|||{l}",
        ]
    )
    seen: dict[tuple[str, str], str] = {}
    for raw_line in out.splitlines():
        line = ANSI_ESCAPE_RE.sub("", raw_line).strip()
        if not line or "|||" not in line:
            continue
        pkg_part, lic_part = line.split("|||", 1)
        pkg_part = pkg_part.replace(" (*)", "").replace(" (proc-macro)", "").strip()
        lic_part = lic_part.removesuffix(" (*)").strip()
        parts = pkg_part.split()
        if len(parts) < 2:
            continue
        name = parts[0]
        version = parts[1].lstrip("v")
        seen[(name, version)] = lic_part
    return [ActivePackage(name=k[0], version=k[1], license_expr=v) for k, v in sorted(seen.items())]


def check_supply_chain(deny_path: pathlib.Path) -> tuple[list[str], int]:
    """Verify banned crates, licenses, and sources against `deny.toml` and `cargo metadata`."""
    violations: list[str] = []
    if not deny_path.is_file():
        return [f"Missing {deny_path.relative_to(ROOT)}"], 0

    deny_cfg = tomllib.loads(deny_path.read_text(encoding="utf-8"))
    allowed_licenses = set(deny_cfg.get("licenses", {}).get("allow", []))
    if not allowed_licenses:
        violations.append("deny.toml [licenses].allow is empty")
    for allowed_lic in sorted(allowed_licenses):
        if any(bad in allowed_lic.upper() for bad in FORBIDDEN_COPYLEFT_SUBSTRINGS):
            violations.append(
                f"Forbidden copyleft license {allowed_lic!r} listed in deny.toml allowlist"
            )

    banned = set(DEFAULT_BANNED_CRATES)
    for entry in deny_cfg.get("bans", {}).get("deny", []):
        if isinstance(entry, dict):
            crate_name = entry.get("crate") or entry.get("name")
            if crate_name:
                banned.add(crate_name)
        elif isinstance(entry, str):
            banned.add(entry)

    allowed_registries = set(deny_cfg.get("sources", {}).get("allow-registry", []))

    # 1. Check active resolved packages (all targets, all features).
    # Workspace crates themselves are licensed under AGPL-3.0-only; all third-party
    # dependencies must remain strictly permissive per `deny.toml` (enabling dual licensing).
    active_pkgs = collect_active_packages()
    for pkg in active_pkgs:
        if pkg.name in LAYER_BY_CRATE:
            if pkg.license_expr != "AGPL-3.0-only":
                violations.append(
                    f"Workspace crate {pkg.name} v{pkg.version} expected license 'AGPL-3.0-only', got {pkg.license_expr!r}"
                )
            continue
        if pkg.name in banned:
            violations.append(
                f"Banned C-runtime/native crate resolved in active graph: {pkg.name} v{pkg.version}"
            )
        if not pkg.license_expr:
            violations.append(f"Missing license expression on {pkg.name} v{pkg.version}")
            continue
        try:
            ok = spdx_expr_allowed(pkg.license_expr, allowed_licenses)
        except ValueError as exc:
            violations.append(f"Invalid SPDX license on {pkg.name} v{pkg.version}: {exc}")
            continue
        if not ok:
            violations.append(
                f"Disallowed license on {pkg.name} v{pkg.version}: {pkg.license_expr!r}"
            )

    # 2. Cross-check `cargo metadata --format-version 1` for sources & weak-dep invariants
    meta = json.loads(run_cmd(["cargo", "metadata", "--format-version", "1"]))
    workspace_ids = set(meta.get("workspace_members", []))
    for pkg in meta.get("packages", []):
        if pkg["id"] in workspace_ids:
            continue
        src = pkg.get("source") or ""
        if src.startswith("registry+"):
            reg = src.removeprefix("registry+")
            if allowed_registries and reg not in allowed_registries:
                violations.append(
                    f"Disallowed registry source on {pkg['name']} v{pkg['version']}: {reg}"
                )
        elif src.startswith("git+") and deny_cfg.get("sources", {}).get("unknown-git") == "deny":
            if src.removeprefix("git+") not in set(deny_cfg.get("sources", {}).get("allow-git", [])):
                violations.append(
                    f"Disallowed git source on {pkg['name']} v{pkg['version']}: {src}"
                )

    for node in meta.get("resolve", {}).get("nodes", []):
        if "rustls-webpki@" in node["id"]:
            feats = set(node.get("features", []))
            for forbidden_feat in ("ring", "aws-lc-rs", "aws-lc-rs-fips"):
                if forbidden_feat in feats:
                    violations.append(
                        f"rustls-webpki activated forbidden crypto feature {forbidden_feat!r}"
                    )

    return violations, len(active_pkgs)


def main() -> int:
    all_violations: list[str] = []

    dag_violations, crate_dirs = check_workspace_dag()
    all_violations.extend(dag_violations)

    src_violations = check_source_layers(crate_dirs)
    all_violations.extend(src_violations)

    supply_violations, active_count = check_supply_chain(ROOT / "deny.toml")
    all_violations.extend(supply_violations)

    if all_violations:
        print("FAIL: Layer / supply-chain policy violations detected:", file=sys.stderr)
        for v in all_violations:
            print(f"  - {v}", file=sys.stderr)
        return 1

    print(
        f"PASS: 5-crate acyclic layer DAG verified ({len(crate_dirs)} workspace crates), "
        f"{active_count} active resolved packages checked, 0 banned C-runtime crates, "
        f"0 disallowed/copyleft licenses."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
