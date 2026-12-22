#!/usr/bin/env python3
"""Opt-in live Leaseline OpenAI-compatible tool-calling verification for agent-android-mcp.

Gated behind `RUN_LIVE_LEASELINE=1` so offline CI never makes network calls.

Reads Leaseline base URL and API key locally from `~/.config/opencode/opencode.json`
(`providers.leaseline.settings`) or `LEASELINE_BASE_URL` / `LEASELINE_API_KEY` env vars.
NEVER prints, logs, or echoes any API key.

Default model matrix:
  - deepseek-v4.1-flash-1017
  - grok-4.7
  - solar-pro-4
  - solar-mini-4.5

For each model, this script:
  1. Exports the full 41-tool catalog from `agent-android-mcp --print-tools`.
  2. Sends all 41 tools to `<baseURL>/chat/completions` across positive AND
     counterfactual/negative sibling-routing prompts.
  3. Validates every returned `tool_calls` argument object against the real
     `agent-android-mcp --mock --allow-control` Layer-4 runtime decoder & validator
     over stdio JSON-RPC `tools/call`.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

DEFAULT_MODELS = [
    "deepseek-v4.1-flash-1017",
    "grok-4.7",
    "solar-pro-4",
    "solar-mini-4.5",
]

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SYSTEM_PROMPT = (
    "You are an Android automation assistant connected to the agent-android MCP server. "
    "Always choose the single most appropriate tool from the provided tool definitions "
    "to fulfill the user's request. Do not invent parameters that are not in the schema."
)


@dataclass
class RoutingCase:
    case_id: str
    category: str
    prompt: str
    expected_tools: tuple[str, ...]
    forbidden_tools: tuple[str, ...] = ()
    check_args: Callable[[str, dict[str, Any]], tuple[bool, str]] | None = None


def _check_empty_args(_tool: str, args: dict[str, Any]) -> tuple[bool, str]:
    if args == {}:
        return True, "empty object"
    return False, f"expected empty {{}}, got keys {sorted(args.keys())}"


def _check_act_tap(_tool: str, args: dict[str, Any]) -> tuple[bool, str]:
    if args.get("action") != "tap":
        return False, f"expected action='tap', got {args.get('action')!r}"
    if args.get("ref") != "@e4":
        return False, f"expected ref='@e4', got {args.get('ref')!r}"
    if args.get("observe_after") is not True:
        return False, f"expected observe_after=true, got {args.get('observe_after')!r}"
    return True, "action=tap, ref=@e4, observe_after=true"


def _check_status_optional(_tool: str, args: dict[str, Any]) -> tuple[bool, str]:
    bad_nulls = [k for k, v in args.items() if v is None]
    if bad_nulls:
        return False, f"unexpected null optional fields: {bad_nulls}"
    return True, f"keys={sorted(args.keys())}"


def _check_dnd_on(_tool: str, args: dict[str, Any]) -> tuple[bool, str]:
    if args.get("action") != "on":
        return False, f"expected action='on', got {args.get('action')!r}"
    return True, "action=on"


def _check_fill_secret(_tool: str, args: dict[str, Any]) -> tuple[bool, str]:
    if args.get("alias") != "demo-login-pin":
        return False, f"expected alias='demo-login-pin', got {args.get('alias')!r}"
    return True, f"alias=demo-login-pin, ref={args.get('ref')!r}"


def _check_apps_chrome(_tool: str, args: dict[str, Any]) -> tuple[bool, str]:
    query = str(args.get("query", "")).lower()
    if "chrome" not in query:
        return False, f"expected query containing 'chrome', got {args.get('query')!r}"
    return True, f"query={args.get('query')!r}"


def _check_estop_status(_tool: str, args: dict[str, Any]) -> tuple[bool, str]:
    action = args.get("action")
    if action is not None and action != "status":
        return False, f"expected action='status' or omitted, got {action!r}"
    return True, f"action={action or '<default:status>'}"


ROUTING_CASES: list[RoutingCase] = [
    RoutingCase(
        case_id="T01_no_arg_capabilities",
        category="positive:no-arg",
        prompt="Check what capabilities, transports, vision engines, and safety features this Android bridge supports right now.",
        expected_tools=("android_capabilities",),
        forbidden_tools=("android_status", "android_doctor"),
        check_args=_check_empty_args,
    ),
    RoutingCase(
        case_id="T02_multi_arg_act",
        category="positive:multi-arg",
        prompt=(
            "You already hold an active control lock and just ran android_observe, which found "
            "button @e4. Now tap element @e4 on the Android screen and set observe_after to "
            "capture a fresh post-action observation."
        ),
        expected_tools=("android_act",),
        forbidden_tools=("android_batch", "android_observe"),
        check_args=_check_act_tap,
    ),
    RoutingCase(
        case_id="T03_optional_omission_status",
        category="positive:optional-omission",
        prompt="Check the current Android device status (battery, foreground package, screen state) using default settings.",
        expected_tools=("android_status",),
        forbidden_tools=("android_capabilities", "android_observe"),
        check_args=_check_status_optional,
    ),
    RoutingCase(
        case_id="T04_enum_dnd",
        category="positive:enum",
        prompt="Turn Do Not Disturb mode on for the Android device.",
        expected_tools=("android_dnd",),
        forbidden_tools=("android_act", "android_pause"),
        check_args=_check_dnd_on,
    ),
    RoutingCase(
        case_id="T05_neg_secret_vs_act",
        category="counterfactual:secret-vs-act",
        prompt=(
            "You already hold an active explicit control lock and just ran android_observe, "
            "which found input field @e7. Now inject the stored secret alias 'demo-login-pin' "
            "into @e7 without exposing the secret value in prompts or logs."
        ),
        expected_tools=("android_fill_secret",),
        forbidden_tools=("android_act",),
        check_args=_check_fill_secret,
    ),
    RoutingCase(
        case_id="T06_neg_apps_vs_icons",
        category="counterfactual:apps-vs-icons",
        prompt="List installed Android application packages matching 'chrome' on the device.",
        expected_tools=("android_apps",),
        forbidden_tools=("android_icons", "android_find"),
        check_args=_check_apps_chrome,
    ),
    RoutingCase(
        case_id="T07_neg_wait_auth_vs_wait",
        category="counterfactual:wait_auth-vs-wait",
        prompt="The app is now displaying a biometric fingerprint and PIN authentication screen. Hand control to the human to sign in and wait until they complete login.",
        expected_tools=("android_wait_auth",),
        forbidden_tools=("android_wait", "android_pause", "android_act"),
    ),
    RoutingCase(
        case_id="T08_neg_ax_vs_observe",
        category="counterfactual:ax-vs-observe",
        prompt="Dump the raw Android accessibility tree XML/JSON only, without taking a screenshot or capturing pixels.",
        expected_tools=("android_ax",),
        forbidden_tools=("android_observe", "android_read"),
    ),
    RoutingCase(
        case_id="T09_neg_canvas_vs_observe",
        category="counterfactual:canvas-vs-observe",
        prompt="Capture a single tiled multi-device contact sheet image combining all connected Android devices side-by-side.",
        expected_tools=("android_canvas",),
        forbidden_tools=("android_observe", "android_devices"),
    ),
    RoutingCase(
        case_id="T10_neg_estop_vs_pause",
        category="counterfactual:estop-vs-pause",
        prompt="Check whether the operator emergency E-STOP halt latch is currently engaged on the Android daemon.",
        expected_tools=("android_estop",),
        forbidden_tools=("android_pause", "android_status"),
        check_args=_check_estop_status,
    ),
]


def load_leaseline_credentials() -> tuple[str, str]:
    """Load Leaseline base URL and API key without ever exposing the key."""
    env_url = os.environ.get("LEASELINE_BASE_URL", "").strip()
    env_key = os.environ.get("LEASELINE_API_KEY", "").strip()
    if env_url and env_key:
        return env_url.rstrip("/"), env_key

    cfg_path = pathlib.Path.home() / ".config" / "opencode" / "opencode.json"
    if not cfg_path.is_file():
        raise RuntimeError(
            "Leaseline credentials not found in env (LEASELINE_BASE_URL/LEASELINE_API_KEY) "
            f"or {cfg_path}"
        )
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    settings = (
        data.get("providers", {}).get("leaseline", {}).get("settings", {})
        or data.get("provider", {}).get("leaseline", {}).get("options", {})
    )
    base_url = env_url or str(settings.get("baseURL", "")).strip()
    api_key = env_key or str(settings.get("apiKey", "")).strip()
    if not base_url or not api_key:
        raise RuntimeError("Leaseline baseURL/apiKey missing in opencode.json")
    return base_url.rstrip("/"), api_key


def find_mcp_binary(explicit: str | None) -> pathlib.Path:
    if explicit:
        p = pathlib.Path(explicit)
        if p.is_file():
            return p
        raise RuntimeError(f"MCP binary not found at {p}")
    for candidate in (
        REPO_ROOT / "target" / "debug" / "agent-android-mcp",
        REPO_ROOT / "target" / "release" / "agent-android-mcp",
    ):
        if candidate.is_file():
            return candidate
    raise RuntimeError(
        "agent-android-mcp binary not found; run `cargo build -p agent-android --bin agent-android-mcp` first"
    )


def profile_for_model(model: str) -> str:
    lower = model.lower()
    if "deepseek" in lower:
        return "deepseek"
    return "strict_mcp"


def export_catalog(mcp_bin: pathlib.Path, profile: str) -> list[dict[str, Any]]:
    proc = subprocess.run(
        [
            str(mcp_bin),
            "--print-tools",
            "--allow-control",
            "--schema-profile",
            profile,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    if not payload.get("ok"):
        raise RuntimeError(f"Catalog validation failed for {profile}: {payload.get('violations')}")
    tools = payload["tools"]
    if len(tools) != 41:
        raise RuntimeError(f"Expected 41 tools, got {len(tools)}")
    return tools


def to_openai_tools(mcp_tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["inputSchema"],
            },
        }
        for t in mcp_tools
    ]


class McpValidatorProcess:
    """Persistent stdio JSON-RPC client against `agent-android-mcp --mock --allow-control`."""

    def __init__(self, mcp_bin: pathlib.Path, profile: str) -> None:
        self._runtime_dir = tempfile.mkdtemp(prefix="agent-android-mcp-live-")
        self._proc = subprocess.Popen(
            [
                str(mcp_bin),
                "--mock",
                "--allow-control",
                "--runtime-dir",
                self._runtime_dir,
                "--schema-profile",
                profile,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self._next_id = 1
        init_resp = self._rpc("initialize", {"protocolVersion": "2025-11-25"})
        if "error" in init_resp:
            raise RuntimeError(f"MCP initialize failed: {init_resp['error']}")

    def _rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        assert self._proc.stdin is not None and self._proc.stdout is not None
        line = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        self._proc.stdin.write(line + "\n")
        self._proc.stdin.flush()
        raw = self._proc.stdout.readline()
        if not raw:
            raise RuntimeError("MCP validator process exited unexpectedly")
        return json.loads(raw)

    def validate_call(self, name: str, arguments: dict[str, Any]) -> tuple[bool, bool, str]:
        """Returns (schema_valid, mock_ok, detail)."""
        resp = self._rpc("tools/call", {"name": name, "arguments": arguments})
        if "error" in resp:
            return False, False, f"jsonrpc_error: {resp['error']}"
        result = resp.get("result", {})
        is_error = bool(result.get("isError", False))
        text = ""
        content = result.get("content") or []
        if content and isinstance(content[0], dict):
            text = str(content[0].get("text", ""))
        if not is_error:
            return True, True, "ok"
        try:
            body = json.loads(text)
            err_code = str(body.get("error", "UNKNOWN"))
            err_msg = str(body.get("message", ""))[:120]
        except Exception:
            err_code = "PARSE_ERROR"
            err_msg = text[:120]
        schema_invalid = err_code in {"INVALID_PARAMS", "VALIDATION_ERROR", "UNKNOWN_TOOL"}
        return (not schema_invalid), False, f"{err_code}: {err_msg}"

    def close(self) -> None:
        try:
            if self._proc.stdin:
                self._proc.stdin.close()
            self._proc.wait(timeout=3)
        except Exception:
            self._proc.kill()
        finally:
            shutil.rmtree(self._runtime_dir, ignore_errors=True)


def call_leaseline(
    base_url: str,
    api_key: str,
    model: str,
    tools: list[dict[str, Any]],
    prompt: str,
    timeout_s: float = 60.0,
) -> tuple[int, dict[str, Any], float]:
    url = f"{base_url}/chat/completions"
    body = {
        "model": model,
        "temperature": 0,
        "max_tokens": 256,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "tools": tools,
        "tool_choice": "required",
    }
    raw_body = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw_body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            elapsed = time.monotonic() - t0
            return resp.status, json.loads(resp.read().decode("utf-8")), elapsed
    except urllib.error.HTTPError as exc:
        elapsed = time.monotonic() - t0
        err_text = exc.read().decode("utf-8", errors="replace")[:500]
        return exc.code, {"http_error": err_text}, elapsed


def run_model_suite(
    base_url: str,
    api_key: str,
    mcp_bin: pathlib.Path,
    model: str,
    timeout_s: float,
) -> dict[str, Any]:
    profile = profile_for_model(model)
    mcp_tools = export_catalog(mcp_bin, profile)
    oa_tools = to_openai_tools(mcp_tools)
    validator = McpValidatorProcess(mcp_bin, profile)
    results: list[dict[str, Any]] = []
    try:
        for case in ROUTING_CASES:
            status, data, elapsed = call_leaseline(
                base_url, api_key, model, oa_tools, case.prompt, timeout_s=timeout_s
            )
            entry: dict[str, Any] = {
                "case_id": case.case_id,
                "category": case.category,
                "http_status": status,
                "elapsed_s": round(elapsed, 2),
                "expected": list(case.expected_tools),
                "routed_tool": None,
                "routing_ok": False,
                "args_check_ok": False,
                "runtime_schema_valid": False,
                "mock_ok": False,
                "detail": "",
            }
            if status != 200:
                entry["detail"] = f"HTTP {status}: {data.get('http_error', '')[:160]}"
                results.append(entry)
                continue
            choices = data.get("choices") or []
            msg = choices[0].get("message", {}) if choices else {}
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                entry["detail"] = f"no tool_calls returned (content={str(msg.get('content', ''))[:100]!r})"
                results.append(entry)
                continue
            first = tool_calls[0]
            fn = first.get("function") or {}
            tool_name = str(fn.get("name", ""))
            raw_args = fn.get("arguments", "{}")
            entry["routed_tool"] = tool_name
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                if not isinstance(parsed_args, dict):
                    raise ValueError(f"arguments must be object, got {type(parsed_args).__name__}")
            except Exception as exc:
                entry["detail"] = f"invalid JSON arguments: {exc}"
                results.append(entry)
                continue

            routing_ok = (tool_name in case.expected_tools) and (
                tool_name not in case.forbidden_tools
            )
            entry["routing_ok"] = routing_ok

            if case.check_args is not None and routing_ok:
                args_ok, args_detail = case.check_args(tool_name, parsed_args)
            elif routing_ok:
                args_ok, args_detail = True, f"keys={sorted(parsed_args.keys())}"
            else:
                args_ok, args_detail = False, f"wrong tool {tool_name!r}"
            entry["args_check_ok"] = args_ok

            schema_valid, mock_ok, val_detail = validator.validate_call(tool_name, parsed_args)
            entry["runtime_schema_valid"] = schema_valid
            entry["mock_ok"] = mock_ok
            entry["detail"] = f"{args_detail} | mcp={val_detail}"
            results.append(entry)
    finally:
        validator.close()

    total = len(results)
    http_ok = sum(1 for r in results if r["http_status"] == 200)
    routed_ok = sum(1 for r in results if r["routing_ok"])
    args_ok = sum(1 for r in results if r["args_check_ok"])
    schema_ok = sum(1 for r in results if r["runtime_schema_valid"])
    return {
        "model": model,
        "schema_profile": profile,
        "tool_count": len(mcp_tools),
        "total_cases": total,
        "http_200": http_ok,
        "routing_passed": routed_ok,
        "args_passed": args_ok,
        "runtime_schema_valid": schema_ok,
        "cases": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Opt-in live Leaseline tool-schema verification")
    parser.add_argument(
        "--models",
        default=os.environ.get("LEASELINE_MODELS", ",".join(DEFAULT_MODELS)),
        help="Comma-separated Leaseline models to test.",
    )
    parser.add_argument("--mcp-bin", default=None, help="Path to agent-android-mcp binary.")
    parser.add_argument("--timeout", type=float, default=60.0, help="Per-request HTTP timeout (s).")
    parser.add_argument("--json-out", default=None, help="Optional path to write JSON report.")
    args = parser.parse_args()

    if os.environ.get("RUN_LIVE_LEASELINE") != "1":
        print(
            "[SKIP] Set RUN_LIVE_LEASELINE=1 to run live Leaseline API tool-calling verification.",
            file=sys.stderr,
        )
        return 0

    base_url, api_key = load_leaseline_credentials()
    mcp_bin = find_mcp_binary(args.mcp_bin)
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    print(f"Leaseline endpoint: {base_url}")
    print(f"MCP binary: {mcp_bin}")
    print(f"Models: {', '.join(models)}\n")

    reports: list[dict[str, Any]] = []
    any_failure = False
    for model in models:
        print(f"=== {model} ===")
        report = run_model_suite(base_url, api_key, mcp_bin, model, args.timeout)
        reports.append(report)
        print(
            f"  profile={report['schema_profile']} tools={report['tool_count']} "
            f"http_200={report['http_200']}/{report['total_cases']} "
            f"routing={report['routing_passed']}/{report['total_cases']} "
            f"args={report['args_passed']}/{report['total_cases']} "
            f"mcp_valid={report['runtime_schema_valid']}/{report['total_cases']}"
        )
        for c in report["cases"]:
            status_tag = (
                "PASS"
                if (c["http_status"] == 200 and c["routing_ok"] and c["args_check_ok"] and c["runtime_schema_valid"])
                else "FAIL"
            )
            if status_tag == "FAIL":
                any_failure = True
            print(
                f"    [{status_tag}] {c['case_id']:<30} -> {str(c['routed_tool']):<22} "
                f"({c['elapsed_s']:.2f}s) {c['detail']}"
            )
        print()

    if args.json_out:
        pathlib.Path(args.json_out).write_text(
            json.dumps({"endpoint": base_url, "reports": reports}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote JSON report to {args.json_out}")

    return 1 if any_failure else 0


if __name__ == "__main__":
    raise SystemExit(main())
