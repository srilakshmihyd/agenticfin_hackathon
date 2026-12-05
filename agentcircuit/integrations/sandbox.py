"""Code mode: run model-written Python in Pyodide inside a permissionless Deno.

Opt-in only: RISK_SANDBOX_ENABLED=true and RISK_SANDBOX_PROVIDER=deno.

- The Python runs in Pyodide (WebAssembly) inside Deno with no network,
  write, env, subprocess, FFI or sys permission. It can read only the Pyodide
  asset directory, which it needs in order to boot.
- The sandboxed code reaches tools only through ``await call_tool(name, **args)``.
  Every call goes through ToolRegistry.call on the host, which applies the same
  schema, mode, run-scope and size checks as the normal tool loop.
- Possible alternative to Deno: Archil (not implemented or verified). A new provider must keep
  every property here, including fail-closed behaviour.
- Fails closed: when Deno or Pyodide is missing, or anything goes wrong,
  SandboxUnavailable / SandboxError is raised. There is no in-process
  eval/exec and no fallback to an unrestricted subprocess.
"""

from __future__ import annotations

import json
import os
import selectors
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from agentcircuit.risk_payment.tools.registry import ToolContext, ToolError, ToolRegistry

RUNNER = Path(__file__).with_name("sandbox_runner.ts")
MAX_CODE_BYTES = 20_000
MAX_OUTPUT_BYTES = 200_000
MAX_TOOL_CALLS = 20


class SandboxDisabled(RuntimeError):
    pass


class SandboxUnavailable(RuntimeError):
    pass


class SandboxError(RuntimeError):
    pass


@dataclass
class SandboxResult:
    stdout: str
    result: Any
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


def _enabled() -> None:
    if os.environ.get("RISK_SANDBOX_ENABLED", "").lower() != "true":
        raise SandboxDisabled("code mode is off (set RISK_SANDBOX_ENABLED=true)")
    if os.environ.get("RISK_SANDBOX_PROVIDER", "") != "deno":
        raise SandboxDisabled("RISK_SANDBOX_PROVIDER must be 'deno'")


def find_pyodide() -> Optional[Path]:
    explicit = os.environ.get("PYODIDE_DIR")
    candidates = [Path(explicit)] if explicit else []
    deno_dir = Path(os.environ.get("DENO_DIR", Path.home() / ".cache" / "deno"))
    base = deno_dir / "npm" / "registry.npmjs.org" / "pyodide"
    if base.is_dir():
        candidates += sorted((p for p in base.iterdir() if p.is_dir()), reverse=True)
    for c in candidates:
        if (c / "pyodide.mjs").is_file() and (c / "pyodide.asm.wasm").is_file():
            return c.resolve()
    return None


def _command(deno: str, pyodide_dir: Path) -> list[str]:
    return [
        deno, "run", "--quiet", "--no-prompt", "--no-remote", "--no-npm", "--no-config",
        f"--allow-read={pyodide_dir}",
        "--v8-flags=--max-old-space-size=512",
        str(RUNNER), str(pyodide_dir),
    ]


def run_code(
    code: str,
    *,
    registry: ToolRegistry,
    ctx: ToolContext,
    mode: str = "batch",
    timeout_s: float = 60.0,
) -> SandboxResult:
    _enabled()
    if len(code.encode()) > MAX_CODE_BYTES:
        raise SandboxError("code exceeds size limit")
    deno = shutil.which("deno") or (str(Path.home() / ".deno/bin/deno") if (Path.home() / ".deno/bin/deno").exists() else None)
    if not deno:
        raise SandboxUnavailable("deno is not installed")
    pyodide_dir = find_pyodide()
    if pyodide_dir is None:
        raise SandboxUnavailable("pyodide assets not found (set PYODIDE_DIR)")

    env = {"PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/tmp"), "NO_COLOR": "1"}
    if "DENO_DIR" in os.environ:
        env["DENO_DIR"] = os.environ["DENO_DIR"]
    proc = subprocess.Popen(
        _command(deno, pyodide_dir), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, env=env, cwd=str(pyodide_dir), text=True, bufsize=1,
    )
    calls: list[dict[str, Any]] = []
    received = 0
    deadline = time.monotonic() + timeout_s
    sel = selectors.DefaultSelector()
    sel.register(proc.stdout, selectors.EVENT_READ)
    try:
        proc.stdin.write(json.dumps({"code": code}) + "\n")
        proc.stdin.flush()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SandboxError("sandbox timed out")
            if not sel.select(timeout=remaining):
                continue
            line = proc.stdout.readline()
            if not line:
                raise SandboxError("sandbox exited without a result")
            received += len(line)
            if received > MAX_OUTPUT_BYTES:
                raise SandboxError("sandbox output exceeds limit")
            msg = json.loads(line)
            if msg.get("type") == "tool_call":
                if len(calls) >= MAX_TOOL_CALLS:
                    reply = {"id": msg["id"], "error": "tool-call limit reached"}
                else:
                    try:
                        out = registry.call(ctx, str(msg.get("name")), msg.get("args"), mode=mode)
                        reply = {"id": msg["id"], "result": out}
                    except ToolError as exc:
                        reply = {"id": msg["id"], "error": str(exc)}
                    calls.append({"name": msg.get("name"), "ok": "result" in reply,
                                  "evidence": (reply.get("result") or {}).get("evidence", [])})
                proc.stdin.write(json.dumps(reply, default=str) + "\n")
                proc.stdin.flush()
            elif msg.get("type") == "done":
                return SandboxResult(stdout=msg.get("stdout", ""), result=msg.get("result"), tool_calls=calls)
            elif msg.get("type") == "error":
                raise SandboxError(f"sandboxed code failed: {msg.get('error')}")
            else:
                raise SandboxError("unknown sandbox message")
    finally:
        sel.close()
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=5)
