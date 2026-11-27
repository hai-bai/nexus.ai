"""Isolated subprocess Python sandbox used by both UI code-runner and Nexus thinking verification."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Optional

_SAFE_MATH_MODULES = {
    "math",
    "cmath",
    "statistics",
    "decimal",
    "fractions",
    "random",
    "itertools",
    "functools",
    "datetime",
    "re",
    "json",
}
_FORBIDDEN_CALLS = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "input",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
}
_FORBIDDEN_ATTRS = {
    "__builtins__",
    "__globals__",
    "__subclasses__",
    "__mro__",
    "__bases__",
    "__class__",
    "__dict__",
    "__code__",
    "__import__",
}


def validate_safe_python_ast(code: str, *, strict_math_only: bool = False) -> Optional[str]:
    """Return an error string if `code` fails static AST safety verification."""
    try:
        tree = ast.parse(code or "")
    except SyntaxError as exc:
        return f"SyntaxError: {exc.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in _FORBIDDEN_ATTRS:
            return f"Blocked unsafe attribute '{node.attr}' in sandbox."
        if strict_math_only:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    if root not in _SAFE_MATH_MODULES:
                        return f"Blocked module '{alias.name}' in auto-verification sandbox."
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".", 1)[0]
                if root not in _SAFE_MATH_MODULES:
                    return f"Blocked import '{node.module}' in auto-verification sandbox."
            elif isinstance(node, ast.Name) and node.id in _FORBIDDEN_CALLS:
                return f"Blocked builtin '{node.id}' in auto-verification sandbox."
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                return f"Blocked call '{node.func.id}()' in auto-verification sandbox."
    return None


def _apply_posix_rlimits() -> None:
    """Apply best-effort CPU and file-size caps inside the sandboxed child process."""
    try:
        import resource  # noqa: PLC0415

        resource.setrlimit(resource.RLIMIT_CPU, (6, 6))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
    except Exception:
        pass


def run_python_sandbox(
    code: str,
    *,
    timeout: float = 5.0,
    strict_math_only: bool = False,
) -> dict[str, Any]:
    """Execute Python snippet in an isolated temp dir with `-I -S`, stripped env, and timeout cap."""
    src = code or ""
    if not src.strip():
        return {"ok": True, "exit_code": 0, "stdout": "", "stderr": "", "elapsed_ms": 0}
    if len(src) > 64000:
        return {"ok": False, "exit_code": 1, "stdout": "", "stderr": "Code exceeds 64 KB sandbox limit.", "elapsed_ms": 0}

    ast_err = validate_safe_python_ast(src, strict_math_only=strict_math_only)
    if ast_err:
        return {"ok": False, "exit_code": 1, "stdout": "", "stderr": ast_err, "elapsed_ms": 0}

    capped_timeout = max(0.1, min(float(timeout or 5.0), 10.0))
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="nexus_sandbox_") as tmpdir:
        script_path = Path(tmpdir) / "snippet.py"
        script_path.write_text(src, encoding="utf-8")
        safe_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-S", str(script_path)],
                cwd=tmpdir,
                env=safe_env,
                capture_output=True,
                text=True,
                timeout=capped_timeout,
                preexec_fn=_apply_posix_rlimits if os.name == "posix" else None,
                check=False,
            )
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return {
                "ok": proc.returncode == 0,
                "exit_code": proc.returncode,
                "stdout": (proc.stdout or "")[:16384],
                "stderr": (proc.stderr or "")[:16384],
                "elapsed_ms": elapsed_ms,
            }
        except subprocess.TimeoutExpired:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return {
                "ok": False,
                "exit_code": 124,
                "stdout": "",
                "stderr": f"Execution timed out after {capped_timeout:.0f}s.",
                "elapsed_ms": elapsed_ms,
            }
