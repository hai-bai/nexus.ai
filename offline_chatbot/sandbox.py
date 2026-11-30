"""Compatibility response for the retired server code runner."""

def run_python_sandbox(code: str, *, timeout: float = 5.0, strict_math_only: bool = False) -> dict:
    """Untrusted snippets must never run in the application process or its children."""
    return {"ok": False, "exit_code": 1, "stdout": "", "stderr": "Blocked: Python execution is disabled.", "elapsed_ms": 0}
