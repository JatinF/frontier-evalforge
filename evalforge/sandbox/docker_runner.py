"""Hardened Docker / gVisor container execution backend with fail-closed enforcement."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from evalforge.sandbox.runner import SandboxResult, static_security_scan


class DockerContainerSandbox:
    """Executes untrusted Python code inside a hardened, network-isolated Docker/gVisor container.

    Enforces:
    - `--network=none` (zero network egress)
    - `--read-only` root filesystem with bounded `/tmp` tmpfs
    - `--cap-drop=ALL` and `--security-opt=no-new-privileges`
    - `--cpus`, `--memory`, `--pids-limit` resource caps
    - Optional `--runtime=runsc` (gVisor)
    - Fail-closed behavior when container isolation is required but Docker is unavailable.
    """

    def __init__(
        self,
        image: str = "python:3.12-slim",
        runtime: str | None = None,
        cpu_limit: str = "0.5",
        memory_limit: str = "256m",
        pids_limit: int = 32,
        timeout_seconds: float = 5.0,
        max_output_bytes: int = 65536,
    ) -> None:
        self.image = image
        self.runtime = runtime
        self.cpu_limit = cpu_limit
        self.memory_limit = memory_limit
        self.pids_limit = pids_limit
        self.timeout_seconds = timeout_seconds
        self.max_output_bytes = max_output_bytes

    @staticmethod
    def is_available() -> bool:
        return shutil.which("docker") is not None

    def execute_test_cases(
        self,
        candidate_code: str,
        test_cases: list[dict[str, Any]],
        entrypoint: str = "solve",
        timeout_seconds: float | None = None,
    ) -> SandboxResult:
        """Run untrusted candidate code inside a locked-down container (fail-closed if unavailable)."""
        start = time.perf_counter()
        violation = static_security_scan(candidate_code)
        if violation is not None:
            return SandboxResult(
                passed=False,
                passed_cases=0,
                total_cases=len(test_cases),
                stdout="",
                stderr=violation,
                duration_ms=(time.perf_counter() - start) * 1000.0,
                security_violation=violation,
                case_results=[],
            )

        docker_bin = shutil.which("docker")
        if docker_bin is None:
            return SandboxResult(
                passed=False,
                passed_cases=0,
                total_cases=len(test_cases),
                stdout="",
                stderr="isolation_unavailable_fail_closed: docker binary not found on host",
                duration_ms=(time.perf_counter() - start) * 1000.0,
                security_violation="isolation_unavailable_fail_closed",
                case_results=[],
            )

        effective_timeout = timeout_seconds or self.timeout_seconds
        harness_script = """
import json, sys
with open("/work/candidate.py", "r", encoding="utf-8") as f:
    code = f.read()
with open("/work/inputs.json", "r", encoding="utf-8") as f:
    inputs = json.load(f)
ns = {}
exec(compile(code, "<candidate>", "exec"), ns, ns)
fn = ns.get(sys.argv[1])
if not callable(fn):
    print(json.dumps({"error": "missing_entrypoint", "outputs": []}))
    sys.exit(0)
outputs = []
for args in inputs:
    try:
        outputs.append({"ok": True, "value": fn(*args)})
    except Exception as exc:
        outputs.append({"ok": False, "error": str(exc)})
print(json.dumps({"error": None, "outputs": outputs}))
"""
        # Note: Expected answers NEVER enter the untrusted container!
        only_inputs = [c.get("input", []) for c in test_cases]

        with tempfile.TemporaryDirectory(prefix="evalforge_dkr_") as tmpdir:
            tmp = Path(tmpdir)
            (tmp / "candidate.py").write_text(candidate_code, encoding="utf-8")
            (tmp / "inputs.json").write_text(json.dumps(only_inputs), encoding="utf-8")
            (tmp / "harness.py").write_text(harness_script, encoding="utf-8")

            cmd = [
                docker_bin,
                "run",
                "--rm",
                "--network=none",
                "--read-only",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                f"--cpus={self.cpu_limit}",
                f"--memory={self.memory_limit}",
                f"--pids-limit={self.pids_limit}",
                "--tmpfs=/tmp:rw,noexec,nosuid,size=32m",
                "-v",
                f"{tmpdir}:/work:ro",
            ]
            if self.runtime:
                cmd.extend(["--runtime", self.runtime])
            cmd.extend([self.image, "python", "-I", "/work/harness.py", entrypoint])

            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=effective_timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return SandboxResult(
                    passed=False,
                    passed_cases=0,
                    total_cases=len(test_cases),
                    stdout="",
                    stderr=f"sandbox_timeout: exceeded {effective_timeout}s",
                    duration_ms=(time.perf_counter() - start) * 1000.0,
                    timed_out=True,
                    case_results=[],
                )

        duration_ms = (time.perf_counter() - start) * 1000.0
        stdout = proc.stdout[: self.max_output_bytes]
        stderr = proc.stderr[: self.max_output_bytes]
        if proc.returncode != 0:
            return SandboxResult(
                passed=False,
                passed_cases=0,
                total_cases=len(test_cases),
                stdout=stdout,
                stderr=stderr or f"container_exit: {proc.returncode}",
                duration_ms=duration_ms,
                case_results=[],
            )

        payload = json.loads(stdout.strip().splitlines()[-1])
        if payload.get("error"):
            return SandboxResult(
                passed=False,
                passed_cases=0,
                total_cases=len(test_cases),
                stdout=stdout,
                stderr=str(payload["error"]),
                duration_ms=duration_ms,
                case_results=[],
            )

        # Trusted comparison happens strictly outside the container
        raw_outputs = payload.get("outputs", [])
        results: list[dict[str, Any]] = []
        for idx, (case, out) in enumerate(zip(test_cases, raw_outputs, strict=False)):
            expected = case.get("expected")
            ok = bool(out.get("ok")) and (out.get("value") == expected)
            results.append(
                {
                    "index": idx,
                    "passed": ok,
                    "actual": out.get("value"),
                    "expected": expected,
                    "error": out.get("error"),
                }
            )
        passed_cases = sum(1 for r in results if r["passed"])
        return SandboxResult(
            passed=(passed_cases == len(test_cases) and len(test_cases) > 0),
            passed_cases=passed_cases,
            total_cases=len(test_cases),
            stdout=stdout,
            stderr=stderr,
            duration_ms=duration_ms,
            case_results=results,
        )
