from __future__ import annotations
import atexit
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

from deform_guava.agent.config import RobotConfig

_sam3_proc: subprocess.Popen | None = None


def _tcp_ready(host: str, port: int, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except (OSError, ConnectionRefusedError, TimeoutError):
        return False


def _start_sam3(url: str, timeout: float = 120.0) -> None:
    """Spawn the SAM3 server as a background subprocess and wait for it to be ready."""
    global _sam3_proc
    parsed = urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8114

    print(f"[perception] Starting SAM3 server on {host}:{port}...")
    _sam3_proc = subprocess.Popen(
        [sys.executable, "-m", "deform_guava.serve.sam3",
         "--host", host, "--port", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    atexit.register(_stop_sam3)

    deadline = time.monotonic() + timeout
    interval = 1.0
    while time.monotonic() < deadline:
        if _sam3_proc.poll() is not None:
            try:
                _, err = _sam3_proc.communicate(timeout=5.0)
                err_text = err.decode("utf-8", errors="replace").strip()
            except Exception:
                err_text = "(could not read server output)"
            raise RuntimeError(
                f"[perception] SAM3 server process exited early (code {_sam3_proc.returncode}).\n"
                f"Server output:\n{err_text}"
            )
        if _tcp_ready(host, port):
            print(f"[perception] SAM3 server ready at {url}")
            return
        time.sleep(min(interval, deadline - time.monotonic()))
        interval = min(interval * 1.5, 5.0)

    _sam3_proc.terminate()
    raise RuntimeError(
        f"[perception] SAM3 server did not become ready within {timeout:.0f}s"
    )


def _stop_sam3() -> None:
    global _sam3_proc
    if _sam3_proc is not None and _sam3_proc.poll() is None:
        print("[perception] Stopping SAM3 server...")
        _sam3_proc.terminate()
        try:
            _sam3_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _sam3_proc.kill()
        _sam3_proc = None


def get_position_solver(robot_cfg: RobotConfig, output_dir: str | None = None):
    """Return a SAM3 solver, starting the local SAM3 server if it is not reachable."""
    from deform_guava.agent.perception.sam3 import SAM3Solver
    if not robot_cfg.sam3_url:
        raise RuntimeError("[perception] robot.sam3_url is not set")
    debug_dir = str(Path(output_dir) / "debug_sam3") if robot_cfg.sam3_debug and output_dir else None
    solver = SAM3Solver(robot_cfg.sam3_url, debug_dir=debug_dir)
    if not solver.is_available():
        _start_sam3(robot_cfg.sam3_url)
        if not solver.is_available():
            raise RuntimeError(f"[perception] SAM3 started but still unreachable at {robot_cfg.sam3_url}")
    print(f"[perception] Using SAM3 at {robot_cfg.sam3_url}")
    return solver
