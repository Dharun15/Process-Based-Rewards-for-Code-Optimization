"""Run untrusted compilers and generated programs with hard limits.

This limits damage from buggy or hostile model output. It is not a full security
boundary: run it inside a disposable container, never on a machine with secrets.
"""
import os
import resource
import shutil
import signal
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@dataclass
class RunResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False


@lru_cache(maxsize=1)
def _network_isolation() -> tuple:
    """Prefix that removes network access, or () where the host does not allow it."""
    if shutil.which("unshare") is None:
        return ()
    for prefix in (("unshare", "--net"), ("unshare", "--map-root-user", "--net")):
        if subprocess.run([*prefix, "true"], capture_output=True).returncode == 0:
            return prefix
    return ()


def run_limited(cmd, cwd, timeout: float, memory_mb: int = 4096,
                file_mb: int = 64, isolate_network: bool = False, env=None) -> RunResult:
    """Run `cmd` in `cwd` with time, memory and file-size limits.

    Output goes to files, so a program that prints forever hits the file limit
    instead of filling this process's memory.
    """
    cwd = Path(cwd)
    if isolate_network:
        cmd = [*_network_isolation(), *cmd]

    def limits():
        cpu = int(timeout) + 1
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        resource.setrlimit(resource.RLIMIT_AS, (memory_mb << 20,) * 2)
        resource.setrlimit(resource.RLIMIT_FSIZE, (file_mb << 20,) * 2)
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    clean_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LC_ALL": "C.UTF-8",
                 "TMPDIR": str(cwd), **(env or {})}
    out_path, err_path = cwd / "stdout.txt", cwd / "stderr.txt"
    timed_out = False
    with open(out_path, "wb") as out, open(err_path, "wb") as err:
        proc = subprocess.Popen(cmd, cwd=cwd, stdout=out, stderr=err, stdin=subprocess.DEVNULL,
                                env=clean_env, start_new_session=True, preexec_fn=limits)
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            try:  # also kills anything the program left running
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()

    def read(path):
        return path.read_bytes()[-2_000_000:].decode("utf-8", errors="replace")

    return RunResult(proc.returncode, read(out_path), read(err_path), timed_out)
