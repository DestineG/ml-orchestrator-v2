"""Run the remote Python tests on Linux, WSL or a restricted Windows worker.

If WSL access is denied, keep the generated fencing logic, real interprocess
locks, supervisor and trainer. Adapt only the POSIX-specific OS primitives.
"""

import inspect
import os
import shutil
import subprocess
import sys

from ml_orch_v2.adapters.compute_local import windows_identity


def interpreter(tmp_path):
    if os.name != "nt" or not shutil.which("wsl.exe"):
        return [sys.executable]
    wsl = ["wsl.exe", "-d", "Ubuntu", "--", "python3"]
    probe = subprocess.run(
        [*wsl, "-I", "-c", "import fcntl"],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        timeout=30,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if probe.returncode and b"E_ACCESSDENIED" in (probe.stdout + probe.stderr).replace(b"\0", b""):
        return [sys.executable]
    probe.check_returncode()
    return wsl


def native_windows(python):
    return os.name == "nt" and python == [sys.executable]


_WINDOWS_LOCK = """
import ctypes, msvcrt, sys
class FileLock:
    LOCK_EX, LOCK_NB = 2, 4
    @staticmethod
    def flock(file, flags):
        file.seek(0)
        mode = msvcrt.LK_NBLCK if flags & FileLock.LOCK_NB else msvcrt.LK_LOCK
        try:
            msvcrt.locking(file.fileno(), mode, 1)
        except PermissionError as exc:
            raise BlockingIOError from exc
sys.modules["fcntl"] = FileLock

def launch_on_windows(argv, *, cwd, pass_fds, stdout, stderr, creationflags, **kwargs):
    executable, isolated, option, agent_source, fd = argv
    assert isolated == "-I" and option == "-c" and pass_fds == (int(fd),)
    agent = cwd / "agent.py"
    agent.write_text(agent_source, encoding="utf-8")
    return subprocess.Popen([executable, isolated, str(agent)], cwd=cwd,
        stdin=int(fd), stdout=stdout, stderr=stderr, creationflags=creationflags)
"""


def remote_script(python, source):
    if not native_windows(python):
        return source
    # Windows has no pass_fds or /proc, and the embedded agent exceeds
    # CreateProcess's command-line limit. Feed the same pipe through stdin.
    if "pass_fds=" in source:
        compile(source, "bootstrap", "exec")
        source = source.replace("child=subprocess.Popen(", "child=launch_on_windows(", 1)
        source = source.replace(
            "Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19]",
            "str(windows_identity(child.pid))",
        )
        source = inspect.getsource(windows_identity) + "\n" + source
    return _WINDOWS_LOCK + source
