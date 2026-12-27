"""Process identity and termination for local supervisors and persisted SSH tunnels."""

import ctypes
import os
import select
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import suppress
from functools import partial
from pathlib import Path


def win_kernel32() -> ctypes.CDLL | None:
    if sys.platform == "win32":
        return ctypes.windll.kernel32
    return None


def windows_identity(pid: int, expected: int | None = None) -> int:
    """Read creation time and optionally terminate via the same kernel handle."""
    if sys.platform != "win32":
        raise OSError("Windows only")
    if type(pid) is not int or not 1 < pid <= 0xFFFFFFFF:
        raise ValueError("invalid process ID")
    # Keep this function self-contained for embedded supervisor scripts.
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel.OpenProcess.restype = ctypes.c_void_p
    # PROCESS_QUERY_LIMITED_INFORMATION, plus PROCESS_TERMINATE only when requested.
    handle = ctypes.c_void_p(kernel.OpenProcess(0x1000 | (1 if expected is not None else 0), 0, pid))
    if not handle:
        error = ctypes.get_last_error()
        if error == 87:  # OpenProcess reports ERROR_INVALID_PARAMETER for a nonexistent PID.
            raise ProcessLookupError(pid)
        raise ctypes.WinError(error)
    try:
        code = ctypes.c_uint32()
        if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
            raise ctypes.WinError(ctypes.get_last_error())
        if code.value != 259:  # STILL_ACTIVE
            raise ProcessLookupError(pid)
        times = [ctypes.c_uint64() for _ in range(4)]
        if not kernel.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
            raise ctypes.WinError(ctypes.get_last_error())
        birth = times[0].value
        if type(expected) is int and birth == expected > 0 and not kernel.TerminateProcess(handle, 1):
            raise ctypes.WinError(ctypes.get_last_error())
        return birth
    finally:
        kernel.CloseHandle(handle)


def checked_birth(pid: int) -> int | None:
    """Distinguish a gone process from a failed identity check during durable cleanup."""
    try:
        if sys.platform == "win32":
            return windows_identity(pid)
        if sys.platform == "linux":
            # comm can contain spaces, closing parentheses and non-UTF-8 bytes.
            fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()
            return None if fields[0] in (b"Z", b"X") else int(fields[19])
    except (ProcessLookupError, FileNotFoundError):
        return None
    except (ValueError, IndexError):
        raise OSError("invalid process identity") from None
    raise OSError("process identity unavailable")


def process_birth(pid: int) -> int | None:
    """Return a live process's creation timestamp, or None if unverifiable."""
    if type(pid) is not int or pid <= 1:
        return None
    with suppress(OSError):
        return checked_birth(pid)
    return None


def terminate_pid(pid: int, expected_birth: int | None = None, *, grace_s: float = 2.0) -> None:
    """Only signal a verified process via its own handle, even if the PID is reused."""
    if type(pid) is not int or pid <= 1 or type(expected_birth) is not int or expected_birth <= 0:
        return
    if sys.platform == "win32":
        with suppress(OSError, ValueError, OverflowError):
            windows_identity(pid, expected_birth)
    if sys.platform != "linux":
        return
    with suppress(OSError, ValueError, OverflowError):
        fd = os.pidfd_open(pid)
        try:
            if process_birth(pid) != expected_birth:
                return
            if grace_s > 0:
                signal.pidfd_send_signal(fd, signal.SIGTERM)
                poller = select.poll()
                poller.register(fd, select.POLLIN)
                if poller.poll(int(grace_s * 1000)):
                    return
            signal.pidfd_send_signal(fd, signal.SIGKILL)
        finally:
            os.close(fd)


def _start_control_job(proc: subprocess.Popen[bytes]) -> tuple[ctypes.c_void_p, Callable[[], int]]:
    """The Windows child is still suspended, so descendants cannot escape assignment."""
    if sys.platform != "win32":
        raise OSError("Windows only")
    kernel = ctypes.WinDLL("kernel32")
    kernel.CreateJobObjectW.restype = ctypes.c_void_p
    job = ctypes.c_void_p(kernel.CreateJobObjectW(None, None))
    if not job:
        raise OSError("job creation failed")
    try:
        # JobObjectExtendedLimitInformation, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE.
        info = ctypes.create_string_buffer(144 if sys.maxsize > 2**32 else 112)
        ctypes.c_uint32.from_buffer(info, 16).value = 0x2000
        handle = ctypes.c_void_p(int(vars(proc)["_handle"]))
        if not kernel.SetInformationJobObject(job, 9, info, len(info)):
            raise OSError("job configuration failed")
        if not kernel.AssignProcessToJobObject(job, handle):
            raise OSError("job assignment failed")
        # Popen retains only the process handle. Resolve the resume API here,
        # while even a missing DLL or entry point is a definite setup failure.
        return job, partial(ctypes.WinDLL("ntdll").NtResumeProcess, handle)
    except BaseException:
        kernel.CloseHandle(job)
        raise


def _abort_control(proc: subprocess.Popen[bytes], job: ctypes.c_void_p | None) -> None:
    # The leader can exit while a child still holds the output pipe. Terminate the
    # whole group even when the leader has already returned.
    with suppress(OSError):
        if sys.platform == "win32":
            if job:
                ctypes.windll.kernel32.TerminateJobObject(job, 1)
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    with suppress(OSError):
        proc.kill()
    with suppress(OSError, subprocess.TimeoutExpired):
        proc.wait(timeout=1)


class ControlNotStarted(OSError):
    """The local command could not run and therefore could not issue a request."""


def run_control(argv: list[str], *, timeout: float | None) -> subprocess.CompletedProcess[str]:
    """Run an SSH host lifecycle CLI in a dedicated process tree."""
    deadline = None if timeout is None else time.monotonic() + timeout
    flags = 0
    if sys.platform == "win32":
        create_suspended = 0x4
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW | create_suspended
    try:
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
            start_new_session=sys.platform != "win32",
        )
    except (OSError, ValueError):
        raise ControlNotStarted("SSH lifecycle command could not start") from None
    job = None
    suspended = sys.platform == "win32"
    try:
        if suspended:
            job, resume = _start_control_job(proc)
            # Once the call begins, even an exception cannot prove non-execution.
            suspended = False
            if resume() != 0:
                raise OSError("job resume failed")
        remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
        stdout, _ = proc.communicate(timeout=remaining)
        if sys.platform != "win32" and proc.returncode:
            # A failed leader can leave descendants that closed their copies of stdout.
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)
        return subprocess.CompletedProcess(argv, proc.returncode, stdout.decode("utf-8", "replace"), "")
    except BaseException as exc:
        _abort_control(proc, job)
        if suspended and isinstance(exc, Exception):
            raise ControlNotStarted("SSH lifecycle command could not start") from None
        raise
    finally:
        if sys.platform == "win32" and job:
            ctypes.windll.kernel32.CloseHandle(job)
            # Windows communicate() owns a pipe reader thread. Let it close
            # stdout itself rather than block indefinitely on its buffer lock.
            if proc.stdout is not None and not proc.stdout.closed:
                with suppress(OSError, subprocess.TimeoutExpired):
                    proc.communicate(timeout=0.5)
        elif proc.stdout is not None:
            with suppress(OSError):
                proc.stdout.close()
