"""Process identity and termination for local supervisors and persisted SSH tunnels."""

import ctypes
import os
import select
import signal
import sys
from contextlib import suppress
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
        raise ctypes.WinError(ctypes.get_last_error())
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


def process_birth(pid: int) -> int | None:
    """Return a live process's creation timestamp, or None if unverifiable."""
    if type(pid) is not int or pid <= 1:
        return None
    with suppress(OSError, ValueError, IndexError):
        if sys.platform == "win32":
            return windows_identity(pid)
        if sys.platform == "linux":
            # comm can contain spaces, closing parentheses and non-UTF-8 bytes.
            fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()
            if fields[0] not in (b"Z", b"X"):
                return int(fields[19])
    return None


def terminate_pid(pid: int, expected_birth: int | None = None, *, grace_s: float = 2.0) -> None:
    """Only signal a verified process via its own handle, even if the PID is reused."""
    if type(pid) is not int or pid <= 1 or type(expected_birth) is not int or expected_birth <= 0:
        return
    with suppress(OSError, ValueError, OverflowError):
        if sys.platform == "win32":
            windows_identity(pid, expected_birth)
        elif sys.platform == "linux":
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
