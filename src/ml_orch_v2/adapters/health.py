"""Identical stdlib checks locally and on the allocated host."""

import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time

from ..types import HealthResult

TPU_PREFIXES = ("v2-", "v3-", "v4-", "v5e", "v5p", "v6e", "tpu")

CUDA = """
import ctypes as c,sys
lib=c.WinDLL('nvcuda.dll') if sys.platform=='win32' else c.CDLL('libcuda.so.1')
def call(fn,*args):
    if fn(*args): raise SystemExit(1)
call(lib.cuInit,0)
count=c.c_int()
call(lib.cuDeviceGetCount,c.byref(count))
if count.value<1: raise SystemExit(1)
for i in range(count.value):
    dev,ctx,ptr=c.c_int(),c.c_void_p(),c.c_uint64()
    call(lib.cuDeviceGet,c.byref(dev),i)
    call(lib.cuCtxCreate_v2,c.byref(ctx),0,dev)
    try:
        call(lib.cuMemAlloc_v2,c.byref(ptr),c.c_size_t(4096))
        call(lib.cuMemFree_v2,ptr)
    finally:
        call(lib.cuCtxDestroy_v2,ctx)
"""


def probe(
    path: str, hardware: str, gpus: tuple[int, ...] | None, deep: bool, deadline: float | None = None
) -> tuple[float, bool | None]:
    free = shutil.disk_usage(os.path.expanduser(path)).free / 2**30
    if hardware.lower() in ("", "cpu") or hardware.lower().startswith(TPU_PREFIXES):
        return free, None
    env = os.environ.copy()
    if gpus is not None:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
    visible = env.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip() in ("", "-1"):
        return free, False
    cmd = ["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"]
    if visible:
        cmd += ["-i", visible]

    def run(args: list[str]) -> str:
        timeout = min(8, deadline - time.time()) if deadline is not None else 8
        if timeout <= 0:
            raise TimeoutError
        return subprocess.run(
            args,
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout

    try:
        result = run(cmd)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return free, False
    rows = [r for r in result.splitlines() if r.strip()]

    def matches(row: str) -> bool:
        index, _, name = row.partition(",")
        if not index.strip().isdigit() or not name.strip():
            return False
        model = hardware.casefold().strip()
        if model in ("gpu", "cuda", "nvidia"):
            return True
        aliases = ("g4", "rtx pro 6000") if model == "g4" else (model,)
        return any(re.search(r"\b" + re.escape(alias) + r"\b", name.casefold()) for alias in aliases)

    if (
        not rows
        or "ERR!" in result.upper()
        or not all(matches(row) for row in rows)
        or (visible and len(rows) != len(visible.split(",")))
    ):
        return free, False
    if deep:
        try:
            run([sys.executable, "-I", "-c", CUDA])
        except subprocess.CalledProcessError:
            return free, False
    return free, True


def source(path: str, hardware: str, gpus: tuple[int, ...] | None, deep: bool) -> str:
    return f"""from __future__ import annotations
import os,re,shutil,subprocess,sys,json,time
TPU_PREFIXES={TPU_PREFIXES!r}
CUDA={CUDA!r}
{inspect.getsource(probe)}
print(json.dumps(probe({path!r},{hardware!r},{gpus!r},{deep!r})))
"""


def result(value: str | tuple[float, bool | None], minimum: float) -> HealthResult:
    free, gpu = json.loads(value) if isinstance(value, str) else value
    if not math.isfinite(free) or (gpu is not None and type(gpu) is not bool):
        raise ValueError("invalid health response")
    reason = "DISK" if free < minimum else "GPU_UNHEALTHY" if gpu is False else None
    return HealthResult(reason is None, reason, free, gpu, time.time())


def failed() -> HealthResult:
    return HealthResult(False, "PROBE_UNCERTAIN", checked_at=time.time())
