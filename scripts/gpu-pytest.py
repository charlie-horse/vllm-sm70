#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the `gpu` pytest tier: one pytest process per test file, several at once.

Each file gets one GPU (CUDA_VISIBLE_DEVICES) and runs next to files on the
other GPUs. Files marked `exclusive` run alone, with every GPU visible.
Slowest files (from the last run's timings.json in the log directory) start
first. A file that runs past --timeout is killed and counts as failed.
How to run it: docs/checks.md#gpu-pytest. Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass


def pytest_cmd(python: str) -> list[str]:
    return [python, "-m", "pytest", "-p", "no:cacheprovider"]


PYTEST = pytest_cmd(sys.executable)
TIMINGS = "timings.json"


@dataclass
class Result:
    file: str
    status: str  # "pass", "fail" or "timeout"
    rc: int | None
    seconds: float
    gpus: str
    summary: str


def collect(pytest: list[str], paths: list[str], marker: str) -> list[str]:
    """Test files with at least one test matching `marker`, in collection order."""
    # --rootdir=. makes node ids relative to the working directory.
    out = subprocess.run(
        [*pytest, "--collect-only", "-q", "--rootdir=.", "-m", marker, *paths],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    if out.returncode not in (0, 5):  # 5: nothing collected
        sys.exit(
            f"collection failed (exit {out.returncode}):\n{out.stdout}{out.stderr}"
        )
    files: list[str] = []
    for line in out.stdout.splitlines():
        if "::" in line:
            f = line.split("::", 1)[0]
            if f not in files:
                files.append(f)
    return files


def order(files: list[str], timings: dict[str, float]) -> list[str]:
    """Longest first; files with no past time go first, in their given order."""
    unknown = [f for f in files if f not in timings]
    known = sorted((f for f in files if f in timings), key=lambda f: -timings[f])
    return unknown + known


def last_line(log: pathlib.Path) -> str:
    lines = [ln for ln in log.read_text(errors="replace").splitlines() if ln.strip()]
    return re.sub(r"=+", "", lines[-1]).strip() if lines else ""


def run_file(
    pytest: list[str], file: str, gpus: str, log_dir: pathlib.Path, timeout: float,
    extra: list[str],
) -> Result:  # fmt: skip
    """Run one file in its own process group; kill the group on timeout."""
    log = log_dir / (file.replace("/", "_") + ".log")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus)
    # Keep Triton autotune results on disk next to its compiled kernels.
    env.setdefault("TRITON_CACHE_AUTOTUNING", "1")
    start = time.monotonic()
    with open(log, "w") as out:
        proc = subprocess.Popen(
            [*pytest, "-q", "-rs", "-m", "gpu", *extra, file],
            stdout=out, stderr=subprocess.STDOUT, env=env, start_new_session=True,
        )  # fmt: skip
        try:
            rc: int | None = proc.wait(timeout=timeout)
            status = "pass" if rc == 0 else "fail"
        except subprocess.TimeoutExpired:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    proc.wait(timeout=10)
                    break
                except subprocess.TimeoutExpired:
                    pass
            rc, status = None, "timeout"
    return Result(file, status, rc, time.monotonic() - start, gpus, last_line(log))


def run_all(exclusive, shared, gpus, per_gpu, run) -> list[Result]:
    """Run `exclusive` files one at a time on all GPUs, then `shared` files on
    per_gpu slots per GPU. `run(file, visible_gpus)` returns a Result."""
    results: list[Result] = []
    every = ",".join(gpus)
    for f in exclusive:
        results.append(run(f, every))
    todo: queue.Queue[str] = queue.Queue()
    for f in shared:
        todo.put(f)
    lock = threading.Lock()

    def slot(gpu: str) -> None:
        while True:
            try:
                f = todo.get_nowait()
            except queue.Empty:
                return
            r = run(f, gpu)
            with lock:
                results.append(r)

    threads = [
        threading.Thread(target=slot, args=(g,)) for g in gpus for _ in range(per_gpu)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def visible_gpus() -> list[str]:
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env is not None:
        return [g for g in env.split(",") if g.strip()]
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return out.stdout.split()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("paths", nargs="*", default=["sm70/tests"])
    p.add_argument("--python", default=sys.executable, help="python that runs pytest")
    p.add_argument("--log-dir", default="gpu-pytest-logs")
    p.add_argument("--gpus", help="comma list (default: CUDA_VISIBLE_DEVICES or all)")
    p.add_argument("--per-gpu", type=int, default=1, help="files at once per GPU")
    p.add_argument("--timeout", type=float, default=900, help="seconds per file")
    p.add_argument("--pytest-arg", action="append", default=[], help="extra pytest arg")
    a = p.parse_args(argv)

    gpus = a.gpus.split(",") if a.gpus else visible_gpus()
    if not gpus:
        sys.exit("no GPUs")
    log_dir = pathlib.Path(a.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    tfile = log_dir / TIMINGS
    timings = json.loads(tfile.read_text()) if tfile.exists() else {}

    pytest = pytest_cmd(a.python)
    files = collect(pytest, a.paths, "gpu")
    excl = set(collect(pytest, a.paths, "gpu and exclusive"))
    exclusive = order([f for f in files if f in excl], timings)
    shared = order([f for f in files if f not in excl], timings)
    print(f"{len(files)} files ({len(exclusive)} exclusive) on GPUs {','.join(gpus)}, "
          f"{a.per_gpu} per GPU", flush=True)  # fmt: skip

    def run(f: str, g: str) -> Result:
        r = run_file(pytest, f, g, log_dir, a.timeout, a.pytest_arg)
        print(f"{r.status.upper():7} {r.seconds:6.0f}s gpu {r.gpus:3} {f}  {r.summary}",
              flush=True)  # fmt: skip
        return r

    start = time.monotonic()
    results = run_all(exclusive, shared, gpus, a.per_gpu, run)
    timings.update({r.file: round(r.seconds, 1) for r in results if r.status == "pass"})
    tfile.write_text(json.dumps(timings, indent=1, sort_keys=True) + "\n")
    bad = sorted(r.file for r in results if r.status != "pass")
    print(f"\n{len(results) - len(bad)}/{len(results)} files passed in "
          f"{time.monotonic() - start:.0f}s")  # fmt: skip
    for f in bad:
        print(f"FAIL {f}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
