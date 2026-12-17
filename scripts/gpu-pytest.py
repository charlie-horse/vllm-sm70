#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the `gpu` pytest tier: one pytest process per test file, several at once.

Each file gets one GPU (CUDA_VISIBLE_DEVICES) and runs next to files on the
other GPUs. Files marked `exclusive` run alone, with every GPU visible.
Slowest files (from the last run's timings.json in the log directory) start
first. A file that runs past --timeout is killed and counts as failed.
--preload imports modules once and forks each file's process from there.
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
    return [python, "-m", "pytest"]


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
        [*pytest, "-p", "no:cacheprovider", "--collect-only", "-q", "--rootdir=.", "-m", marker, *paths],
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


class Zygote:
    """A child python that imports `modules` once, never touches the GPU, and
    forks a fresh process per test file, so each file skips those imports.
    Each fork runs pytest in its own session and writes its exit code to
    `<log>.rc`; the zygote reaps forks itself (SIGCHLD ignored)."""

    def __init__(self, python: str, modules: list[str]):
        self.proc = subprocess.Popen(
            [python, os.path.abspath(__file__), "--zygote", ",".join(modules)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
        )  # fmt: skip
        self.lock = threading.Lock()
        if self.proc.stdout.readline().strip() != "ready":
            sys.exit("--preload: the zygote failed to start (see its stderr)")

    def start(self, args: list[str], env: dict[str, str], log: pathlib.Path) -> int:
        req = json.dumps(
            {"args": args, "env": env, "log": str(log), "cwd": os.getcwd()}
        )
        with self.lock:
            self.proc.stdin.write(req + "\n")
            self.proc.stdin.flush()
            return int(self.proc.stdout.readline())

    def close(self) -> None:
        self.proc.stdin.close()
        self.proc.wait()


def zygote_main(modules: str) -> None:
    import importlib

    for m in filter(None, modules.split(",")):
        importlib.import_module(m)
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        sys.exit(f"--preload {modules} initialised CUDA; fork would break it")
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    print("ready", flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        pid = os.fork()
        if pid == 0:
            rc = 1
            try:
                signal.signal(signal.SIGCHLD, signal.SIG_DFL)
                os.setsid()
                os.chdir(req["cwd"])
                os.environ.clear()
                os.environ.update(req["env"])
                fd = os.open(req["log"], os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
                null = os.open(os.devnull, os.O_RDONLY)
                os.dup2(null, 0)
                os.dup2(fd, 1)
                os.dup2(fd, 2)
                import pytest

                rc = int(pytest.main(req["args"]))
            finally:
                sys.stdout.flush()
                sys.stderr.flush()
                with open(req["log"] + ".rc", "w") as f:
                    f.write(str(rc))
                os._exit(rc)
        print(pid, flush=True)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def run_file(
    pytest: list[str], file: str, gpus: str, log_dir: pathlib.Path, timeout: float,
    extra: list[str], zygote: Zygote | None = None,
) -> Result:  # fmt: skip
    """Run one file in its own process group; kill the group on timeout."""
    log = log_dir / (file.replace("/", "_") + ".log")
    rc_file = pathlib.Path(str(log) + ".rc")
    rc_file.unlink(missing_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus)
    # Keep Triton autotune results on disk next to its compiled kernels.
    env.setdefault("TRITON_CACHE_AUTOTUNING", "1")
    args = ["-p", "no:cacheprovider", "-q", "-rs", "-m", "gpu", *extra, file]
    start = time.monotonic()
    rc: int | None = None
    if zygote is None:
        with open(log, "w") as out:
            proc = subprocess.Popen(
                [*pytest, *args], stdout=out, stderr=subprocess.STDOUT, env=env,
                start_new_session=True,
            )  # fmt: skip
            pid = proc.pid
            try:
                rc = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                pass
    else:
        pid = zygote.start(args, env, log)
        while _alive(pid) and time.monotonic() - start < timeout:
            time.sleep(0.2)
        if not _alive(pid):
            rc = int(rc_file.read_text()) if rc_file.exists() else -1
    if rc is None:

        def gone() -> bool:
            return proc.poll() is not None if zygote is None else not _alive(pid)

        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(pid, sig)
            except ProcessLookupError:
                break
            deadline = time.monotonic() + 10
            while not gone() and time.monotonic() < deadline:
                time.sleep(0.2)
            if gone():
                break
        status = "timeout"
    else:
        status = "pass" if rc == 0 else "fail"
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
    p.add_argument("--per-gpu", type=int, default=2, help="files at once per GPU")
    p.add_argument("--timeout", type=float, default=900, help="seconds per file")
    p.add_argument("--pytest-arg", action="append", default=[], help="extra pytest arg")
    p.add_argument(
        "--preload", metavar="MODULES", default="torch,vllm,vllm_sm70",
        help="comma list to import once, then fork a process per file ('' = off)",
    )  # fmt: skip
    p.add_argument("--zygote", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.zygote is not None:
        zygote_main(a.zygote)
        return 0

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

    zygote = Zygote(a.python, a.preload.split(",")) if a.preload else None

    def run(f: str, g: str) -> Result:
        r = run_file(pytest, f, g, log_dir, a.timeout, a.pytest_arg, zygote)
        print(f"{r.status.upper():7} {r.seconds:6.0f}s gpu {r.gpus:3} {f}  {r.summary}",
              flush=True)  # fmt: skip
        return r

    start = time.monotonic()
    try:
        results = run_all(exclusive, shared, gpus, a.per_gpu, run)
    finally:
        if zygote is not None:
            zygote.close()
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
