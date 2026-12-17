# SPDX-License-Identifier: Apache-2.0
"""scripts/gpu-pytest.py without a GPU: collection, ordering, slot scheduling
and the per-file timeout. Fake test trees and `sleep` processes, a few
seconds in all."""

import importlib.util
import pathlib
import sys
import threading
import time

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "gpu-pytest.py"
spec = importlib.util.spec_from_file_location("gpu_pytest", SCRIPT)
gp = importlib.util.module_from_spec(spec)
sys.modules["gpu_pytest"] = gp
spec.loader.exec_module(gp)

PYPROJECT = """[tool.pytest.ini_options]
markers = ["gpu: gpu", "exclusive: alone"]
"""


def _tree(tmp_path):
    root = tmp_path / "pkg"
    (root / "tests" / "a").mkdir(parents=True)
    (root / "pyproject.toml").write_text(PYPROJECT)
    (root / "tests" / "a" / "test_one_gpu.py").write_text(
        "import pytest\npytestmark = pytest.mark.gpu\ndef test_x(): pass\ndef test_y(): pass\n"
    )
    (root / "tests" / "a" / "test_two_gpu.py").write_text(
        "import pytest\npytestmark = [pytest.mark.gpu, pytest.mark.exclusive]\n"
        "def test_z(): pass\n"
    )
    (root / "tests" / "a" / "test_cpu.py").write_text("def test_c(): pass\n")
    return root


def test_collect_gives_files_relative_to_cwd(tmp_path, monkeypatch):
    _tree(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert gp.collect(gp.PYTEST, ["pkg/tests"], "gpu") == [
        "pkg/tests/a/test_one_gpu.py",
        "pkg/tests/a/test_two_gpu.py",
    ]
    assert gp.collect(gp.PYTEST, ["pkg/tests"], "gpu and exclusive") == [
        "pkg/tests/a/test_two_gpu.py"
    ]


def test_order_puts_unknown_then_longest_first():
    timings = {"b": 5.0, "c": 50.0}
    assert gp.order(["a", "b", "c", "d"], timings) == ["a", "d", "c", "b"]


def test_run_all_respects_slots_and_runs_exclusive_alone():
    active: dict[str, int] = {}
    peak: dict[str, int] = {}
    lock = threading.Lock()
    seen = []

    def run(f, gpus):
        with lock:
            for g in gpus.split(","):
                active[g] = active.get(g, 0) + 1
                peak[g] = max(peak.get(g, 0), active[g])
            if f.startswith("x"):
                assert all(v == 1 for v in active.values()), active
            seen.append((f, gpus))
        time.sleep(0.02)
        with lock:
            for g in gpus.split(","):
                active[g] -= 1
        return gp.Result(f, "pass", 0, 0.02, gpus, "")

    shared = [f"s{i}" for i in range(12)]
    results = gp.run_all(["x1", "x2"], shared, ["0", "1"], 2, run)
    assert sorted(r.file for r in results) == sorted(["x1", "x2", *shared])
    assert [g for f, g in seen if f.startswith("x")] == ["0,1", "0,1"]
    assert all(g in ("0", "1") for f, g in seen if f.startswith("s"))
    assert peak == {"0": 2, "1": 2}


def test_run_file_passes_gpu_and_kills_on_timeout(tmp_path):
    show = "import os; e = os.environ; print('cvd', e['CUDA_VISIBLE_DEVICES'], e['TRITON_CACHE_AUTOTUNING'])"
    ok = [sys.executable, "-c", show]
    r = gp.run_file(ok, "t/ok.py", "1", tmp_path, 30, [])
    assert (r.status, r.rc, r.summary) == ("pass", 0, "cvd 1 1")

    hang = [sys.executable, "-c", "import time; time.sleep(60)"]
    start = time.monotonic()
    r = gp.run_file(hang, "t/hang.py", "0", tmp_path, 0.5, [])
    assert (r.status, r.rc) == ("timeout", None)
    assert time.monotonic() - start < 15

    bad = [sys.executable, "-c", "raise SystemExit(1)"]
    assert gp.run_file(bad, "t/bad.py", "0", tmp_path, 30, []).status == "fail"


def test_zygote_runs_files_in_forks_and_kills_on_timeout(tmp_path, monkeypatch):
    root = _tree(tmp_path)
    (root / "tests" / "a" / "test_hang_gpu.py").write_text(
        "import os, pytest, subprocess, time\npytestmark = pytest.mark.gpu\n"
        "def test_h(): subprocess.run(['sleep', '0']); time.sleep(60)\n"
    )
    (root / "tests" / "a" / "test_env_gpu.py").write_text(
        "import os, subprocess, sys, pytest\npytestmark = pytest.mark.gpu\n"
        "def test_e():\n"
        "    assert os.environ['CUDA_VISIBLE_DEVICES'] == '1'\n"
        "    assert 'json' in sys.modules\n"
        "    assert subprocess.run(['true']).returncode == 0\n"
        "def test_f(): assert False\n"
    )
    monkeypatch.chdir(tmp_path)
    logs = tmp_path / "logs"
    logs.mkdir()
    zyg = gp.Zygote(sys.executable, ["json"])
    try:
        ok = gp.run_file(
            gp.PYTEST, "pkg/tests/a/test_one_gpu.py", "0", logs, 30, [], zyg
        )
        assert (ok.status, ok.rc) == ("pass", 0), ok.summary
        assert "2 passed" in ok.summary
        bad = gp.run_file(
            gp.PYTEST, "pkg/tests/a/test_env_gpu.py", "1", logs, 30, [], zyg
        )
        assert (bad.status, bad.rc) == ("fail", 1)
        assert "1 failed, 1 passed" in bad.summary
        start = time.monotonic()
        hang = gp.run_file(
            gp.PYTEST, "pkg/tests/a/test_hang_gpu.py", "0", logs, 2, [], zyg
        )
        assert (hang.status, hang.rc) == ("timeout", None)
        assert time.monotonic() - start < 20
    finally:
        zyg.close()
