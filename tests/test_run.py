"""The local job runner: done markers skip jobs, `wait` orders stages, failures are reported."""
import subprocess
import sys
from pathlib import Path

import pytest

from syntofi.run import parse, slots


def test_parse_splits_stages_at_wait_and_ignores_comments():
    stages = parse(["# list", "a.done echo a", "", "wait", "b.done echo b", "c.done echo c", "wait"])
    assert [[str(j.done) for j in s] for s in stages] == [["a.done"], ["b.done", "c.done"]]


def test_parse_rejects_a_line_without_command():
    with pytest.raises(ValueError, match="not a job line"):
        parse(["lonely_marker"])


def test_slots_per_gpu_and_cpu():
    assert slots(["0", "1"], 2, 9) == ["0", "0", "1", "1"]
    assert slots(None, 1, 3) == ["", "", ""]


def _run(tmp_path: Path, lines: list[str]) -> subprocess.CompletedProcess:
    jobs = tmp_path / "jobs.txt"
    jobs.write_text("\n".join(lines) + "\n")
    return subprocess.run([sys.executable, "-m", "syntofi.run", str(jobs), "--workers", "2",
                           "--logs", str(tmp_path / "logs")], capture_output=True, text=True, cwd=Path.cwd())


def test_second_stage_sees_first_stage_output(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    r = _run(tmp_path, [f"{a} sleep 1 && touch {a}", "wait", f"{b} test -e {a} && touch {b}"])
    assert r.returncode == 0, r.stderr
    assert a.exists() and b.exists()


def test_failure_and_missing_marker_are_reported(tmp_path):
    r = _run(tmp_path, [f"{tmp_path / 'x'} false", f"{tmp_path / 'y'} true"])
    assert r.returncode == 1
    assert "2 job(s) failed" in r.stderr


def test_empty_job_list_is_an_error(tmp_path):
    """An empty list usually means `syntofi.jobs` failed while writing it; running nothing must not look like success."""
    r = _run(tmp_path, ["# nothing"])
    assert r.returncode != 0
    assert "no jobs" in r.stderr
