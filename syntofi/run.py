"""Run a job list on the local machine, spread over its GPUs.

A job list (written by `syntofi.jobs`) has one job per line, `<done marker> <command>`. A job whose done marker
exists is skipped, so an interrupted list can simply be run again. A line `wait` is a barrier: the jobs after it
start only once every job before it has finished (for example, re-scoring needs the trained weights).

Each worker slot runs one job at a time. With `--gpus 0 1 --per-gpu 2` there are four slots, two per GPU, and a
job sees only its slot's GPU (`CUDA_VISIBLE_DEVICES`). Without `--gpus`, `--workers` CPU slots run the jobs and
every GPU is hidden. One log per job is written to `--logs`.

    python -m syntofi.jobs --study finetune > jobs.txt
    python -m syntofi.run jobs.txt --gpus 0 --per-gpu 2

A failed job does not stop the others; the run ends with a non-zero exit code and lists the failures.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

BARRIER = "wait"


@dataclass(frozen=True)
class Job:
    done: Path
    command: str


def parse(lines: list[str]) -> list[list[Job]]:
    """Stages of jobs, split at `wait` lines; blank lines and `#` comments are ignored."""
    stages, current = [], []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line == BARRIER:
            stages.append(current)
            current = []
            continue
        done, sep, command = line.partition(" ")
        if not sep or not command.strip():
            raise ValueError(f"not a job line (`<done marker> <command>`): {line[:120]}")
        current.append(Job(Path(done), command.strip()))
    stages.append(current)
    return [s for s in stages if s]


def slots(gpus: list[str] | None, per_gpu: int, workers: int) -> list[str]:
    """CUDA_VISIBLE_DEVICES value per worker slot ("" hides every GPU)."""
    if gpus:
        return [g for g in gpus for _ in range(per_gpu)]
    return [""] * workers


def log_path(logs: Path, job: Job) -> Path:
    return logs / (re.sub(r"[^A-Za-z0-9._-]+", "_", str(job.done)).strip("_") + ".log")


def run_stage(jobs: list[Job], devices: list[str], logs: Path) -> list[Job]:
    """Run one stage to completion; returns the jobs that failed or did not write their done marker."""
    pending = [j for j in jobs if not j.done.exists()]
    skipped = len(jobs) - len(pending)
    if skipped:
        print(f"skip {skipped} finished job(s)", flush=True)
    running: dict[int, tuple[Job, subprocess.Popen, object]] = {}
    failed = []
    while pending or running:
        for slot, device in enumerate(devices):
            if slot in running or not pending:
                continue
            job = pending.pop(0)
            log = log_path(logs, job).open("w")
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": device}
            print(f"start [{device or 'cpu'}] {job.done}", flush=True)
            running[slot] = (job, subprocess.Popen(job.command, shell=True, env=env, stdout=log,
                                                   stderr=subprocess.STDOUT), log)
        for slot in list(running):
            job, proc, log = running[slot]
            if proc.poll() is None:
                continue
            log.close()
            del running[slot]
            if proc.returncode != 0 or not job.done.exists():
                failed.append(job)
                print(f"FAILED (exit {proc.returncode}) {job.done}; log {log_path(logs, job)}", flush=True)
            else:
                print(f"done {job.done}", flush=True)
        time.sleep(1)
    return failed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs", type=Path, help="job list: `<done marker> <command>` per line, `wait` between stages")
    ap.add_argument("--gpus", nargs="+", help="GPU ids to use (as listed by nvidia-smi)")
    ap.add_argument("--per-gpu", type=int, default=1, help="jobs per GPU at the same time")
    ap.add_argument("--workers", type=int, default=1, help="CPU slots when no --gpus are given")
    ap.add_argument("--logs", type=Path, default=Path("logs/jobs"))
    args = ap.parse_args()
    if args.per_gpu < 1 or args.workers < 1:
        ap.error("--per-gpu and --workers must be at least 1")
    args.logs.mkdir(parents=True, exist_ok=True)
    devices = slots(args.gpus, args.per_gpu, args.workers)
    stages = parse(args.jobs.read_text().splitlines())
    if not stages:
        sys.exit(f"{args.jobs}: no jobs (did `syntofi.jobs` fail while writing it?)")
    failed = []
    for i, stage in enumerate(stages, 1):
        print(f"stage {i}: {len(stage)} job(s) on {len(devices)} slot(s)", flush=True)
        failed += run_stage(stage, devices, args.logs)
        if failed:
            break                       # a later stage may depend on the failed job
    if failed:
        print(f"{len(failed)} job(s) failed:\n" + "\n".join(f"  {j.done}" for j in failed), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
