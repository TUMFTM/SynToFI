"""The stamp every result file carries: the code version and the command that produced it."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git_commit(repo_root: Path = ROOT) -> str:
    """Short HEAD hash, with `-dirty` when tracked files have uncommitted changes."""
    try:
        commit = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "-C", str(repo_root), "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise RuntimeError(f"{repo_root} is not a git checkout (or git is not installed); results need "
                           "a commit to be traceable, so run from a clone of this repository") from exc
    return commit + ("-dirty" if status else "")


def command() -> str:
    """The invocation as `python -m <module> <args>`, without the local path of the module file."""
    script = Path(sys.argv[0]).resolve()
    if script.is_relative_to(ROOT) and script.suffix == ".py":
        return " ".join(["python -m " + ".".join(script.relative_to(ROOT).with_suffix("").parts), *sys.argv[1:]])
    return " ".join([script.name, *sys.argv[1:]])


def provenance() -> dict:
    """{git_commit, command} for a result file."""
    return {"git_commit": git_commit(), "command": command()}


def machine() -> dict:
    """The software and GPU a training run used; the cost report reads `gpu` (None on a machine without CUDA)."""
    import platform

    import torch

    has_cuda = torch.cuda.is_available()
    return {"python": platform.python_version(), "torch": torch.__version__,
            "cuda_build": torch.version.cuda if has_cuda else None,
            "gpu": torch.cuda.get_device_name(0) if has_cuda else None}
