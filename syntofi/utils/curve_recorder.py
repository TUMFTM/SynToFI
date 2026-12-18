"""Training-curve recorder: one point per validation checkpoint, shared by every trainer.

- `train_loss` is the mean loss since the last checkpoint, not the last minibatch: each step draws a
  random city, demand scenario and reveal fraction, so a single step's loss mostly reflects the draw.
- Each point is appended and flushed to a ``.jsonl`` sidecar, so a running job can be inspected.
- `train_nmae` is optional and stays None when not passed (the trainers here do not pass it). When
  given, it must be the same metric as `val_nmae`, on training scenarios with the same stored reveal
  sets, so that `val_nmae - train_nmae` is a generalization gap.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

logger = logging.getLogger(__name__)


class CurveRecorder:
    """Accumulates per-step losses and emits one normalized curve point per checkpoint.

    ``sidecar`` is the ``.jsonl`` path to append to; ``None`` disables the sidecar (tests, smokes)
    but the in-memory ``points`` list is always kept.
    """

    def __init__(self, sidecar: Path | None = None, meta: dict | None = None,
                 metric: str = "share_nmae") -> None:
        self.points: list[dict] = []
        self._losses: list = []                  # floats or 0-d tensors; converted in checkpoint()
        self._tic = time.perf_counter()
        # `val_nmae`/`train_nmae` are generic key names; `metric` says which error they hold
        # (share_nmae or flow_nmae), so runs scored differently are not compared by mistake.
        self.metric = metric
        self.sidecar = Path(sidecar) if sidecar is not None else None
        if self.sidecar is not None:
            self.sidecar.parent.mkdir(parents=True, exist_ok=True)
            # Truncate: a rerun that writes the same sidecar replaces its curve instead of splicing two trainings into one.
            header = {"_meta": (meta or {}) | {"metric": metric},
                      "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
            self.sidecar.write_text(json.dumps(header) + "\n")

    def observe(self, loss) -> None:
        """Record one training step's loss (called every step).

        A 0-d device tensor is kept as is and converted to float once per interval in `checkpoint`,
        so the training loop does not wait for the GPU on every step.
        """
        self._losses.append(loss)

    def checkpoint(self, step: int, val_nmae: float, train_nmae: float | None = None) -> dict:
        """Close the interval: emit the point, append it to the sidecar, reset the accumulator."""
        if not self._losses:
            raise ValueError(f"checkpoint at step {step} with no observed training steps: call observe() "
                             "once per training step before checkpoint()")
        losses = [float(v) for v in self._losses]     # the one host sync per interval
        point = {"step": int(step),
                 "train_loss": sum(losses) / len(losses),
                 "train_nmae": None if train_nmae is None else float(train_nmae),
                 "val_nmae": float(val_nmae),
                 "seconds": time.perf_counter() - self._tic}
        self._losses.clear()
        self.points.append(point)
        if self.sidecar is not None:
            with self.sidecar.open("a") as fh:
                fh.write(json.dumps(point) + "\n")
                fh.flush()
        return point

    def log(self, point: dict, label: str = "") -> None:
        """The standard one-line progress record, so every trainer prints the same thing."""
        gap = ("" if point["train_nmae"] is None
               else f" | train-nMAE {point['train_nmae']:.4f} "
                    f"(gap {point['val_nmae'] - point['train_nmae']:+.4f})")
        logger.info("step %5d (%.0fs) train-loss %.4f | %sval-nMAE %.4f%s",
                    point["step"], point["seconds"], point["train_loss"],
                    f"{label} " if label else "", point["val_nmae"], gap)
