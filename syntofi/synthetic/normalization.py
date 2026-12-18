"""Global z-score normalization of the scalar node features, fit once on the pretraining cities.

- The stats are fit on the pretraining cities, saved as checkpoint ``norm_stats`` and applied
  unchanged everywhere, held-out cities included.
- Global, not per city, on purpose: a 50 km/h road must look the same in every city, which is what
  lets the prior transfer across cities.
- The three scalar features (``num_lanes``, ``speed_limit``, ``length``) are the trailing columns of
  ``Data.x``; the leading road-class columns are left untouched. The z-score definition is the one of
  ``syntofi.features.normalization``.
"""
import logging

import pandas as pd
import torch

from syntofi.features.normalization import NormStats, _fit_cols

logger = logging.getLogger(__name__)


class FeatureNormalizer:
    """Fit/apply frozen global z-score stats to the scalar columns of ``Data.x``."""

    def __init__(self, cfg, stats: NormStats | None = None) -> None:
        self.cfg = cfg
        self.cols = list(cfg.numeric_cols)
        self.stats = stats

    def _scalar_slice(self) -> slice:
        start = self.cfg.input_dim - self.cfg.n_scalar
        return slice(start, self.cfg.input_dim)

    def fit(self, datas: list) -> "FeatureNormalizer":
        """Fit z-score stats on the stacked raw scalar columns across the given cities."""
        sl = self._scalar_slice()
        stacked = torch.cat([d.x[:, sl] for d in datas], dim=0).numpy()
        df = pd.DataFrame(stacked, columns=self.cols)
        self.stats = _fit_cols(df, self.cols)
        logger.info("Fit global norm on %d nodes across %d cities: mean=%s std=%s",
                    len(stacked), len(datas),
                    {k: round(v, 3) for k, v in self.stats.mean.items()},
                    {k: round(v, 3) for k, v in self.stats.std.items()})
        return self

    def transform(self, data):
        """Z-score the scalar columns of ``data.x`` in place using the frozen stats."""
        if self.stats is None:
            raise RuntimeError("FeatureNormalizer.transform requires fitted or supplied statistics")
        start = self.cfg.input_dim - self.cfg.n_scalar
        for i, col in enumerate(self.cols):
            j = start + i
            data.x[:, j] = (data.x[:, j] - self.stats.mean[col]) / self.stats.std[col]
        return data
