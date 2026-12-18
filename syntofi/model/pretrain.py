"""Pretraining: one TurnGNN (or baseline) trained on the synthetic flows of many cities; the result is the prior.

- Task: each step draws a (city, tile) window, one training demand scenario of that city and a log-uniform
  reveal fraction (1–20 %). The revealed segments' flow shares (flow / mean flow of the scored segments) enter
  as input; the loss is L1 on the shares of the hidden scored segments.
- One parameter set serves every road network: GraphNorm and no per-segment parameters keep it inductive.
- Selection: the best validation round on held-out demand scenarios of every training city (new demand on a
  seen road network), at the stored reveal sets of `syntofi.model.pretrain_split`.
- Input features are standardized with statistics fit over all training cities; the checkpoint stores them.
- Output: ``data/priors/<step-name>.pt`` (weights, architecture, normalization) and ``<step-name>.json`` (report,
  learning curve). Job lines with the paper's settings: ``python -m syntofi.jobs --study pretrain``.
"""
import argparse
import hashlib
import json
import logging
import os
import time
import zlib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from syntofi.config import PretrainConfig, ModelConfig
from syntofi.provenance import git_commit, provenance
from syntofi.utils.rosters import pretraining
from syntofi.model.lr_schedule import make_lr_scheduler
from syntofi.model.episodic import CityEpisodes, FlowModel, MLPBaseline, _EncoderSpec
from syntofi.model.encoder import _CONV, resolve_encoder
from syntofi.model.train_utils import N_REVEAL_CHANNELS, share_nmae
from syntofi.model.pretrain_split import load_impute_split, reveal_set, scored_mask
from syntofi.model.core_scope import induce, map_to_subgraph
from syntofi.model.tile_patch import build_patch_pool, load_node_lonlat
from syntofi.synthetic.normalization import FeatureNormalizer
from syntofi.utils.curve_recorder import CurveRecorder
from syntofi.utils.device import CHOICES as DEVICES, resolve_device

# CLI defaults for validation cadence and patience (long multi-city runs). They override the
# PretrainConfig defaults on every command-line run; the paper's job lines set both explicitly.
PRETRAIN_VAL_EVERY = 10_000
PRETRAIN_PATIENCE = 5           # validations without improvement before stopping; 0 disables

# Seconds between resume snapshots (time, not steps, because a step's cost varies with patch size).
# Snapshots land on a validation step, where the early-stopping state is consistent.
RESUME_EVERY_SECONDS = 600

logger = logging.getLogger(__name__)


def archive_grid(total_steps: int, val_every: int, n: int) -> set[int]:
    """Log-spaced steps at which to persist an intermediate checkpoint.

    Log-spaced because validation error falls fast early and slowly late. Snapped to `val_every` so
    every archived step has a validation score; the final step is excluded (the run saves it anyway).
    """
    if n <= 0:
        return set()
    lo, hi = np.log(val_every), np.log(total_steps)
    raw = np.exp(np.linspace(lo, hi, n + 1)[:-1])       # drop the endpoint = the final checkpoint
    snapped = {int(round(s / val_every)) * val_every for s in raw}
    return {s for s in snapped if 0 < s < total_steps}


def shuffled_share(share: torch.Tensor, scored: torch.Tensor, seed: int, city: str) -> torch.Tensor:
    """Control for the syntofi_shuffled variant: one fixed permutation per demand scenario of the flow
    over the scored segments. Seeded by (seed, crc32(city)), not Python's per-process `hash`."""
    rng = np.random.default_rng([seed, 91, zlib.crc32(city.encode())])
    idx = torch.nonzero(scored).squeeze(1).cpu()
    out = share.clone()
    for ep in range(share.shape[0]):
        perm = torch.from_numpy(rng.permutation(idx.numel()))
        out[ep, idx.to(share.device)] = share[ep, idx[perm].to(share.device)]
    return out


class _CityCtx:
    """Per-city state: demand scenarios, split masks, share targets, graph and patches."""

    def __init__(self, city: str, cfg: PretrainConfig, ucfg: ModelConfig,
                 device: torch.device):
        self.city = city
        self.ce = CityEpisodes(city, cfg.sim_config(), ucfg, device)
        self.split = load_impute_split(city, cfg)
        self.train_eps = list(self.split["train_episodes"])
        n_full = self.ce.n
        zm = pd.read_parquet(cfg.sim_config().city_sim_dir(city) / "zone_map.parquet")
        scc_np = (zm.sort_values("node_idx")["zone"] >= 0).to_numpy()
        scored_np = scored_mask(self.split, scc_np)
        # share = flow / the scenario's mean flow over the scored segments
        scored_t = torch.from_numpy(scored_np).to(device)
        share = self.ce.flow / self.ce.flow[:, scored_t].mean(dim=1, keepdim=True).clamp(min=1e-9)

        # Full-graph indexing before patch extraction: the all-True mask makes `induce`
        # an identity remap, preserving segment indices and edge order.
        node_mask = np.ones(n_full, dtype=bool)
        self.core_idx_np, self.old2new_np, edge_core = induce(self.ce.edge_index.cpu().numpy(),
                                                              node_mask)
        self.n = int(self.core_idx_np.shape[0])
        self.core_t = torch.from_numpy(self.core_idx_np).to(device)
        base_ei = torch.from_numpy(edge_core).to(device)
        # Turn features align 1:1 with graph_edges.csv rows: node_mask is all-True, so `induce` is an
        # identity remap and preserves edge order. A graph without turn features has edge_attr None;
        # `Pretrainer.setup` raises if the encoder needs them.
        ea = self.ce.data.edge_attr
        if ea is not None and ea.shape[0] != base_ei.shape[1]:
            raise ValueError(f"{city}: {ea.shape[0]} turn-feature rows for {base_ei.shape[1]} turns")
        self.edge_attr = None if ea is None else ea.to(device)
        self.scored = scored_t[self.core_t]
        self.share = share[:, self.core_t]
        if cfg.shuffle_targets:
            self.share = shuffled_share(self.share, scored_t[self.core_t], cfg.seed, city)
        self.log_share = torch.log1p(self.share)
        self.pool_idx = torch.nonzero(self.scored).squeeze(1)
        # constant for the run; counted once to avoid a host sync per step
        self.n_scored = int(self.scored.sum())

        # --- patch pool (syntofi.model.tile_patch) ---
        # Patches are built once. Their tensors stay on CPU and move per step unless
        # --cache-patches caches the fixed tensors on the training device.
        if self.core_idx_np.shape[0] != n_full:
            raise ValueError(f"{city}: tile scope assumes the identity node map")
        lon, lat = load_node_lonlat(city, cfg.cities_dir)
        # layers/hidden are passed only when gradient checkpointing is on; otherwise every patch's
        # needs_checkpoint stays False.
        ckpt_kw = (dict(layers=cfg.num_layers, hidden=cfg.hidden_dim,
                        ckpt_budget_gib=cfg.ckpt_budget_gib) if cfg.grad_checkpoint else {})
        # the fixed disjoint tiles serve training and evaluation alike, so every scored segment is
        # graded once
        self.patches_eval = [self._to_device(p) for p in build_patch_pool(
            city=city, split=self.split, lon=lon, lat=lat, edge_index_np=base_ei.cpu().numpy(),
            scored_np=scored_np, tile_km=cfg.tile_km, margin_km=cfg.tile_margin_km,
            min_scored=cfg.patch_min_scored, **ckpt_kw)]
        self.patches_train = self.patches_eval

    def _to_device(self, patch) -> dict:
        """Patch → the tensors the forward needs. Index tensors stay on CPU (moved per step);
        turn features are sliced with the patch's `edge_keep` so they stay aligned."""
        ei = torch.from_numpy(patch.edge_index)
        ea = None
        if self.edge_attr is not None:
            ea = self.edge_attr.cpu()[torch.from_numpy(patch.edge_keep)]
        return {"node_idx": torch.from_numpy(patch.node_idx),
                "edge_index": ei, "edge_attr": ea,
                "scored_local": torch.from_numpy(patch.scored_local),
                "tile_id": patch.tile_id, "n": int(patch.node_idx.shape[0]),
                "grad_checkpoint": bool(patch.needs_checkpoint)}

    def patch_input(self, x_core: torch.Tensor, ep: int, nodes: torch.Tensor,
                    revealed_full: torch.Tensor) -> torch.Tensor:
        """Model input on a patch's nodes: the five node features, log1p(revealed share), revealed flag.

        `revealed_full` is a city-wide mask (training: drawn over all scored tiles; evaluation: the
        stored sets over the whole domain), intersected here with the patch, so a revealed segment in
        the halo outside the scored tile still informs it."""
        rev = revealed_full[nodes].float()
        return torch.cat([x_core[nodes], (self.log_share[ep][nodes] * rev)[:, None], rev[:, None]],
                         dim=1)


def _require_paper_arch(arch: dict) -> None:
    """Refuse a checkpoint whose architecture options this code does not build (it would rebuild a
    different network). Checkpoints written by this code store these keys at these values."""
    fixed = {"edge_mode": "dirbidir", "junction_features": False, "rwse": False,
               "global_tokens": 0}
    bad = {k: arch[k] for k, v in fixed.items() if k in arch and arch[k] != v}
    if bad:
        raise ValueError(f"checkpoint arch uses options this code does not build: {bad}")


class Pretrainer:
    # The error `_eval_city` returns, i.e. what the learning curve's `val_nmae` holds. A subclass that
    # scores differently must override it, so that curves on different metrics are never compared.
    CURVE_METRIC = "share_nmae"

    def __init__(self, cfg: PretrainConfig, cities: list[str],
                 model_kind: str = "gnn", val_cities: list[str] | None = None,
                 cache_patches: bool = False):
        """`val_cities` are for evaluation only (`setup_for_eval`). Training validates on every training
        city's own held-out demand scenarios: new demand on a seen road network, as when a city
        fine-tunes on its own detectors."""
        self.cache_patches = cache_patches
        self.cfg = cfg
        self.cities = list(cities)
        self.val_cities = list(val_cities or [])
        self.model_kind = model_kind
        self.device = torch.device(cfg.device)

    def setup(self) -> None:
        cfg = self.cfg
        if self.val_cities:
            raise ValueError("val_cities are eval-only (setup_for_eval); training validates on the "
                             "training cities' own held-out demand scenarios")
        torch.manual_seed(cfg.seed)     # seeds torch's initialisation and dropout; numpy alone does not
        ucfg = ModelConfig(workspace=cfg.workspace)
        self.ctx = {c: _CityCtx(c, cfg, ucfg, self.device) for c in self.cities}
        norm = FeatureNormalizer(ucfg)
        norm.fit([self.ctx[c].ce.data for c in self.cities])     # one fit over the training cities
        # stored with the prior, so any later evaluation scales inputs exactly as in training
        self.normalizer = norm
        self.x_core = {}
        for c in self.cities:
            norm.transform(self.ctx[c].ce.data)
            # node features in the model's node order (same nodes the ctx masks use)
            self.x_core[c] = self.ctx[c].ce.data.x.to(self.device)[self.ctx[c].core_t]

        enc = resolve_encoder(cfg.encoder, cfg.edge_mode)
        # The convolution class declares whether it needs turn features.
        needs_turn = bool(getattr(_CONV[enc], "NEEDS_EDGE_DIM", False))
        edge_dim = 0
        if needs_turn:
            missing = [c for c in self.cities if self.ctx[c].edge_attr is None]
            if missing:
                raise ValueError(f"encoder {enc!r} needs turn features but these cities have none: "
                                 f"{missing}")
            widths = {int(self.ctx[c].edge_attr.shape[1]) for c in self.cities}
            if len(widths) != 1:
                raise ValueError(f"turn-feature width differs across cities: {widths}")
            edge_dim = widths.pop()
            logger.info("turn-conditioned encoder: edge_dim=%d turn features per turn", edge_dim)
        self.edge_dim = edge_dim
        spec = _EncoderSpec(encoder=enc, edge_dim=edge_dim,
                            input_dim=ucfg.input_dim + N_REVEAL_CHANNELS,
                            hidden_dim=cfg.hidden_dim, num_layers=cfg.num_layers,
                            embed_dim=cfg.embed_dim, dropout=cfg.dropout, norm=cfg.encoder_norm,
                            attn_heads=cfg.attn_heads,
                            head_layers=cfg.head_layers, head_hidden=cfg.head_hidden,
                            grad_checkpoint=cfg.grad_checkpoint, residual=cfg.residual)
        if self.model_kind == "gnn":
            self.model = FlowModel(spec).to(self.device)
        elif self.model_kind == "mlp":
            self.model = MLPBaseline(spec.input_dim, cfg.hidden_dim, cfg.dropout,
                                     n_layers=cfg.num_layers).to(self.device)
        else:
            raise ValueError(f"unknown model_kind {self.model_kind!r}")
        if self.cache_patches:
            self._cache_patches_on_device()
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.impute_lr,
                                     weight_decay=cfg.impute_weight_decay)
        self.sched = make_lr_scheduler(self.opt, cfg.lr_schedule, cfg.impute_steps, cfg.impute_lr)
        # Every (city, tile) window is one entry, so a step draws uniformly over windows, not cities:
        # a city with 4 tiles gets a quarter of the steps of a city with 16.
        self._windows = [(c, j) for c in self.cities
                         for j in range(len(self.ctx[c].patches_train))]
        logger.info("training windows: %d over %d cities (%.1f per city; min %d, max %d)",
                    len(self._windows), len(self.cities), len(self._windows) / len(self.cities),
                    min(len(self.ctx[c].patches_train) for c in self.cities),
                    max(len(self.ctx[c].patches_train) for c in self.cities))
        for c in self.cities:
            ctx = self.ctx[c]
            logger.info("%s: scored %d, windows %d, pool %d, train eps %s",
                        c, int(ctx.scored.sum()), len(ctx.patches_train),
                        ctx.pool_idx.numel(), ctx.train_eps)

    def _cache_patches_on_device(self) -> None:
        """Move the fixed patch tensors to the GPU once, so the per-step `.to(device)` is a no-op.
        Same numbers, less copying. patches_train is patches_eval, so this moves both."""
        moved = 0
        for ctx in self.ctx.values():
            for p in ctx.patches_eval:
                for k in ("node_idx", "edge_index", "edge_attr", "scored_local"):
                    if p[k] is not None:
                        p[k] = p[k].to(self.device, non_blocking=True)
                moved += 1
        logger.info("cached %d patch dicts on %s (per-step host->device copy removed)",
                    moved, self.device)

    def setup_for_eval(self, ckpt: dict) -> None:
        """Evaluation-only setup: build the val-city contexts, rebuild the model from `ckpt`'s
        architecture and apply the prior's own input normalization (`ckpt["norm_stats"]`), so inputs
        are scaled as in training. Cities and splits come from `self.cfg` (the target roster). Nothing
        here trains.
        """
        from syntofi.features.normalization import NormStats

        cfg, arch = self.cfg, ckpt["arch"]
        if "norm_stats" not in ckpt:
            raise ValueError("checkpoint has no norm_stats; evaluation cannot reproduce its "
                             "input scaling")
        _require_paper_arch(arch)
        ucfg = ModelConfig(workspace=cfg.workspace)
        self.ctx = {c: _CityCtx(c, cfg, ucfg, self.device) for c in self.val_cities}
        ns = ckpt["norm_stats"]
        norm = FeatureNormalizer(ucfg, NormStats(mean=ns["mean"], std=ns["std"]))
        self.x_core = {}
        for c in self.val_cities:
            norm.transform(self.ctx[c].ce.data)
            self.x_core[c] = self.ctx[c].ce.data.x.to(self.device)[self.ctx[c].core_t]

        enc = resolve_encoder(arch["encoder"], arch["edge_mode"])
        self.edge_dim = arch["edge_dim"]
        spec = _EncoderSpec(encoder=enc, edge_dim=arch["edge_dim"],
                            input_dim=ucfg.input_dim + N_REVEAL_CHANNELS,
                            hidden_dim=arch["hidden_dim"], num_layers=arch["num_layers"],
                            embed_dim=arch["embed_dim"], dropout=arch["dropout"],
                            norm=cfg.encoder_norm, attn_heads=arch["attn_heads"],
                            head_layers=arch["head_layers"], head_hidden=arch["head_hidden"],
                            residual=arch.get("residual", False))
        self.model = FlowModel(spec).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    def _forward_patch(self, ctx: _CityCtx, ep: int, patch: dict,
                       revealed_full: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward one patch. Returns (pred over patch nodes, the patch's node index on device)."""
        nodes = patch["node_idx"].to(self.device, non_blocking=True)
        ei = patch["edge_index"].to(self.device, non_blocking=True)
        ea = None if patch["edge_attr"] is None else patch["edge_attr"].to(self.device,
                                                                           non_blocking=True)
        raw = self.model(ctx.patch_input(self.x_core[ctx.city], ep, nodes, revealed_full), ei, ea,
                        grad_checkpoint=patch["grad_checkpoint"])
        return torch.nn.functional.softplus(raw), nodes

    def _draw_reveals(self, ctx: _CityCtx, rng: np.random.Generator) -> torch.Tensor:
        """City-wide reveal mask at a log-uniform fraction."""
        frac = float(np.exp(rng.uniform(*np.log(self.cfg.reveal_frac_range))))
        n_rev = min(ctx.pool_idx.numel() - 1,
                    max(1, int(round(frac * ctx.n_scored))))
        # sliced on the host before the device copy — same draw, same segments, smaller transfer
        perm = torch.from_numpy(rng.permutation(ctx.pool_idx.numel())[:n_rev]).to(self.device)
        revealed = torch.zeros(ctx.n, dtype=torch.bool, device=self.device)
        revealed[ctx.pool_idx[perm]] = True
        return revealed

    def _step(self, rng: np.random.Generator) -> torch.Tensor:
        city, window = self._windows[int(rng.integers(len(self._windows)))]
        ctx = self.ctx[city]
        ep = int(rng.choice(ctx.train_eps))
        revealed = self._draw_reveals(ctx, rng)
        patch = ctx.patches_train[window]
        pred, nodes = self._forward_patch(ctx, ep, patch, revealed)
        m = (patch["scored_local"].to(self.device, non_blocking=True)
             & ~revealed[nodes])
        if not bool(m.any()):
            # Every scored segment of the patch is revealed; raise rather than return a zero loss
            # that would look like a converged step.
            raise RuntimeError(
                f"{ctx.city} tile {patch['tile_id']}: all {int(patch['scored_local'].sum())} "
                f"scored segments revealed — reveal_frac_range or the patch pool is wrong")
        loss = torch.mean(torch.abs(pred[m] - ctx.share[ep][nodes][m]))
        loss.backward()
        # device scalar; read on the host only at validation
        return loss.detach()

    @torch.no_grad()
    def _eval_city(self, city: str, episodes: list[int]) -> tuple[float, list[dict]]:
        """share-nMAE over the validation/test demand scenarios `episodes` at their stored reveal sets."""
        ctx = self.ctx[city]
        self.model.eval()
        units = []
        for ep in episodes:
            for k in ctx.split["eval_ks"]:
                rev = map_to_subgraph(reveal_set(ctx.split, ep, k), ctx.old2new_np)
                revealed = torch.zeros(ctx.n, dtype=torch.bool, device=self.device)
                revealed[torch.from_numpy(rev).to(self.device)] = True
                for tile_id, y, p in self._predict_per_tile(ctx, ep, revealed):
                    units.append({"city": city, "tile": tile_id, "episode": ep, "k": k,
                                  "share_nmae": share_nmae(y, p)})
        self.model.train()
        return float(np.mean([u["share_nmae"] for u in units])), units

    def _arch(self) -> dict:
        """What a loader needs to rebuild this model; used by every save.

        `junction_features`, `rwse`, `global_tokens`, `global_every` and `init_from` are fixed
        constants, so every checkpoint has the same key set."""
        return {"model_kind": self.model_kind, "encoder": self.cfg.encoder,
                "attn_heads": self.cfg.attn_heads, "hidden_dim": self.cfg.hidden_dim,
                "num_layers": self.cfg.num_layers, "embed_dim": self.cfg.embed_dim,
                "dropout": self.cfg.dropout, "edge_mode": self.cfg.edge_mode,
                "head_layers": self.cfg.head_layers, "head_hidden": self.cfg.head_hidden,
                "edge_dim": self.edge_dim, "junction_features": False,
                "residual": self.cfg.residual, "rwse": False,
                "global_tokens": 0, "global_every": 5, "init_from": None}

    def _norm_stats(self) -> dict:
        """The prior's input-feature standardization (mean, std), stored so any evaluation scales
        inputs exactly as in training."""
        s = self.normalizer.stats
        return {"mean": s.mean, "std": s.std, "cols": self.normalizer.cols}

    def _archive_checkpoint(self, step_name: str | None, step: int, val: float) -> None:
        """Save the weights at this step, so that a later evaluation can choose the step budget on a
        metric too expensive to compute inside the training loop.
        """
        if step_name is None:
            return                                   # an unnamed run (test) saves nothing
        out = self.cfg.out_dir / "archive"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{step_name}_step{step}.pt"
        torch.save({"state_dict": {k: v.cpu() for k, v in self.model.state_dict().items()},
                    "arch": self._arch(), "norm_stats": self._norm_stats(),
                    "train_city": "+".join(self.cities),
                    "cities": self.cities, "val_cities": self.val_cities, "step": step,
                    "best_val_share_nmae": val}, path)
        self.archived.append({"step": step, "val_share_nmae": val, "path": str(path)})
        logger.info("archived step %d (held-out val %.4f) → %s", step, val, path)

    @torch.no_grad()
    def _eval_val_cities(self) -> float:
        """The selection metric: unweighted mean share-nMAE over every tile of every training city's
        held-out validation scenarios.

        Each tile counts once, not each city, matching how training steps draw (city, tile) windows;
        a city with 16 tiles weighs four times one with 4.
        """
        missing = [c for c in self.cities if not self.ctx[c].split["val_episodes"]]
        if missing:
            raise RuntimeError("these cities have no held-out val_episodes in their split (build "
                               f"it with pretrain_split --n-val-episodes N): {missing[:5]}")
        units = [u for c in self.cities
                 for u in self._eval_city(c, self.ctx[c].split["val_episodes"])[1]]
        return float(np.mean([u["share_nmae"] for u in units]))

    @torch.no_grad()
    def _predict_per_tile(self, ctx: _CityCtx, ep: int, revealed: torch.Tensor
                          ) -> list[tuple[int, np.ndarray, np.ndarray]]:
        """(tile_id, y_true, y_pred) per scored tile, the unit the selection metric averages over."""
        out = []
        for patch in ctx.patches_eval:
            pred, nodes = self._forward_patch(ctx, ep, patch, revealed)
            m = patch["scored_local"].to(self.device) & ~revealed[nodes]
            if not bool(m.any()):
                continue                      # this tile is fully revealed at this k; nothing to grade
            out.append((int(patch["tile_id"]), ctx.share[ep][nodes[m]].cpu().numpy(),
                        pred[m].cpu().numpy()))
        if not out:
            raise RuntimeError(f"{ctx.city} ep {ep}: no scored segment left unrevealed in any tile")
        return out

    def _resume_fingerprint(self) -> str:
        """What a snapshot must match before it may be loaded back.

        Hashes the whole config, the cities and the git commit, so a resumed run can never continue
        with different settings or different code.
        """
        payload = {"cfg": asdict(self.cfg), "cities": self.cities, "commit": git_commit()}
        # cache_patches is not in the fingerprint: it gives identical numbers either way.
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def _save_resume(self, path: Path, step: int, rng, rec, best: float, best_step: int | None,
                     best_state: dict | None, waited: int) -> None:
        """Snapshot everything the loop needs to continue as if it had never stopped."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "fingerprint": self._resume_fingerprint(),
            "step": step, "best": best, "best_step": best_step, "waited": waited,
            "best_state": best_state,
            "model": self.model.state_dict(),
            "opt": self.opt.state_dict(),
            "sched": self.sched.state_dict(),
            "np_rng": rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "curve": rec.points,
        }
        # write then rename (atomic), so a kill mid-write leaves the previous snapshot intact
        tmp = path.with_suffix(".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)

    def _load_resume(self, path: Path, rng, rec
                     ) -> tuple[int, float, int | None, dict | None, int]:
        """Restore a snapshot: (last completed step, best, best_step, best_state, waited)."""
        snap = torch.load(path, map_location=self.device, weights_only=False)
        found = snap["fingerprint"]
        want = self._resume_fingerprint()
        if found != want:
            raise ValueError(
                f"resume snapshot {path} was written by a DIFFERENT configuration or a different "
                f"commit (fingerprint {found}, this run {want} at commit {git_commit()}). "
                f"Continuing would splice two hyperparameter settings — or two codebases — into "
                f"one training run. Check out the commit the run started at, or use a new "
                f"--step-name, or delete the snapshot to start over.")
        self.model.load_state_dict(snap["model"])
        self.opt.load_state_dict(snap["opt"])
        self.sched.load_state_dict(snap["sched"])
        rng.bit_generator.state = snap["np_rng"]
        torch.set_rng_state(snap["torch_rng"].cpu())
        if snap["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in snap["cuda_rng"]])
        rec.points = snap["curve"]
        logger.info("resumed %s at step %d (best dev val %.4f)", path, snap["step"], snap["best"])
        return snap["step"], snap["best"], snap["best_step"], snap["best_state"], snap["waited"]

    def train(self, step_name: str | None = None) -> None:
        cfg = self.cfg
        rng = np.random.default_rng([cfg.seed, 61])
        best, best_step, best_state, waited = float("inf"), None, None, 0
        self.stopped_at_step = cfg.impute_steps      # overwritten if early stopping fires
        archive_steps = archive_grid(cfg.impute_steps, cfg.val_every, cfg.archive_checkpoints)
        self.archived: list[dict] = []
        if archive_steps:
            logger.info("archiving %d intermediate checkpoints at steps %s",
                        len(archive_steps), sorted(archive_steps))
        rec = CurveRecorder(
            None if step_name is None else self.cfg.out_dir / "curves" / f"{step_name}.jsonl",
            meta={"trainer": type(self).__name__, "cities": self.cities,
                  "val_cities": self.val_cities,
                  "seed": cfg.seed, "encoder": cfg.encoder, "steps": cfg.impute_steps},
            metric=self.CURVE_METRIC)
        # Resume: a long run may be stopped by a job time limit and continue from its last snapshot.
        # Keyed on step_name, which names the run's artifacts; an unnamed run (test) does not snapshot.
        resume_path = (None if step_name is None else
                       cfg.out_dir / "resume" / f"{step_name}.pt")
        done_step = 0
        if resume_path is not None and resume_path.is_file():
            done_step, best, best_step, best_state, waited = self._load_resume(
                resume_path, rng, rec)
        last_snap = time.monotonic()
        for step in range(done_step + 1, cfg.impute_steps + 1):
            self.opt.zero_grad()
            loss = self._step(rng)
            if cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
            self.opt.step()
            self.sched.step()
            rec.observe(loss)
            if step % cfg.val_every == 0:
                val = self._eval_val_cities()
                rec.log(rec.checkpoint(step, val_nmae=val), label="val_cities")
                if step in archive_steps:
                    self._archive_checkpoint(step_name, step, val)
                if val < best - cfg.val_min_delta:
                    best, best_step, waited = val, step, 0
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in self.model.state_dict().items()}
                else:
                    waited += 1
                    # patience 0 = run the full budget. If validation noise exceeds the stopping bar,
                    # early stopping cannot tell convergence from an unlucky streak, so runs to be
                    # compared should all run to the same step.
                    if cfg.patience > 0 and waited >= cfg.patience:
                        logger.info("early stop at step %d: %d val rounds (%d steps) without a "
                                    "%.4f improvement; best held-out val %.4f",
                                    step, waited, waited * cfg.val_every, cfg.val_min_delta, best)
                        self.stopped_at_step = step
                        break
                if resume_path is not None and time.monotonic() - last_snap >= RESUME_EVERY_SECONDS:
                    self._save_resume(resume_path, step, rng, rec, best, best_step, best_state,
                                      waited)
                    last_snap = time.monotonic()
        # The run returns the state with the best validation score, and `selected_step` names it.
        self.selected_step = self.stopped_at_step
        if best_state is not None:
            # selected_step names the restored state, not the step at which training stopped
            self.model.load_state_dict(best_state)
            self.selected_step = best_step
        self.best_val = best
        self.curve = rec.points
        # The run finished: delete the snapshot so it can never resume a complete run.
        if resume_path is not None:
            resume_path.unlink(missing_ok=True)

    def _require_roster_cities(self) -> None:
        """Raise unless every city is in `cfg.roster` and has its synthetic bank on disk."""
        roster = set(pretraining(self.cfg.roster))
        outside = sorted(c for c in self.cities + self.val_cities if c not in roster)
        if outside:
            raise ValueError(f"{outside} not in pretraining roster {self.cfg.roster!r} (configs/rosters.json)")
        sim = self.cfg.sim_config()
        missing = [str(sim.city_sim_dir(c)) for c in self.cities + self.val_cities if not sim.city_sim_dir(c).is_dir()]
        if missing:
            raise FileNotFoundError(f"synthetic bank directories missing: {missing}")

    def run(self, step_name: str) -> dict:
        self._require_roster_cities()
        self.setup()
        self.train(step_name)   # step_name → the live curve sidecar
        # Record the units the selection metric scored: every training city's held-out validation scenarios.
        val_units = []
        for c in self.cities:
            _, units = self._eval_city(c, self.ctx[c].split["val_episodes"])
            val_units.extend(units)
        # Peak GPU memory, recorded to tell whether a run needs --grad-checkpoint.
        peak_gib = (torch.cuda.max_memory_allocated() / 2**30
                    if self.device.type == "cuda" else None)
        if peak_gib is not None:
            logger.info("peak VRAM %.2f GiB (grad_checkpoint=%s)", peak_gib, self.cfg.grad_checkpoint)
        report = {"cities": self.cities, "val_cities": self.val_cities,
                  "seed": self.cfg.seed, "commit": git_commit(), "roster": self.cfg.roster,
                  "peak_vram_gib": peak_gib, "grad_checkpoint": self.cfg.grad_checkpoint,
                  "model": self.model_kind, "best_heldout_val_share_nmae": self.best_val,
                  "stopped_at_step": self.stopped_at_step, "steps_requested": self.cfg.impute_steps,
                  "lr": self.cfg.impute_lr, "lr_schedule": self.cfg.lr_schedule,
                  "shuffle_targets": self.cfg.shuffle_targets,
                  # which rule picked the returned weights, and which step they came from
                  "select_on": "val", "selected_step": self.selected_step,
                  "archived_checkpoints": self.archived,
                  "curve": self.curve, "curve_metric": self.CURVE_METRIC,
                  "val_units": val_units, "provenance": provenance()}
        self.cfg.out_dir.mkdir(parents=True, exist_ok=True)
        (self.cfg.out_dir / f"{step_name}.json").write_text(
            json.dumps(report, indent=2))
        ckpt_path = self.cfg.out_dir / f"{step_name}.pt"
        torch.save({"state_dict": {k: v.cpu() for k, v in self.model.state_dict().items()},
                    "arch": self._arch(), "norm_stats": self._norm_stats(),
                    "train_city": "+".join(self.cities), "cities": self.cities,
                    "selected_step": self.selected_step,
                    "best_val_share_nmae": self.best_val}, ckpt_path)
        logger.info("checkpoint → %s", ckpt_path)
        return report


if __name__ == "__main__":
    from syntofi.utils.logging_utils import setup_logging

    setup_logging("pretrain")
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities", nargs="+", required=True)
    ap.add_argument("--model", default="gnn", choices=("gnn", "mlp"))
    ap.add_argument("--device", default="auto", choices=DEVICES)
    ap.add_argument("--cache-patches", action="store_true",
                    help="move the fixed patch tensors (node/edge index, turn features, scored mask) "
                         "to the GPU once at setup instead of copying them every step. Same numbers, "
                         "faster; uses more GPU memory.")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--patience", type=int, default=PRETRAIN_PATIENCE,
                    help=f"val rounds without improvement before stopping "
                         f"(default {PRETRAIN_PATIENCE} x --val-every steps). "
                         f"0 disables early stopping and runs the full --steps budget")
    ap.add_argument("--val-every", type=int, default=PRETRAIN_VAL_EVERY,
                    help=f"steps between held-out val evaluations (default {PRETRAIN_VAL_EVERY})")
    ap.add_argument("--archive-checkpoints", type=int, default=None,
                    help="intermediate checkpoints to save, log-spaced over the step budget "
                         "(default 8, 0 = none), so the step budget can be selected afterwards")
    ap.add_argument("--roster", required=True,
                    help="pretraining roster name (configs/rosters.json); every --cities entry must be in "
                         "it, and the splits are read from data/priors/splits/<roster>/")
    ap.add_argument("--residual", action="store_true",
                    help="add a skip connection around every width-preserving encoder layer "
                         "(all but the first and last). Adds no parameters")
    ap.add_argument("--step-name", default="pretrain")
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--encoder", default=None, choices=("sage", "gat", "flowsplit_turn"),
                    help="convolution: sage → dirsage, gat → dirgatv2 (turn features); "
                         "flowsplit_turn = TurnGNN (turn split from turn features)")
    ap.add_argument("--attn-heads", type=int, default=None,
                    help="attention heads (gat, flowsplit_turn; averaged)")
    ap.add_argument("--hidden", type=int, default=None)
    ap.add_argument("--head-layers", type=int, default=None,
                    help="hidden blocks in the MLP head after the encoder")
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--reveal-range", nargs=2, type=float, default=None, metavar=("LO", "HI"),
                    help="training reveal-fraction range (default 0.01 0.20)")
    ap.add_argument("--shuffle-targets", action="store_true",
                    help="control (syntofi_shuffled): permute each demand scenario's flow over the scored segments")
    ap.add_argument("--grad-checkpoint", action="store_true",
                    help="enable gradient checkpointing (identical gradients, more compute, much "
                         "less GPU memory) for each patch whose predicted memory exceeds "
                         "PretrainConfig.ckpt_budget_gib. Without this flag no patch is checkpointed.")
    ap.add_argument("--patch-km", type=float, default=None,
                    help="scored tile side in km (overrides the split geometry; the scored set "
                         "stays the split's)")
    ap.add_argument("--halo-km", type=float, default=None, help="halo width in km")
    # Single-choice flags: each names the setting used, and the job lines state it explicitly.
    ap.add_argument("--encoder-norm", default="graph", choices=("graph",),
                    help="inter-layer normalization (GraphNorm)")
    ap.add_argument("--edges", default="dirbidir", choices=("dirbidir",),
                    help="both directions, separate up/down weights")
    ap.add_argument("--scope", default="tile", choices=("tile",), help="patch training on 20 x 20 km domains")
    ap.add_argument("--patch-mode", default="fixed", choices=("fixed",),
                    help="train on the split's fixed tiles")
    ap.add_argument("--select-on", default="val", choices=("val",),
                    help="return the best validation round")
    ap.add_argument("--val-mode", default="episodes", choices=("episodes",),
                    help="validate every training city on its own held-out demand scenarios")
    args = ap.parse_args()
    over = {"scope": args.scope, "edge_mode": args.edges, "encoder_norm": args.encoder_norm}
    if args.grad_checkpoint: over["grad_checkpoint"] = True
    if args.patch_km is not None: over["tile_km"] = args.patch_km
    if args.halo_km is not None: over["tile_margin_km"] = args.halo_km
    over["device"] = resolve_device(args.device)
    if args.steps is not None: over["impute_steps"] = args.steps
    if args.seed is not None: over["seed"] = args.seed
    if args.patience is not None: over["patience"] = args.patience
    if args.val_every is not None: over["val_every"] = args.val_every
    if args.archive_checkpoints is not None: over["archive_checkpoints"] = args.archive_checkpoints
    if args.residual: over["residual"] = True
    if args.layers is not None: over["num_layers"] = args.layers
    if args.encoder: over["encoder"] = args.encoder
    if args.attn_heads is not None: over["attn_heads"] = args.attn_heads
    if args.hidden is not None: over["hidden_dim"] = args.hidden
    if args.head_layers is not None: over["head_layers"] = args.head_layers
    if args.dropout is not None: over["dropout"] = args.dropout
    if args.lr is not None: over["impute_lr"] = args.lr
    if args.reveal_range is not None: over["reveal_frac_range"] = tuple(args.reveal_range)
    if args.shuffle_targets: over["shuffle_targets"] = True
    over["roster"] = args.roster
    Pretrainer(PretrainConfig(**over), cities=args.cities, model_kind=args.model,
                           cache_patches=args.cache_patches).run(step_name=args.step_name)
