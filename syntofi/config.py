"""Typed settings for the graph representation, the synthetic-flow generator and pretraining.

- ``ModelConfig``: the road-class vocabulary and the five node features shared by every city.
- ``SimConfig``: the synthetic-flow generator (H3 zones, random gravity demand, perturbed shortest-path routing).
- ``PretrainConfig``: the pretraining task (reveal some segments' flow shares, predict the rest) and the TurnGNN size.
- Inputs are the OSM graph files ``graph_nodes.csv`` / ``graph_edges.csv`` (``syntofi.graph.from_osm``);
  paths derive from ``workspace`` (the repository root).
"""
from dataclasses import dataclass, field
from pathlib import Path

from syntofi.utils.rosters import pretraining


# Fixed map from the 16 OSM highway classes to 6 functional groups, identical for every city.
# An unlisted class maps to "local_other" with a warning.
GROUP_ORDER: tuple[str, ...] = (
    "motorway_trunk", "link_ramp", "primary", "secondary", "tertiary", "local_other",
)
_ROAD_TYPE_GROUPS: dict[str, str] = {
    "motorway": "motorway_trunk", "trunk": "motorway_trunk",
    "motorway_link": "link_ramp", "trunk_link": "link_ramp", "primary_link": "link_ramp",
    "secondary_link": "link_ramp", "tertiary_link": "link_ramp",
    "primary": "primary", "secondary": "secondary", "tertiary": "tertiary",
    "residential": "local_other", "living_street": "local_other", "unclassified": "local_other",
    "road": "local_other", "busway": "local_other", "emergency_bay": "local_other",
}
FALLBACK_GROUP = "local_other"

@dataclass
class ModelConfig:
    """Node-feature spec shared by every city and the graph directory root.

    The network and its optimiser are set by the pretraining command (`syntofi/jobs.py` over the defaults
    in `PretrainConfig`) and by the fine-tuning flags, `FIXED_HP` and `FINETUNE_WEIGHT_DECAY` in
    `syntofi.model.finetune`.
    """

    workspace: Path | None = None

    # --- node features (the five inputs: road class rank, is_link, lanes, speed limit, length) ---
    road_type_groups: dict[str, str] = field(default_factory=lambda: dict(_ROAD_TYPE_GROUPS))
    group_order: tuple[str, ...] = GROUP_ORDER
    numeric_cols: tuple[str, ...] = ("num_lanes", "speed_limit", "length")   # standardized scalar inputs
    speed_to_kmh: float = 3.6                 # graph files store speed in m/s

    def __post_init__(self) -> None:
        if self.workspace is None:
            self.workspace = Path(".")
        self.cities_dir = self.workspace / "data" / "cities"

    def city_dir(self, city: str):
        """This city's graph directory, via the grouped `data/cities` layout (syntofi.utils.city_paths)."""
        from syntofi.utils.city_paths import city_dir
        return city_dir(city, self.cities_dir)

    @property
    def n_binary(self) -> int:
        """Leading UNNORMALIZED columns: road_class_rank and is_link."""
        return 2

    @property
    def input_dim(self) -> int:
        """Five columns: road_class_rank, is_link, num_lanes, speed_limit and length.

        Road rank is ordinal and is_link is binary; both stay unnormalized. The trailing
        three scalars are z-scored with the frozen pretraining statistics.
        """
        return self.n_binary + len(self.numeric_cols)

    @property
    def n_scalar(self) -> int:
        """Number of trailing scalar columns in x (the standardized ones)."""
        return len(self.numeric_cols)


# Per-lane capacity (veh/h) per road group, one table for every city: cap_e = num_lanes_e × cap_per_lane[group].
_CAPACITY_PER_LANE: dict[str, float] = {
    "motorway_trunk": 2000.0,
    "link_ramp": 1500.0,
    "primary": 1400.0,
    "secondary": 1100.0,
    "tertiary": 800.0,
    "local_other": 600.0,
}


@dataclass
class SimConfig:
    """Synthetic-flow generator: H3 zones, random gravity demand, perturbed shortest-path routing.

    The θ ranges define the randomization envelope: each demand scenario draws its demand parameters from them.
    The settings used for the paper are `syntofi.synthetic.build_bank.lean_diverse_config`.
    ``__post_init__`` validates the supported algorithm settings. Fields marked "recorded only"
    or "recorded in the bank fingerprint only" are inert metadata, not validated settings.
    Bank configuration fields remain part of the artifact format.
    """

    workspace: Path | None = None
    seed: int = 42

    # --- zones ---
    zone_size_m: float = 1000.0               # fixed; recorded in the bank fingerprint only
    max_connectors_per_zone: int = 3          # fixed; recorded in the bank fingerprint only

    # --- θ sampling ranges (drawn once per demand scenario) ---
    # Total demand = rate × n_zones; rate log-uniform (veh/h per zone). Routing ignores congestion, so
    # the demand level scales every flow alike and leaves the flow shares unchanged.
    rate_per_zone_range: tuple[float, float] = (300.0, 3000.0)
    # Gravity deterrence via a characteristic trip time τ (minutes), log-uniform; β = 1 / (60 · τ) in s⁻¹.
    # A wide range varies the trip-length distribution across demand scenarios.
    trip_time_min_range: tuple[float, float] = (7.0, 70.0)
    pa_sigma_range: tuple[float, float] = (0.25, 1.0)   # P_i, A_j ~ LogNormal(0, σ) i.i.d.; σ uniform in this range
    pa_flip_prob: float = 0.5                 # chance to swap productions and attractions (morning vs evening pattern)

    # --- assignment (fixed) ---
    # "spt" = stochastic perturbed times: per routing draw, every edge's free-flow time is multiplied by
    #         exp(σ·N(0,1)) and trip endpoints are re-sampled over each H3 cell's edges; flow = mean loading
    #         over n_route_draws draws. No congestion; the noise spreads flow over alternative routes.
    assignment: str = "spt"

    # --- spt routing (H3 zones + travel-time perturbation) ---
    h3_res: int = 8                            # H3 resolution for origin-destination cells (res 8 ≈ 0.74 km²)
    tt_sigma_range: tuple[float, float] = (0.15, 0.6)   # per-scenario σ of log travel-time noise
    n_route_draws: int = 10                    # R: perturbed routing draws averaged per scenario
    endpoints_per_cell: int = 16               # K: endpoint edges sampled per cell per draw
    # --- demand source (fixed) ---
    demand_source: str = "lognormal"           # cell masses: i.i.d. lognormal jitter
    activity_dirichlet_conc: float = 1.5       # fixed; recorded in the bank fingerprint only
    activity_rate_per_zone: float = 1000.0     # fixed; recorded in bank_config.json only
    # Cell P/A masses ∝ Σ num_lanes over the cell's edges × lognormal jitter, so dense cells produce and
    # attract more trips than empty ones (fixed: only True).
    pa_lane_weighting: bool = True
    # Minimum trip length (network distance between zone representatives): closer pairs get zero
    # demand, because a one-junction "trip" is not a route. Must be > 0; applies to cells and gateways.
    min_trip_dist_m: float = 500.0
    # What the minimum-trip filter measures (fixed): segment metres plus the route's turn seconds.
    trip_dist_metric: str = "length_m_plus_turn_s"
    # Gateway ("external station") zones: boundary stubs of the classes in gateway_class_weight become
    # extra zones, so inbound, outbound and through traffic loads the boundary motorways. Per-gateway
    # mass ∝ lanes × class weight × lognormal jitter; total gateway P (and A) = γ × the internal totals,
    # γ log-uniform over gateway_share_range.
    gateway_share_range: tuple[float, float] = (0.15, 0.6)   # γ range: gateway demand relative to internal demand
    gateway_jitter_sigma: float = 0.5          # lognormal spread of per-gateway masses
    gateway_class_weight: dict[str, float] = field(default_factory=lambda: {
        "motorway": 3.0, "trunk": 2.5, "primary": 1.5, "motorway_link": 1.0, "trunk_link": 1.0})
    bank_tag: str | None = "spt"               # bank directory suffix: sim_root/<city>_<bank_tag>
    bank_dirname: str = "bank"                 # bank root directory under data/sim/

    # --- travel-time noise (fixed) ---
    tt_noise_mode: str = "edge"        # noise drawn i.i.d. per road segment
    tt_noise_rho: float = 0.7          # fixed; recorded in the bank fingerprint only

    # --- turn cost (fixed) ---
    # "valhalla" = the Valhalla router's auto-costing table: straight 0.5, slight 0.75, favourable 1.0,
    # favourable-sharp 1.5, unfavourable 2.5, unfavourable-sharp 3.5, reverse 9.5 seconds, where
    # "unfavourable" crosses oncoming traffic. The cost does not depend on volume, so flow stays linear
    # in demand and the flow shares do not depend on the demand scale.
    turn_cost_model: str = "valhalla"
    # Which turn crosses oncoming traffic ("left"/"right"). Required; never guessed, because a wrong side
    # inverts the penalty. Derived per city with `python -m syntofi.graph.driving_side`.
    driving_side: str | None = None
    turn_cost_scale: float = 1.0               # fixed (table as published); recorded in the fingerprint only

    # Trip ends lie only inside the city's `domain_bbox` (qc.json); the 0.5 km ring around it only routes (fixed).
    zone_scope: str = "domain"

    # --- junction cost (fixed: none; the values are recorded in the bank fingerprint only) ---
    junction_cost_model: str | None = None
    signal_penalty_s: float = 15.0             # recorded only
    yield_penalty_s: float = 7.0               # recorded only

    # --- capacity (written per segment) and BPR volume-delay constants (recorded only) ---
    capacity_per_lane: dict[str, float] = field(default_factory=lambda: dict(_CAPACITY_PER_LANE))
    bpr_alpha: float = 0.15                    # recorded only
    bpr_beta: float = 4.0                      # recorded only

    # --- bank of demand scenarios ---
    # The paper uses 25 demand scenarios per city: 20 train, 5 validation, 0 test.
    # `build_bank --episodes` sets the total; pretraining split generation allocates the scenarios.
    n_episodes: int = 25                      # demand scenarios per city; rng seeded with [seed, scenario]
    n_workers: int | None = None              # bank-generation processes; None → cpu_count() - 2
    # Origins routed per batch. Peak RAM per worker ≈ source_chunk × n_nodes × 12 B. Results do not
    # depend on it (up to float summation order); lower it when a worker runs out of memory.
    source_chunk: int = 2048

    def __post_init__(self) -> None:
        fixed = {"assignment": (self.assignment, "spt"),
                   "demand_source": (self.demand_source, "lognormal"),
                   "tt_noise_mode": (self.tt_noise_mode, "edge"),
                   "junction_cost_model": (self.junction_cost_model, None),
                   "turn_cost_model": (self.turn_cost_model, "valhalla"),
                   "turn_cost_scale": (self.turn_cost_scale, 1.0),
                   "zone_scope": (self.zone_scope, "domain"),
                   "trip_dist_metric": (self.trip_dist_metric, "length_m_plus_turn_s"),
                   "pa_lane_weighting": (self.pa_lane_weighting, True)}
        for name, (got, only) in fixed.items():
            if got != only:
                raise ValueError(f"{name}={got!r}: only {only!r} is implemented "
                                 f"(this field is fixed)")
        if self.gateway_share_range is None or self.min_trip_dist_m <= 0:
            raise ValueError("gateways and the minimum-trip filter are always on: "
                             f"gateway_share_range={self.gateway_share_range!r}, "
                             f"min_trip_dist_m={self.min_trip_dist_m!r}")
        if self.workspace is None:
            self.workspace = Path(".")
        self.cities_dir = self.workspace / "data" / "cities"
        self.sim_root = self.workspace / "data" / "sim" / self.bank_dirname

    def city_dir(self, city: str):
        """This city's graph directory, resolved through the grouped `data/cities` layout.

        `syntofi.utils.city_paths` owns the layout; never join `cities_dir / city` directly.
        """
        from syntofi.utils.city_paths import city_dir
        return city_dir(city, self.cities_dir)

    def city_sim_dir(self, city: str) -> Path:
        """One city's bank of demand scenarios and cached zone artifacts."""
        return self.sim_root / (f"{city}_{self.bank_tag}" if self.bank_tag else city)


@dataclass
class PretrainConfig:
    """Pretraining task and TurnGNN size.

    Training reveals flow shares on sampled segments and supervises hidden segments in scored
    tiles. Validation holds out demand scenarios, not a permanent set of segments. Evaluation
    reveal sets are stored and shared by all models. Seven input channels combine five static
    node features with log1p(revealed share) and a reveal flag; generator demand is not an input.

    The values below are defaults, not the paper's settings. The paper's runs set the network and the
    optimiser on the command line (`syntofi/jobs.py`, e.g. `TURN`: 25 layers, width 256), and the
    pretraining table of the paper is written from that command and the checkpoint
    (`syntofi.eval.turngnn_figures`).
    """

    workspace: Path | None = None
    city: str = "madrid_2017sq"
    bank_tag: str | None = "spt"              # bank location data/sim/bank/<city>_spt/, passed to sim_config()
    bank_dirname: str = "bank"
    seed: int = 42
    device: str = "cpu"                       # torch device: "cpu" or "cuda"

    # --- splits (built once by syntofi.model.pretrain_split and stored; the paper uses 5 / 0) ---
    n_val_episodes: int = 1                    # demand scenarios before the test ones → validation
    n_test_episodes: int = 2                   # last demand scenarios → test
    # Pretraining city roster (configs/rosters.json "pretraining"); splits live in data/priors/splits/<roster>/.
    roster: str = "syntofi"
    eval_ks: tuple[float, ...] = (0.01, 0.02, 0.05, 0.10)   # evaluated reveal fractions (of the revealable domain population)

    # --- training: each step draws a training scenario and a log-uniform reveal fraction, reveals that
    # share of the city's scored segments, and takes an L1 loss on the flow shares of the hidden ones. ---
    reveal_frac_range: tuple[float, float] = (0.01, 0.20)
    # Control for the syntofi_shuffled variant: permute each scenario's flows across the scored segments
    # once at load, so inputs and targets agree but carry no relation to the road network.
    shuffle_targets: bool = False

    # Shares are of total cross-section flow, which is conserved and smooth along a corridor, so message
    # passing propagates it well. The only value; validated in __post_init__.
    target_space: str = "total"

    # --- model (GNNEncoder from syntofi.model.encoder) ---
    encoder: str = "sage"                      # sage | gat | flowsplit_turn (TurnGNN)
    attn_heads: int = 1                        # attention heads (gat, flowsplit_turn), averaged
    hidden_dim: int = 128                      # width of the message-passing layers
    num_layers: int = 15                       # message-passing layers (graph hops)
    embed_dim: int = 128                       # width of the node embedding fed to the head
    dropout: float = 0.1
    encoder_norm: str = "graph"                # GraphNorm, so the encoder transfers across cities
    # Skip connection around every width-preserving layer; adds no parameters, so checkpoints load either way.
    residual: bool = False
    edge_dim: int = 0                          # not read: training takes the width from the turn features, evaluation from the checkpoint
    head_layers: int = 1                       # hidden blocks of the MLP head after the encoder
    head_hidden: int = 128                     # width of those blocks

    # --- training (the head outputs softplus(raw) = the flow share of each segment) ---
    impute_steps: int = 20000                  # optimisation steps
    impute_lr: float = 1e-3                    # peak learning rate
    lr_schedule: str = "cosine"               # learning-rate schedule (syntofi.model.lr_schedule)
    impute_weight_decay: float = 5e-4          # L2 penalty on the weights
    grad_clip: float = 1.0                     # max gradient norm; bounds the update from large gradients
    # Gradient checkpointing: recompute each layer in the backward pass instead of storing its
    # activations (much less GPU memory for more compute, same numbers). Per-turn message
    # tensors dominate memory. For tiles, each patch's peak is predicted from its turn count
    # (syntofi.model.tile_patch.predict_no_ckpt_gib) and checkpointing applies only above `ckpt_budget_gib`.
    # False switches it off for every patch.
    grad_checkpoint: bool = False
    ckpt_budget_gib: float = 12.0               # predicted GiB above which a patch is checkpointed
    val_every: int = 1000                      # steps between validations
    patience: int = 8                          # validations without improvement before early stopping
    #: Minimum improvement in validation share-nMAE that resets the patience counter; set above
    #: run-to-run noise so that jitter does not keep training alive.
    val_min_delta: float = 0.002
    #: Intermediate checkpoints a multi-city run saves, log-spaced over its step budget (0 = none), so the
    #: step budget can be selected afterwards on validation data.
    archive_checkpoints: int = 8

    # --- scope: which segments the model sees, reveals, supervises and scores ---
    # "tile": the graph is a 20 × 20 km domain; scored segments lie in a grid of disjoint `tile_km`
    # tiles inset by `tile_margin_km` from the domain edge. The margin carries synthetic flow but is
    # never scored: it keeps scoring away from the gateways, whose flow is least realistic, and it
    # covers the receptive field of the message-passing layers. At evaluation, margin segments may be
    # revealed, since real detectors also sit outside the area being estimated; training reveals only
    # scored segments.
    scope: str = "tile"                        # the only scope; splits use <roster>/<city>.json
    # --- tile geometry ---
    tile_km: float = 4.0                       # side of one scored tile
    tile_margin_km: float = 2.0                # inset from the domain edge = halo + cordon stand-off
    # Tiles with fewer scored segments than this are dropped (0 = keep every tile); a small city
    # contributes fewer tiles rather than tiles padded with rural road.
    tile_min_segments: int = 0
    # --- patch training (syntofi.model.tile_patch) ---
    # Each training step runs on one patch = a scored tile plus a `tile_margin_km` halo, never on a
    # whole 400 km² city. A step draws a (city, tile) window uniformly, so every tile gets the same
    # weight whatever its city's size. `--steps` is the total sampled-window update budget.
    patch_min_scored: int = 50                 # drop a patch with fewer supervisable segments
    edge_mode: str = "dirbidir"                # messages flow both ways along each turn, with separate
                                               # weights for upstream and downstream neighbours

    def __post_init__(self) -> None:
        if self.workspace is None:
            self.workspace = Path(".")
        if self.scope != "tile":
            raise ValueError(f"unknown scope {self.scope!r} — only 'tile'")
        if self.tile_km <= 0 or self.tile_margin_km < 0:
            raise ValueError(f"tile_km must be > 0 and tile_margin_km >= 0, got "
                             f"{self.tile_km} / {self.tile_margin_km}")
        if self.tile_min_segments < 0:
            raise ValueError(f"tile_min_segments must be >= 0, got {self.tile_min_segments}")
        if self.edge_mode != "dirbidir":
            raise ValueError(f"unknown edge_mode {self.edge_mode!r} — only 'dirbidir'")
        # Labels are cross-section totals, so total-flow shares are the only target.
        if self.target_space != "total":
            raise ValueError(f"target_space must be 'total', got {self.target_space!r} — labels are "
                             "cross-section totals")
        self.cities_dir = self.workspace / "data" / "cities"
        self.out_dir = self.workspace / "data" / "priors"
        pretraining(self.roster)               # raises on an unknown roster name
        self.splits_dir = self.out_dir / "splits" / self.roster
        if self.encoder_norm != "graph":
            raise ValueError(f"encoder_norm {self.encoder_norm!r}: only 'graph' is implemented")

    def city_dir(self, city: str):
        """This city's graph directory, via the grouped `data/cities` layout (syntofi.utils.city_paths)."""
        from syntofi.utils.city_paths import city_dir
        return city_dir(city, self.cities_dir)

    def sim_config(self) -> "SimConfig":
        """The matching SimConfig view (bank location)."""
        return SimConfig(workspace=self.workspace, seed=self.seed, bank_tag=self.bank_tag,
                         bank_dirname=self.bank_dirname)
