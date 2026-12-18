"""The paper's job lines (`syntofi.jobs`): a done marker, then the command that writes it."""
from syntofi import jobs as pl


def test_utd19_line_is_the_registered_command():
    job = pl.line("speyer_2016_core", *pl.ARMS[1][6])
    done, cmd = job.split(" ", 1)
    assert done == "data/runs/p1/speyer_2016_core/preds_syntofi.parquet"
    assert cmd.startswith(pl.PY) and "--steps 12000 --val-every 250 --patience 8" in cmd
    assert cmd.endswith("--device auto --preds-dir data/runs/p1/speyer_2016_core")


def test_zero_shot_lines_train_nothing():
    assert "--steps 0" in pl.line("speyer_2016_core", *pl.ARMS[1][5]) and "--val-every" not in pl.line(
        "speyer_2016_core", *pl.ARMS[1][5])


def test_rescore_loads_weights_only_for_trained_arms():
    trained, nulls = pl.line("speyer_2016_core", *pl.ARMS[1][6]), pl.line("speyer_2016_core", *pl.ARMS[1][0])
    assert pl.rescore(trained).endswith("--full-reveal --from-weights data/runs/p1/speyer_2016_core")
    assert pl.rescore(nulls).endswith("--full-reveal")
    assert "--preds-dir data/runs/fullk/p1/speyer_2016_core" in pl.rescore(nulls)


def test_paper_cities_drop_the_topology_unseen_pair():
    """The two cities no multi-city prior has a synthetic-flow twin of are not paper cities."""
    assert not set(pl.paper_cities()) & set(pl.TOPOLOGY_UNSEEN_EVERYWHERE)


def test_graph_rebuild_uses_the_archived_graphs_class_defaults():
    """The archived pretraining graphs fill untagged speeds and lanes from the city's own tagged ways."""
    import json
    spec = json.loads(pl.GRAPHS.read_text())
    city = next(c for c in pl.bank_cities() if c not in spec["detector_centred"])
    assert pl.graph_line(city).endswith(" --per-city-defaults")


def test_coverage_levels_need_four_owned_detectors(tmp_path, monkeypatch):
    """With 2-3 owned detectors no training step hides two labels, so such a level gets no jobs."""
    import json
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"folds": {"counts": {str(f): {"train": 40} for f in range(5)}}}))
    monkeypatch.setattr(pl, "split_file", lambda city, tag: split)
    monkeypatch.setattr(pl, "_city_rows", lambda: [{"city": "speyer_2016_core", "segments": "2576"}])
    levels = [lv for lv, n in pl.coverage_cells()["speyer_2016_core"]]
    assert levels == ["0.2", "0.5", "1"]                 # 0.1 % keeps 3; 2 % keeps 52 >= 40 train detectors
    assert pl.MIN_OWNED == 4


def test_retune2_rescores_after_training(monkeypatch):
    monkeypatch.setattr(pl, "retune_selection", lambda city: {"lrsel": "L25_lr3e4", "best": "L8_lr1e3"})
    train, rescore = pl.retune2_stages(["speyer_2016_core"])
    assert [j.split(" ", 1)[0] for j in train] == ["data/runs/p1/speyer_2016_core/preds_turngnn_lrsel.parquet",
                                                   "data/runs/p1/speyer_2016_core/preds_turngnn_best.parquet"]
    assert rescore == [pl.rescore(j) for j in train]
    assert all(j.endswith("--full-reveal --from-weights data/runs/p1/speyer_2016_core") for j in rescore)
