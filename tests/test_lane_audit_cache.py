"""`syntofi.utd19.lane_audit` without the osmnx cache of the original downloads."""
import pandas as pd

from syntofi.utd19 import lane_audit


def test_empty_cache_marks_the_city_without_a_cached_response(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(lane_audit, "CACHE_DIR", tmp_path / "data/cache/osmnx")
    city = tmp_path / "data/cities/core/speyer_2016_core"
    city.mkdir(parents=True)
    pd.DataFrame({"lon": [8.40, 8.45], "lat": [49.30, 49.33]}).to_csv(city / "graph_nodes.csv", index=False)
    cache = lane_audit._cache_bboxes()
    assert cache.empty and list(cache.columns) == ["tag", "w", "e", "s", "n", "ways"]
    assert lane_audit.candidate_attempts("speyer_2016_core", cache) == []
    assert lane_audit.audit_city("speyer_2016_core", cache, 0.99)["status"] == "no_cached_response"
