"""Graph facts the appendix discloses, computed from the labels and graphs.

* Implausible speed tags: segments whose tagged speed exceeds `from_osm.MAXSPEED_PLAUSIBLE_KMH` in the paper cities'
  graphs, their tagged value and how many carry a label.
* Writes `paper/figures/data/label_stats/params.tex`.

    python -m syntofi.eval.label_stats
"""
import json
from pathlib import Path

import pandas as pd

from syntofi.eval.paper_report import TOPOLOGY_UNSEEN_EVERYWHERE as SEALED
from syntofi.graph.from_osm import MAXSPEED_PLAUSIBLE_KMH
from syntofi.utils.city_paths import city_dir, display_name

ROSTER = Path("configs/paper_roster.json")
PARAMS = Path("paper/figures/data/label_stats/params.tex")
MS_TO_KMH = 3.6


def fast_segments(city: str) -> pd.DataFrame:
    """Segments tagged faster than the plausibility bound, with whether they carry a label."""
    root = city_dir(city)
    nodes = pd.read_csv(root / "graph_nodes.csv", usecols=["osm_edge_id", "speed"], dtype={"osm_edge_id": str})
    fast = nodes[nodes["speed"] * MS_TO_KMH > MAXSPEED_PLAUSIBLE_KMH].copy()
    labelled = set(pd.read_parquet(root / "model_dataset.parquet", columns=["edge_id"])["edge_id"].astype(str))
    fast["labelled"] = fast["osm_edge_id"].isin(labelled)
    fast["city"] = city
    return fast


def main() -> None:
    cities = [c for c in json.loads(ROSTER.read_text())["utd19"] if c not in SEALED]
    fast = pd.concat([fast_segments(c) for c in cities], ignore_index=True)
    if fast["city"].nunique() != 1:
        raise ValueError(f"implausible speed tags in {sorted(fast['city'].unique())}: the appendix names one city")
    macros = {
        "osmFastCity": display_name(fast["city"].iloc[0]),
        "osmFastN": str(len(fast)),
        "osmFastKmh": f"{fast['speed'].max() * MS_TO_KMH:.0f}",
        "osmFastLabelled": str(int(fast["labelled"].sum())),
    }
    PARAMS.parent.mkdir(parents=True, exist_ok=True)
    PARAMS.write_text("% Written by syntofi.eval.label_stats; do not edit.\n"
                      + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
    print(macros)


if __name__ == "__main__":
    main()
