"""tab:cities arithmetic, checkable by hand: coverage formatting, slot length, train/val/test day split."""
import numpy as np
import pandas as pd
import pytest

from syntofi.eval import cities_table as ct


def test_coverage_decimals():
    assert ct.coverage_pct(146, 8532) == "1.7"         # 1.711 %
    assert ct.coverage_pct(541, 223826) == "0.24"      # 0.2417 %
    assert ct.coverage_pct(91, 9110) == "1.0"          # 0.9989 % rounds to 1.00, so one decimal
    with pytest.raises(ValueError):
        ct.coverage_pct(5, 0)


def test_slot_minutes_and_thousands():
    times = pd.date_range("2017-01-02", periods=8, freq="60min").astype(str).to_numpy()
    assert ct.slot_minutes(times) == 60
    assert ct.thousands(353193) == "353\\,193"


def test_role_days_ten_usable_days_split_7_1_2():
    # 11 calendar days x 4 slots, 4 detectors; day 5 has no reports, so 10 usable days.
    i = np.arange(44)
    times = (pd.Timestamp("2016-05-02") + pd.to_timedelta(i // 4, "D") + pd.to_timedelta(15 * (i % 4), "min"))
    times = times.astype(str).to_numpy()
    F = np.ones((44, 4))
    F[20:24] = np.nan
    assert ct.role_days(times, F, "toy") == {"train": 7, "val": 1, "test": 2}


def test_pinned_splits_refuse_a_changed_split(tmp_path, monkeypatch):
    import json
    split = tmp_path / "data/splits/a_core/a_core_cv5_split_p1.json"
    split.parent.mkdir(parents=True)
    split.write_text("{}")
    pins = tmp_path / "pins.json"
    pins.write_text(json.dumps({"files": {"data/splits/a_core/a_core_cv5_split_p1.json": ct._sha(split)}}))
    monkeypatch.setattr(ct, "ROOT", tmp_path)
    monkeypatch.setattr(ct, "SPLITS", pins)
    assert ct.pinned_splits() == {"a_core": split}
    split.write_text('{"changed": 1}')
    with pytest.raises(ValueError, match="differ from the paper's"):
        ct.pinned_splits()


@pytest.mark.parametrize("has_split", [True, False])
def test_table_requires_pins_only_for_displayed_cities(tmp_path, monkeypatch, has_split):
    import json
    from pathlib import Path

    monkeypatch.chdir(tmp_path)
    roster = Path("roster.json")
    roster.write_text(json.dumps({"utd19": ["a_core", *ct.SEALED]}))
    monkeypatch.setattr(ct, "ROSTER", roster)
    monkeypatch.setattr(ct, "OUT", tmp_path / "out")
    monkeypatch.setattr(ct, "pinned_splits", lambda: {"a_core": Path("split.json")} if has_split else {})
    monkeypatch.setattr(ct, "p1_row", lambda city, split: {"city": city})
    monkeypatch.setattr(ct, "check_census", lambda rows: None)
    monkeypatch.setattr(ct, "kits_row", lambda key: ({"city": key}, []))
    monkeypatch.setattr(ct, "table_tex", lambda *args: "table")
    monkeypatch.setattr(ct, "macros", lambda *args: {})
    monkeypatch.setattr(ct, "_sha", lambda path: "test checksum")
    if not has_split:
        with pytest.raises(ValueError, match="no pinned split for.*a_core"):
            ct.main()
        return
    ct.main()
    rows = json.loads((ct.OUT / "provenance.json").read_text())["rows"]
    assert [r["city"] for r in rows] == ["a_core", *ct.KITS]
