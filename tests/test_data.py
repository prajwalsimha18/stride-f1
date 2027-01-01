"""Data loading, cleaning, filtering and calendar tests."""
import numpy as np
import pandas as pd

from strid import config
from strid.data.calendar import CALENDAR, race_order_key
from strid.data.loader import (REQUIRED_COLUMNS, RaceId, canonical_circuit, clean, list_races, list_seasons,
                               load_raw, previous_races, race_frame, race_info, track_status_label)


def test_dataset_loads_with_required_columns():
    raw = load_raw()
    assert len(raw) > 90_000
    for c in REQUIRED_COLUMNS:
        assert c in raw.columns


def test_raw_file_not_modified_by_cleaning():
    before = config.RAW_DATA_PATH.stat().st_mtime
    raw = load_raw()
    clean(raw)
    assert config.RAW_DATA_PATH.stat().st_mtime == before


def test_types_after_cleaning(df):
    assert df["Year"].dtype.kind == "i"
    for c in ["LapNumber", "Stint", "TyreLife", "LapTime"]:
        assert df[c].dtype.kind == "f"
    assert df["FreshTyre"].dtype == bool
    assert df["TrackStatus"].dtype.kind == "i"


def test_missing_values_are_flagged_not_dropped(df):
    raw = load_raw()
    assert len(df) == len(raw)                                  # nothing silently dropped
    missing = df["LapTime"].isna()
    assert missing.any()
    assert not df.loc[missing, "IsGreenRacingLap"].any()        # never used as a racing lap
    assert (df.loc[df["Compound"] == "UNKNOWN"].shape[0]) == raw["Compound"].isna().sum()


def test_season_and_race_filtering_never_mixes_seasons(df):
    for y in list_seasons(df):
        for r in list_races(df, y)[:5]:
            f = race_frame(df, RaceId(y, r))
            assert set(f["Year"]) == {y}
            assert set(f["Race"]) == {r}


def test_empty_filter_is_handled(df):
    rid = RaceId(2026, "Nonexistent Grand Prix")
    assert race_frame(df, rid).empty
    assert race_info(df, rid)["available"] is False


def test_races_follow_calendar_order(df):
    for y, cal in CALENDAR.items():
        races = list_races(df, y)
        assert races == [r for r in cal if r in races]
        assert set(races) <= set(cal), f"{y}: race missing from calendar table"


def test_previous_races_strictly_earlier(df):
    rid = RaceId(2026, "British Grand Prix")
    prev = previous_races(df, rid)
    assert prev and all(race_order_key(p.year, p.race) < race_order_key(2026, "British Grand Prix") for p in prev)
    assert RaceId(2026, "Belgian Grand Prix") not in prev


def test_circuit_aliases():
    assert canonical_circuit("Miami Gardens") == "Miami"
    assert canonical_circuit("Monte Carlo") == "Monaco"
    assert canonical_circuit("Monza") == "Monza"


def test_in_out_laps_derived_from_stint_changes(df):
    f = race_frame(df, RaceId(2024, "Spanish Grand Prix"))
    d = f[f["Driver"] == "VER"].set_index("LapNumber")
    for lap in d.index[d["OutLap"]]:
        assert d.loc[lap, "Stint"] > d.loc[lap - 1, "Stint"]
        assert d.loc[lap - 1, "InLap"]


def test_track_status_labels():
    assert track_status_label(1) == "GREEN"
    assert track_status_label(41) == "SAFETY CAR"
    assert track_status_label(671) == "VSC"
    assert track_status_label(25) == "RED FLAG"


def test_2026_has_no_car_telemetry(df):
    """Documented data limitation used by the UI."""
    d26 = df[df["Year"] == 2026]
    assert d26["BrakeUsagePct"].isna().all() and d26["AvgSpeed"].isna().all()
    assert d26["SpeedST"].notna().mean() > 0.8
