"""Loading and cleaning of the historical lap dataset.

The raw CSV is never modified.  Cleaning is done in memory and every derived column
is documented here.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from strid.config import RAW_DATA_PATH, DRY_COMPOUNDS, WET_COMPOUNDS
from strid.data.calendar import race_order_key

REQUIRED_COLUMNS = [
    "Year", "Race", "Circuit", "Driver", "LapNumber", "Stint", "Compound",
    "TyreLife", "FreshTyre", "LapTime", "TrackStatus",
]
TELEMETRY_COLUMNS = [
    "Sector1Time", "Sector2Time", "Sector3Time", "SpeedI1", "SpeedI2", "SpeedFL",
    "SpeedST", "AvgSpeed", "MaxSpeed", "AvgRPM", "MaxRPM", "AvgThrottle",
    "MaxThrottle", "BrakeUsagePct", "MaxBrake",
]

# FastF1's ``event.Location`` is not consistent across seasons for some venues.
# These aliases refer to the same physical circuit; the canonical key is used for
# geometry, circuit statistics and the new pace model.  The raw ``Circuit`` column is
# kept unchanged so the legacy models still receive the inputs they were trained on.
CIRCUIT_ALIASES = {
    "Miami Gardens": "Miami",
    "Monte Carlo": "Monaco",
}


def canonical_circuit(name: str) -> str:
    return CIRCUIT_ALIASES.get(name, name)


def parse_track_status(code) -> set[str]:
    """FastF1 TrackStatus is a concatenation of single-digit codes seen during the lap.

    1 green, 2 yellow, 4 Safety Car, 5 red flag, 6 VSC deployed, 7 VSC ending.
    """
    s = str(int(code)) if pd.notna(code) else ""
    return set(s)


def track_status_label(code) -> str:
    st = parse_track_status(code)
    if "5" in st:
        return "RED FLAG"
    if "4" in st:
        return "SAFETY CAR"
    if "6" in st or "7" in st:
        return "VSC"
    if "2" in st:
        return "YELLOW"
    if st == {"1"} or not st:
        return "GREEN"
    return "GREEN"


def load_raw(path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Type-normalise and annotate the raw data.

    Adds (all derived from observed columns only, never from future laps):
      CircuitKey      canonical circuit name
      IsDryCompound   compound in SOFT/MEDIUM/HARD
      SC, VSC, Yellow, Red   flags parsed from TrackStatus
      InLap / OutLap  lap before / after a stint change (pit stop) for the driver
      IsGreenRacingLap  green-flag lap, not lap 1, not an in/out lap, lap time known
    The original rows are preserved (no rows dropped here).
    """
    df = df.copy()
    df["Year"] = df["Year"].astype(int)
    for c in ["LapNumber", "Stint", "TyreLife", "LapTime"] + TELEMETRY_COLUMNS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["FreshTyre"] = df["FreshTyre"].astype(str).str.lower().isin(["true", "1", "1.0"])
    df["Compound"] = df["Compound"].fillna("UNKNOWN").astype(str).str.upper()
    df["TrackStatus"] = pd.to_numeric(df["TrackStatus"], errors="coerce").fillna(1).astype(int)
    df["CircuitKey"] = df["Circuit"].map(canonical_circuit)
    df["IsDryCompound"] = df["Compound"].isin(DRY_COMPOUNDS)
    df["IsWetCompound"] = df["Compound"].isin(WET_COMPOUNDS)

    ts = df["TrackStatus"].astype(str)
    df["SC"] = ts.str.contains("4")
    df["VSC"] = ts.str.contains("6") | ts.str.contains("7")
    df["Yellow"] = ts.str.contains("2")
    df["Red"] = ts.str.contains("5")

    df = df.sort_values(["Year", "Race", "Driver", "LapNumber"]).reset_index(drop=True)
    g = df.groupby(["Year", "Race", "Driver"], sort=False)
    nxt = g["Stint"].shift(-1)
    prv = g["Stint"].shift(1)
    df["InLap"] = (nxt > df["Stint"]).fillna(False)
    df["OutLap"] = (prv < df["Stint"]).fillna(False)
    df["IsGreenRacingLap"] = (
        (df["TrackStatus"] == 1) & ~df["InLap"] & ~df["OutLap"]
        & (df["LapNumber"] > 1) & df["LapTime"].notna()
    )
    return df


@lru_cache(maxsize=2)
def load_clean(path: str = str(RAW_DATA_PATH)) -> pd.DataFrame:
    return clean(load_raw(path))


@dataclass(frozen=True)
class RaceId:
    year: int
    race: str

    def __str__(self) -> str:
        return f"{self.year} {self.race}"


def list_seasons(df: pd.DataFrame) -> list[int]:
    return sorted(int(y) for y in df["Year"].unique())


def list_races(df: pd.DataFrame, year: int) -> list[str]:
    races = df.loc[df["Year"] == int(year), "Race"].unique().tolist()
    return sorted(races, key=lambda r: race_order_key(year, r))


def race_frame(df: pd.DataFrame, rid: RaceId) -> pd.DataFrame:
    """Rows of exactly one (season, race).  Never mixes seasons."""
    out = df[(df["Year"] == rid.year) & (df["Race"] == rid.race)]
    return out.sort_values(["Driver", "LapNumber"]).reset_index(drop=True)


def race_info(df: pd.DataFrame, rid: RaceId) -> dict:
    r = race_frame(df, rid)
    if r.empty:
        return {"available": False, "race": str(rid)}
    telem = {c: float(r[c].notna().mean()) for c in TELEMETRY_COLUMNS if c in r.columns}
    return {
        "available": True,
        "year": rid.year,
        "race": rid.race,
        "circuit": str(r["Circuit"].mode().iloc[0]),
        "circuit_key": str(r["CircuitKey"].mode().iloc[0]),
        "total_laps": int(r["LapNumber"].max()),
        "drivers": sorted(r["Driver"].unique().tolist()),
        "n_laps_recorded": int(len(r)),
        "sc_laps": int(r.groupby("LapNumber")["SC"].any().sum()),
        "vsc_laps": int(r.groupby("LapNumber")["VSC"].any().sum()),
        "wet_laps": int(r.groupby("LapNumber")["IsWetCompound"].any().sum()),
        "telemetry_coverage": telem,
        "compounds_used": sorted(r["Compound"].unique().tolist()),
    }


def previous_races(df: pd.DataFrame, rid: RaceId) -> list[RaceId]:
    """All races strictly before ``rid`` in championship order (any season)."""
    keys = df[["Year", "Race"]].drop_duplicates()
    target = race_order_key(rid.year, rid.race)
    out = [RaceId(int(y), r) for y, r in keys.itertuples(index=False)
           if race_order_key(int(y), r) < target]
    return sorted(out, key=lambda x: race_order_key(x.year, x.race))
