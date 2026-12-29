"""Season- and race-specific sporting rules used by the strategy engine.

Sources (FIA Formula One Sporting Regulations, summarised):
* Grand Prix points 2023-2026: 25-18-15-12-10-8-6-4-2-1 for P1-P10.
* Fastest-lap bonus point (P1-P10 finishers only): in force 2019-2024, removed from 2025.
* Dry race: each driver must use at least two different specifications of dry-weather
  tyre during the race, unless intermediate or wet tyres were used during the race
  (Art. 30.5 in the 2023-2025 editions; same principle carried into 2026).
* Race-specific exceptions encoded explicitly:
    - 2023 Qatar GP: maximum 18 laps on any set (tyre-safety directive).
    - 2025 Monaco GP: minimum of two mandatory pit stops (three tyre sets).
Sprint races are not in the dataset, so sprint points are not encoded.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from strid.config import DRY_COMPOUNDS, WET_COMPOUNDS

GP_POINTS = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]
FASTEST_LAP_POINT_SEASONS = {2019, 2020, 2021, 2022, 2023, 2024}
SUPPORTED_SEASONS = {2023, 2024, 2025, 2026}


@dataclass(frozen=True)
class PointsRules:
    season: int
    table: tuple
    fastest_lap_point: bool
    supported: bool

    def points_for(self, position: int, fastest_lap: bool = False) -> float:
        pts = float(self.table[position - 1]) if 1 <= position <= len(self.table) else 0.0
        if self.fastest_lap_point and fastest_lap and 1 <= position <= 10:
            pts += 1.0
        return pts

    def describe(self) -> str:
        fl = "+1 fastest lap (top 10)" if self.fastest_lap_point else "no fastest-lap point"
        return f"{self.season} GP points {'-'.join(map(str, self.table))}, {fl}"


def points_rules(season: int) -> PointsRules:
    return PointsRules(
        season=int(season),
        table=tuple(GP_POINTS),
        fastest_lap_point=int(season) in FASTEST_LAP_POINT_SEASONS,
        supported=int(season) in SUPPORTED_SEASONS,
    )


@dataclass(frozen=True)
class TyreRules:
    season: int
    race: str
    min_dry_compounds: int = 2
    waived_if_wet_used: bool = True
    min_pit_stops: int = 0
    max_stint_laps: int | None = None
    notes: tuple = field(default_factory=tuple)

    def describe(self) -> list[str]:
        out = [f"Use >= {self.min_dry_compounds} different dry compounds"
               + (" (waived if INTER/WET used)" if self.waived_if_wet_used else "")]
        if self.min_pit_stops:
            out.append(f"Minimum {self.min_pit_stops} pit stops (race-specific rule)")
        if self.max_stint_laps:
            out.append(f"Maximum {self.max_stint_laps} laps per tyre set (race-specific rule)")
        out.extend(self.notes)
        return out


_RACE_OVERRIDES = {
    (2023, "Qatar Grand Prix"): dict(max_stint_laps=18,
                                     notes=("2023 Qatar tyre-safety limit",)),
    (2025, "Monaco Grand Prix"): dict(min_pit_stops=2,
                                      notes=("2025 Monaco mandatory two-stop rule",)),
}


def tyre_rules(season: int, race: str) -> TyreRules:
    kw = _RACE_OVERRIDES.get((int(season), race), {})
    return TyreRules(season=int(season), race=race, **kw)


def wet_used(compounds_used) -> bool:
    return any(c in WET_COMPOUNDS for c in compounds_used)


def plan_is_legal(rules: TyreRules, compounds_sequence: list[str], stint_lengths: list[int],
                  stops_already: int = 0) -> tuple[bool, str]:
    """Check a complete race tyre history (past + planned) against the rules.

    ``compounds_sequence`` is every set used in the race, in order (including past stints).
    ``stint_lengths`` are the laps run on each of those sets (same order).
    """
    if not compounds_sequence:
        return False, "no tyres"
    stops = len(compounds_sequence) - 1
    if stops < rules.min_pit_stops:
        return False, f"needs >= {rules.min_pit_stops} stops"
    if rules.max_stint_laps is not None and any(l > rules.max_stint_laps for l in stint_lengths):
        return False, f"stint exceeds {rules.max_stint_laps} laps"
    if not (rules.waived_if_wet_used and wet_used(compounds_sequence)):
        dry = {c for c in compounds_sequence if c in DRY_COMPOUNDS}
        if len(dry) < rules.min_dry_compounds:
            return False, f"must use {rules.min_dry_compounds} dry compounds"
    return True, "ok"
