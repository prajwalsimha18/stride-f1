"""Central configuration: file paths and *explicit, labelled* modelling assumptions.

Anything in ``ASSUMPTIONS`` is NOT an observation from the dataset.  Each value is
shown in the UI's assumption list so the user can see what drives a strategy
recommendation.  Change them here (or via ``Assumptions(...)``) - nothing else in
the code hardcodes these numbers.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
import hashlib
import json

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"
REPORTS_DIR = BASE_DIR / "reports"

RAW_DATA_PATH = DATA_DIR / "f1_training_data_2023_2026.csv"
LEGACY_RESULTS_PATH = DATA_DIR / "model_test_results_2026.csv"
CIRCUITS_GEOJSON = ASSETS_DIR / "f1-circuits.geojson"

# Existing (legacy) Random Forest lap-time models from the original project.
LEGACY_V1_MODEL = MODELS_DIR / "race_pace_model.pkl"      # PreviousLapTime feature
LEGACY_V2_MODEL = MODELS_DIR / "strategy_model_v2.pkl"    # RollingAvg_3Laps feature

# New artefacts written by ``train_models.py``.
PACE_MODEL_PATH = MODELS_DIR / "pace_sim_model.joblib"
PACE_MODEL_META = MODELS_DIR / "pace_sim_model.meta.json"
LAPTIME_META_PATH = MODELS_DIR / "laptime_models.meta.json"
CIRCUIT_STATS_PATH = MODELS_DIR / "circuit_stats.json"

TRAIN_YEARS = (2023, 2024, 2025)
VALIDATION_YEAR = 2025          # used ONLY for model-selection decisions
TEST_YEAR = 2026                # held-out final test season

DRY_COMPOUNDS = ("SOFT", "MEDIUM", "HARD")
WET_COMPOUNDS = ("INTERMEDIATE", "WET")
COMPOUND_COLORS = {
    "SOFT": (218, 41, 28),
    "MEDIUM": (255, 210, 0),
    "HARD": (235, 235, 235),
    "INTERMEDIATE": (67, 176, 42),
    "WET": (0, 103, 173),
    "UNKNOWN": (120, 120, 120),
}


@dataclass(frozen=True)
class Assumptions:
    """Configurable simulation assumptions (all labelled ASSUMPTION in the UI)."""

    # Minimum time gap (s) a following car keeps at the timing line when it cannot pass.
    follow_gap_s: float = 0.4
    # Pace advantage (s/lap) a car needs over the car ahead to complete a pass on that lap.
    overtake_delta_s: float = 0.6
    # Time lost (s/lap) by a car that is held up behind a slower car (dirty air), on top of
    # simply matching the car ahead.
    dirty_air_loss_s: float = 0.2
    # Gap (s) between consecutive cars when the field is bunched behind a Safety Car.
    sc_bunch_gap_s: float = 0.8
    # Rival behaviour: a car whose planned next stop is within this many laps
    # takes it under a Safety Car.
    sc_opportunistic_window: int = 8
    # Whether stochastic Safety Car periods (hazard estimated from history) are simulated.
    simulate_safety_car: bool = True
    # Retirements of any car, hazard per driver-lap estimated from 2023-25 (not driver-specific).
    simulate_retirements: bool = True
    # Pace-level drift: extra level uncertainty (SD estimated on 2025 validation).
    pace_drift: bool = True
    # Monte Carlo runs per strategy candidate (common random numbers across candidates).
    mc_runs: int = 40
    # Rival plan jitter (laps): rivals' planned stop laps are perturbed by +/- this.
    rival_stop_jitter: int = 2
    # Hypothetical tyre inventory (new sets available at race start).  Real allocations
    # are NOT in the dataset; this is a configured assumption.
    inventory: tuple = (("SOFT", 1), ("MEDIUM", 2), ("HARD", 2))
    # Shrinkage weight (in laps) for in-race driver-pace calibration toward the prior.
    calibration_prior_laps: float = 6.0
    random_seed: int = 2026

    def inventory_dict(self) -> dict:
        return dict(self.inventory)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["inventory"] = self.inventory_dict()
        return d

    def fingerprint(self) -> str:
        return hashlib.sha1(json.dumps(self.as_dict(), sort_keys=True).encode()).hexdigest()[:12]

    def describe(self) -> list[str]:
        inv = ", ".join(f"{k} x{v}" for k, v in self.inventory)
        return [
            f"Pass requires >{self.overtake_delta_s:.1f}s/lap pace advantage; otherwise car follows at {self.follow_gap_s:.1f}s (+{self.dirty_air_loss_s:.1f}s dirty-air loss)",
            f"Safety Car periods {'simulated (hazard from history)' if self.simulate_safety_car else 'NOT simulated'}; field bunches to {self.sc_bunch_gap_s:.1f}s gaps",
            f"Cars with a stop due within {self.sc_opportunistic_window} laps pit under SC",
            f"Rival stop laps jittered +/-{self.rival_stop_jitter} laps around their planner's optimum",
            f"Retirements {'simulated (hazard from history, same for every car)' if self.simulate_retirements else 'NOT simulated'}; "
            f"pace-level drift {'included' if self.pace_drift else 'not included'}",
            f"Hypothetical new-tyre inventory per car: {inv}",
            f"{self.mc_runs} Monte Carlo runs/candidate, seed {self.random_seed}",
        ]


DEFAULT_ASSUMPTIONS = Assumptions()
