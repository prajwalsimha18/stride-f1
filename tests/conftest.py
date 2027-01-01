import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from strid.data.loader import load_clean, RaceId  # noqa: E402
from strid.models.registry import ModelRegistry  # noqa: E402


@pytest.fixture(scope="session")
def df():
    return load_clean()


@pytest.fixture(scope="session")
def registry():
    r = ModelRegistry()
    r.load_all()
    if r.pace is None:
        pytest.skip("pace model not trained - run `python train_models.py`")
    return r


@pytest.fixture(scope="session")
def levels(df, registry):
    from strid.geometry.circuits import get_circuit
    from strid.models.calibration import PaceLevels
    return PaceLevels(df, registry.pace, {c: get_circuit(c).length_m for c in df["CircuitKey"].unique()})


@pytest.fixture(scope="session")
def make_ctx(df, registry, levels):
    from strid.sim.context import build_context

    def _make(year, race, **kw):
        return build_context(df, RaceId(year, race), registry.pace, registry.stats, levels, **kw)
    return _make


@pytest.fixture(scope="session")
def ctx_dry(make_ctx):
    return make_ctx(2026, "Italian Grand Prix")


@pytest.fixture(scope="session")
def ctx_2024(make_ctx):
    return make_ctx(2024, "Spanish Grand Prix")
