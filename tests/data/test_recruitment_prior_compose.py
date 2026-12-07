"""The Step 2 modules compose on the declared config (axes -> curve -> noise -> trials).

Run once on 2026-12-07 with 20,000 draws, the composition crashed on 3.7 % of curves: ``late`` and ``early`` means flat
on [0, 1]. They are now resampled within their family and case (``axes.sample_visible_curve``; user, 2026-12-07). This
test pins that every draw composes and that the declared family and moment-case weights still hold.
"""
from __future__ import annotations

import os
from collections import Counter
from typing import Any

import numpy as np
import pytest
import yaml

from pfns4neurostim.data.recruitment_prior import noise
from pfns4neurostim.data.recruitment_prior.axes import sample_visible_curve
from pfns4neurostim.seeding import rng_for

_CFG = os.path.join(os.path.dirname(__file__), "..", "..", "configs", "generator", "recruitment_prior_mvp.yaml")
N_DRAWS = 10_000
SHARE_ATOL = 0.02  # generator_spec.md, tests table
N_TRIALS = 32


@pytest.fixture(scope="module")
def cfg() -> dict[str, Any]:
    """Load the declared generator config."""
    with open(_CFG, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def test_every_draw_composes_and_weights_hold(cfg: dict[str, Any]) -> None:
    grid = np.linspace(0.0, 1.0, cfg["store"]["mean_grid_points"])          # [n_grid]
    families: Counter = Counter()
    cases: Counter = Counter()
    resampled = 0
    for i in range(N_DRAWS):
        rng = rng_for("compose-test", i)
        params, curve, n_resampled = sample_visible_curve(cfg, rng)
        resampled += n_resampled > 0
        families[params.family] += 1
        cases[params.moment_case] += 1
        knobs = noise.sample_noise_knobs(cfg["noise"], params.moment_case, rng)
        solved = noise.solve_noise(curve(grid), params.offset, knobs, cfg["noise"])
        y = noise.draw_responses(curve(rng.uniform(0.0, 1.0, N_TRIALS)), params.offset, solved, rng)   # [N_TRIALS]
        assert np.isfinite(y).all() and (y > 0).all()
    for name, w in cfg["family"]["weights"].items():
        assert abs(families[name] / N_DRAWS - w) <= SHARE_ATOL, (name, families[name] / N_DRAWS)
    for name, w in cfg["recruitment_moment"]["weights"].items():
        assert abs(cases[name] / N_DRAWS - w) <= SHARE_ATOL, (name, cases[name] / N_DRAWS)
    assert 0 < resampled / N_DRAWS < 0.1
