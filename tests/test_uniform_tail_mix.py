"""numeric/uniform_tail_mix.py: the published-CDF uniform mixture keeps the server's rules."""

from __future__ import annotations

import numpy as np
import pytest

from metaculus_bot.numeric import uniform_tail_mix
from metaculus_bot.numeric.config import grid_step_constraints


def _concentrated_cdf(n: int, *, open_lower: bool, open_upper: bool) -> np.ndarray:
    x = np.linspace(0, 1, n)
    cdf = 1 / (1 + np.exp(-(x - 0.5) * 60))
    lo = 0.001 if open_lower else 0.0
    hi = 0.999 if open_upper else 1.0
    cdf = lo + (hi - lo) * (cdf - cdf[0]) / (cdf[-1] - cdf[0])
    min_step, _ = grid_step_constraints(n)
    for i in range(1, n):
        cdf[i] = max(cdf[i], cdf[i - 1] + min_step)
    return lo + (hi - lo) * (cdf - cdf[0]) / (cdf[-1] - cdf[0])


@pytest.mark.parametrize("n", [201, 82])
@pytest.mark.parametrize(("open_lower", "open_upper"), [(True, True), (False, True), (True, False), (False, False)])
def test_mixture_is_server_legal(n: int, open_lower: bool, open_upper: bool) -> None:
    cdf = _concentrated_cdf(n, open_lower=open_lower, open_upper=open_upper)
    mixed = uniform_tail_mix.mix_with_uniform(cdf, open_lower=open_lower, open_upper=open_upper, weight=0.02)
    min_step, max_step = grid_step_constraints(n)
    steps = np.diff(mixed)
    assert np.all(steps >= min_step - 1e-12)
    assert np.all(steps <= max_step + 1e-12)
    if not open_lower:
        assert mixed[0] == 0.0
    if not open_upper:
        assert mixed[-1] == 1.0


def test_thin_bins_gain_mass_and_the_worst_loss_is_bounded() -> None:
    cdf = _concentrated_cdf(201, open_lower=True, open_upper=True)
    mixed = uniform_tail_mix.mix_with_uniform(cdf, open_lower=True, open_upper=True, weight=0.02)
    pmf = np.diff(np.concatenate([[0.0], cdf, [1.0]]))
    pmf_mixed = np.diff(np.concatenate([[0.0], mixed, [1.0]]))
    assert pmf_mixed.min() > pmf.min()
    assert np.all(pmf_mixed >= 0.98 * pmf - 1e-12)  # no bin loses more than the mixture weight


def test_weight_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(uniform_tail_mix.NUMERIC_UNIFORM_MIX_WEIGHT_ENV, raising=False)
    assert uniform_tail_mix.uniform_mix_weight() == 0.02  # production default when unset
    monkeypatch.setenv(uniform_tail_mix.NUMERIC_UNIFORM_MIX_WEIGHT_ENV, "0")
    assert uniform_tail_mix.uniform_mix_weight() == 0.0
    monkeypatch.setenv(uniform_tail_mix.NUMERIC_UNIFORM_MIX_WEIGHT_ENV, "0.5")
    assert uniform_tail_mix.uniform_mix_weight() == 0.10
    monkeypatch.setenv(uniform_tail_mix.NUMERIC_UNIFORM_MIX_WEIGHT_ENV, "junk")
    assert uniform_tail_mix.uniform_mix_weight() == 0.02
