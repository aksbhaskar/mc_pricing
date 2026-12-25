"""Tests that variance-reduction techniques actually reduce variance and stay
unbiased.
"""

from __future__ import annotations

import numpy as np
import pytest

from mc_pricing import OptionSpec, OptionType, black_scholes as bs, monte_carlo_price
from mc_pricing.variance_reduction import (
    apply_control_variate,
    collapse_antithetic,
    expected_terminal,
)


def test_antithetic_reduces_variance(market_params):
    """Antithetic sampling yields SE no larger than plain MC (usually smaller)."""
    S, K, T, r, sigma, q = market_params
    spec = OptionSpec(S, K, T, r, sigma, OptionType.CALL, q)
    plain = monte_carlo_price(spec, 200_000, seed=5)
    anti = monte_carlo_price(spec, 200_000, antithetic=True, seed=5)
    assert anti.std_error < plain.std_error
    assert anti.variance_reduction_ratio > 1.0


def test_control_variate_reduces_variance(market_params):
    """The terminal-price control variate reduces variance."""
    S, K, T, r, sigma, q = market_params
    spec = OptionSpec(S, K, T, r, sigma, OptionType.CALL, q)
    plain = monte_carlo_price(spec, 200_000, seed=6)
    cv = monte_carlo_price(spec, 200_000, control_variate=True, seed=6)
    assert cv.std_error < plain.std_error
    assert cv.variance_reduction_ratio > 1.0


def test_combined_is_best(atm_call):
    """Antithetic + control variate beats either technique alone."""
    plain = monte_carlo_price(atm_call, 200_000, seed=8)
    anti = monte_carlo_price(atm_call, 200_000, antithetic=True, seed=8)
    cv = monte_carlo_price(atm_call, 200_000, control_variate=True, seed=8)
    both = monte_carlo_price(
        atm_call, 200_000, antithetic=True, control_variate=True, seed=8
    )
    assert both.std_error < anti.std_error
    assert both.std_error < cv.std_error
    assert both.variance_reduction_ratio > plain.variance_reduction_ratio


def test_variance_reduction_stays_unbiased(atm_call):
    """Every technique's estimate agrees with the analytic price within CI."""
    analytic = bs.price(atm_call)
    for kwargs in (
        {},
        {"antithetic": True},
        {"control_variate": True},
        {"antithetic": True, "control_variate": True},
    ):
        res = monte_carlo_price(atm_call, 400_000, confidence=0.99, seed=3, **kwargs)
        lo, hi = res.confidence_interval
        assert lo <= analytic <= hi, kwargs


def test_collapse_antithetic_preserves_mean():
    """Averaging antithetic pairs preserves the sample mean."""
    rng = np.random.default_rng(0)
    base = rng.standard_normal(1000)
    values = np.concatenate([base, -base])
    collapsed = collapse_antithetic(values)
    assert collapsed.size == 1000
    assert collapsed.mean() == pytest.approx(values.mean(), abs=1e-12)


def test_collapse_antithetic_rejects_odd_length():
    with pytest.raises(ValueError):
        collapse_antithetic(np.arange(5.0))


def test_control_variate_beta_zero_for_constant_control(atm_call):
    """A degenerate (zero-variance) control leaves the payoffs untouched."""
    payoffs = np.array([1.0, 2.0, 3.0, 4.0])
    controls = np.full(4, 7.0)  # constant -> zero variance
    res = apply_control_variate(payoffs, controls, control_mean=7.0)
    assert res.beta == 0.0
    np.testing.assert_allclose(res.adjusted, payoffs)


def test_expected_terminal_formula():
    """E[S_T] = S0 exp((r - q) T)."""
    spec = OptionSpec(100, 100, 2.0, 0.05, 0.20, OptionType.CALL, 0.03)
    assert expected_terminal(spec) == pytest.approx(100 * np.exp((0.05 - 0.03) * 2.0))


@pytest.mark.parametrize(("antithetic", "n_paths"), [(False, 2), (True, 4)])
def test_two_samples_do_not_fit_a_zero_error_control(antithetic, n_paths):
    """Two samples always fit a line exactly; that must not read as zero error."""
    spec = OptionSpec(100, 100, 1.0, 0.05, 0.2, OptionType.CALL)
    res = monte_carlo_price(
        spec, n_paths, antithetic=antithetic, control_variate=True, seed=3
    )
    uncontrolled = monte_carlo_price(spec, n_paths, antithetic=antithetic, seed=3)
    assert res.control_beta == 0.0
    assert res.std_error == uncontrolled.std_error > 1.0


@pytest.mark.parametrize("antithetic", [False, True])
@pytest.mark.parametrize("option_type", [OptionType.CALL, OptionType.PUT])
def test_zero_volatility_gives_no_control_adjustment(antithetic, option_type):
    """Rounding noise in a constant S_T must not be fitted as a control."""
    strike = 100.0 if option_type is OptionType.CALL else 110.0
    spec = OptionSpec(100, strike, 1.0, 0.05, 0.0, option_type, 0.02)
    res = monte_carlo_price(
        spec, 1_001, antithetic=antithetic, control_variate=True, seed=1
    )
    assert res.control_beta == 0.0
    assert res.price == pytest.approx(bs.price(spec), abs=1e-12)


@pytest.mark.parametrize("antithetic", [False, True])
@pytest.mark.parametrize("control_variate", [False, True])
def test_ratio_is_one_when_no_path_pays(antithetic, control_variate):
    """With no payoff at all there is no variance to reduce."""
    spec = OptionSpec(100, 1000, 0.1, 0.05, 0.2, OptionType.CALL)
    res = monte_carlo_price(
        spec, 1_000, antithetic=antithetic, control_variate=control_variate, seed=0
    )
    assert res.price == 0.0
    assert res.variance_reduction_ratio == 1.0
