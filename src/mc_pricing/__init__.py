"""mc_pricing: a Monte Carlo option-pricing engine for vanilla European options.

The package is organised in layers, each in its own module:

* :mod:`mc_pricing.option`: the :class:`OptionSpec` value object and payoff type.
* :mod:`mc_pricing.black_scholes`: closed-form Black-Scholes-Merton prices and
  Greeks (the analytical ground truth).
* :mod:`mc_pricing.engine`: exact geometric-Brownian-motion terminal sampling.
* :mod:`mc_pricing.payoff`: vanilla call/put payoff functions.
* :mod:`mc_pricing.variance_reduction`: antithetic and control variates.
* :mod:`mc_pricing.pricer`: the user-facing :func:`monte_carlo_price`.
* :mod:`mc_pricing.greeks`: pathwise and finite-difference Monte Carlo Greeks.
* :mod:`mc_pricing.stats`: confidence intervals and estimate summaries.
* :mod:`mc_pricing.implied_vol`: Brent's-method implied-volatility solver.

Quick start
-----------
>>> from mc_pricing import OptionSpec, OptionType, monte_carlo_price, black_scholes
>>> spec = OptionSpec(spot=100, strike=100, maturity=1.0, rate=0.05,
...                   volatility=0.2, option_type=OptionType.CALL)
>>> analytic = black_scholes.price(spec)
>>> mc = monte_carlo_price(spec, n_paths=200_000, antithetic=True,
...                        control_variate=True, seed=0)
>>> abs(mc.price - analytic) < 3 * mc.std_error
True
"""

from __future__ import annotations

from importlib import import_module as _import_module
from typing import TYPE_CHECKING as _TYPE_CHECKING

from . import black_scholes
from .option import OptionSpec, OptionType

if _TYPE_CHECKING:
    from . import (
        engine as engine,
        greeks,
        implied_vol as implied_vol,
        payoff as payoff,
        pricer as pricer,
        stats as stats,
        variance_reduction as variance_reduction,
    )
    from .greeks import GreekEstimate, monte_carlo_greeks
    from .implied_vol import implied_volatility
    from .pricer import PricingResult, monte_carlo_price, monte_carlo_price_to_accuracy
    from .stats import MCResult, summarize
else:
    # Analytical pricing needs only the standard library. Load NumPy and SciPy
    # when callers first use an export that depends on them.
    _MODULES = {
        "engine", "greeks", "implied_vol", "payoff", "pricer", "stats", "variance_reduction"
    }
    _EXPORTS = {
        "GreekEstimate": "greeks",
        "monte_carlo_greeks": "greeks",
        "implied_volatility": "implied_vol",
        "PricingResult": "pricer",
        "monte_carlo_price": "pricer",
        "monte_carlo_price_to_accuracy": "pricer",
        "MCResult": "stats",
        "summarize": "stats",
    }

    # reload() reuses the module dictionary. Refresh previously cached aliases.
    for _name in _EXPORTS:
        globals().pop(_name, None)
    del _name

    def __getattr__(name: str) -> object:
        if name not in _MODULES and name not in _EXPORTS:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        try:
            if name in _MODULES:
                return _import_module(f".{name}", __name__)
            value = getattr(_import_module(f".{_EXPORTS[name]}", __name__), name)
        except AttributeError as exc:
            # A from-import would mistake a broken dependency for an absent name.
            raise ImportError(f"could not load {__name__}.{name}") from exc
        globals()[name] = value
        return value

    def __dir__() -> list[str]:
        return sorted(set(globals()).union(_MODULES, _EXPORTS))

__all__ = [
    "OptionSpec",
    "OptionType",
    "MCResult",
    "summarize",
    "PricingResult",
    "monte_carlo_price",
    "monte_carlo_price_to_accuracy",
    "GreekEstimate",
    "monte_carlo_greeks",
    "implied_volatility",
    "black_scholes",
    "greeks",
]

__version__ = "0.1.0"
