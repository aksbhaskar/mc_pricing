"""Exercise package imports before pytest fixtures load the numerical libraries."""

import subprocess
import sys
from textwrap import dedent

import pytest


def test_analytical_price_does_not_load_numerical_libraries():
    code = """
        import sys
        before = set(sys.modules)
        from mc_pricing import OptionSpec, OptionType, black_scholes

        spec = OptionSpec(100, 100, 1, 0.05, 0.2, OptionType.CALL)
        assert abs(black_scholes.price(spec) - 10.450583572185565) < 1e-10
        assert not ({"numpy", "scipy"} & (sys.modules.keys() - before))
    """
    subprocess.run([sys.executable, "-c", dedent(code)], check=True)


@pytest.mark.parametrize("first", ["import mc_pricing.greeks", "from mc_pricing import greeks"])
def test_package_exports_in_either_import_order(first):
    code = """
        import mc_pricing as package
        from importlib import import_module

        modules = {"engine", "greeks", "implied_vol", "payoff", "pricer", "stats",
                   "variance_reduction"}
        assert modules.union(package.__all__).issubset(dir(package))
        for name in modules:
            assert getattr(package, name) is import_module("mc_pricing." + name)
        assert not hasattr(package, "no_such_name")

        exports = {}
        exec("from mc_pricing import *", exports)
        for name in package.__all__:
            assert exports[name] is getattr(package, name)
        assert package.monte_carlo_price is package.pricer.monte_carlo_price
        assert package.implied_volatility is package.implied_vol.implied_volatility
    """
    subprocess.run([sys.executable, "-c", first + "\n" + dedent(code)], check=True)
