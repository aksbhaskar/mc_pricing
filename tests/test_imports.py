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


@pytest.mark.parametrize("first", ["import mc_pricing.greeks", "from mc_pricing import *"])
def test_package_exports_in_either_import_order(first):
    code = """
        import mc_pricing as package
        from importlib import import_module, reload

        sources = {
            "option": ["OptionSpec", "OptionType"],
            "stats": ["MCResult", "summarize"],
            "pricer": ["PricingResult", "monte_carlo_price", "monte_carlo_price_to_accuracy"],
            "greeks": ["GreekEstimate", "monte_carlo_greeks"],
            "implied_vol": ["implied_volatility"],
        }
        names = [name for group in sources.values() for name in group]
        assert package.__all__ == names + ["black_scholes", "greeks"]
        modules = set(sources) | {"black_scholes", "engine", "payoff", "variance_reduction"}
        assert modules.union(names).issubset(dir(package))
        assert "TYPE_CHECKING" not in dir(package)
        assert not hasattr(package, "no_such_name")

        exports = {}
        exec("from mc_pricing import *", exports)
        for name in modules:
            assert getattr(package, name) is import_module("mc_pricing." + name)
        for module, group in sources.items():
            for name in group:
                assert exports[name] is getattr(getattr(package, module), name)
        for name in package.__all__:
            assert exports[name] is getattr(package, name)

        package.monte_carlo_price = None
        reload(package)
        for name in package.__all__:
            assert exports[name] is getattr(package, name)
    """
    subprocess.run([sys.executable, "-c", first + "\n" + dedent(code)], check=True)


def test_failed_import_preserves_the_cause_and_can_be_retried():
    code = """
        import sys
        from unittest import TestCase
        import mc_pricing as package

        class BrokenDependency:
            def find_spec(self, fullname, *args):
                if fullname == "scipy.optimize":
                    raise AttributeError("dependency failed during import")

        check = TestCase()
        sys.meta_path.insert(0, BrokenDependency())
        with check.assertRaises(ImportError) as failure:
            from mc_pricing import implied_volatility
        assert isinstance(failure.exception.__cause__, AttributeError)
        sys.meta_path.pop(0)

        sys.modules["scipy.optimize"] = None
        with check.assertRaises(ModuleNotFoundError):
            package.implied_volatility
        del sys.modules["scipy.optimize"]

        from mc_pricing import implied_volatility
        assert implied_volatility is package.implied_vol.implied_volatility
    """
    subprocess.run([sys.executable, "-c", dedent(code)], check=True)
