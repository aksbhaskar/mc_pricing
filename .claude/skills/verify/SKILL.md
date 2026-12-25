---
name: verify
description: Build, test, benchmark and try to break a change to mc_pricing. Use before committing or opening a pull request that touches src/, tests/ or benchmarks/.
---

# Verify a change

## 1. Build and run what CI runs

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,lint]"
pytest && ruff check . && mypy
python examples/demo.py
```

In a git worktree, give it its own venv, or set `PYTHONPATH=$PWD/src`. Otherwise
the editable install silently tests the other checkout. To check:
`python -c "import mc_pricing; print(mc_pricing.__file__)"`.

CI also runs `python benchmarks/run_benchmarks.py`. It overwrites the two
committed plots, so run `git checkout -- benchmarks/*.png` afterwards unless
you meant to update them.

## 2. Check the statistics, not one seed

One seed inside its interval proves little, and `4 * std_error + slack` hides a
wrong standard error. Run many seeds against the closed form. This takes a few
seconds:

```python
import numpy as np
from mc_pricing import OptionSpec, OptionType, black_scholes as bs, greeks, monte_carlo_price

ESTIMATORS = {
    "price": (lambda s, seed: monte_carlo_price(
        s, 20_000, antithetic=True, control_variate=True, seed=seed).result, "estimate"),
    "delta": (lambda s, seed: greeks.pathwise_delta(s, 20_000, seed=seed), "value"),
    # The default 1% bump is too wide near expiry, so scale it to the market.
    "gamma": (lambda s, seed: greeks.fd_gamma(
        s, 20_000, rel_bump=0.1 * s.volatility * s.maturity**0.5, seed=seed), "value"),
    "vega": (lambda s, seed: greeks.pathwise_vega(s, 20_000, seed=seed), "value"),
    "theta": (lambda s, seed: greeks.fd_theta(s, 20_000, seed=seed), "value"),
    "rho": (lambda s, seed: greeks.fd_rho(s, 20_000, seed=seed), "value"),
}
for T, vol in ((1.0, 0.2), (0.02, 0.2), (1 / 365, 0.1), (2.0, 0.8)):
    for kind in OptionType:
        spec = OptionSpec(100, 100, T, 0.05, vol, kind)
        for name, (run, attr) in ESTIMATORS.items():
            runs = [run(spec, seed) for seed in range(200)]
            values = np.array([getattr(r, attr) for r in runs])
            spread = values.std(ddof=1)
            bias = (values.mean() - getattr(bs, name)(spec)) / (spread / 200**0.5)
            honesty = np.mean([r.std_error for r in runs]) / spread
            print(f"{name:6} {kind.value:4} T={T:.4f} vol={vol} bias_z={bias:7.1f} se/spread={honesty:.2f}")
```

Want `|bias_z| < 4` and `se/spread` within 0.85 to 1.15. For anything outside,
run the same script on `main` before blaming the change.

## 3. Benchmark

Nothing else may be running. Compare `main` and the branch in alternating
processes, at least 15 timed calls per case after one warm-up, and report the
median and quartiles with the CPU, Python and NumPy versions.

If the random draws or the estimator changed, raw time means nothing. Compare
(mean squared error against the closed form over many seeds) x (time).

## 4. Try to break it

- `volatility=0`, with the forward above, below and exactly at the strike
- maturity of a day or less, and `volatility * sqrt(T)` far below 1%
- strikes at 0.1x and 10x spot, where few or no paths pay
- 1, 2, 3 and 4 paths, odd counts, and a last chunk of 1 or 2 paths
- puts as well as calls, `antithetic` on and off, non-zero dividend, negative rate
- the same seed twice, from several threads, and with different `chunk_size`

A bug fix needs a test that fails on `main`. Confirm it does.
