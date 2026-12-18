# Guide for coding agents

Implements the numerical checks of Angoshtari and Zariphopoulou, "On the solvability and regularization of inverse
investment problems" (arXiv:2612.27535): binomial series solution, Example 5.1 tilt-dependence, Black-Scholes
Tikhonov regularization, and a general-kernel check of Thm 2.6/3.1 and Prop. 4.2. Only synthetic/analytic inputs are
used; there is no market data and no API key.

## Layout
- `src/` flat modules; `src/config.py` holds every parameter (module-level variables, each with meaning and source).
- `exp/exp1.py` … `exp/exp4.py` experiments; `data/generate_synthetic.py` synthetic inputs.
- `tests/test_src.py` unit tests; `tests/test_experiments.py` end-to-end experiment tests (write to a temp dir).
- `results/` aggregate JSON/CSV/PNG outputs and `RESULTS.md`.

## Commands
- Setup: `pip install -r requirements.txt`
- Tests: `python -m pytest -m "not market_data"` (about 40 s)
- Experiments (single paper configuration, no `--full` flag): `python -m exp.exp1` … `python -m exp.exp4`
- Everything: `bash reproduce.sh`

## Conventions
- Parameters only in `src/config.py`; synthetic data only through `data/generate_synthetic.py`.
- Never commit time series (prices, returns, equity curves, `.html`); results hold aggregate tables and PNG figures only.
- If market data is ever added, API keys go in an uncommitted `.env`.
- Re-running an experiment overwrites its files in `results/`; numbers and verdicts in `results/RESULTS.md` must be
  checked against the new files and updated by hand.
