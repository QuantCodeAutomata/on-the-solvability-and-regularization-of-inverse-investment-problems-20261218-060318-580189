# On the solvability and regularization of inverse investment problems

Replication of numerical results for: Bahman Angoshtari and Thaleia Zariphopoulou,
*On the solvability and regularization of inverse investment problems*
(arXiv:2612.27535, q-fin.MF, December 2026).

The paper studies the linear integral equation of the first kind `E[Z J(yZ)] = I(y)` (IE') that is the core of
inverse investment problems (IIP). It gives the solvability criterion (Picard condition, Thm 2.6), the regularity
condition guaranteeing that the solution is an inverse marginal (Thm 3.1/3.2), the stability dichotomy
(Prop. 4.2), Tikhonov regularization with error bounds (Prop. 4.3, Cor. 4.4), the tilt-dependence example
(Example 5.1) and the two benchmark models (binomial, Sect. 6.1; Black-Scholes, Sect. 6.2).
No market data is used: all inputs are analytically specified or synthetic, so no API key is needed.

## Experiments

| Command | Content |
|---|---|
| `python -m exp.exp1` | Binomial model: series solution (6.5), condition (6.3), residual of the functional equation, stability bound (4.4), utility recovery (3.4) |
| `python -m exp.exp2` | Example 5.1: tilt-dependence, closed forms of `J^{theta'}`, `J^{theta''}`, homogeneous solution `D`, zero of `phi_{theta_0}` |
| `python -m exp.exp3` | Black-Scholes model: instability, Tikhonov solution (6.10), bounds (4.7), (4.8), rate (4.10), minimiser property, full IIP |
| `python -m exp.exp4` | General pricing kernel `Z = exp(Y)/E exp(Y)`, `Y ~ Gamma`: Picard condition, uniqueness, non-existence, regularity (3.2)/(3.3), forward identity, IIP |

Each script runs in well under a minute and overwrites its files in `results/` (JSON summaries, CSV tables indexed by
parameter setting, PNG figures). `results/RESULTS.md` reports the findings next to the paper's statements.
Nothing was reduced to save time, so there is a single configuration (`src/config.py`).

## Setup and usage

```
pip install -r requirements.txt
python -m pytest -m "not market_data"     # unit and integration tests
bash reproduce.sh                          # tests and all four experiments
```

## Layout

- `src/` – library modules (`config.py` holds all parameters; `kernels.py`, `tilted_fourier.py`, `binomial.py`,
  `inverse_marginal.py`, `regularization.py`, `conditions.py`, `ground_truth.py`, `reporting.py`).
- `exp/` – experiment scripts. `data/generate_synthetic.py` – synthetic inputs (data and perturbations).
- `tests/` – unit tests of `src/` and integration tests of the experiment workflows.
- `results/` – aggregate metrics and figures.
