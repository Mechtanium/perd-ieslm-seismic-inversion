# Seismic Inversion iES-LM

This workflow estimates **P-wave velocity, S-wave velocity and density** from seismic traces at three incidence angles with two ensemble smoothers, and it compares them on synthetic data. It is a PERD rework of [lutomio/ieslm-seismic-inversion](https://github.com/lutomio/ieslm-seismic-inversion), the practical part of an undergraduate thesis in Computer Science by Lucas Tomio at the Universidade Federal de Santa Catarina.

- **ES-MDA**, the ensemble smoother with multiple data assimilation (Emerick and Reynolds, 2013), applies a fixed sequence of inflation factors.
- **iES-LM**, the iterative ensemble smoother with a Levenberg and Marquardt step (Ma and Bi, 2019, Algorithm 2), adapts its regularization at each iteration through a trust-region rule and stops once the data misfit reaches the noise level (Eq. 43).

Two benchmarks stand beside them, the **prior mean** (the estimate before any seismic data) and the analytic **Bayesian linearized inversion** of Buland and Omre (2003) with the same prior.

> Ma, X. and Bi, L. (2019). A robust adaptive iterative ensemble smoother scheme for practical history matching applications. Computational Geosciences 23, 415 to 442. doi:10.1007/s10596-018-9786-9

## Operations

| Operation | Kind | Content |
| --- | --- | --- |
| `compare` | output stream | Runs both methods and both benchmarks on one synthetic scenario and streams the scores, the profiles and the misfit per iteration |
| `battery` | output stream | Repeats `compare` over paired seeds and streams the mean, the lowest and the highest scores |
| `invert` | unary | Estimates the three profiles from angle traces and a prior model of your own, and returns CSV text |
| `forward` | unary | Computes synthetic angle traces from elastic logs |
| `example` | unary | Returns the bundled prior model, traces or well log as CSV text |

A comparison takes about one second with 500 members, and 20 seeds take about ten seconds on two cores.

## The forward model and the data

The forward model is the linearized Aki and Richards reflectivity of the logarithms of the three properties, convolved with a 45 Hz Ricker wavelet, at 15, 30 and 45 degrees. The observations are synthetic. They come from the true profile with added Gaussian noise of variance $10^{-4}$, as in the SeReMpy seismic inversion driver, so the inversion avoids an "inverse crime".

The true profile is either the SeReMpy well log or a synthetic profile (six layers, twelve layers or a smoothed log) with constants fitted to that well.

## The prior and held-out scoring

The original experiment builds the prior from the very profile that it scores. The prior mean is a low-pass trend of the true log, and the prior covariance between the properties is that of the true log. The scores of that procedure are optimistic, as the original README states.

This workflow therefore uses a **held-out prior** by default. The prior mean is the constant mean of the SeReMpy well log, the covariance is that of the well log, and the default true profile is a random six-layer model that never shapes the prior. With the well itself as the true profile, the held-out prior still uses its overall mean and covariance, a small leak that the page names. The option "Original (from the true profile)" restores the procedure of the thesis.

## Results

The scores are the RMSE of the ensemble mean against the true profile, and the coverage of the P10 to P90 envelope, whose ideal value is 0.8. All rows use 20 paired seeds, 42 to 61, with 500 members.

**Published test T01** (SeReMpy well, original prior). The workflow reproduces the published table of the thesis to all printed digits, and the single runs of seeds 42 and 43 to within $10^{-8}$.

| Estimate | RMSE $V_p$ (km/s) | RMSE $V_s$ (km/s) | RMSE $\rho$ (g/cm³) | Coverage $V_p$ |
| --- | --- | --- | --- | --- |
| ES-MDA, published | 0.1534 | 0.1173 | 0.0465 | 0.72 |
| ES-MDA, this workflow | 0.1534 | 0.1173 | 0.0465 | 0.72 |
| iES-LM, published | 0.1558 | 0.1204 | 0.0495 | 0.86 |
| iES-LM, this workflow | 0.1558 | 0.1204 | 0.0495 | 0.86 |
| Prior mean | 0.2075 | 0.1534 | 0.0744 | 0.87 |
| Buland and Omre | 0.1526 | 0.1165 | 0.0456 | 0.75 |

**Held-out prior, six-layer target.**

| Estimate | RMSE $V_p$, mean (range) | RMSE $V_s$, mean | RMSE $\rho$, mean | Coverage $V_p$ |
| --- | --- | --- | --- | --- |
| ES-MDA | 0.177 (0.086 to 0.305) | 0.116 | 0.033 | 0.57 |
| iES-LM | 0.192 (0.107 to 0.293) | 0.123 | 0.029 | 0.70 |
| Prior mean | 0.226 (0.149 to 0.333) | 0.144 | 0.032 | 0.77 |
| Buland and Omre | 0.176 (0.092 to 0.302) | 0.116 | 0.033 | 0.60 |

**Held-out prior, SeReMpy well.**

| Estimate | RMSE $V_p$, mean (range) | RMSE $V_s$, mean | RMSE $\rho$, mean | Coverage $V_p$ |
| --- | --- | --- | --- | --- |
| ES-MDA | 0.171 (0.158 to 0.207) | 0.126 | 0.059 | 0.70 |
| iES-LM | 0.188 (0.174 to 0.207) | 0.137 | 0.066 | 0.83 |
| Prior mean | 0.240 (0.237 to 0.245) | 0.171 | 0.089 | 0.82 |
| Buland and Omre | 0.167 (0.156 to 0.188) | 0.123 | 0.057 | 0.73 |

These results lead to the following plain conclusions.

- Both ensemble methods beat the prior mean for the velocities in all three settings. For density on the six-layer target, ES-MDA does not beat the prior mean, and iES-LM beats it only slightly.
- **Neither ensemble method beats the Buland and Omre benchmark** in RMSE. The problem is nearly linear at this noise level, so the analytic Gaussian solution is hard to improve on. ES-MDA ties with it on the published test and on the six-layer target and loses to it on the well with the held-out prior. iES-LM loses to it in all three settings (paired Wilcoxon test, $p < 0.05$).
- ES-MDA has a lower RMSE than iES-LM in all three settings. iES-LM makes a single update in all seeds, stops by Eq. 43 and costs two forward runs against five. Its wider envelopes bring the coverage of the velocities closer to 0.8 in all three settings, and the result for density is mixed.
- The data are synthetic and the prior is Gaussian, so these numbers do not carry over to field data without a new study.

The iterative core also reproduces the synthetic linear example of Section 5.1 of Ma and Bi (2019), whose analytic maximum-likelihood solution is 4.76543. The core gives 4.76640, 4.76599 and 4.76385 for 10, 100 and 500 members, against 4.76552, 4.76528 and 4.7654 in Fig. 1 of the paper.

## Your own data

The operation `invert` reads two tables. The prior table has the columns time (s), vp (km/s), vs (km/s) and rho (g/cm³) on a regular time grid. The seismic table has a time column and one column per incidence angle, headed by the angle in degrees, on the midpoints of that grid, so it has one row fewer. The prior spread is a fraction of the mean of each property, with the correlation between the properties of the SeReMpy well. The wavelet is a 64-sample Ricker wavelet at a chosen frequency, so traces of field data need a wavelet of that kind and a known noise variance.

## A file of your own

On the tab for your data, press **Prior model** and **Angle traces**. The buttons offer the JSON files of PERD's file manager, and the operation reads the chosen ones itself. The files are lists of records with the names of the columns above, such as `[{"time": 1.8, "vp": 2.9, "vs": 1.5, "rho": 2.3}, ...]` and `[{"time": 1.801, "15": 0.012, "30": 0.009, "45": 0.004}, ...]`. `python tools/to_json.py traces.csv` turns a CSV file into one. In a call from Python, pass connected files as `prior_data` and `seismic_data`, or CSV text as `prior_csv` and `seismic_csv`.

## Files

| File | Content |
| --- | --- |
| `workflow.py` | The PERD operations |
| `page.py` | The page |
| `ensemble_inversion.py` | The method in English terms, importable without PERD |
| `serempy_lite.py` | A re-implementation of the SeReMpy functions in use, checked against the SeReMpy traces |
| `ieslm.py` | The iES-LM algorithm of the thesis, unchanged |
| `bateria.py`, `sensibilidade.py`, `experimento_elastico.py` | The original experiments, which now run without SeReMpy |
| `docs/UPSTREAM_README.md` | The original README, with the sensitivity study and the notes on the paper |

## Changes from the original

- SeReMpy is not on PyPI, and PERD workspaces have no internet access, so `serempy_lite.py` replaces the library. It reproduces the SeReMpy traces to within $10^{-7}$ and the published runs to within $10^{-8}$. The script `teste_buland_omre.py` uses its own `SeismicInversion`, which may differ from that of SeReMpy in detail.
- The default prior is held out, as described above.
- The prior mean and the Buland and Omre inversion are new benchmarks.

## Credits, licence and data

The code is © 2026 Lucas Tomio under the MIT licence, see `LICENSE`. The forward model and the ES-MDA update follow SeReMpy, © 2020 Dario Grana, MIT licence, see `THIRD_PARTY.md`.

The two data files in `data/` come from SeReMpy under its MIT licence (Grana, Mukerji and Doyen, 2021, Seismic Reservoir Modeling, Wiley, and Grana and de Figueiredo, 2021, SeReMpy, Geophysics 86, F61 to F69). The well log and the traces are synthetic, and the traces carry no noise. The workflow adds noise to observations that it computes from the true profile.
