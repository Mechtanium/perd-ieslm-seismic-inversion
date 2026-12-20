"""Elastic seismic inversion with iES-LM and ES-MDA, importable without PERD.

This module wraps the thesis code of Lucas Tomio (``ieslm.py``, ``prior.py``, ``forward_elastico.py``, ``metricas.py``, ``referencia.py``) behind an English interface. It estimates P-wave velocity, S-wave velocity and density from three-angle seismic traces with two ensemble methods and scores them against the true profile and against two benchmarks.

The two ensemble methods are the following.

- ES-MDA, the ensemble smoother with multiple data assimilation, with a fixed sequence of inflation factors.
- iES-LM, the iterative ensemble smoother of Ma and Bi (2019) with a Levenberg and Marquardt step, whose regularization adapts at each iteration.

The two benchmarks are the following.

- The prior mean, the estimate before any seismic data are used.
- The Bayesian linearized inversion of Buland and Omre (2003), an analytic Gaussian solution with the same prior.

The original experiment builds the prior trend and the prior covariance from the very profile that it later scores. The setting ``prior="reference"`` keeps that procedure and reproduces the published numbers. The default ``prior="held_out"`` builds a constant prior mean and the covariance from the SeReMpy well log, and the default target is a synthetic layered profile, so the scored profile never shapes the prior.
"""

from __future__ import annotations

import csv
import io
import time as clock
from dataclasses import dataclass, field, replace

import numpy as np

import dados
import forward_elastico as fe
import ieslm
import metricas as mt
import prior as pr
import referencia as ref
import serempy_lite as sl

#: Target names of this module and the matching names of ``referencia.ALVOS``.
TARGETS = {"layered": "6 camadas", "layered12": "12 camadas", "smoothed": "suavizado", "well": "poço"}
PRIORS = ("held_out", "reference")
PROPERTIES = ("Vp", "Vs", "rho")
UNITS = {"Vp": "km/s", "Vs": "km/s", "rho": "g/cm³"}
METHODS = ("ES-MDA", "iES-LM", "Prior mean", "Buland-Omre")
#: Noise variance of the SeReMpy seismic inversion driver, used by the published test T01.
SEREMPY_NOISE_VARIANCE = 1e-4
Z90 = 1.2815515655446004  # standard normal quantile of 0.9


@dataclass(frozen=True)
class Settings:
    """Inputs of one inversion.

    The defaults of the methods are those of the published test T01, which follows the SeReMpy driver. Only ``target`` and ``prior`` differ, as explained in the module docstring.
    """

    target: str = "layered"
    prior: str = "held_out"
    seed: int = 42
    ensemble_size: int = 500
    noise_variance: float = SEREMPY_NOISE_VARIANCE
    assimilations: int = 4
    alpha_ratio: float = 1.0
    gamma0: float = 1.0
    noise_factor: float = 4.0
    max_iterations: int = 10
    wavelet_hz: float = 45.0
    angles: tuple = (15.0, 30.0, 45.0)
    bounds: bool = False

    def check(self) -> None:
        """Raise ``ValueError`` with a message that names the problem and the fix."""
        if self.target not in TARGETS:
            raise ValueError(f"target must be one of {', '.join(TARGETS)}, not {self.target!r}.")
        if self.prior not in PRIORS:
            raise ValueError(f"prior must be 'held_out' or 'reference', not {self.prior!r}.")
        limits = {
            "seed": (self.seed, 0, 2**31 - 1),
            "ensemble_size": (self.ensemble_size, 10, 2000),
            "noise_variance": (self.noise_variance, 1e-8, 1.0),
            "assimilations": (self.assimilations, 1, 20),
            "alpha_ratio": (self.alpha_ratio, 0.1, 10.0),
            "gamma0": (self.gamma0, 1e-3, 100.0),
            "noise_factor": (self.noise_factor, 0.0, 100.0),
            "max_iterations": (self.max_iterations, 1, 50),
            "wavelet_hz": (self.wavelet_hz, 5.0, 150.0),
        }
        for name, (value, low, high) in limits.items():
            if not (np.isfinite(value) and low <= value <= high):
                raise ValueError(f"{name} must lie between {low} and {high}, not {value}.")
        if not 1 <= len(self.angles) <= 6 or not all(0 <= a < 80 for a in self.angles):
            raise ValueError("angles must hold one to six incidence angles between 0 and 80 degrees, such as '15,30,45'.")


def parse_angles(text: str) -> tuple:
    """Read incidence angles in degrees from a text such as ``"15,30,45"``."""
    try:
        angles = tuple(float(part) for part in str(text).replace(";", ",").split(",") if part.strip())
    except ValueError:
        raise ValueError(f"angles must be numbers separated by commas, such as '15,30,45', not {text!r}.") from None
    if not angles:
        raise ValueError("angles is empty. Give one to six angles in degrees, such as '15,30,45'.")
    return angles


def published_settings(seed: int = 42) -> Settings:
    """Settings of the published test T01, with the prior taken from the scored well."""
    return Settings(target="well", prior="reference", seed=seed)


# ---------------------------------------------------------------- scenario
def _truth(target: str, seed: int) -> dict:
    model = ref.alvo_por_nome(TARGETS[target], seed)
    return dados.carrega_dados() if model is None else model


def _well_statistics(nm: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Constant prior mean, covariance and log covariance from the SeReMpy well log."""
    well = dados.carrega_dados()
    logs = np.hstack([well["Vp"], well["Vs"], well["Rho"]])
    trend = np.tile(logs.mean(axis=0), (nm, 1))
    return trend, np.cov(logs.T), np.cov(np.log(logs).T)


def scenario(settings: Settings) -> dict:
    """Forward model, noisy observations, prior ensemble and bounds for one run.

    With ``target="well"`` and ``prior="reference"`` the scenario is the one of ``bateria.cenario`` for the test T01, number for number.
    """
    settings.check()
    truth = _truth(settings.target, settings.seed)
    Time, dt = truth["Time"], truth["dt"]
    Vp, Vs, Rho = truth["Vp"], truth["Vs"], truth["Rho"]
    nm = Vp.shape[0]
    true_model = fe.empilha(Vp, Vs, Rho)
    g, wavelet = fe.monta_forward(Time, dt, freq=settings.wavelet_hz, ntw=64, theta=settings.angles)
    clean = g(true_model)
    snr = float(np.std(clean)) / np.sqrt(settings.noise_variance)
    d_obs, C_D = fe.adiciona_ruido(clean, snr, np.random.default_rng(settings.seed))
    if settings.prior == "reference":
        trend = np.hstack([pr.tendencia_suave(x, ordem=3, corte=0.04) for x in (Vp, Vs, Rho)])
        logs = np.hstack([Vp, Vs, Rho])
        sigma0, log_sigma0 = np.cov(logs.T), np.cov(np.log(logs).T)
    else:
        trend, sigma0, log_sigma0 = _well_statistics(nm)
    ensemble = pr.conjunto_prior_multivariado(
        trend, settings.ensemble_size, dt, sigma0, comprimento_correlacao=5.0 * dt, rng=np.random.default_rng(settings.seed)
    )
    if settings.bounds:
        source = np.hstack([Vp, Vs, Rho]) if settings.prior == "reference" else np.hstack(
            [dados.carrega_dados()[k] for k in ("Vp", "Vs", "Rho")]
        )
        low = np.vstack([np.full((nm, 1), 0.7 * source[:, i].min()) for i in range(3)])
        high = np.vstack([np.full((nm, 1), 1.3 * source[:, i].max()) for i in range(3)])
        limits = (low, high)
    else:
        limits = (-np.inf, np.inf)
    return dict(
        Time=Time, dt=dt, nm=nm, truth=true_model, g=g, wavelet=wavelet, d_obs=d_obs, C_D=C_D, clean=clean,
        prior=ensemble, trend=trend, log_sigma0=log_sigma0, limits=limits, settings=settings,
    )


# ----------------------------------------------------------------- methods
def run_esmda(sc: dict) -> tuple[np.ndarray, list, int]:
    """ES-MDA as in ``experimento_elastico.roda_esmda``. Returns the ensemble, the misfit history and the cost."""
    s = sc["settings"]
    np.random.seed(s.seed)  # the SeReMpy update draws from NumPy's global generator
    C_D_inv = np.linalg.inv(sc["C_D"])
    M = sc["prior"].copy()
    G = sc["g"](M)
    history = [ieslm.desajuste_medio(sc["d_obs"], G, C_D_inv)]
    for alpha in mt.sequencia_alpha_esmda(s.assimilations, razao=s.alpha_ratio):
        M, _ = sl.EnsembleSmootherMDA(M, sc["d_obs"], G, alpha, sc["C_D"])
        M = np.clip(M, sc["limits"][0], sc["limits"][1])
        G = sc["g"](M)
        history.append(ieslm.desajuste_medio(sc["d_obs"], G, C_D_inv))
    return M, history, s.assimilations + 1


def run_ieslm(sc: dict) -> ieslm.ResultadoIESLM:
    """iES-LM of ``ieslm.py`` with the stopping rule of Eq. 43 unless ``noise_factor`` is 0."""
    s = sc["settings"]
    return ieslm.ieslm(
        prior=sc["prior"], d_obs=sc["d_obs"], g=sc["g"], C_D=sc["C_D"], gamma0=s.gamma0, max_iter=s.max_iterations,
        eta1=1e-4, eta2=1e-2, limites=sc["limits"], fator_ruido=s.noise_factor or None,
        rng=np.random.default_rng(s.seed),
    )


def run_buland_omre(sc: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Analytic linearized Bayesian inversion with the same prior trend. Returns the median, P10 and P90."""
    s, nm = sc["settings"], sc["nm"]
    corr = pr.covariancia_espacial(nm, sc["dt"], 5.0 * sc["dt"])
    sigma_prior = np.kron(sc["log_sigma0"], corr)
    Vp, Vs, Rho = (sc["trend"][:, i] for i in range(3))
    median, low95, high95, _ = sl.SeismicInversion(
        sc["d_obs"], None, Vp, Vs, Rho, sigma_prior, sc["C_D"], sc["wavelet"], np.asarray(s.angles), 3
    )
    mu = np.log(median)
    sd = (np.log(high95) - np.log(low95)) / (2 * 1.96)
    return median, np.exp(mu - Z90 * sd), np.exp(mu + Z90 * sd)


# ----------------------------------------------------------------- scoring
@dataclass
class Score:
    """Scores of one estimate of one property."""

    rmse: float
    coverage: float
    width: float

    @property
    def calibration_error(self) -> float:
        return abs(self.coverage - 0.8)


def score_ensemble(M: np.ndarray, truth: np.ndarray) -> list[Score]:
    """RMSE of the ensemble mean, P10 to P90 coverage and mean width, per property."""
    out = []
    for prop, true in zip(fe.desempilha(M), fe.desempilha(truth)):
        out.append(Score(mt.rmse(prop, true), mt.taxa_cobertura(prop, true), mt.largura_envelope(prop)))
    return out


def score_interval(mid: np.ndarray, p10: np.ndarray, p90: np.ndarray, truth: np.ndarray) -> list[Score]:
    out = []
    for m, lo, hi, true in zip(fe.desempilha(mid), fe.desempilha(p10), fe.desempilha(p90), fe.desempilha(truth)):
        t = true.ravel()
        out.append(Score(
            float(np.sqrt(np.mean((m.ravel() - t) ** 2))),
            float(np.mean((t >= lo.ravel()) & (t <= hi.ravel()))),
            float(np.mean(hi.ravel() - lo.ravel())),
        ))
    return out


@dataclass
class Comparison:
    """Results of the four estimates on one scenario."""

    settings: Settings
    scores: dict  # method -> list of three Score
    evaluations: dict  # method -> number of forward-model runs
    seconds: dict  # method -> wall time
    misfit: dict  # method -> list of normalized misfits per iteration
    ieslm_iterations: int
    stop_reason: str
    profiles: dict = field(default_factory=dict)  # name -> (3*nm,) array
    time: np.ndarray | None = None


def compare(settings: Settings, keep_profiles: bool = True) -> Comparison:
    """Run ES-MDA, iES-LM and both benchmarks on one scenario and score them against the true profile."""
    sc = scenario(settings)
    truth = sc["truth"]
    started = clock.perf_counter()
    M_mda, hist_mda, cost_mda = run_esmda(sc)
    t_mda = clock.perf_counter() - started
    started = clock.perf_counter()
    res = run_ieslm(sc)
    t_lm = clock.perf_counter() - started
    started = clock.perf_counter()
    bo = run_buland_omre(sc)
    t_bo = clock.perf_counter() - started
    M_lm = res.conjunto
    scores = {
        "ES-MDA": score_ensemble(M_mda, truth),
        "iES-LM": score_ensemble(M_lm, truth),
        "Prior mean": score_ensemble(sc["prior"], truth),
        "Buland-Omre": score_interval(*bo, truth),
    }
    out = Comparison(
        settings=settings, scores=scores,
        evaluations={"ES-MDA": cost_mda, "iES-LM": res.n_avaliacoes, "Prior mean": 0, "Buland-Omre": 0},
        seconds={"ES-MDA": t_mda, "iES-LM": t_lm, "Prior mean": 0.0, "Buland-Omre": t_bo},
        misfit={"ES-MDA": hist_mda, "iES-LM": list(res.desajuste)},
        ieslm_iterations=res.iteracao_final, stop_reason=res.motivo_parada,
    )
    if keep_profiles:
        p = lambda M, q: np.percentile(M, q, axis=1)  # noqa: E731
        out.time = np.asarray(sc["Time"]).ravel()
        out.profiles = {
            "truth": truth.ravel(), "prior": sc["prior"].mean(axis=1),
            "mda_mean": M_mda.mean(axis=1), "mda_p10": p(M_mda, 10), "mda_p90": p(M_mda, 90),
            "lm_mean": M_lm.mean(axis=1), "lm_p10": p(M_lm, 10), "lm_p90": p(M_lm, 90),
            "bo": bo[0].ravel(),
        }
    return out


def battery(settings: Settings, seeds: int):
    """Yield one ``Comparison`` per seed, from ``settings.seed`` on, with paired seeds for all methods."""
    if not 1 <= seeds <= 50:
        raise ValueError(f"seeds must lie between 1 and 50, not {seeds}.")
    for k in range(seeds):
        yield compare(replace(settings, seed=settings.seed + k), keep_profiles=False)


# -------------------------------------------------------------- user data
PRIOR_COLUMNS = ("time", "vp", "vs", "rho")


def _read_table(text: str, what: str) -> tuple[list[str], np.ndarray]:
    rows = [row for row in csv.reader(io.StringIO(text.strip())) if row and any(c.strip() for c in row)]
    if len(rows) < 3:
        raise ValueError(f"The {what} table needs a header line and at least two rows of numbers.")
    header = [c.strip().lower() for c in rows[0]]
    try:
        values = np.array([[float(c) for c in row] for row in rows[1:]], dtype=float)
    except ValueError:
        raise ValueError(f"The {what} table holds a cell that is not a number. Remove text below the header line.") from None
    if values.shape[1] != len(header) or not np.all(np.isfinite(values)):
        raise ValueError(f"The {what} table has rows of unequal length or empty cells.")
    return header, values


def example_prior_csv() -> str:
    """Prior low-frequency model for the bundled SeReMpy well, as in the SeReMpy driver (a smooth trend of the log)."""
    well = dados.carrega_dados()
    trend = [pr.tendencia_suave(well[k], ordem=3, corte=0.04).ravel() for k in ("Vp", "Vs", "Rho")]
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(PRIOR_COLUMNS)
    for i, t in enumerate(well["Time"].ravel()):
        w.writerow([f"{t:.4f}"] + [f"{x[i]:.6f}" for x in trend])
    return out.getvalue()


def example_seismic_csv() -> str:
    """The three angle traces shipped with SeReMpy (15, 30 and 45 degrees, noise free)."""
    well = dados.carrega_dados()
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["time", "15", "30", "45"])
    for i, t in enumerate(well["TimeSeis"].ravel()):
        w.writerow([f"{t:.4f}"] + [f"{well[k][i, 0]:.8f}" for k in ("Snear", "Smid", "Sfar")])
    return out.getvalue()


def invert_tables(
    prior_csv: str, seismic_csv: str, noise_variance: float, prior_cv: float, ensemble_size: int, seed: int,
    wavelet_hz: float, method: str,
) -> tuple[np.ndarray, dict]:
    """Invert user traces for Vp, Vs and density.

    ``prior_csv`` holds the columns time (s), vp (km/s), vs (km/s) and rho (g/cm³) on a regular time grid of ``nm`` samples. ``seismic_csv`` holds a time column and one column per incidence angle, with the angle in degrees as the header, on the ``nm - 1`` midpoints of that grid. The prior spread is ``prior_cv`` times the mean of each property, with the correlation between properties of the SeReMpy well log.

    :returns: the time axis and a dictionary of mean, P10 and P90 profiles per property.
    """
    if method not in ("iES-LM", "ES-MDA"):
        raise ValueError(f"method must be 'iES-LM' or 'ES-MDA', not {method!r}.")
    if not (0.001 <= prior_cv <= 0.5):
        raise ValueError(f"prior_cv must lie between 0.001 and 0.5, not {prior_cv}.")
    header, model = _read_table(prior_csv, "prior")
    if tuple(header[:4]) != PRIOR_COLUMNS:
        raise ValueError(f"The prior table needs the columns {', '.join(PRIOR_COLUMNS)} in this order, not {', '.join(header)}.")
    if np.any(model[:, 1:4] <= 0):
        raise ValueError("The prior table holds a velocity or a density that is not positive.")
    Time = model[:, [0]]
    steps = np.diff(Time.ravel())
    if np.any(steps <= 0) or np.ptp(steps) > 1e-6 * max(abs(steps.mean()), 1e-12):
        raise ValueError("The time column of the prior table must increase in equal steps.")
    dt = float(steps.mean())
    nm = model.shape[0]
    sheader, seis = _read_table(seismic_csv, "seismic")
    if sheader[0] != "time" or len(sheader) < 2:
        raise ValueError("The seismic table needs a time column followed by one column per angle, headed by the angle in degrees.")
    angles = parse_angles(",".join(sheader[1:]))
    if seis.shape[0] != nm - 1:
        raise ValueError(f"The seismic table needs {nm - 1} rows, one fewer than the prior table, but it has {seis.shape[0]}.")
    settings = Settings(seed=seed, ensemble_size=ensemble_size, noise_variance=noise_variance, wavelet_hz=wavelet_hz, angles=angles)
    settings.check()
    g, _ = fe.monta_forward(Time, dt, freq=wavelet_hz, ntw=64, theta=angles)
    d_obs = seis[:, 1:].T.reshape(-1, 1)  # angles one after another, as in forward_elastico
    C_D = noise_variance * np.eye(d_obs.shape[0])
    trend = model[:, 1:4]
    _, sigma_well, _ = _well_statistics(nm)
    sd_well = np.sqrt(np.diag(sigma_well))
    correlation = sigma_well / np.outer(sd_well, sd_well)
    sd = prior_cv * trend.mean(axis=0)
    sigma0 = correlation * np.outer(sd, sd)
    ensemble = pr.conjunto_prior_multivariado(trend, ensemble_size, dt, sigma0, comprimento_correlacao=5.0 * dt, rng=np.random.default_rng(seed))
    sc = dict(prior=ensemble, d_obs=d_obs, g=g, C_D=C_D, limits=(-np.inf, np.inf), settings=settings)
    M = run_esmda(sc)[0] if method == "ES-MDA" else run_ieslm(sc).conjunto
    out = {}
    for name, prop in zip(PROPERTIES, fe.desempilha(M)):
        out[name] = (prop.mean(axis=1), np.percentile(prop, 10, axis=1), np.percentile(prop, 90, axis=1))
    return Time.ravel(), out


def profiles_csv(time: np.ndarray, profiles: dict) -> str:
    """CSV text with the time and the mean, P10 and P90 of each property."""
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["time"] + [f"{p}_{s}" for p in PROPERTIES for s in ("mean", "p10", "p90")])
    for i, t in enumerate(time):
        w.writerow([f"{t:.4f}"] + [f"{profiles[p][k][i]:.6f}" for p in PROPERTIES for k in range(3)])
    return out.getvalue()


def example_well_csv() -> str:
    """The SeReMpy well log with the columns time, vp, vs and rho."""
    well = dados.carrega_dados()
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(PRIOR_COLUMNS)
    for i, t in enumerate(well["Time"].ravel()):
        w.writerow([f"{t:.4f}"] + [f"{well[k][i, 0]:.7f}" for k in ("Vp", "Vs", "Rho")])
    return out.getvalue()


def forward_tables(logs_csv: str, angles: tuple, wavelet_hz: float) -> str:
    """Synthetic angle traces, as CSV text, from logs in the format of the prior table."""
    header, model = _read_table(logs_csv, "logs")
    if tuple(header[:4]) != PRIOR_COLUMNS:
        raise ValueError(f"The logs table needs the columns {', '.join(PRIOR_COLUMNS)} in this order, not {', '.join(header)}.")
    if np.any(model[:, 1:4] <= 0):
        raise ValueError("The logs table holds a velocity or a density that is not positive.")
    Settings(wavelet_hz=wavelet_hz, angles=tuple(angles)).check()
    Time = model[:, [0]]
    steps = np.diff(Time.ravel())
    if np.any(steps <= 0) or np.ptp(steps) > 1e-6 * max(abs(steps.mean()), 1e-12):
        raise ValueError("The time column of the logs table must increase in equal steps.")
    wavelet, _ = sl.RickerWavelet(wavelet_hz, float(steps.mean()), 64)
    seis, tseis = sl.SeismicModel(model[:, 1], model[:, 2], model[:, 3], Time, angles, wavelet)
    traces = seis.reshape(len(angles), -1)
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["time"] + [f"{a:g}" for a in angles])
    for i, t in enumerate(tseis.ravel()):
        w.writerow([f"{t:.4f}"] + [f"{traces[k, i]:.8f}" for k in range(len(angles))])
    return out.getvalue()
