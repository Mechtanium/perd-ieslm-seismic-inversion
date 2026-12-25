"""Elastic seismic inversion with iES-LM and ES-MDA as a PERD workflow.

The operations serve the thesis code of Lucas Tomio, which compares the iterative ensemble smoother iES-LM of Ma and Bi (2019) with ES-MDA on the estimation of P-wave velocity, S-wave velocity and density from three-angle seismic traces. The method lives in ``ensemble_inversion.py``, and the operations import it only when they run, so importing this module stays light.

- ``compare`` runs both methods and two benchmarks on one synthetic scenario and streams the scores and the profiles.
- ``battery`` repeats ``compare`` over several paired seeds and streams the range of the scores.
- ``invert`` estimates the three profiles from traces and a prior model that the user supplies as CSV text.
- ``forward`` computes synthetic angle traces from elastic logs.
- ``example`` returns the bundled example tables, so a first run needs no upload.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any, AsyncIterator, Iterator

from perd_worker import WorkflowData, WorkflowStreamOutput, workflow

from user_files import table_of

TARGETS = ("layered", "layered12", "smoothed", "well")
PRIORS = ("held_out", "reference")
PADDING = 0.0


async def _from_thread(items: Iterator[Any]) -> AsyncIterator[Any]:
    """Run a blocking iterator in a thread, so the worker stays responsive.

    The thread stops at its next item after the caller cancels the job.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue()
    cancelled = threading.Event()
    finished = object()

    def work() -> None:
        try:
            for item in items:
                if cancelled.is_set():
                    return
                loop.call_soon_threadsafe(queue.put_nowait, item)
        finally:
            if not cancelled.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, finished)

    task = asyncio.ensure_future(asyncio.to_thread(work))
    try:
        while (item := await queue.get()) is not finished:
            yield item
        await task  # raises the error of the thread, if any
    finally:
        cancelled.set()


def _settings(
    target: str, prior: str, seed: int, ensemble_size: int, noise_variance: float, assimilations: int,
    alpha_ratio: float, gamma0: float, noise_factor: float, wavelet_hz: float, angles: str,
):
    import ensemble_inversion as ei

    s = ei.Settings(
        target=target, prior=prior, seed=int(seed), ensemble_size=int(ensemble_size), noise_variance=float(noise_variance),
        assimilations=int(assimilations), alpha_ratio=float(alpha_ratio), gamma0=float(gamma0),
        noise_factor=float(noise_factor), wavelet_hz=float(wavelet_hz), angles=ei.parse_angles(angles),
    )
    s.check()
    return s


def _row(kind: str, method: str, prop: str, index: int, *values: float) -> tuple:
    floats = [float(v) for v in values] + [PADDING] * (10 - len(values))
    return (kind, method, prop, int(index), *floats)


def _compare_rows(settings) -> Iterator[tuple]:
    import ensemble_inversion as ei

    c = ei.compare(settings)
    for method in ei.METHODS:
        for prop, s in zip(ei.PROPERTIES, c.scores[method]):
            yield _row("score", method, prop, c.evaluations[method], s.rmse, s.coverage, s.width, s.calibration_error, c.seconds[method])
    for method, history in c.misfit.items():
        for i, value in enumerate(history):
            yield _row("misfit", method, "", i, value)
    nm = c.time.size
    keys = ("truth", "prior", "mda_mean", "mda_p10", "mda_p90", "lm_mean", "lm_p10", "lm_p90", "bo")
    for k, prop in enumerate(ei.PROPERTIES):
        for i in range(nm):
            j = k * nm + i
            yield _row("profile", "", prop, i, c.time[i], *(c.profiles[key][j] for key in keys))
    yield _row("done", c.stop_reason, "", c.ieslm_iterations)


@workflow.output_stream
async def compare(
    target: str = "layered",
    prior: str = "held_out",
    seed: int = 42,
    ensemble_size: int = 500,
    noise_variance: float = 0.0001,
    assimilations: int = 4,
    alpha_ratio: float = 1.0,
    gamma0: float = 1.0,
    noise_factor: float = 4.0,
    wavelet_hz: float = 45.0,
    angles: str = "15,30,45",
) -> WorkflowStreamOutput[str, str, str, int, float, float, float, float, float, float, float, float, float, float]:
    """Invert one synthetic scenario with ES-MDA and iES-LM and score them beside two benchmarks.

    ``target`` is the true profile, one of ``layered`` (a random six-layer model), ``layered12``, ``smoothed`` or ``well`` (the SeReMpy well log). ``prior`` is ``held_out``, a constant prior mean and covariance from the well log, or ``reference``, the original procedure, where the smooth trend and covariance of the scored profile itself form the prior. The published test T01 is ``target="well"`` with ``prior="reference"``. Observations come from the true profile with Gaussian noise of variance ``noise_variance``. ``noise_factor`` is the constant of the stopping rule of Eq. 43, and 0 turns the rule off.

    The answers are rows of 14 fields, and field 0 names their kind.

    - ``("score", method, property, forward runs, RMSE, P10 to P90 coverage, mean P10 to P90 width, calibration error, seconds, 0, ...)``
    - ``("misfit", method, "", iteration, normalized misfit, 0, ...)``
    - ``("profile", "", property, sample, time, truth, prior mean, ES-MDA mean, ES-MDA P10, ES-MDA P90, iES-LM mean, iES-LM P10, iES-LM P90, Buland-Omre median)``
    - ``("done", stop reason of iES-LM, "", iteration of the returned iES-LM ensemble, 0, ...)``
    """
    settings = _settings(target, prior, seed, ensemble_size, noise_variance, assimilations, alpha_ratio, gamma0, noise_factor, wavelet_hz, angles)
    async for row in _from_thread(_compare_rows(settings)):
        yield row


def _battery_rows(settings, seeds: int) -> Iterator[tuple]:
    import numpy as np

    import ensemble_inversion as ei

    collected = {m: [] for m in ei.METHODS}
    for k, c in enumerate(ei.battery(settings, seeds), 1):
        for method in ei.METHODS:
            collected[method].append(c.scores[method])
            for prop, s in zip(ei.PROPERTIES, c.scores[method]):
                yield ("seed", method, prop, c.settings.seed, s.rmse, s.coverage, s.calibration_error, PADDING, PADDING, PADDING)
        yield ("progress", "", "", k, PADDING, PADDING, PADDING, PADDING, PADDING, PADDING)
    for method in ei.METHODS:
        for i, prop in enumerate(ei.PROPERTIES):
            rmse = np.array([s[i].rmse for s in collected[method]])
            cov = np.array([s[i].coverage for s in collected[method]])
            cal = np.abs(cov - 0.8)
            yield ("summary", method, prop, seeds, float(rmse.mean()), float(rmse.min()), float(rmse.max()), float(cov.mean()), float(cal.mean()), PADDING)


@workflow.output_stream
async def battery(
    seeds: int = 5,
    target: str = "layered",
    prior: str = "held_out",
    first_seed: int = 42,
    ensemble_size: int = 500,
    noise_variance: float = 0.0001,
    assimilations: int = 4,
    alpha_ratio: float = 1.0,
    gamma0: float = 1.0,
    noise_factor: float = 4.0,
    wavelet_hz: float = 45.0,
    angles: str = "15,30,45",
) -> WorkflowStreamOutput[str, str, str, int, float, float, float, float, float, float]:
    """Repeat ``compare`` over paired seeds and report the range of the scores.

    The seeds run from ``first_seed`` to ``first_seed + seeds - 1``. A seed sets the noise, the prior ensemble, the random target and the perturbations of both methods. The other arguments are those of ``compare``.

    The answers are rows of 10 fields.

    - ``("seed", method, property, seed, RMSE, coverage, calibration error, 0, 0, 0)``
    - ``("progress", "", "", seeds done, 0, ...)``
    - ``("summary", method, property, seeds, mean RMSE, lowest RMSE, highest RMSE, mean coverage, mean calibration error, 0)``
    """
    if not 1 <= seeds <= 50:
        raise ValueError(f"seeds must lie between 1 and 50, not {seeds}.")
    settings = _settings(target, prior, first_seed, ensemble_size, noise_variance, assimilations, alpha_ratio, gamma0, noise_factor, wavelet_hz, angles)
    async for row in _from_thread(_battery_rows(settings, seeds)):
        yield row


@workflow.unary
async def invert(
    prior_csv: str = "",
    seismic_csv: str = "",
    noise_variance: float = 0.0001,
    prior_cv: float = 0.05,
    method: str = "iES-LM",
    ensemble_size: int = 500,
    seed: int = 42,
    wavelet_hz: float = 45.0,
    prior_data: WorkflowData = None,
    seismic_data: WorkflowData = None,
) -> str:
    """Estimate Vp, Vs and density from angle traces and a prior model, and return the profiles as CSV text.

    ``prior_csv`` holds the columns time (s), vp (km/s), vs (km/s) and rho (g/cm³) on a regular grid. ``seismic_csv`` holds a time column and one column per incidence angle, headed by the angle in degrees, on the midpoints of that grid, so it has one row fewer. Empty texts stand for the bundled SeReMpy example. The wavelet is a Ricker wavelet of 64 samples at ``wavelet_hz``. ``prior_cv`` sets the prior standard deviation as a fraction of the mean of each property. ``method`` is ``iES-LM`` or ``ES-MDA``.

    The answer has the columns time and the mean, P10 and P90 of each property.

    ``prior_data`` is a file with the same columns from PERD's file manager and takes the place of ``prior_csv``.

    ``seismic_data`` is a file with the same columns from PERD's file manager and takes the place of ``seismic_csv``.
    """
    seismic_csv = await asyncio.to_thread(table_of, seismic_csv, seismic_data)
    prior_csv = await asyncio.to_thread(table_of, prior_csv, prior_data)
    import ensemble_inversion as ei

    prior_csv = prior_csv.strip() or ei.example_prior_csv()
    seismic_csv = seismic_csv.strip() or ei.example_seismic_csv()
    time, profiles = await asyncio.to_thread(
        ei.invert_tables, prior_csv, seismic_csv, float(noise_variance), float(prior_cv), int(ensemble_size), int(seed), float(wavelet_hz), method
    )
    return ei.profiles_csv(time, profiles)


@workflow.unary
async def forward(logs_csv: str = "", angles: str = "15,30,45", wavelet_hz: float = 45.0) -> str:
    """Compute synthetic angle traces from elastic logs with the linearized Aki and Richards model.

    ``logs_csv`` holds the columns time, vp, vs and rho on a regular grid, and empty text stands for the bundled SeReMpy well log. The answer is CSV text with the time of the midpoints and one trace per angle, in the format that ``invert`` reads.
    """
    import ensemble_inversion as ei

    logs_csv = logs_csv.strip() or ei.example_well_csv()
    return await asyncio.to_thread(ei.forward_tables, logs_csv, ei.parse_angles(angles), float(wavelet_hz))


@workflow.unary
def example(kind: str = "prior") -> str:
    """Return a bundled example table as CSV text.

    ``kind`` is ``prior`` for the smooth prior model of the SeReMpy well, ``seismic`` for the three noise-free SeReMpy angle traces or ``well`` for the full well log.
    """
    import ensemble_inversion as ei

    if kind == "prior":
        return ei.example_prior_csv()
    if kind == "seismic":
        return ei.example_seismic_csv()
    if kind == "well":
        return ei.example_well_csv()
    raise ValueError(f"kind must be 'prior', 'seismic' or 'well', not {kind!r}.")
