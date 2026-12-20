"""Re-implementation of the SeReMpy functions that this project uses.

The original project imports these functions from the SeReMpy library by Dario Grana (MIT licence, https://github.com/dariograna/SeReMpy). SeReMpy is not published on PyPI, and PERD workspaces have no internet access at run time, so the rework ships this small re-implementation instead. The names, the arguments and the conventions follow ``SeReMpy.Inversion``.

The functions are checked against the seismic traces that SeReMpy ships in ``data/data5seis.dat``. The traces are reproduced to within 1e-7, which is the precision of the file (see ``tests/test_serempy_lite.py``).

References:

- Grana, Mukerji and Doyen (2021), Seismic Reservoir Modeling, Wiley.
- Grana and de Figueiredo (2021), SeReMpy, Geophysics 86, F61 to F69.
- Buland and Omre (2003), Bayesian linearized AVO inversion, Geophysics 68, 185 to 198.
- Emerick and Reynolds (2013), Ensemble smoother with multiple data assimilation, Computers and Geosciences 55, 3 to 15.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "RickerWavelet",
    "DifferentialMatrix",
    "WaveletMatrix",
    "AkiRichardsCoefficientsMatrix",
    "SeismicModel",
    "EnsembleSmootherMDA",
    "SeismicInversion",
]


def RickerWavelet(freq, dt, ntw):
    """Ricker wavelet with peak frequency ``freq`` (Hz), step ``dt`` (s) and ``ntw`` samples.

    :returns: the wavelet and its time axis, centred so that the peak is at sample ``round(ntw / 2)``.
    """
    tmin = -dt * np.round(ntw / 2)
    tw = tmin + dt * np.arange(int(ntw))
    a = (np.pi * freq * tw) ** 2
    w = (1.0 - 2.0 * a) * np.exp(-a)
    return w, tw


def DifferentialMatrix(nt, nv):
    """Block matrix of first differences, of shape ``(nv*(nt-1), nv*nt)``.

    The product with a stacked vector of ``nv`` properties returns ``x[k+1] - x[k]`` for each property.
    """
    one = np.zeros((nt - 1, nt))
    idx = np.arange(nt - 1)
    one[idx, idx] = -1.0
    one[idx, idx + 1] = 1.0
    return np.kron(np.eye(nv), one)


def WaveletMatrix(wavelet, nv, ntheta):
    """Convolution matrix of shape ``(ntheta*(nv-1), ntheta*(nv-1))``.

    The wavelet is centred on its maximum, so the product equals a "same" convolution of a reflectivity series of ``nv - 1`` samples per angle.
    """
    wavelet = np.asarray(wavelet, dtype=float).ravel()
    n = nv - 1
    imax = int(np.argmax(wavelet))
    j, k = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    lag = imax + j - k
    inside = (lag >= 0) & (lag < wavelet.size)
    block = np.where(inside, wavelet[np.clip(lag, 0, wavelet.size - 1)], 0.0)
    return np.kron(np.eye(ntheta), block)


def AkiRichardsCoefficientsMatrix(Vp, Vs, theta, nv):
    """Linearized Aki and Richards coefficients for log-property contrasts.

    :returns: the matrix of shape ``(ntheta*(nm-1), nv*(nm-1))`` that maps the differences of ``log Vp``, ``log Vs`` and ``log rho`` to the reflectivity at each angle in ``theta`` (degrees).
    """
    Vp = np.asarray(Vp, dtype=float).ravel()
    Vs = np.asarray(Vs, dtype=float).ravel()
    n = Vp.size - 1
    avgvp = 0.5 * (Vp[:-1] + Vp[1:])
    avgvs = 0.5 * (Vs[:-1] + Vs[1:])
    k2 = (avgvs / avgvp) ** 2
    rows = []
    for angle in np.asarray(theta, dtype=float).ravel():
        t = np.deg2rad(angle)
        cp = 0.5 * (1.0 + np.tan(t) ** 2) * np.ones(n)
        cs = -4.0 * k2 * np.sin(t) ** 2
        cr = 0.5 * (1.0 - 4.0 * k2 * np.sin(t) ** 2)
        blocks = [np.diag(cp), np.diag(cs), np.diag(cr)][:nv]
        rows.append(np.hstack(blocks))
    return np.vstack(rows)


def SeismicModel(Vp, Vs, Rho, Time, theta, wavelet):
    """Synthetic angle gathers from elastic logs, by convolution of linearized reflectivity.

    :returns: the stacked traces of shape ``(ntheta*(nm-1), 1)``, angles one after another, and the seismic time, the midpoints of ``Time``.
    """
    Vp = np.asarray(Vp, dtype=float).ravel()
    Vs = np.asarray(Vs, dtype=float).ravel()
    Rho = np.asarray(Rho, dtype=float).ravel()
    wavelet = np.asarray(wavelet, dtype=float).ravel()
    theta = np.asarray(theta, dtype=float).ravel()
    n = Vp.size - 1
    imax = int(np.argmax(wavelet))
    dlp, dls, dlr = np.diff(np.log(Vp)), np.diff(np.log(Vs)), np.diff(np.log(Rho))
    k2 = (0.5 * (Vs[:-1] + Vs[1:]) / (0.5 * (Vp[:-1] + Vp[1:]))) ** 2
    traces = []
    for angle in theta:
        t = np.deg2rad(angle)
        s2 = np.sin(t) ** 2
        r = 0.5 * (1.0 + np.tan(t) ** 2) * dlp - 4.0 * k2 * s2 * dls + 0.5 * (1.0 - 4.0 * k2 * s2) * dlr
        traces.append(np.convolve(r, wavelet)[imax:imax + n])
    seis = np.concatenate(traces).reshape(-1, 1)
    Time = np.asarray(Time, dtype=float).reshape(-1, 1)
    return seis, 0.5 * (Time[:-1] + Time[1:])


def EnsembleSmootherMDA(PriorModels, SeisData, SeisPred, alpha, sigmaerr):
    """One ES-MDA update (Emerick and Reynolds, 2013), as in SeReMpy.

    The perturbed data are drawn from NumPy's global generator, as SeReMpy does, so ``np.random.seed`` makes a run repeatable.

    :returns: the updated ensemble and the Kalman gain.
    """
    PriorModels = np.asarray(PriorModels, dtype=float)
    SeisPred = np.asarray(SeisPred, dtype=float)
    SeisData = np.asarray(SeisData, dtype=float).reshape(-1, 1)
    sigmaerr = np.asarray(sigmaerr, dtype=float)
    nd = SeisData.shape[0]
    ne = PriorModels.shape[1]
    SeisPert = SeisData @ np.ones((1, ne)) + np.sqrt(alpha * sigmaerr) @ np.random.randn(nd, ne)
    dm = PriorModels - PriorModels.mean(axis=1, keepdims=True)
    dd = SeisPred - SeisPred.mean(axis=1, keepdims=True)
    smd = dm @ dd.T / (ne - 1)
    sdd = dd @ dd.T / (ne - 1)
    KalmanGain = smd @ np.linalg.pinv(sdd + alpha * sigmaerr)
    PostModels = PriorModels + KalmanGain @ (SeisPert - SeisPred)
    return PostModels, KalmanGain


def SeismicInversion(Seis, TimeSeis, Vpprior, Vsprior, Rhoprior, sigmaprior, sigmaerr, wavelet, theta, nv):
    """Bayesian linearized AVO inversion (Buland and Omre, 2003).

    The prior is Gaussian in the logarithms of the properties, with mean ``log`` of the prior profiles and covariance ``sigmaprior``. The forward operator is linearized around the prior.

    :returns: the posterior median and the lower and upper bounds of the 95 % interval, each of shape ``(nv*nm, 1)``, and ``TimeSeis``.
    """
    mprior = np.log(np.concatenate([np.ravel(Vpprior), np.ravel(Vsprior), np.ravel(Rhoprior)])).reshape(-1, 1)
    nm = np.size(Vpprior)
    ntheta = len(np.ravel(theta))
    A = AkiRichardsCoefficientsMatrix(np.ravel(Vpprior), np.ravel(Vsprior), theta, nv)
    D = DifferentialMatrix(nm, nv)
    W = WaveletMatrix(wavelet, nm, ntheta)
    G = W @ A @ D
    S = G @ sigmaprior @ G.T + sigmaerr
    gain = np.linalg.solve(S, G @ sigmaprior).T
    mpost = mprior + gain @ (np.asarray(Seis, dtype=float).reshape(-1, 1) - G @ mprior)
    spost = sigmaprior - gain @ G @ sigmaprior
    sd = np.sqrt(np.clip(np.diag(spost), 0.0, None)).reshape(-1, 1)
    return np.exp(mpost), np.exp(mpost - 1.96 * sd), np.exp(mpost + 1.96 * sd), TimeSeis
