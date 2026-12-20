"""The re-implementation of SeReMpy against the traces that SeReMpy ships."""

import numpy as np
import pytest

import dados
import prior
import serempy_lite as sl


@pytest.fixture(scope="module")
def well():
    return dados.carrega_dados()


def test_seismic_model_reproduces_the_serempy_traces(well):
    wavelet, _ = sl.RickerWavelet(45, well["dt"], 64)
    seis, tseis = sl.SeismicModel(well["Vp"], well["Vs"], well["Rho"], well["Time"], [15, 30, 45], wavelet)
    shipped = np.vstack([well["Snear"], well["Smid"], well["Sfar"]])
    assert seis.shape == shipped.shape == (3 * 98, 1)
    assert np.max(np.abs(seis - shipped)) < 1e-7
    assert np.allclose(tseis, well["TimeSeis"])


def test_the_matrix_form_equals_the_convolution(well):
    wavelet, _ = sl.RickerWavelet(45, well["dt"], 64)
    theta = [15, 30, 45]
    nm = well["Vp"].shape[0]
    G = sl.WaveletMatrix(wavelet, nm, 3) @ sl.AkiRichardsCoefficientsMatrix(well["Vp"], well["Vs"], theta, 3) @ sl.DifferentialMatrix(nm, 3)
    m = np.log(np.vstack([well["Vp"], well["Vs"], well["Rho"]]))
    seis, _ = sl.SeismicModel(well["Vp"], well["Vs"], well["Rho"], well["Time"], theta, wavelet)
    assert np.allclose(G @ m, seis, atol=1e-12)


def test_the_ricker_wavelet_peaks_at_its_centre():
    w, tw = sl.RickerWavelet(45, 0.001, 64)
    assert w.size == tw.size == 64
    assert np.argmax(w) == 32 and tw[32] == pytest.approx(0.0) and w[32] == pytest.approx(1.0)


def test_es_mda_matches_a_linear_kalman_update():
    rng = np.random.default_rng(0)
    M = rng.normal(size=(2, 4000))
    H = np.array([[1.0, 0.5], [0.0, 2.0], [1.0, 1.0]])
    C_D = 0.1 * np.eye(3)
    d = np.array([[1.0], [2.0], [1.5]])
    np.random.seed(1)
    post, gain = sl.EnsembleSmootherMDA(M, d, H @ M, 1.0, C_D)
    exact = np.linalg.solve(H @ H.T + C_D, H).T
    assert np.allclose(gain, exact, atol=0.06)
    assert np.allclose(post.mean(axis=1), (exact @ d).ravel(), atol=0.06)


def test_buland_omre_recovers_a_linear_truth_with_small_noise(well):
    wavelet, _ = sl.RickerWavelet(45, well["dt"], 64)
    nm = well["Vp"].shape[0]
    trend = [prior.tendencia_suave(x).ravel() for x in (well["Vp"], well["Vs"], well["Rho"])]
    seis, _ = sl.SeismicModel(well["Vp"], well["Vs"], well["Rho"], well["Time"], [15, 30, 45], wavelet)
    sigma = np.kron(np.diag([0.003, 0.003, 0.001]), np.eye(nm))
    median, low, high, _ = sl.SeismicInversion(seis, None, *trend, sigma, 1e-6 * np.eye(seis.size), wavelet, [15, 30, 45], 3)
    assert np.all(low <= median) and np.all(median <= high)
    prior_error = np.sqrt(np.mean((trend[0] - well["Vp"].ravel()) ** 2))
    post_error = np.sqrt(np.mean((median[:nm, 0] - well["Vp"].ravel()) ** 2))
    assert post_error < prior_error
