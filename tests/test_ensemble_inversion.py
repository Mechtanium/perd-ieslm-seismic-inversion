"""The method module: reproduction of the published test T01, the held-out prior and the benchmarks."""

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import ensemble_inversion as ei

ROOT = Path(__file__).resolve().parents[1]


def published_rows():
    with open(ROOT / "resultados" / "bateria" / "bateria.csv", encoding="utf-8") as f:
        return {int(r["semente"]): r for r in csv.DictReader(f) if r["teste"] == "T01"}


@pytest.mark.parametrize("seed", [42, 43])
def test_the_published_t01_runs_are_reproduced(seed):
    row = published_rows()[seed]
    c = ei.compare(ei.published_settings(seed), keep_profiles=False)
    for i, prop in enumerate(ei.PROPERTIES):
        for method, suffix in (("ES-MDA", "mda"), ("iES-LM", "lm")):
            s = c.scores[method][i]
            assert s.rmse == pytest.approx(float(row[f"rmse_{prop}_{suffix}"]), rel=1e-8)
            assert s.coverage == pytest.approx(float(row[f"cob_{prop}_{suffix}"]))
    assert c.evaluations["ES-MDA"] == int(row["aval_mda"]) and c.evaluations["iES-LM"] == int(row["aval_lm"])


def test_the_held_out_prior_ignores_the_scored_profile():
    a = ei.scenario(ei.Settings(target="layered", seed=5))
    b = ei.scenario(ei.Settings(target="smoothed", seed=5))
    assert not np.allclose(a["truth"], b["truth"])
    assert np.array_equal(a["prior"], b["prior"])
    ref = ei.scenario(ei.Settings(target="layered", prior="reference", seed=5))
    assert not np.array_equal(a["prior"], ref["prior"])


def test_the_noise_has_the_requested_variance():
    sc = ei.scenario(ei.Settings(target="well", noise_variance=1e-4))
    assert np.allclose(np.diag(sc["C_D"]), 1e-4)
    assert np.var(sc["d_obs"] - sc["clean"]) == pytest.approx(1e-4, rel=0.15)


def test_the_methods_beat_the_prior_mean_on_the_velocities():
    c = ei.compare(ei.Settings(seed=42))
    for method in ("ES-MDA", "iES-LM", "Buland-Omre"):
        for i in (0, 1):
            assert c.scores[method][i].rmse < c.scores["Prior mean"][i].rmse
    assert c.profiles["truth"].size == 3 * c.time.size
    assert np.all(c.profiles["lm_p10"] <= c.profiles["lm_p90"])


def test_the_battery_pairs_the_seeds():
    comps = list(ei.battery(ei.Settings(ensemble_size=100), 3))
    assert [c.settings.seed for c in comps] == [42, 43, 44]
    assert len({round(c.scores["ES-MDA"][0].rmse, 10) for c in comps}) == 3


def test_a_run_repeats_itself():
    s = ei.Settings(ensemble_size=100, seed=7)
    assert ei.compare(s).scores["iES-LM"][0].rmse == ei.compare(s).scores["iES-LM"][0].rmse


@pytest.mark.parametrize(
    "change, message",
    [({"target": "mars"}, "target"), ({"prior": "truth"}, "prior"), ({"ensemble_size": 1}, "ensemble_size"), ({"angles": (95.0,)}, "angles")],
)
def test_bad_settings_name_the_problem(change, message):
    with pytest.raises(ValueError, match=message):
        replace(ei.Settings(), **change).check()


def test_angles_are_parsed_and_checked():
    assert ei.parse_angles("15, 30,45") == (15.0, 30.0, 45.0)
    with pytest.raises(ValueError, match="angles"):
        ei.parse_angles("fifteen")


def test_the_example_inversion_improves_on_its_prior():
    time, profiles = ei.invert_tables(ei.example_prior_csv(), ei.example_seismic_csv(), 1e-4, 0.05, 300, 1, 45.0, "iES-LM")
    well = ei.dados.carrega_dados()
    trend = np.array([[float(x) for x in line.split(",")] for line in ei.example_prior_csv().splitlines()[1:]])
    for k, key in enumerate(("Vp", "Vs", "Rho")):
        truth = well[key].ravel()
        name = ei.PROPERTIES[k]
        assert np.sqrt(np.mean((profiles[name][0] - truth) ** 2)) < np.sqrt(np.mean((trend[:, k + 1] - truth) ** 2))
    assert ei.profiles_csv(time, profiles).startswith("time,Vp_mean,Vp_p10,Vp_p90")


def test_user_tables_are_checked():
    seismic = ei.example_seismic_csv()
    with pytest.raises(ValueError, match="columns time, vp, vs, rho"):
        ei.invert_tables("a,b,c,d\n1,2,3,4\n2,3,4,5\n", seismic, 1e-4, 0.05, 100, 1, 45.0, "iES-LM")
    short = "\n".join(seismic.splitlines()[:-1])
    with pytest.raises(ValueError, match="rows"):
        ei.invert_tables(ei.example_prior_csv(), short, 1e-4, 0.05, 100, 1, 45.0, "iES-LM")
    with pytest.raises(ValueError, match="method"):
        ei.invert_tables(ei.example_prior_csv(), seismic, 1e-4, 0.05, 100, 1, 45.0, "magic")


def test_forward_tables_reproduce_the_shipped_traces():
    text = ei.forward_tables(ei.example_well_csv(), (15.0, 30.0, 45.0), 45.0)
    ours = np.array([[float(x) for x in line.split(",")] for line in text.splitlines()[1:]])
    shipped = np.array([[float(x) for x in line.split(",")] for line in ei.example_seismic_csv().splitlines()[1:]])
    assert np.max(np.abs(ours - shipped)) < 1e-6
