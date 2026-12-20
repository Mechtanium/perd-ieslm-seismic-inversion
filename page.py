"""The page of the seismic inversion workflow, with the scenario on the left and the results on the right.

The Comparison tab runs ``compare`` and shows the scores of iES-LM and ES-MDA beside the prior mean and the Buland and Omre benchmark. The Seeds tab runs ``battery``. The Your data tab runs ``invert`` on uploaded traces.
"""

import perdlit as pl

from workflow import PRIORS, TARGETS, battery, compare, invert

METHODS = ("ES-MDA", "iES-LM", "Prior mean", "Buland-Omre")
PROPERTIES = (("Vp", "km/s"), ("Vs", "km/s"), ("rho", "g/cm³"))
TARGET_NAMES = {
    "layered": "Synthetic, 6 layers",
    "layered12": "Synthetic, 12 layers",
    "smoothed": "Synthetic, smoothed",
    "well": "SeReMpy well log",
}


def run_line(run: pl.Run, idle: str) -> None:
    """The state of a run in words."""
    if run.state == "running":
        pl.caption("Running. The results fill in as the answers arrive.")
    elif run.state == "error":
        pl.markdown(f"**The run failed.** `{run.error}`")
    elif run.state == "done" and run.started_at and run.finished_at:
        pl.caption(f"Finished in {run.finished_at - run.started_at:.1f} s.")
    elif run.state == "detached":
        pl.caption("The page restarted during this run. Run it again for its results.")
    else:
        pl.caption(idle)


# --------------------------------------------------------------------- sidebar
with pl.sidebar:
    pl.header("Scenario")
    target_label = pl.selectbox("True profile", [TARGET_NAMES[t] for t in TARGETS], key="target")
    target = next(t for t in TARGETS if TARGET_NAMES[t] == target_label)
    prior_label = pl.radio(
        "Prior",
        ["Held out (from the well log)", "Original (from the true profile)"],
        key="prior",
        help="The original procedure builds the prior trend and covariance from the profile that it scores, so its scores are optimistic.",
    )
    prior = PRIORS[0] if prior_label.startswith("Held") else PRIORS[1]
    pl.caption("The published test T01 uses the SeReMpy well log with the original prior.")
    seed = pl.number_input("Random seed", 0, 2**31 - 1, 42, 1, key="seed")
    noise_variance = pl.number_input("Noise variance", 0.000001, 0.1, 0.0001, 0.00001, key="noise_variance")
    angles = pl.text_input("Incidence angles (degrees)", "15,30,45", key="angles")
    wavelet_hz = pl.number_input("Ricker wavelet (Hz)", 5.0, 150.0, 45.0, 5.0, key="wavelet_hz")
    ensemble_size = pl.number_input("Ensemble size", 10, 2000, 500, 50, key="ensemble_size")
    with pl.expander("ES-MDA"):
        assimilations = pl.number_input("Assimilations", 1, 20, 4, 1, key="assimilations")
        alpha_ratio = pl.number_input(
            "Ratio of inflation factors", 0.1, 10.0, 1.0, 0.5, key="alpha_ratio", help="1 gives a constant factor equal to the number of assimilations."
        )
    with pl.expander("iES-LM"):
        gamma0 = pl.number_input("Initial gamma", 0.001, 100.0, 1.0, 0.25, key="gamma0")
        noise_factor = pl.number_input(
            "Stopping constant of Eq. 43", 0.0, 100.0, 4.0, 0.5, key="noise_factor", help="The iterations stop once the misfit falls below this constant times the number of data. 0 turns the rule off."
        )

common = {
    "target": target,
    "prior": prior,
    "ensemble_size": ensemble_size,
    "noise_variance": noise_variance,
    "assimilations": assimilations,
    "alpha_ratio": alpha_ratio,
    "gamma0": gamma0,
    "noise_factor": noise_factor,
    "wavelet_hz": wavelet_hz,
    "angles": angles,
}

# ------------------------------------------------------------------------ page
pl.title("Seismic inversion with iES-LM and ES-MDA")
pl.markdown(
    "Two ensemble smoothers estimate **P-wave velocity, S-wave velocity and density** from seismic traces at several incidence angles. "
    "ES-MDA uses a fixed sequence of inflation factors, and iES-LM adapts its regularization at each iteration. "
    "The prior mean and the analytic Bayesian inversion of Buland and Omre serve as benchmarks."
)

compare_tab, seeds_tab, data_tab = pl.tabs(["Comparison", "Seeds", "Your data"], key="tabs")

with compare_tab:
    run = pl.button("Run the comparison", callable=compare, kwargs={**common, "seed": seed}, key="compare")
    run_line(run, "A run takes about one second with 500 members.")
    pl.subheader("RMSE of the estimate of Vp (km/s)")
    columns = pl.columns(4)
    for column, method in zip(columns, METHODS):
        column.metric(method, run, field=4, fmt=".4f", where=[(0, "score"), (1, method), (2, "Vp")])
    pl.caption(
        "The prior mean and the Buland and Omre inversion are the benchmarks. With the held-out prior over 20 seeds, both ensemble methods beat the prior mean for the velocities, "
        "but neither beats the Buland and Omre inversion, and ES-MDA has a lower RMSE than iES-LM."
    )
    pl.feed(
        run,
        fields=[1, 2, 4, 5, 6, 3],
        labels=["Estimate", "Property", "RMSE", "P10 to P90 coverage (ideal 0.8)", "Mean P10 to P90 width", "Forward runs"],
        where=(0, "score"),
        height=330,
        key="scores",
        empty="The scores appear after the run.",
    )
    for prop, unit in PROPERTIES:
        pl.subheader(f"Profile of {prop}")
        pl.line_chart(
            run,
            x=4,
            y=[5, 7, 10, 13, 6],
            where=[(0, "profile"), (2, prop)],
            labels=["Time (s)", f"{prop} ({unit})"],
            legend=["Truth", "ES-MDA mean", "iES-LM mean", "Buland-Omre", "Prior mean"],
            height=260,
            key=f"profile_{prop}",
        )
    pl.subheader("Data misfit by iteration")
    pl.line_chart(
        run, x=3, y=4, where=[(0, "misfit"), (1, "iES-LM")], labels=["Iteration", "Normalized misfit of iES-LM"], y_scale="log", height=200, key="misfit_lm"
    )
    pl.line_chart(
        run, x=3, y=4, where=[(0, "misfit"), (1, "ES-MDA")], labels=["Assimilation", "Normalized misfit of ES-MDA"], y_scale="log", height=200, key="misfit_mda"
    )

with seeds_tab:
    pl.markdown("The seeds change the noise, the prior ensemble, the random target and the perturbations of both methods. All estimates see the same seeds.")
    seeds = pl.number_input("Number of seeds", 1, 50, 5, 1, key="seeds")
    many = pl.button("Run the seeds", callable=battery, kwargs={**common, "seeds": seeds, "first_seed": seed}, key="battery")
    run_line(many, "Each seed takes about half a second, so 20 seeds take about ten seconds.")
    pl.progress(many, total=seeds, field=3, where=(0, "progress"))
    pl.feed(
        many,
        fields=[1, 2, 4, 5, 6, 7, 8],
        labels=["Estimate", "Property", "Mean RMSE", "Lowest RMSE", "Highest RMSE", "Mean coverage", "Mean calibration error"],
        where=(0, "summary"),
        height=330,
        key="summary",
        empty="The summary appears after the last seed.",
    )
    pl.line_chart(
        many, x=3, y=4, where=[(0, "seed"), (1, "iES-LM"), (2, "Vp")], labels=["Seed", "RMSE of Vp, iES-LM"], height=200, key="seed_lm"
    )
    pl.line_chart(
        many, x=3, y=4, where=[(0, "seed"), (1, "ES-MDA"), (2, "Vp")], labels=["Seed", "RMSE of Vp, ES-MDA"], height=200, key="seed_mda"
    )

with data_tab:
    pl.markdown(
        "Upload a prior model and the angle traces as CSV files. The prior table has the columns time, vp, vs and rho on a regular time grid. "
        "The seismic table has a time column and one column per angle, headed by the angle in degrees, with one row fewer than the prior table. "
        "Without uploads, the run uses the SeReMpy example, a smooth trend of the well log and the three noise-free SeReMpy traces."
    )
    prior_file = pl.file_uploader("Prior model", type=["csv"], key="prior_file")
    seismic_file = pl.file_uploader("Angle traces", type=["csv"], key="seismic_file")
    a, b, c = pl.columns(3)
    method = a.selectbox("Method", ["iES-LM", "ES-MDA"], key="method")
    prior_cv = b.number_input("Prior spread (fraction of the mean)", 0.001, 0.5, 0.05, 0.01, key="prior_cv")
    data_noise = c.number_input("Noise variance of the traces", 0.000001, 0.1, 0.0001, 0.00001, key="data_noise")
    prior_text = prior_file.read().decode("utf-8", errors="replace") if prior_file is not None else ""
    seismic_text = seismic_file.read().decode("utf-8", errors="replace") if seismic_file is not None else ""
    inverted = pl.button(
        "Invert",
        callable=invert,
        kwargs={
            "prior_csv": prior_text,
            "seismic_csv": seismic_text,
            "noise_variance": data_noise,
            "prior_cv": prior_cv,
            "method": method,
            "ensemble_size": ensemble_size,
            "seed": seed,
            "wavelet_hz": wavelet_hz,
        },
        key="invert",
    )
    run_line(inverted, "An inversion takes about one second for 100 samples and 500 members.")
    if inverted.state == "done" and inverted.outputs:
        pl.download("Download the profiles", inverted, filename="profiles.csv", mime="text/csv", key="profiles_csv")
        pl.code(str(inverted.last)[:2000])

pl.caption(
    "Method and code by Lucas Tomio (MIT). Data and forward model after SeReMpy by Dario Grana (MIT). Ma and Bi (2019), Computational Geosciences 23, 415 to 442."
)
