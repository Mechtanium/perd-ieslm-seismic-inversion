# Changelog

## 0.1.0

- First version as a PERD workflow, ported from the iES-LM thesis code of Lucas Tomio.
- The SeReMpy functions of the forward model and the ES-MDA update come from `serempy_lite.py`, a re-implementation checked against the SeReMpy traces, because SeReMpy is not on PyPI.
- The default prior no longer comes from the profile that is scored. An option restores the original prior and the published numbers.
- The prior mean and a Buland and Omre linearized inversion stand beside the two ensemble methods as benchmarks.
- Operations compare the methods on one seed or on many paired seeds, invert uploaded traces and compute synthetic traces.
