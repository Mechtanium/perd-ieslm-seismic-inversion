# Changelog

## 0.2.0

- The page takes the user's data from PERD's file manager with **Prior model** and **Angle traces**, as JSON lists of records, in place of a CSV upload. `tools/to_json.py` makes such a file from CSV.
- `invert` accepts the files as the new optional parameters `prior_data` and `seismic_data` and reads them from the file manager. Earlier parameters and all answers are unchanged.
- The workflow is built with perd-worker 0.10, so its worker and its page have read-only files, `/tmp` in memory and 50 MiB of scratch disk each.

## 0.1.0

- First version as a PERD workflow, ported from the iES-LM thesis code of Lucas Tomio.
- The SeReMpy functions of the forward model and the ES-MDA update come from `serempy_lite.py`, a re-implementation checked against the SeReMpy traces, because SeReMpy is not on PyPI.
- The default prior no longer comes from the profile that is scored. An option restores the original prior and the published numbers.
- The prior mean and a Buland and Omre linearized inversion stand beside the two ensemble methods as benchmarks.
- Operations compare the methods on one seed or on many paired seeds, invert uploaded traces and compute synthetic traces.
