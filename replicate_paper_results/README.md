# Replication of Ramirez et al. (2024)

This folder holds everything needed to recreate our replication of *A novel optimal transport-based approach for
interpolating spectral time series* (M. Ramirez et al., A&A 2024, [arXiv:2409.10701](https://arxiv.org/abs/2409.10701)):
the code that downloads and builds the datasets, the replication code, and the results.

- [methods.md](methods.md): the paper's methods, where we depart from them, and the settings the paper leaves open.
- [replicate_results.md](replicate_results.md): the scripts, the results and what they show.
- [data/data_description.md](data/data_description.md): the three datasets, their sources and their format.

## 1. Environment

Python 3.13 (3.11 or newer should work). With conda:

```bash
cd replicate_paper_results
conda env create -f environment.yml
conda activate supernova
```

or with a plain virtual environment:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` gives the minimum versions; `requirements-lock.txt` pins the exact versions of the tested run
(`pip install -r requirements-lock.txt`).

## 2. Recreate everything

```bash
bash run_all.sh            # data + tests + every figure
bash run_all.sh data       # only the datasets
bash run_all.sh figures    # only the tests and figures (needs the datasets)
```

Set `PY=/path/to/python` to use an interpreter other than the `python` on `PATH`.

**The data step** needs network access and about 2 GB of disk space (thousands of files):

| Step | Script | Source | Writes |
|---|---|---|---|
| black bodies (Fig. 2) | `scripts/build_blackbody.py` | none, computed | `data/processed/blackbody_spectra_ot.h5` |
| CMFGEN models (Figs. 3–5) | `scripts/download_models.py`, `scripts/build_models.py` | Zenodo, ~200 MB download, ~1 GB extracted | `data/processed/model_spectra_ot.h5` |
| observed SNe (Fig. 6) | `scripts/download_data.py`, `scripts/build_dataset.py`, `scripts/validate_dataset.py` | Open Supernova Catalog on GitHub + CSP, ~720 MB | `data/processed/sn_spectra_ot.h5` |

`data/raw/` and `data/processed/` are not in git. To keep them on another disk, make them symlinks before the
first run, e.g. `ln -s /scratch/$USER/supernova_data/raw data/raw`.

The downloads are skipped when the files already exist. The data step takes about 5 minutes after the downloads;
the figure step about 12 minutes on 16 cores (Slurm job 25855582: 11.6 min). Results go to `outputs/`. The barycenters use the batched NumPy port of POT by default (`BACKEND=numpy`); `BACKEND=pot bash run_all.sh` calls POT itself, one problem at a time, and is much slower.

## 3. Layout

| Path | Content |
|---|---|
| `snprep/` | readers and builders of the datasets (`snprep.load.ModelDataset`, `SNDataset`, `BBDataset`) |
| `scripts/` | download, build and validation scripts for the datasets |
| `data/meta/` | inputs of the data build: filter curves, the paper's Table C.1, download lists |
| `otrep/` | the replication code shared by every test (barycenters, interpolation, metrics, Σ(ε) planes) |
| `fig*.py`, `diagnose_exact_w2.py`, `moving_line.py` | one script per figure or test |
| `tests/test_otrep.py` | checks of `otrep` |
| `outputs/` | figures, tables and Σ(ε) planes written by the scripts |
| `run_all.sh` | runs everything in order |
| `environment.yml`, `requirements*.txt` | dependencies |
