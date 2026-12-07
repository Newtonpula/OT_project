# OT_project: interpolating supernova spectra in time

Agent guide for this repository (github.com/Newtonpula/OT_project). Read this first.

Class project (L2MD, NYU, Fall 2026; Yixiao Feng, Sara Vargas, Qi Liu). Posters: `Poster/poster.tex` and
`Poster/poster_duot.tex`; write-ups: `Writeup/main.tex` and `Writeup/duot_method.tex`.
Baseline paper: M. Ramirez et al. 2024, *A novel optimal transport-based approach for interpolating spectral time
series*, A&A, [arXiv:2409.10701](https://arxiv.org/abs/2409.10701), PDF in the repository root; authors' code
github.com/mramirezz/STS_OT.

## The task

- A spectrum f_t(λ) ≥ 0 is the flux of the supernova at wavelength λ observed at time t. Its brightness is
  F_t = ∫ f_t(λ) dλ (on the grid: the sum of the bin masses over 3000–10000 Å).
- **Given** two spectra f_a, f_b at times a < b and the brightness F_t at a time t in between, **predict** f_t.
- The brightness counts as known because photometry (brightness) is sampled far more densely in time than
  spectroscopy.

## Evaluation protocol (Ramirez et al. 2024, Test 1 / Fig. 3)

- **Test cases:** all triplets t_a < t < t_b of epochs of one model with α = (t − t_a)/(t_b − t_a) ∈ [0.45, 0.55]
  and t_b − t_a ≤ 45 d, inside the type's phase window (Ia −5…30 d, II −120…0 d). That gives 1102 triplets
  (644 Ia, 458 II).
- **Split:** 6 held-out models (split seed 42): DDC10, DDC25, PDDEL1, PDDEL11, m15mlt3, m15z2m3. They give 258
  test triplets. The other 16 models (844 triplets) are the only ones used to choose parameters.
- **Error:** Eq. 4 of the paper, ε = (1/n) Σ_λ |f_true − f_pred| / f_true over the n = 1400 bins of 3000–10000 Å.
- **Baseline to beat:** linear interpolation of the unit-sum shapes, rescaled to F_t; and the paper's "OT", which
  in practice is a pixel-wise geometric mean (see Known issues).
- Always quote with a score: the error measure, the wavelength window, the split, how brightness enters (true F_t
  or something else), and how scores are averaged over models and types.
- Code: `replicate_paper_results/otrep/pairs.py` (`triplets`) builds the test cases and `otrep/metrics.py`
  computes Eq. 4. `HELDOUT` in `duot/common.py` and `wlf/common.py` lists the held-out models, and
  `wfr/results/figure3-paired/scores.csv` archives the 258 held-out triplets (model and three phases).

Not every score in this repo follows this protocol exactly:

- `duot/` scores (`Poster/figures/duot_numbers.json`) leave out the 11 triplets, 5 of them held out, where its
  closed-form solution cannot reach F_t; its held-out scores cover 253 of the 258 triplets.
- `lam/`, `wlf/`, `Writeup/main.tex` and `Poster/poster.tex` use a second setting. The brightness is hidden (methods
  predict F_t too; baselines use the linearly interpolated total), and the tests come from thinning each trajectory
  (`split` in `wlf/common.py`; Δ = 5, 10, 20, 30 d, three start offsets), which allows endpoints outside the phase
  window: 620 tests, 169 held out. These scores are not comparable with the protocol above.

## Data

CMFGEN simulations, noiseless (Dessart et al. 2014 for SN Ia, 2013 for SN II), from Zenodo. 5 Å bins, 3000–10000 Å
(J = 1400 bins). Day 0 is the brightest day (V maximum for Ia; for II, the plateau-to-tail transition t_PT).

|                           | SN Ia (exploding white dwarfs) | SN II (collapsing massive stars) |
| ------------------------- | ------------------------------ | -------------------------------- |
| models                    | 16                             | 6                                |
| phase window              | −5 to 30 d                    | −120 to 0 d                     |
| spectra per model / total | 12–14 / 199                   | 20–27 / 138                     |
| mean spacing              | 2.7 d                          | 4.6 d                            |

The paper also uses black bodies (5000–10000 K, its Fig. 2) and 141 observed supernovae (its Fig. 6).

Read the data with `snprep.load.ModelDataset().ot_measures(name, window=(3000, 10000), phase_range=...)`. By default
it reads `data/processed/model_spectra_ot.h5` and returns `wave, mass, total, t` (t is the phase in days from day 0),
plus `t_exp` (days since explosion), `F_band`, `mag` and `window`. **`mass` does not sum to 1**: the shape is
`rho = mass / total[:, None]`. `snprep/` sits at the repository root; scripts in subfolders put it on the path by
importing `otrep.paths` from `replicate_paper_results/` (see `wfr/pilot.py`).

## Layout

| Path | Content |
| --- | --- |
| `data/`, `scripts/`, `snprep/` | data pipeline: download and build scripts (`scripts/`), the reader (`snprep/load.py`), the data and its description (`data/data_description.md`) |
| `replicate_paper_results/` | replication of the paper: code (`otrep/`, `fig*.py`, `moving_line.py`, `diagnose_exact_w2.py`), checks (`tests/`), results (`outputs/`), docs (`methods.md`, `replicate_results.md`) |
| `wfr/` | WFR geodesics (`geodesic.py`), the paired brightness test (`brightness_test.py`), WFR with the brightness imposed (`constrained_test.py`), rollouts (`rollout.py`); per-test results in `results/` |
| `wlf/` | Wasserstein Lagrangian flows fitted to whole trajectories, and the thinned-trajectory benchmark (`common.py`, `run.py`); tables in `outputs/` |
| `lam/` | least action on WFR with a learned reference potential, brightness hidden; `photometry*.py`: a setting where the BVRI band fluxes of the hidden epoch are given |
| `duot/` | unbalanced OT in the magnitude geometry with the brightness imposed at the hidden time: E1 without transport (`e1_growth.py`), E2 with transport (`e2_sweep.py`, `mwfr.py`) |
| `Writeup/` | `main.tex` (brightness hidden: least action and WLF), `duot_method.tex` (brightness given: duot) |
| `Poster/` | `poster.tex` (least action), `poster_duot.tex` (duot), their figure scripts, and the numbers they quote (`figures/*.json`) |
| `README.md`, `.agents/skills/supernova/SKILL.md` | the paired brightness test of `wfr/` and how to repeat it |

## Recreating the replication

There is no environment file. The replication needs numpy, h5py and matplotlib; the data pipeline also needs NumPy 2,
requests, astropy and extinction; the method code also uses scipy and pandas, and torch in `wlf/` and `duot/`. POT is
optional: without it `otrep` uses its NumPy port (`--backend auto|pot|numpy`). From the repository root:

```bash
python scripts/build_blackbody.py && python scripts/download_models.py && python scripts/build_models.py
python scripts/download_data.py && python scripts/build_dataset.py   # downloads (network), builds data/processed/
python replicate_paper_results/tests/test_otrep.py
python replicate_paper_results/fig3_model_pairs.py                    # Test 1; run it before fig5 and fig6
```

Details, the other figure scripts and timings: `replicate_paper_results/replicate_results.md` (Running) and
`data/data_description.md`. `data/raw/` and the `.h5` files in `data/processed/` are not in git; regenerate them.

**On the NYU cluster (Qi's setup):**

- env: `/scratch/ql2221/envs/ot_wlf` (used by the `*.sbatch` files and the `Poster/` scripts);
- data: `wlf/common.py` (also used by `lam/`) and `duot/common.py` hardcode `DATASET`, Qi's copy of
  `model_spectra_ot.h5` under `/scratch/ql2221/CodeX/SuperNova/outputs/figure3-25002397-LXnIm2/`. Elsewhere, point
  it at `data/processed/model_spectra_ot.h5`. The `wfr/` scripts take their inputs as arguments;
- outputs and logs: `/scratch/ql2221/Claude/OT_project/` (`wlf/run1`, `lam/run1`, `duot/e1`, `duot/e2`,
  `wfr_constrained/run1`). `duot/common.py` writes there (`OUT`), and `lam/summarize.py` and the `Poster/` scripts
  read those runs by default. The per-test scores of `lam/`, `wlf/` and `duot/` exist only there; the repo keeps
  their summaries (`wlf/outputs/`, `Poster/figures/*.json`). `wfr/results/` does keep per-test scores;
- Slurm: `--partition=cpu_short --account=torch_pr_347_courant`, as in `wfr/constrained.sbatch` and `wlf/*.sbatch`.
  Keep `--mem` ≤ 16G while a 100G Jupyter job runs, or the job pends on QOSMaxMemoryPerUser.

## Known issues and gaps of the replication

1. **The paper's "OT" barely transports.** The authors' code runs 10 Sinkhorn iterations at reg = 5e-7, which gives
   the pixel-wise geometric mean. Converged balanced OT (exact W2) is far worse than linear interpolation, because the
   colour change shifts every line by 100–200 Å.
2. **SN Ia Test 1 does not match the paper quantitatively.** We get a median ε of 20.5% at a 25 d gap, against the
   paper's "below 10%". SN II matches. The cause is not known.
3. **Departures from the paper.** Brightness comes from the true `total` instead of the paper's photometric
   calibration, and the photometric validation (Figs. 7, 8, C.1, C.2) is not reproduced. Several settings the paper
   leaves open were chosen by us (`replicate_paper_results/methods.md` §7).
4. `replicate_paper_results/outputs/example_supernova_spectrum.png` (used by `Writeup/main.tex`) has no script
   that produces it.

## Working rules

- Experiments go through Slurm; run a small check first.
- Keep the 6 held-out models out of any parameter choice.
- Large outputs go to `/scratch`, not `/home` (the home file quota is tight).
- Do not commit `data/raw/`, the `.h5` files in `data/processed/` or `__pycache__/` (all in `.gitignore`); the
  build logs and summary CSVs in `data/processed/` are tracked.
