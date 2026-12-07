# hybrid: the continuum by the geometric mean, the lines by warping

**Task.** Predict a supernova spectrum at time t from two given spectra (t_a < t < t_b) and the brightness F of the
hidden spectrum.

**Why not just the geometric mean.** The bin-wise geometric mean (GM) is exact for exponential changes, and it is in
effect what the 2024 "OT" computes. It fails where lines move. For a line of width w and log depth τ₀ that moves by Δ,
GM's error at the line centre is about 0.69 τ₀ (Δ/w)².

**Idea.** The hybrid keeps GM for the continuum and moves the line pattern. It does not depend on `duot/`.

## Method (`hybrid.py`)

1. **Split.** Write each given spectrum as log f = log C + p.
   - C is the continuum: log f smoothed by a Gaussian of 15000 km/s in log λ.
   - p is the line pattern; a trough is a dip in p.
2. **Fit a shift field.** Find a smooth s(log λ), in km/s and defined at the hidden time, that lines up the two line
   patterns:

   min over s of  mean [p_b(x + (1−α)s) − p_a(x − αs)]² + μ mean(Δs/s₀)² + ν mean(s/s₀)²

   - s is piecewise linear, with knots every 1500 km/s, and s₀ = 1000 km/s.
   - The fit goes coarse to fine (p smoothed by 3000, 1500 and 0 km/s) and uses L-BFGS-B, with |s| ≤ 8000 km/s.
   - With "redward only", s ≥ 0: the troughs move to longer wavelengths as the ejecta slow down.
3. **Predict.** Take the geometric mean of the two warped spectra and rescale it to F:

   log f_t = (1−α) log C_a + α log C_b + (1−α) p_a(x − αs) + α p_b(x + (1−α)s)

Properties:

- With s = 0 this is exactly GM, whatever the continuum.
- The shift is fitted from the two given spectra only, in about 0.05 s per spectrum, with numpy and scipy.

The default setting is μ = 0.1, ν = 0.001, redward only, chosen on the development models.

```python
from hybrid import predict          # run from hybrid/ or put it on sys.path
f_hat, shift = predict(wave, f_a, f_b, alpha, F)
```

## Evaluation (`run.py`)

**Brightness and score.**

- Every method is given the true F. GM and linear interpolation work on the unit-sum shapes and are rescaled to F.
- The error is Eq. 4 of Ramirez et al. (2024), `otrep.metrics.eps`, over the spectrum's window.
- Averages are type-balanced: mean over the tests of a model (or SN), then over the models of a type, then SN Ia and
  SN II equally.
- Held-out models (split seed 42): DDC10, DDC25, PDDEL1, PDDEL11, m15mlt3 and m15z2m3.

**Test sets.**

| Set | What it is | Tests |
| --- | --- | ---: |
| T1 | the paper's Fig. 3 triplets: α ∈ [0.45, 0.55], gap ≤ 45 d, all three epochs inside the phase window (Ia −5 to 30 d, II −120 to 0 d) | 1102 (258 held-out) |
| T2 | the thinned-trajectory tests of `wlf/common.split`, each triplet counted once | 304 |
| whole series | the Fig. 3 rule on each model's complete series, with no phase window: every spectrum with suitable neighbours | 16524 |
| observed SNe | the paper's Test 3 leave-one-out (`replicate_paper_results/fig6_observed.py`, 'single'): each interior OT-ready spectrum rebuilt from the tightest bracketing pair spanning less than 40 d | 1751, from 131 SNe |

For the observed SNe:

- the sample is 105 SN Ia and 26 SN II;
- 113 tests are left out because one of the two given spectra has zero-flux bins, and GM and the hybrid both need
  logs;
- Eq. 4 skips bins where the observed truth is ≤ 0.

**Setting.**

- 12 settings are run on T1: μ ∈ {0.01, 0.1}, ν ∈ {0.001, 0.01, 0.1}, and the shift sign free or redward only.
- The setting with the lowest development mean is chosen.
- Every setting beats GM on development: 8.02–8.27% against 8.29%.
- The held-out mean of each setting is in `results/settings.json`.

## Results

Mean ε (%), Eq. 4, type-balanced:

| Test set | tests | linear | GM: II / Ia / all | hybrid: II / Ia / all | hybrid beats GM |
| --- | ---: | ---: | --- | --- | ---: |
| T1, held-out | 258 | 8.27 | 3.89 / 10.42 / 7.15 | **3.47 / 10.24 / 6.86** | 90% |
| T1, development | 844 | 10.85 | 4.88 / 11.70 / 8.29 | **4.60 / 11.44 / 8.02** | 93% |
| T2, held-out | 81 | 19.43 | 2.93 / 37.32 / 20.13 | **2.74 / 37.11 / 19.92** | 76% |
| T2, development | 223 | 22.59 | 3.35 / 43.10 / 23.22 | **3.21 / 42.95 / 23.08** | 79% |
| whole series, held-out | 4247 | 22.94 | 5.94 / **36.21** / 21.08 | **5.72** / 36.27 / **20.99** | 55% |
| whole series, development | 12277 | 24.70 | 6.06 / **41.18** / 23.62 | **5.92** / 41.26 / **23.59** | 52% |
| observed SNe | 1751 | 8.39 | 7.51 / 8.96 / 8.23 | **7.34 / 8.87 / 8.10** | 81% |

**Findings.**

1. **The hybrid beats GM within the paper's protocol and on real spectra.**
   - T1: better in all 22 models, and on 93% of triplets.
   - T2: better for both types.
   - Observed SNe: better for both types and on 81% of the tests. The mean gain is positive in 25 of 26 SN II and 94 of
     105 SN Ia. The gain grows with the gap between the two spectra (`hybrid_observed.pdf`).
   - The setting comes from model data only, so the observed SNe are an independent check.
2. **The gain grows with the line shift.** On T1 (`hybrid_when.pdf`), the median gain goes from about 0.1 points at
   Δ/w < 0.1 to 0.3–0.6 points at Δ/w 0.25–1. For SN II, the hybrid has the lowest median error in every gap bin
   (`hybrid_gap.pdf`). In the shortest gaps it ties GM.
3. **The hybrid loses where the two given spectra differ greatly in brightness** (`hybrid_phase.pdf`, whole model
   series).
   - **SN Ia before −5 d (the early rise), 9791 triplets.** The median gain is −0.04 points, the mean −0.20, and the
     hybrid wins 44%. The worst cases have an earlier spectrum taken about 1 d after explosion and about 400 times
     fainter; there GM and the hybrid both exceed 100% error.
   - **SN II after 0 d (the radioactive tail), 117 triplets.** The mean gain is −0.55 points, and the hybrid is worse
     on 97%.
   - The win rate on the whole series falls with the brightness ratio of the two given spectra:

     | Brightness ratio | SN Ia wins | SN II wins |
     | --- | ---: | ---: |
     | below 2 | 78% | 85% |
     | 2–10 | 66% | 27% |
     | 10–100 | 42% | — |
     | above 100 | 29% | — |

   - Restricted to whole-series triplets within a factor of 10, the hybrid beats GM for both types: 13.66% against
     13.81%, with 71% wins.
   - Because the early rise dominates the whole SN Ia series, the hybrid's SN Ia mean there is slightly worse than
     GM's. 10 of the 22 models, all SN Ia, have a negative mean gain.
4. **T2.** Linear beats both GM and the hybrid on SN Ia, because of the early-rise triplets of item 3 where every
   geometric-mean method fails. On SN II, the hybrid is best.
5. **Example** (`hybrid_example.pdf`): the held-out SN Ia triplet with the largest Δ/w (DDC25, Δ/w = 1.0).
   - Error: hybrid 18.8% against GM's 19.5%.
   - The hybrid puts the Si II trough at 6208 Å, against 6222 Å in the truth and 6162 Å for GM.
   - The fitted shift at the line is 3700 km/s; the measured trough shift is 4600 km/s.
   - The lower panel shows where the hybrid departs from GM: at the moving lines (Si II, and the Ca II triplet near
     8100 Å), with the same sign as the truth.
6. **Why move the line pattern rather than flux.**
   - Moving flux in wavelength also changes the colour, and a trough is a hole in the flux that transport cannot
     carry.
   - The hybrid moves only the line pattern, in log space, where a trough is a bump that can be moved. The colour
     stays with GM.

**Limits.**

- One split, with 6 held-out models.
- The model spectra are noiseless.
- The observed test leaves out pairs with zero-flux bins.
- When the two given spectra differ by more than about 10 times in brightness, or after the plateau of SN II, the warp
  could be switched off. That was not tried.

## Files

| File | Content |
| --- | --- |
| `hybrid.py` | the method (numpy, scipy) |
| `run.py` | test sets, the setting grid, and every test with linear, GM and the hybrid; writes `results/tests.csv.gz` (one row per model triplet), `results/scores.csv.gz` (one row per model triplet and method), `results/observed.csv.gz` and `results/settings.json` |
| `make_figures.py` | the tables (`results/numbers.json`) and the figures, with the colours, fonts and layouts of `Poster/make_duot_figures.py` |
| `results/run.log`, `results/make_figures.log` | what the two scripts printed |
| `figures/hybrid_when.pdf` | gain over GM against Δ/w, T1, per type (like `duot_when.pdf`) |
| `figures/hybrid_phase.pdf` | gain over GM against the phase of the hidden spectrum, whole series (like `duot_when.pdf`) |
| `figures/hybrid_gap.pdf` | median error against the gap, T1: linear, GM, hybrid (like `duot_gap.pdf`) |
| `figures/hybrid_observed.pdf` | gain over GM against the gap, observed SNe (like `duot_when.pdf`) |
| `figures/hybrid_example.pdf` | truth, GM and hybrid on one triplet, and log(f / GM) (like `duot_example.pdf`) |

## Running

Run from the repository root with numpy, scipy, pandas, matplotlib and h5py. The model data is
`data/processed/model_spectra_ot.h5` (`--data`). The observed SNe come from `data/processed/sn_spectra_ot.h5` through
`replicate_paper_results/otrep`.

```bash
python hybrid/run.py --workers 12 | tee hybrid/results/run.log
python hybrid/make_figures.py
```

- `run.py` takes 3.5 minutes on 12 local cores.
- It limits each process to one BLAS thread: with the default threading, 12 workers slowed each other down by more
  than 50 times.
- The code imports `replicate_paper_results/otrep` (test pairs, Eq. 4, observed data), `snprep` (model data) and
  `wlf/common.py` (the T2 split and the held-out list). It imports nothing from `duot/`.
