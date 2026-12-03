# Sara's contribution: brightness comparison sensitivity

This analysis asks whether the brightness benchmark's paper OT vs. WFR result
depends on any one of its six held-out models. It reuses the already-frozen
paired scores, then recomputes the type-balanced aggregate with each model
omitted in turn. The full six-model result is included as the reference row;
the Figure 3 split itself is never changed.

Run from the repository root:

```bash
python sara/brightness_sensitivity.py \
  wfr/results/brightness-test/scores.csv \
  /path/to/new/output-directory
```

The output contains one row for the full set and one per omitted model. The
`*_wfr_minus_paper` columns give the paired method difference in fractional
error units; negative values favor WFR. `metadata.json` records how brightness
was calibrated and which error metric was used. The scores are Eq. 4 mean
absolute relative residual per wavelength bin. Hidden-brightness scores use
unmodified predictions; exact-total scores first scale predictions by
`true_total / predicted_total`. The benchmark also checks the predictions
against the archived photometrically calibrated errors.

This is a sensitivity check on the six simulated held-out models, not a
confidence interval or evidence of performance on a population of observed
supernovae.

## Matched-template spectral interpolation

This benchmark asks whether the change between the two observed spectra can
identify simulated supernovae whose spectral evolution is informative about the
missing epoch. All three methods receive the exact target total flux over
3000–10000 Å and match it with one global rescaling.

- **Geometric mean** interpolates the two observed spectra in log flux.
- **Average template** uses the existing `lam/reference.py` endpoint-anchored
  reference with all available same-type development models.
- **Matched template** starts with the geometric mean and adds the average
  log-flux correction from the closest same-type development models. Each
  correction is the candidate's log flux at the target phase minus its own
  endpoint interpolation. Candidates must cover both endpoint phases. They are
  ranked by the mean squared difference in endpoint log-flux changes after
  subtracting each change's wavelength mean, which removes overall scale
  changes from the ranking. If no candidate covers both phases, the method
  uses the average template.

The benchmark chooses one shared neighbor count from 1, 2, and 3 by
leave-one-development-model-out evaluation. It then scores that setting on all
258 archived Figure 3 triplets from the same six held-out models. Error uses
the paper's Eq. 4 mean absolute relative residual per wavelength bin, averaged
within model, within type, and across the two types equally.

Run the synthetic check from the project root with the existing NumPy
environment:

```bash
python sara/matched_template.py --check
```

For the full benchmark, activate the existing environment with NumPy and h5py
and set `SLURM_ACCOUNT` to your Torch account. After submission is approved, run
from the project root on Torch, replacing the input HDF5 and output paths as
needed:

```bash
sbatch --partition=cpu_short --account="$SLURM_ACCOUNT" sara/matched_template.sbatch \
  data/processed/model_spectra_ot.h5 /path/to/fresh-output-directory
```

The run writes `development.csv` with all candidate settings,
`heldout.csv` with the chosen setting, and `summary.json` with per-model,
per-type, and overall scores, alongside the calibration, metric, and Slurm
job ID. The CSVs identify the neighbors used for each prediction.
