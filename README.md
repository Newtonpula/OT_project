# OT_project
OT project for Romain's class

## Data

The `.h5` datasets (black-body test series, CMFGEN model spectra and SN spectral time series) are not
stored in git.
Build them locally as described in [data/data_description.md](data/data_description.md#building-the-h5-files-locally).
 
Please note that in the SNDataset, `m['mass']` still not sum to one due to some convention in the original paper. Please divide it by the sum manually. For example,
```
m = SNDataset().ot_measures('SN2011fe')
rho = m['mass'] / m['total'][:, None]   # so that sum of rho is 1
F = m['total']                           # the 'total brightness'
```

## Paired brightness test

The test uses the same 258 Figure 3 triplets from six held-out supernova models in both conditions. Each method first predicts a spectrum from the two endpoints. Paper OT uses their linearly interpolated total flux. WFR predicts its own total flux. For the second score we multiply each prediction by the ratio of the true total flux to its predicted total. This preserves the predicted shape. Both scores use the paper’s mean absolute relative error per wavelength bin, averaged over triplets within models, models within types, and then equally over types.

With brightness hidden, paper OT scored 9.68% and WFR scored 9.65%. WFR led on Type Ia and paper OT led on Type II. With the exact total supplied, paper OT scored 7.26% and WFR scored 7.98%.

From the repository root in a CPU Slurm allocation, pass the model HDF5 file, the archived paired reference directory and a fresh output directory. The 5 Å grid spans 3000–10000 Å. The WFR length is 30 Å with eight time steps. The run is deterministic and reuses the model split generated with seed 42.

```bash
python wfr/brightness_test.py data/processed/model_spectra_ot.h5 \
  wfr/results/figure3-paired wfr/results/brightness-repeat
```

See the [aggregate and per-model results](wfr/results/brightness-test/summary.json) and the [paired triplet scores](wfr/results/brightness-test/scores.csv).
