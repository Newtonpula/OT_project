---
name: supernova
description: Resume the supernova spectral interpolation project, reproduce its paired brightness test, and interpret its WFR and paper OT results.
---

# Supernova spectral interpolation

Start with the benchmark section in [the writeup](../../../Writeup/main.tex). The [paired summary](../../../wfr/results/brightness-test/summary.json) records the frozen parameters and the result for each held-out model.

To repeat the brightness test, use the command in the [repository README](../../../README.md). The reference CSV identifies each triplet by model and three phases. The script checks both interpolants against their archived photometrically calibrated errors before scoring the two total-flux conditions.

Use the authors’ Sinkhorn settings for the paper OT comparator. Use the WFR prediction obtained from the unnormalized endpoints. In the hidden condition the paper shape needs an explicit brightness estimate. In the exact-total condition multiply each previously computed spectrum by the target-to-predicted total flux ratio.

Report the wavelength window, error metric and model weighting alongside any comparison. The earlier 48-prediction benchmark measures integrated absolute flux error. The Figure 3 comparison measures the mean relative error per wavelength bin. Forward rollouts from one spectrum are a separate task.

Follow the repository agent instructions when running on Torch. Record the Slurm allocation, split seed, solver settings and a distinct output path for each new run.

The completed paired run used allocation 25115522, split seed 42 and deterministic solvers. The endpoint-only scores were nearly tied. Giving both spectra the exact total favored paper OT. Use the linked summary for the type breakdown, which explains why the endpoint-only aggregate is close.
