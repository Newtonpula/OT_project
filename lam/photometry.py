"""Photometry-known setting: band fluxes at the hidden epoch are given (as from a light curve).

Band flux = photon-weighted mean f_lambda through a filter, discretized on our 5 A bins as a linear functional of
the bin masses: F_b(rho) = sum_j R_bj rho_j with R_bj proportional to T_b(lambda_j) lambda_j (Bessell BVRI curves
of snprep/synphot.py, all inside 3000-10000 A). The same R is used for the "measured" photometry of the true
spectrum and for the reconstructions, so a method that matches the photometry matches it exactly.

Baselines are colour-mangled to the photometry, the standard practice for spectral templates: multiply the
estimate by w(lambda) = exp(a(lambda)), a piecewise linear in lambda through the band effective wavelengths and
constant beyond, with the nodes a_b solved (Newton) so that every band flux matches.
"""
from pathlib import Path

import numpy as np

FILTER_DIR = Path(__file__).resolve().parents[1] / "data" / "meta" / "filters"
FILES = {"B": "bessellb", "V": "bessellv", "R": "bessellr", "I": "besselli"}


def band_matrix(wave, bands=("B", "V", "R", "I")):
    """(n_bands, n) non-negative rows; R @ mass = photon-weighted mean f_lambda times the 5 A bin (mass units)."""
    rows, eff = [], []
    for b in bands:
        w, t = np.loadtxt(FILTER_DIR / f"{FILES[b]}.dat", unpack=True)
        tw = np.clip(np.interp(wave, w, np.clip(t, 0, None), left=0, right=0), 0, None) * wave
        rows.append(tw / tw.sum())
        eff.append(np.sum(tw * wave) / tw.sum())
    return np.array(rows), np.array(eff)


def mangle(estimate, wave, R, eff, target, iters=50):
    """Multiply `estimate` by exp(piecewise-linear a(lambda)) so that R @ result = target."""
    basis = np.array([np.interp(wave, eff, np.eye(len(eff))[b]) for b in range(len(eff))])   # hat functions
    a = np.log(target / (R @ estimate))
    for _ in range(iters):
        out = estimate * np.exp(a @ basis)
        resid = np.log(R @ out) - np.log(target)
        if np.max(abs(resid)) < 1e-10:
            break
        jac = (R * out) @ basis.T / (R @ out)[:, None]      # d log F_b / d a_c
        a -= np.linalg.solve(jac, resid)
    return estimate * np.exp(a @ basis)
