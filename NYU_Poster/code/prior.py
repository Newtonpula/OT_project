"""Physical prior for delta = sigma_omega / sigma_g, from the 16 dev models only (decision D3).

Over the (a, b) pairs of the dev triplets (s runs over one gap):
  sigma_g      how far the growth departs from the black body: per bin r_j = ln(M_b/R_b) - ln(M_a/R_a), the
               log change of the black-body-divided spectrum over the gap (= int (g - g_phys) ds with no transport);
               flux-weighted RMS over bins, then RMS over pairs.
  sigma_omega  how far spectral features move: the black-body-divided log spectra, high-passed (minus a running
               mean of width 0.05 in ln lambda) and resampled on a uniform ln-lambda grid, are cross-correlated;
               the lag of the correlation peak (|lag| <= 0.1, i.e. 30000 km/s) is the shift per gap; RMS over pairs.
delta0 = sigma_omega / sigma_g (units of ln lambda; c * delta0 in km/s).
Version 2 (unweighted growth cost): sigma_g averages r_j^2 uniformly over ln lambda (weights h_j / |X|) instead of
by flux, as the version 2 growth cost does; sigma_omega is unchanged.

    python prior.py [--version v1|v2]     writes results/prior.json (v1) or results/prior_v2.json
"""
import argparse
import json

import numpy as np
from scipy.ndimage import uniform_filter1d

import blackbody as bb
import data

DX = 2e-4                       # uniform ln-lambda step for the cross-correlation
HIGHPASS, MAX_LAG = 0.05, 0.1


def growth_departure(M_a, M_b, edges, T_a, T_b, weight="flux"):
    """RMS of ln(M_b/R_b) - ln(M_a/R_a), R = black body scaled to each spectrum's brightness; weighted by flux
    (version 1) or uniformly over ln lambda (weight="lnlambda", version 2)."""
    R_a, R_b = bb.bin_masses(edges, T_a), bb.bin_masses(edges, T_b)
    R_a *= M_a.sum() / R_a.sum()
    R_b *= M_b.sum() / R_b.sum()
    r = np.log(M_b / R_b) - np.log(M_a / R_a)
    if weight == "flux":
        w = 0.5 * (M_a / M_a.sum() + M_b / M_b.sum())
    else:
        w = np.diff(np.log(edges))
        w = w / w.sum()
    return float(np.sqrt(np.sum(w * r ** 2)))


def feature_shift(M_a, M_b, edges, T_a, T_b):
    """Lag (ln lambda) of the cross-correlation peak of the high-passed black-body-divided log spectra."""
    xc = np.log(0.5 * (edges[1:] + edges[:-1]))
    u = np.arange(xc[0], xc[-1], DX)
    curves = []
    for M, T in ((M_a, T_a), (M_b, T_b)):
        y = np.interp(u, xc, np.log(M / bb.bin_masses(edges, T)))
        y = y - uniform_filter1d(y, int(HIGHPASS / DX), mode="nearest")
        curves.append((y - y.mean()) / y.std())
    lags = np.arange(-int(MAX_LAG / DX), int(MAX_LAG / DX) + 1)
    ya, yb = curves
    cc = [np.mean(ya[max(0, -l):len(u) - max(0, l)] * yb[max(0, l):len(u) - max(0, -l)]) for l in lags]
    return float(lags[int(np.argmax(cc))] * DX)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1", choices=["v1", "v2"])
    args = ap.parse_args()
    weight = "flux" if args.version == "v1" else "lnlambda"
    models = data.load("dev")
    assert not any(m["heldout"] for m in models.values())
    tests = data.tests(models)
    pairs = tests[["model", "type", "i", "k"]].drop_duplicates()
    rows = []
    for p in data.records(pairs):
        m = models[p.model]
        M_a, M_b = m["mass"][p.i], m["mass"][p.k]
        T_a, T_b = bb.fit_temperature(M_a, m["edges"])[0], bb.fit_temperature(M_b, m["edges"])[0]
        rows.append(dict(type=p.type, g=growth_departure(M_a, M_b, m["edges"], T_a, T_b, weight),
                         w=feature_shift(M_a, M_b, m["edges"], T_a, T_b)))
    out = {}
    for kind in ("Ia", "II", "all"):
        sel = [r for r in rows if kind == "all" or r["type"] == kind]
        sg = float(np.sqrt(np.mean([r["g"] ** 2 for r in sel])))
        sw = float(np.sqrt(np.mean([r["w"] ** 2 for r in sel])))
        out[kind] = dict(n_pairs=len(sel), sigma_g=sg, sigma_omega=sw, delta0=sw / sg,
                         delta0_kms=data.C_KMS * sw / sg, median_abs_shift_kms=data.C_KMS * float(
                             np.median([abs(r["w"]) for r in sel])))
    data.RESULTS.mkdir(exist_ok=True)
    json.dump(out, open(data.RESULTS / ("prior.json" if args.version == "v1" else "prior_v2.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
