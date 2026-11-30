"""Why converged balanced OT (exact W2) is worse than linear interpolation on the model spectra (Test 1).

    python replicate_paper_results/diagnose_exact_w2.py

The script reuses the Test 1 triplets of fig3_model_pairs.py and works on unit-sum shapes. Test 1 rescales the
interpolation and the truth with the same total, so eps (Eq. 4) is the same on shapes. It prints the diagnostics
quoted in replicate_results.md:

1. Baselines: eps of linear, geometric and exact W2 interpolation, and of copying one of the two endpoints.
2. Best alpha: the smallest eps along each interpolation path, over alpha in [0, 1].
3. Displacement:
   - Exact W2 moves the earlier spectrum by alpha * d(lambda), where d(lambda) = Q_3(F_1(lambda)) - lambda is the
     monotone map between the two endpoints.
   - This is compared with how far the lines really move between the endpoints, and with how far each
     interpolation's line pattern is offset from the truth. Both come from cross-correlating the spectra after the
     continuum is removed (log flux minus its 100 A Gaussian smoothing).
4. Colour. The colour change of a pair is log(rho_3 / rho_1) smoothed with a 250 A Gaussian. Two tests use it:
   - toy pairs: the true spectrum tilted by that colour change, so that no line moves or changes;
   - colour-matched pairs: the real endpoints with that colour change divided out.
5. Other measures: the W1 distance to the truth, and the relative residual by wavelength region.

Output (replicate_paper_results/outputs/):
    diagnose_exact_w2.png   two example triplets and summary panels

Needs data/processed/model_spectra_ot.h5 (scripts/download_models.py, then scripts/build_models.py).
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from fig3_model_pairs import collect  # noqa: E402
from otrep import plotting  # noqa: E402
from otrep.config import MAX_GAP  # noqa: E402
from otrep.interpolate import interpolate  # noqa: E402
from otrep.metrics import eps  # noqa: E402

COLOUR_SIGMA = 250.0                  # [A] Gaussian sigma that defines the smooth colour change of a pair
LINE_SIGMA = 100.0                    # [A] smoothing removed from log flux to keep only the line pattern
WINDOWS = [(lo, lo + 700.0) for lo in range(3300, 9300, 700)]   # [A] cross-correlation windows
MAX_LAG = 200.0                       # [A] largest lag searched
ALPHAS = np.linspace(0.0, 1.0, 41)    # alpha grid of the best-alpha test
GAP_EDGES = {'Ia': np.arange(0.0, 40.0, 5.0), 'II': np.arange(0.0, 50.0, 10.0)}
REGIONS = [(3000, 4000), (4000, 5000), (5000, 6000), (6000, 7000), (7000, 8000), (8000, 10000)]
# Example triplets near the median eps of exact W2 at their gap: model, ph1, ph3 (ph2 is the epoch between them),
# plotted range [A], and windows [A] that each hold one absorption trough
EXAMPLES = {'Ia': ('DDC15', -3.70, 6.68, (5300, 9000), [('Si II', 5800, 6500), ('Ca II', 7800, 8700)]),
            'II': ('m15z2m3', -62.32, -43.42, (4300, 7000), [('Hβ', 4600, 5100), ('Hα', 6200, 6800)])}


def shapes(method, left, right, alpha, edges):
    """Linear, geometric or exact W2 interpolation of unit-sum shapes."""
    if method == 'exact':
        return interpolate(left, right, alpha, method='ot', solver='exact', edges=edges)[0]
    return interpolate(left, right, alpha, method=method)[0]


def smoother(n, sigma_bins):
    """(n, n) Gaussian smoothing matrix; the edge values are repeated beyond the grid."""
    k = np.arange(-int(4 * sigma_bins), int(4 * sigma_bins) + 1)
    w = np.exp(-0.5 * (k / sigma_bins) ** 2)
    w /= w.sum()
    S = np.zeros((n, n))
    for i in range(n):
        np.add.at(S[i], np.clip(i + k, 0, n - 1), w)
    return S


def cdf(rho):
    """CDFs at the bin edges, (G, L + 1)."""
    c = np.concatenate([np.zeros((len(rho), 1)), np.cumsum(rho, axis=1)], axis=1)
    return c / c[:, -1:]


def monotone_shift(left, right, wave, edges):
    """d(lambda) = Q_right(F_left(lambda)) - lambda at the bin centres: how far the optimal map moves each bin."""
    c1, c3 = cdf(left), cdf(right)
    return np.stack([np.interp(np.interp(wave, edges, a), b, edges) for a, b in zip(c1, c3)]) - wave


def w1(p, q, edges):
    """W1 distance [A] between histograms on the same bins, the integral of |F_p - F_q|."""
    d = np.abs(cdf(p) - cdf(q))
    return (0.5 * (d[:, 1:] + d[:, :-1]) * np.diff(edges)).sum(axis=1)


def line_pattern(rho, S_line):
    """log flux minus its smoothed version: the lines without the continuum."""
    lg = np.log(rho)
    return lg - lg @ S_line.T


def line_offset(x, y, wave):
    """Median over WINDOWS of |lag| [A] that best aligns line pattern y with line pattern x, one value per row."""
    dlam = wave[1] - wave[0]
    max_lag = int(round(MAX_LAG / dlam))
    lags = np.zeros((len(x), len(WINDOWS)))
    for n, (lo, hi) in enumerate(WINDOWS):
        w = np.where((wave >= lo) & (wave < hi))[0]
        a = x[:, w] - x[:, w].mean(axis=1, keepdims=True)
        best = np.full(len(x), -np.inf)
        for lag in range(-max_lag, max_lag + 1):
            b = y[:, w + lag] - y[:, w + lag].mean(axis=1, keepdims=True)
            c = (a * b).sum(axis=1) / np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
            better = c > best
            best[better], lags[better, n] = c[better], abs(lag) * dlam
    return np.median(lags, axis=1)


def normalise(x):
    return x / x.sum(axis=1, keepdims=True)


def by_gap(types, gap, values, sn_type):
    """Gap-bin centres and median of each array in `values` per bin, for one SN type (empty bins dropped)."""
    edges = GAP_EDGES[sn_type]
    edges = np.r_[edges, edges[-1] + edges[1] - edges[0]]
    mids, meds = [], {k: [] for k in values}
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (types == sn_type) & (gap >= lo) & (gap < hi)
        if s.any():
            mids.append(0.5 * (lo + hi))
            for k, v in values.items():
                meds[k].append(np.median(v[s]))
    return np.array(mids), {k: np.array(v) for k, v in meds.items()}


def print_table(title, types, gap, values, unit='%', scale=100.0):
    print(f'\n{title}')
    for sn_type in GAP_EDGES:
        mids, meds = by_gap(types, gap, values, sn_type)
        print(f'  SN {sn_type}   gap bin centre [d]: ' + ' '.join(f'{m:6.1f}' for m in mids) + '      all')
        for k, v in meds.items():
            whole = np.median(values[k][types == sn_type])
            print(f'    {k:34s}' + ' '.join(f'{scale * x:6.1f}' for x in v) + f'   {scale * whole:6.1f} {unit}')


def main():
    wave, edges, rows, left, right, alpha, truth_mass = collect(1, MAX_GAP)
    truth = normalise(truth_mass)
    types = np.array([r['type'] for r in rows])
    gap = np.array([r['dph'] for r in rows])
    print(f'{len(rows)} Test 1 triplets on {len(wave)} bins')

    # 1. baselines --------------------------------------------------------------------------------------------
    interp = {k: shapes(k, left, right, alpha, edges) for k in ('linear', 'geometric', 'exact')}
    e = {k: eps(truth, v) for k, v in interp.items()}
    e_end = np.minimum(eps(truth, left), eps(truth, right))
    print_table('1. eps (Eq. 4), median per gap bin', types, gap,
                {**e, 'better endpoint (no interpolation)': e_end})
    worse = (e['exact'] > eps(truth, left)) & (e['exact'] > eps(truth, right))
    for t in GAP_EDGES:
        s = types == t
        print(f'  SN {t}: exact W2 is worse than both endpoints for {100 * worse[s].mean():.0f}% of the triplets; '
              f'it beats linear for {100 * np.mean(e["exact"][s] < e["linear"][s]):.0f}%')

    # 2. best alpha along each path ---------------------------------------------------------------------------
    path = {k: np.array([eps(truth, shapes(k, left, right, np.full(len(alpha), a), edges)) for a in ALPHAS])
            for k in ('linear', 'exact')}                         # (n_alpha, G)
    best = {f'{k}, best alpha': p.min(axis=0) for k, p in path.items()}
    print_table('2. eps at the best alpha in [0, 1], median per gap bin', types, gap, best)
    for t in GAP_EDGES:
        s = types == t
        a_best = ALPHAS[path['exact'][:, s].argmin(axis=0)]
        print(f'  SN {t}: best alpha of exact W2 is 0 or 1 for {100 * np.mean((a_best == 0) | (a_best == 1)):.0f}% '
              f'of the triplets, within 0.1 of an end for {100 * np.mean(np.minimum(a_best, 1 - a_best) <= 0.1):.0f}%')

    # 3. displacement -----------------------------------------------------------------------------------------
    d = monotone_shift(left, right, wave, edges)
    S_line = smoother(len(wave), LINE_SIGMA / (wave[1] - wave[0]))
    pat = {k: line_pattern(v, S_line) for k, v in [('truth', truth), ('left', left), ('right', right),
                                                    ('linear', interp['linear']), ('exact', interp['exact'])]}
    disp = {'exact W2 moves features by |alpha d|': np.median(np.abs(alpha[:, None] * d), axis=1),
            'lines move between the endpoints': line_offset(pat['left'], pat['right'], wave),
            'line offset of exact W2 vs truth': line_offset(pat['truth'], pat['exact'], wave),
            'line offset of linear vs truth': line_offset(pat['truth'], pat['linear'], wave)}
    print_table('3. displacement, median per gap bin (per triplet: median over bins or windows)', types, gap, disp,
                unit='A', scale=1.0)
    for t in GAP_EDGES:
        s = types == t
        lo = wave < 5000
        f1, f3 = left[s][:, lo].sum(axis=1), right[s][:, lo].sum(axis=1)
        ks = np.abs(cdf(left[s]) - cdf(right[s])).max(axis=1)          # largest CDF difference of each pair
        print(f'  SN {t}: the map moves mass redward in {100 * np.mean(d[s] > 0):.0f}% of the bins; flux share below '
              f'5000 A: {np.median(f1):.2f} (earlier) -> {np.median(f3):.2f} (later); '
              f'largest CDF difference of the endpoints {100 * np.median(ks):.1f}%')

    # 4. colour -----------------------------------------------------------------------------------------------
    S_col = smoother(len(wave), COLOUR_SIGMA / (wave[1] - wave[0]))
    colour = (np.log(right) - np.log(left)) @ S_col.T
    a = alpha[:, None]
    toy = (normalise(truth * np.exp(-a * colour)), normalise(truth * np.exp((1 - a) * colour)))
    matched = (normalise(left * np.exp(a * colour)), normalise(right * np.exp(-(1 - a) * colour)))
    col = {'linear, toy (colour change only)': eps(truth, shapes('linear', *toy, alpha, edges)),
           'exact W2, toy (colour change only)': eps(truth, shapes('exact', *toy, alpha, edges)),
           'linear, colour-matched pairs': eps(truth, shapes('linear', *matched, alpha, edges)),
           'exact W2, colour-matched pairs': eps(truth, shapes('exact', *matched, alpha, edges))}
    print_table(f'4. colour ({COLOUR_SIGMA:g} A smoothing): eps, median per gap bin', types, gap, col)

    # 5. other measures ---------------------------------------------------------------------------------------
    dist = {f'W1 to truth, {k}': w1(truth, interp[k], edges) for k in ('linear', 'geometric', 'exact')}
    print_table('5. W1 distance to the truth, median per gap bin', types, gap, dist, unit='A', scale=1.0)
    for t in GAP_EDGES:
        s = types == t
        print(f'  SN {t}: exact W2 is closer to the truth than linear in W1 for '
              f'{100 * np.mean(dist["W1 to truth, exact"][s] < dist["W1 to truth, linear"][s]):.0f}% of the triplets')
    print('\n   relative residual |f_true - f_interp| / f_true by region, median over triplets [%]')
    print('   ' + ' ' * 18 + ''.join(f'{f"{lo}-{hi}":>11s}' for lo, hi in REGIONS))
    for t in GAP_EDGES:
        s = types == t
        for k in ('linear', 'exact'):
            r = np.abs(truth[s] - interp[k][s]) / truth[s]
            cells = [100 * np.median(r[:, (wave >= lo) & (wave < hi)].mean(axis=1)) for lo, hi in REGIONS]
            print(f'   SN {t:3s}{k:13s}' + ''.join(f'{c:11.1f}' for c in cells))

    marks = example_troughs(wave, edges, rows, left, right, alpha, truth)
    path_med = {t: {k: np.median(p[:, types == t], axis=1) for k, p in path.items()} for t in GAP_EDGES}
    figure(wave, rows, left, right, truth, interp, types, gap, disp, e, col, path_med, marks)


def find_example(rows, model, ph1, ph3):
    return next(n for n, r in enumerate(rows) if r['model'] == model and abs(r['ph1'] - ph1) < 0.01
                and abs(r['ph3'] - ph3) < 0.01)


def example_troughs(wave, edges, rows, left, right, alpha, truth):
    """Print where exact W2 puts the absorption trough of each endpoint in the example triplets.

    The earlier spectrum's flux at lambda goes to lambda + alpha d(lambda), and the later spectrum's flux at lambda
    goes to lambda + (1 - alpha) (T^-1(lambda) - lambda). Returns {type: [(line, trough in the truth [A])]}.
    """
    print('\n   example troughs [A]: in ph1 -> after exact W2;  in ph3 -> after exact W2;  in the true ph2 spectrum')
    marks = {}
    for t, (model, ph1, ph3, _, troughs) in EXAMPLES.items():
        g = find_example(rows, model, ph1, ph3)
        d13 = monotone_shift(left[g:g + 1], right[g:g + 1], wave, edges)[0]     # T(lambda) - lambda
        d31 = monotone_shift(right[g:g + 1], left[g:g + 1], wave, edges)[0]     # T^-1(lambda) - lambda
        marks[t] = []
        for name, lo, hi in troughs:
            s = (wave >= lo) & (wave <= hi)
            m1, m3, mt = (wave[s][np.argmin(x[g, s])] for x in (left, right, truth))
            to1 = m1 + alpha[g] * np.interp(m1, wave, d13)
            to3 = m3 + (1 - alpha[g]) * np.interp(m3, wave, d31)
            print(f'   SN {t} {model}, {name}: {m1:.0f} -> {to1:.0f};  {m3:.0f} -> {to3:.0f};  {mt:.0f}')
            marks[t].append((name, mt))
    return marks


def figure(wave, rows, left, right, truth, interp, types, gap, disp, e, col, path_med, marks):
    plotting.use_style()
    S = plotting.SERIES
    minus = str.maketrans('-', '\u2212')
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6))
    # (a, b) example triplets, with the absorption lines of EXAMPLES named below their trough in the true spectrum
    for ax, (t, (model, ph1, ph3, xlim, _)) in zip(axes[0, :2], EXAMPLES.items()):
        g = find_example(rows, model, ph1, ph3)
        r = rows[g]
        sel = (wave >= xlim[0]) & (wave <= xlim[1])
        k3 = 1e3                                                       # unit-sum shapes per 5 A bin, x 1000
        ax.plot(wave[sel], k3 * left[g, sel], color=plotting.AXIS, lw=1.0, label='Endpoints at ph1 and ph3')
        ax.plot(wave[sel], k3 * right[g, sel], color=plotting.AXIS, lw=1.0)
        ax.plot(wave[sel], k3 * truth[g, sel], color=S['truth']['color'], lw=1.6, label='True spectrum at ph2')
        for k in ('linear', 'exact'):
            ax.plot(wave[sel], k3 * interp[k][g, sel], color=S[k]['color'], ls=S[k]['ls'], lw=1.3,
                    label=f'{S[k]["label"]}: ε = {100 * e[k][g]:.0f}%')
        top = k3 * max(truth[g, sel].max(), interp['exact'][g, sel].max(), left[g, sel].max(), right[g, sel].max())
        ax.set_ylim(-0.14 * top, 1.45 * top)                          # a strip below zero holds the line names
        ax.axhline(0, color=plotting.AXIS, lw=0.8)
        for name, lam in marks[t]:
            ax.annotate(name, (lam, -0.11 * top), ha='center', va='bottom', fontsize=8, color=plotting.SECONDARY)
        title = f'SN {t} model {model}: ph1, ph2, ph3 = {r["ph1"]:.1f}, {r["ph2"]:.1f}, {r["ph3"]:.1f} d'
        ax.set_title(f'({"ab"[t == "II"]}) ' + title.translate(minus), loc='left')
        ax.set_xlabel('Wavelength [Å]')
        ax.set_ylabel('Unit-sum flux per 5 Å bin [×10⁻³]')
        ax.legend(loc='upper left', fontsize=8, ncol=2)
    # (c) displacement against line motion
    ax = axes[0, 2]
    for t, ls in (('Ia', '-'), ('II', '--')):
        mids, med = by_gap(types, gap, disp, t)
        ax.plot(mids, med['exact W2 moves features by |alpha d|'], color=S['exact']['color'], ls=ls, marker='o',
                ms=4, label=f'SN {t}: exact W2 shifts features, α|d|')
        ax.plot(mids, med['lines move between the endpoints'], color=plotting.SECONDARY, ls=ls, marker='s', ms=4,
                label=f'SN {t}: lines move from ph1 to ph3')
    ax.set_title('(c) How far features move, median per triplet', loc='left')
    ax.set_xlabel('Phase gap of the pair, ph3 − ph1 [d]')
    ax.set_ylabel('Displacement [Å]')
    ax.set_ylim(0, 760)
    ax.legend(loc='upper left', fontsize=8)
    # (d) eps along the interpolation path
    ax = axes[1, 0]
    for t, ls in (('Ia', '-'), ('II', '--')):
        for k in ('linear', 'exact'):
            ax.plot(ALPHAS, 100 * path_med[t][k], color=S[k]['color'], ls=ls, lw=1.5,
                    label=f'SN {t}: {"linear" if k == "linear" else "exact W2"}')
    ax.axvspan(0.45, 0.55, color=plotting.GRID, alpha=0.6, lw=0)
    ax.set_title('(d) ε against the true ph2 spectrum along each path', loc='left')
    ax.set_xlabel('α along the path (0: ph1 spectrum, 1: ph3 spectrum; band: α of ph2)')
    ax.set_ylabel('Median ε (Eq. 4) [%]')
    ax.set_ylim(0, 58)
    ax.legend(loc='upper center', fontsize=8, ncol=2)
    # (e, f) colour tests
    lines = [('linear', e['linear'], dict(color=S['linear']['color'], ls='-', marker='o'),
              'Linear, real pairs'),
             ('exact', e['exact'], dict(color=S['exact']['color'], ls='--', marker='o'), 'Exact W2, real pairs'),
             ('toy', col['exact W2, toy (colour change only)'], dict(color=S['exact']['color'], ls=':', marker='s'),
              'Exact W2, toy pairs (colour change only)'),
             ('matched', col['exact W2, colour-matched pairs'], dict(color=S['exact']['color'], ls='-.', marker='^'),
              'Exact W2, colour change divided out')]
    for ax, t in zip(axes[1, 1:], ('Ia', 'II')):
        mids, med = by_gap(types, gap, {k: v for k, v, _, _ in lines}, t)
        for k, _, style, label in lines:
            ax.plot(mids, 100 * med[k], ms=4, lw=1.5, label=label, **style)
        ax.set_title(f'({"ef"[t == "II"]}) SN {t}: colour test, median ε per gap bin', loc='left')
        ax.set_xlabel('Phase gap of the pair, ph3 − ph1 [d]')
        ax.set_ylabel('Median ε (Eq. 4) [%]')
        ax.set_ylim(0, 1.45 * 100 * max(med['exact'].max(), med['toy'].max()))
        ax.legend(loc='upper left', fontsize=8)
    fig.suptitle('Why exact W2 loses to linear interpolation on the model spectra (Test 1 triplets)', x=0.01,
                 ha='left', fontsize=10, color=plotting.SECONDARY)
    fig.tight_layout()
    print('\nwrote', plotting.save(fig, 'diagnose_exact_w2.png'))


if __name__ == '__main__':
    main()
