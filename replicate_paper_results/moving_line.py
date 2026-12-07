"""When does an interpolation keep a moving spectral line as one line? Toy spectra and one real SN Ia pair.

    python replicate_paper_results/moving_line.py

The paper's Fig. 1 argues that linear interpolation between two shifted distributions is bimodal, while the W2
barycenter moves the single peak. In 1D, W2 averages the quantile functions, so it pairs points by their cumulative
mass u = F(lambda), not by their wavelength:
- linear interpolation keeps one line when the two copies of the line overlap in wavelength;
- exact W2 keeps one line when they overlap in u.
A sufficient condition for exact W2 to give two copies of a line is that the u-intervals of the two line cores,
J_i = [F_i(lambda_i - h), F_i(lambda_i + h)], are disjoint.

Four toys on the model grid (3000-10000 A, 5 A bins), interpolated at alpha = 0.5. The line is a Gaussian with
sigma = 60 A (FWHM 141 A):
    (a) the paper's Fig. 1: a lone peak (no continuum) moves 400 A
    (b) an absorption line of depth 0.6 moves 400 A across a flat continuum
    (c) it moves 20 A, as the lines of the model spectra do
    (d) it moves 20 A while the continuum reddens. The reddening is set so that the cumulative mass to the left of
        the line changes as much as for Si II in the DDC15 pair below.

It prints:
- for each toy, where the truth and the linear, geometric and exact W2 interpolations have their troughs or peaks;
- for the toys and the DDC15 pair (phases -3.70 and +6.68 d; Si II and the Ca II IR triplet):
    du       |F_3(lambda_3) - F_1(lambda_1)|, the gap in u between the two copies of the line
    w1, w3   F_i(lambda_i + h) - F_i(lambda_i - h), the mass in the line core, which is the length of J_i
    whether J_1 and J_3 are disjoint, for h = 70.7 A (toys: half the FWHM) or 75 A (real troughs), and for twice h
  The distribution functions F spread the mass of each bin uniformly over the bin, as the exact W2 solver does.

Output (replicate_paper_results/outputs/):
    moving_line.png   the four toys

Needs data/processed/model_spectra_ot.h5 (scripts/download_models.py, then scripts/build_models.py).
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from scipy.signal import find_peaks  # noqa: E402

from otrep import data, plotting  # noqa: E402
from otrep.config import MODEL_PHASES, MODEL_WINDOW  # noqa: E402
from otrep.interpolate import interpolate  # noqa: E402

ALPHA = 0.5
BIN = 5.0                             # [A] bin width of the model grid
SIG = 60.0                            # [A] Gaussian sigma of the toy line (FWHM 141 A)
MU = 6000.0                           # [A] position of the toy line in the earlier spectrum
DEPTH = 0.6                           # depth (or height) of the toy line, relative to the continuum
H_TOY = 1.1775 * SIG                  # [A] half width at half depth of the toy line
H_REAL = 75.0                         # [A] half width of the line core around a real trough
PAIR = ('DDC15', -3.70, 6.68)         # SN Ia model and the phases of the two endpoints
TROUGHS = [('Si II', (5900, 6300)), ('Ca II IR triplet', (7900, 8500))]   # [A] window that holds each trough
METHODS = ['linear', 'geometric', 'exact']


def interpolations(r1, r3, edges):
    """Linear, geometric and exact W2 interpolation at ALPHA of two unit-sum shapes."""
    out = {}
    for k in METHODS:
        kw = dict(method='ot', solver='exact', edges=edges) if k == 'exact' else dict(method=k)
        out[k] = interpolate(r1[None], r3[None], np.array([ALPHA]), **kw)[0][0]
    return out


def toy(wave, kind, shift, tilt=0.0, amp=DEPTH):
    """Unit-sum endpoints and the truth at ALPHA.

    kind   'lone peak', 'absorption' or 'emission'
    shift  [A] how far the line moves between the endpoints
    tilt   colour change: the log slope of the later continuum, per 1000 A
    """
    def shape(mu, a):
        line = np.exp(-0.5 * ((wave - mu) / SIG) ** 2)
        if kind == 'lone peak':
            return line + 1e-12
        sign = -1.0 if kind == 'absorption' else 1.0
        return np.exp(a * tilt * (wave - 6500.0) / 1000.0) * (1 + sign * amp * line)
    return [s / s.sum() for s in (shape(MU, 0.0), shape(MU + shift, 1.0), shape(MU + ALPHA * shift, ALPHA))]


def cdf(rho, edges):
    """F(lambda), with the mass of each bin spread uniformly over the bin."""
    c = np.r_[0.0, np.cumsum(rho)]
    return lambda x: np.interp(x, edges, c / c[-1])


def u_check(r1, r3, edges, lam1, lam3, h):
    """du, w1, w3 and whether the u-intervals J_1 and J_3 of the two line cores are disjoint."""
    F1, F3 = cdf(r1, edges), cdf(r3, edges)
    J1, J3 = (F1(lam1 - h), F1(lam1 + h)), (F3(lam3 - h), F3(lam3 + h))
    return abs(F3(lam3) - F1(lam1)), J1[1] - J1[0], J3[1] - J3[0], bool(J1[1] < J3[0] or J3[1] < J1[0])


def u_row(label, r1, r3, edges, lam1, lam3, h):
    du, w1, w3, dis = u_check(r1, r3, edges, lam1, lam3, h)
    _, w1b, w3b, disb = u_check(r1, r3, edges, lam1, lam3, 2 * h)
    return (f'  {label:38s} du {du:.4f} | h {h:5.1f}: w1 {w1:.4f} w3 {w3:.4f} disjoint {str(dis):5s} | '
            f'h {2 * h:5.1f}: w1 {w1b:.4f} w3 {w3b:.4f} disjoint {disb}')


def features(wave, y, kind, lo, hi):
    """Wavelengths [A] of the troughs (absorption) or peaks (otherwise) of y within [lo, hi]."""
    w = (wave >= lo) & (wave <= hi)
    yy = -y[w] if kind == 'absorption' else y[w]
    found, _ = find_peaks(yy, prominence=0.04 * np.abs(y[w]).max())
    return [int(round(x)) for x in wave[w][found]]


def main():
    edges = np.arange(MODEL_WINDOW[0], MODEL_WINDOW[1] + BIN / 2, BIN)
    wave = 0.5 * (edges[1:] + edges[:-1])

    # the real pair: the troughs in each endpoint
    model, ph1, ph3 = PAIR
    m = data.load('model', model, window=MODEL_WINDOW, phase_range=MODEL_PHASES['Ia'])
    i, k = int(np.argmin(abs(m['t'] - ph1))), int(np.argmin(abs(m['t'] - ph3)))
    R1, R3 = m['rho'][i], m['rho'][k]
    real = []
    for name, (lo, hi) in TROUGHS:
        w = (m['wave'] >= lo) & (m['wave'] < hi)
        lam1 = float(m['wave'][w][np.argmin((R1 / m['dlam'])[w])])
        lam3 = float(m['wave'][w][np.argmin((R3 / m['dlam'])[w])])
        real.append((name, lam1, lam3))
    si_du = u_check(R1, R3, m['edges'], real[0][1], real[0][2], H_REAL)[0]

    # toy (d): the reddening that moves the toy line in u as much as Si II moves in the real pair
    def du_excess(tilt):
        r1, r3, _ = toy(wave, 'absorption', 20.0, tilt)
        return u_check(r1, r3, edges, MU, MU + 20.0, H_TOY)[0] - si_du
    tilt = brentq(du_excess, 1e-3, 0.35)

    # tag (panel), short label, panel title, kind, shift [A], colour tilt, line depth or height
    cases = [
        ('a', 'lone peak moves 400 A',
         "Paper's Fig. 1: a lone peak moves 400 Å.\nW2 and the geometric mean keep one peak; linear makes two",
         'lone peak', 400.0, 0.0, DEPTH),
        ('b', 'absorption line moves 400 A',
         'An absorption line moves 400 Å across a flat continuum.\nAll three methods make two lines',
         'absorption', 400.0, 0.0, DEPTH),
        ('c', 'absorption line moves 20 A',
         'The line moves 20 Å, as SN lines do.\nAll three keep one line in the right place',
         'absorption', 20.0, 0.0, DEPTH),
        ('d', 'moves 20 A, continuum reddens',
         'It moves 20 Å while the continuum reddens.\nW2 makes two lines; linear and geometric keep one',
         'absorption', 20.0, tilt, DEPTH),
        ('-', 'emission, height 0.6, moves 400 A', None, 'emission', 400.0, 0.0, 0.6),
        ('-', 'emission, height 6, moves 400 A', None, 'emission', 400.0, 0.0, 6.0),
    ]
    runs = []
    print(f'Toys: alpha = {ALPHA}, line sigma {SIG:g} A; reddening of (d): log slope {tilt:.4f} per 1000 A')
    print('Troughs or peaks found [A]:')
    for tag, short, _, kind, shift, tl, amp in cases:
        r1, r3, truth = toy(wave, kind, shift, tl, amp)
        I = interpolations(r1, r3, edges)
        runs.append((r1, r3, truth, I))
        lo, hi = MU - 500, MU + shift + 500
        found = {key: features(wave, y, kind, lo, hi) for key, y in [('truth', truth), *I.items()]}
        print(f'  ({tag}) {short:36s} ' + '  '.join(f'{key} {v}' for key, v in found.items()))

    print(f'\nGap in u and line cores (toys: h = {H_TOY:.1f} A; {model}: h = {H_REAL:g} A, '
          f'phases {m["t"][i]:+.2f} and {m["t"][k]:+.2f} d):')
    for (tag, short, _, kind, shift, _, _), (r1, r3, _, _) in zip(cases, runs):
        if kind == 'absorption':
            print(u_row(f'({tag}) {short}', r1, r3, edges, MU, MU + shift, H_TOY))
    for name, lam1, lam3 in real:
        print(u_row(f'{model} {name} {lam1:.0f} -> {lam3:.0f} A', R1, R3, m['edges'], lam1, lam3, H_REAL))

    # figure: the four toys
    plotting.use_style()
    S = plotting.SERIES
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.2))
    for ax, (tag, _, title, kind, shift, _, _), (r1, r3, truth, I) in zip(axs.flat, cases[:4], runs[:4]):
        lo, hi = MU - 450, MU + shift + 450
        w = (wave >= lo) & (wave <= hi)
        k3 = 1e4 / BIN
        ax.plot(wave[w], k3 * r1[w], color=plotting.AXIS, lw=1.0, label='Endpoints ρ₁, ρ₃')
        ax.plot(wave[w], k3 * r3[w], color=plotting.AXIS, lw=1.0)
        ax.plot(wave[w], k3 * truth[w], color=S['truth']['color'], lw=2.2, label=f'Truth at α = {ALPHA}')
        for key, lab in [('linear', 'Linear'), ('geometric', "Geometric mean ≈ authors' OT"), ('exact', 'Exact W2')]:
            ax.plot(wave[w], k3 * I[key][w], color=S[key]['color'], ls=S[key]['ls'], lw=1.5, label=lab)
        ax.set_title(f'({tag}) {title}', loc='left')
        ax.set_xlim(lo, hi)
        top = k3 * max(y[w].max() for y in (r1, r3, truth, I['linear'], I['exact']))
        if kind == 'absorption':
            bot = k3 * min(r1[w].min(), r3[w].min())
            ax.set_ylim(bot - 0.1 * (top - bot), top + 0.12 * (top - bot))
        else:
            ax.set_ylim(0, 1.75 * top)
        ax.set_xlabel('wavelength λ [Å]')
        if tag in 'ac':
            ax.set_ylabel('ρ per Å  [10⁻⁴ Å⁻¹]')
    axs[0, 0].legend(loc='upper left', fontsize=8.5)
    fig.tight_layout()
    print('\nwrote', plotting.save(fig, 'moving_line.png'))


if __name__ == '__main__':
    main()
