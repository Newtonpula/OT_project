"""Figure for the hybrid poster drawn here; the poster's other figures come from hybrid/make_figures.py.

    python Poster/make_hybrid_figures.py

hybrid_rule.pdf   toy: one absorption line that moves to the red between the two given spectra, on a continuum that
                  reddens. The hidden truth has the line halfway and the geometric-mean continuum. The geometric mean
                  leaves two half-depth dips; the hybrid (hybrid/hybrid.py, its default setting) moves the line.
The other figures of poster_hybrid.tex (hybrid_example, hybrid_when) are written by hybrid/make_figures.py to
hybrid/figures/, with the same colours and fonts.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hybrid"))
import hybrid  # noqa: E402  (hybrid/hybrid.py: the method)

OUT = Path(__file__).resolve().parent / "figures"
INK, MUTED = "#191919", "#666666"
GEO, HYB = "#1baf7a", "#d6336c"                 # as in hybrid/make_figures.py
plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 11,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#d9d9d9", "grid.linewidth": 0.6, "lines.linewidth": 1.8,
    "legend.frameon": False, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
})


def fig_rule(alpha=0.5, centre=(6140.0, 6260.0), fwhm=80.0, tau=1.2):
    """Toy on the data's grid (5 A bins, 3000-10000 A): the line (log depth tau) moves by 120 A, 1.5 widths."""
    wave = np.arange(3002.5, 10000.0, 5.0)
    u = wave / 6200.0 - 1
    log_ca, log_cb = 0.1 - 1.6 * u, 0.4 * u - 0.1         # the later continuum is redder and fainter

    def line(c):
        return -tau * np.exp(-4 * np.log(2) * ((wave - c) / fwhm) ** 2)

    fa, fb = np.exp(log_ca + line(centre[0])), np.exp(log_cb + line(centre[1]))
    ft = np.exp((1 - alpha) * log_ca + alpha * log_cb + line((1 - alpha) * centre[0] + alpha * centre[1]))
    F = ft.sum()
    geo = fa ** (1 - alpha) * fb ** alpha
    geo *= F / geo.sum()
    hyb, shift = hybrid.predict(wave, fa, fb, alpha, F)
    k = int(np.argmin(abs(wave - 0.5 * sum(centre))))
    print(f"toy: fitted shift at the line {shift[k]:.0f} km/s, true {hybrid.C_KMS * np.log(centre[1] / centre[0]):.0f};"
          f" Eq. 4 over 3000-10000 A: geometric mean {100 * np.mean(abs(geo - ft) / ft):.2f}%, "
          f"hybrid {100 * np.mean(abs(hyb - ft) / ft):.2f}%")

    use = (wave > 5600) & (wave < 6800)
    fig, ax = plt.subplots(figsize=(8.5, 2.8), layout="constrained")
    ax.plot(wave[use], fa[use], color=MUTED, lw=1.1, label="given, earlier")
    ax.plot(wave[use], geo[use], color=GEO, lw=2.2, ls=":", label="geometric mean: two half-depth dips")
    ax.plot(wave[use], fb[use], color=MUTED, lw=1.1, ls="--", label="given, later")
    ax.plot(wave[use], hyb[use], color=HYB, lw=4.0, label="hybrid: one line, moved halfway")
    ax.plot(wave[use], ft[use], color=INK, lw=1.3, label="truth")      # on top: the hybrid hides it otherwise
    ax.set(xlabel="wavelength", ylabel="flux", xticks=[], yticks=[], ylim=(0, None))
    ax.grid(False)
    fig.legend(loc="outside upper center", ncol=3)    # column-major: row 1 given / given / truth, row 2 the methods
    fig.savefig(OUT / "hybrid_rule.pdf")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    fig_rule()


if __name__ == "__main__":
    main()
