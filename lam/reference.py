"""Reference paths q(t) for the KL potential, learned from the development models of the same type.

Template: LQ(t) = mean over the given models of log flux at phase t (each model linearly interpolated in phase over
its full simulation; only models covering t are averaged; if none covers t, every model is clamped to its nearest
epoch). This is the maximum-likelihood mean of a Gaussian in log flux, i.e. the geometric mean spectrum at phase t.

Context from the two bracketing spectra (the reference must be brought to the supernova at hand):
  'scaled'   (B1)  q(t) = exp(LQ(t) + delta), one scalar delta = mean offset of log f_a, log f_b from the template.
  'anchored' (B2)  log q(t) = LQ(t) + (1 - s) [log f_a - LQ(t_a)] + s [log f_b - LQ(t_b)],  s = (t - t_a) / T,
                   i.e. the template's change in time carried on the supernova's own spectra (q = f at both ends).
"""
import numpy as np


class Template:
    def __init__(self, data):
        """data: list of dicts with 't' (sorted phases) and 'mass' (epochs, n)."""
        self.models = [(d["t"], np.log(d["mass"])) for d in data]

    def __call__(self, tq):
        tq = np.atleast_1d(np.asarray(tq, float))
        total = np.zeros((tq.size, self.models[0][1].shape[1]))
        count = np.zeros(tq.size)
        clamped = np.zeros_like(total)
        for t, lf in self.models:
            idx = np.interp(tq, t, np.arange(len(t)))
            lo = np.floor(idx).astype(int).clip(0, len(t) - 2)
            w = (idx - lo)[:, None]
            val = (1 - w) * lf[lo] + w * lf[lo + 1]
            inside = (tq >= t[0]) & (tq <= t[-1])
            total[inside] += val[inside]
            count += inside
            clamped += val
        out = clamped / len(self.models)
        ok = count > 0
        out[ok] = total[ok] / count[ok, None]
        return out


def reference(template, kind, t_a, t_b, left, right, times):
    """q at the node fractions `times` of the window [t_a, t_b] (rows 0 and -1 unused by the solver)."""
    tq = t_a + times * (t_b - t_a)
    lq, la, lb = template(tq), template(t_a)[0], template(t_b)[0]
    if kind == "scaled":
        delta = 0.5 * (np.mean(np.log(left) - la) + np.mean(np.log(right) - lb))
        return np.exp(lq + delta)
    if kind == "anchored":
        s = times[:, None]
        return np.exp(lq + (1 - s) * (np.log(left) - la) + s * (np.log(right) - lb))
    raise ValueError(kind)
