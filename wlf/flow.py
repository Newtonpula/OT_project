"""Unbalanced Wasserstein Lagrangian flow (WFR) through every training spectrum of a trajectory.

Neklyudov et al. (2024) solve Wasserstein Lagrangian flows through several marginals; for unbalanced OT the
Lagrangian is the WFR one, L = 1/2 |v|^2 + length^2/2 g^2, with dynamics d_t rho + d_x(rho v) = g rho
(their Hamiltonian 1/2 |d_x s|^2 + kappa/2 s^2 with kappa = 1/length^2; at the optimum v = d_x s, g = kappa s).
We solve the same multi-marginal Lagrangian problem in primal form with weighted particles, instead of the
paper's neural min-max dual: spectra are particles at the bin centres with weight = flux in the bin (not
normalized), moving and growing as

    dx/dt = v(t, x),      dw/dt = g(t, x) w.

v and g live on the wavelength grid at `knots` equally spaced times per segment, are linear in time between these and in
wavelength between bin centres, so one flow, continuous in time, covers the whole trajectory. It is fit by
shooting from every training spectrum to the next one (forward) and back (backward):

    loss = mean_k,j |log P_k^j - log mu_{k+1}^j|  +  beta * mean_k int sum_p w (v^2 / (2 length^2) + g^2 / 2) dt / F_k.

The flow starts with no transport and the growth field of the growth-only trajectory model (the time derivative
of a PCHIP spline of log flux through the training spectra); training then learns transport, and the action
term trades growth for transport where transport is cheaper, as in the WFR geodesic.

A test epoch in segment k at fraction alpha is predicted from both sides, forward from mu_k and backward from
mu_{k+1}, combined as exp((1 - alpha) log fwd + alpha log bwd).

`balanced=True` is the ablation without growth (g = 0, unit-sum shapes, total interpolated linearly as for
the other shape methods).
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
import torch
from torch import nn

torch.set_default_dtype(torch.float64)


class GridField(nn.Module):
    def __init__(self, n_seg, m, wave, g_init=None):
        super().__init__()
        self.x0, self.h, self.J, self.m = float(wave[0]), float(wave[1] - wave[0]), len(wave), m
        K, J = n_seg * m + 1, len(wave)
        self.v = nn.Parameter(torch.zeros(K, J))
        self.g = nn.Parameter(torch.zeros(K, J) if g_init is None else torch.as_tensor(g_init).clone())

    def forward(self, seg, frac, x):
        """seg (S,), frac scalar in [0, 1], x (S, P) -> v, g of shape (S, P)."""
        u = ((x - self.x0) / self.h).clamp(0, self.J - 1 - 1e-9)
        j = u.floor().long()
        r = u - j
        out = []
        # m equally spaced time knots per segment: segment k uses knots k*m ... (k+1)*m
        q = min(frac * self.m, self.m - 1e-9)
        lo = seg * self.m + int(q)
        w = frac * self.m - int(q)
        for f in (self.v, self.g):
            knots = (1 - w) * f[lo] + w * f[lo + 1]
            out.append((1 - r) * knots.gather(1, j) + r * knots.gather(1, j + 1))
        return out


def deposit(x, w, x0, h, J):
    """Cloud-in-cell deposit of weighted particles (S, P) on J bins."""
    u = ((x - x0) / h).clamp(0, J - 1 - 1e-9)
    j = u.floor().long()
    r = u - j
    out = torch.zeros(x.shape[0], J, dtype=w.dtype)
    out = out.scatter_add(1, j, (1 - r) * w)
    return out.scatter_add(1, j + 1, r * w)


class Flow:
    def __init__(self, wave, t_train, mass_train, length=30.0, balanced=False, steps=16, beta=1e-3, knots=4):
        self.wave = np.asarray(wave, float)
        self.x0, self.h, self.J = float(wave[0]), float(wave[1] - wave[0]), len(wave)
        self.t = np.asarray(t_train, float)
        self.dt = torch.as_tensor(np.diff(self.t))
        self.scale = float(np.mean(mass_train.sum(1)))
        self.totals = mass_train.sum(1)
        mu = mass_train / (mass_train.sum(1, keepdims=True) if balanced else self.scale)
        self.mu = torch.as_tensor(mu)
        self.length, self.balanced, self.steps, self.beta = length, balanced, steps, beta
        g_init = None
        if not balanced:   # growth-only start: d/dt of the PCHIP log-flux spline through the training spectra
            spline = PchipInterpolator(self.t, np.log(mu), axis=0).derivative()
            tk = np.concatenate([np.linspace(a, b, knots + 1)[:-1] for a, b in zip(self.t[:-1], self.t[1:])]
                                + [self.t[-1:]])
            g_init = spline(tk)
        self.pot = GridField(len(self.t) - 1, knots, self.wave, g_init)
        if balanced:
            self.pot.g.requires_grad_(False)

    def _field(self, seg, frac, x):
        return self.pot(seg, frac, x)

    def shoot(self, seg, w, frac_end, backward=False):
        """Particles at bin centres with weights w (S, J), shot from fraction 0 (or 1) to frac_end."""
        S = len(seg)
        x = torch.as_tensor(self.wave).expand(S, -1).clone()
        start = 1.0 if backward else 0.0
        n = max(1, int(round(self.steps * abs(frac_end - start))))
        span = (frac_end - start) / n
        action = torch.zeros(S)
        frac = start
        for _ in range(n):
            mid = frac + 0.5 * span
            v, g = self._field(seg, mid, x)
            dt = span * self.dt[seg][:, None]               # signed physical time step (days)
            action = action + (w * (v ** 2 / (2 * self.length ** 2) + g ** 2 / 2) * dt.abs()).sum(1)
            x = x + v * dt
            w = w * torch.exp(g * dt)
            frac += span
        return deposit(x, w, self.x0, self.h, self.J), action

    def loss(self):
        seg = torch.arange(len(self.t) - 1)
        fwd, a1 = self.shoot(seg, self.mu[:-1], 1.0)
        bwd, a2 = self.shoot(seg, self.mu[1:], 0.0, backward=True)
        tiny = 1e-12
        fit = torch.sqrt(torch.log((fwd + tiny) / self.mu[1:]) ** 2 + 1e-6).mean() + \
            torch.sqrt(torch.log((bwd + tiny) / self.mu[:-1]) ** 2 + 1e-6).mean()
        mass = self.mu.sum(1)
        action = ((a1 / mass[:-1] + a2 / mass[1:]) / 2).mean()
        return fit / 2 + self.beta * action, fit.item() / 2, action.item()

    def fit(self, iters=600, lr_v=2e-2, lr_g=1e-3, log=None):
        groups = [dict(params=[self.pot.v], lr=lr_v)]
        if self.pot.g.requires_grad:
            groups.append(dict(params=[self.pot.g], lr=lr_g))
        opt = torch.optim.Adam(groups)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
        for it in range(iters):
            opt.zero_grad()
            loss, fit, action = self.loss()
            loss.backward()
            opt.step()
            sched.step()
            if log and (it % 100 == 0 or it == iters - 1):
                log(f"iter {it} loss {loss.item():.4f} fit {fit:.4f} action {action:.4f}")
        return fit, action

    def predict(self, k, alpha):
        """Spectrum (absolute flux) between training epochs k and k + 1 at fraction alpha."""
        seg = torch.tensor([k])
        fwd, _ = self.shoot(seg, self.mu[k:k + 1], alpha)
        bwd, _ = self.shoot(seg, self.mu[k + 1:k + 2], alpha, backward=True)
        tiny = 1e-12
        pred = torch.exp((1 - alpha) * torch.log(fwd + tiny) + alpha * torch.log(bwd + tiny))[0]
        pred = pred.detach().numpy()
        if self.balanced:
            return pred / pred.sum() * ((1 - alpha) * self.totals[k] + alpha * self.totals[k + 1])
        return pred * self.scale
