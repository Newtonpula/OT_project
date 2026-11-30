"""Transfer WFR tangents from development trajectories and integrate on held-out models.

A local regression estimates the potential by averaging training potentials at
the same age, with optional weights from the current simulated spectrum.
Bandwidth is selected by uninterrupted leave-one-model-out rollouts.
"""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded
from pilot import ModelDataset, plt


def load_series(reader, name, merge=4):
    data = reader.ot_measures(name, window=(3000, 10000))
    order = np.argsort(data["t_exp"])
    time = data["t_exp"][order]
    mass = data["mass"][order].reshape(len(time), -1, merge).sum(axis=2)
    dx = np.diff(data["wave"])[0] * merge
    return dict(time=time, mass=mass, dx=dx)


def add_tangents(series, length):
    time, mass, dx = series["time"], series["mass"], series["dx"]
    # On each interval represent the observed time derivative at its midpoint.
    mean = (mass[:-1] + mass[1:]) / 2
    delta = np.diff(mass, axis=0) / np.diff(time)[:, None]
    velocities, growth = [], []
    for rho, derivative in zip(mean, delta):
        face = (rho[1:] + rho[:-1]) / (2 * dx**2)
        diagonal = rho / length**2 + np.r_[face, 0] + np.r_[0, face]
        matrix = np.array([np.r_[0, -face], diagonal, np.r_[-face, 0]])
        phi = solve_banded((1, 1), matrix, derivative)
        velocities.append(np.diff(phi) / dx)
        growth.append(phi / length**2)
    return dict(
        time=time,
        mass=mass,
        velocity=np.array(velocities),
        growth=np.array(growth),
        dx=dx,
    )


def library_at(library, age, prior=None):
    rows, velocity, growth, shape_rates, flux_rates = [], [], [], [], []
    penalties = []
    for index, data in enumerate(library):
        time, mass = data["time"], data["mass"]
        if age < time[0] or age > time[-1]:
            continue
        penalties.append(0.0 if prior is None else prior[index])
        k = min(np.searchsorted(time, age, side="right") - 1, len(time) - 2)
        dt = time[k + 1] - time[k]
        alpha = (age - time[k]) / dt
        rows.append((1 - alpha) * mass[k] + alpha * mass[k + 1])
        velocity.append(data["velocity"][k])
        growth.append(data["growth"][k])
        rate = np.log(mass[k + 1] / mass[k]) / dt
        global_rate = np.log(mass[k + 1].sum() / mass[k].sum()) / dt
        shape_rates.append(rate - global_rate)
        flux_rates.append(global_rate)
    return tuple(
        np.asarray(x)
        for x in (rows, velocity, growth, shape_rates, flux_rates, penalties)
    )


def distance(state, examples):
    totals = examples.sum(axis=1)
    shape = abs(examples / totals[:, None] - state / state.sum()).sum(axis=1)
    return shape + 0.25 * abs(np.log(totals / state.sum()))


def advance(state, dt, dx, fields, method, bandwidth):
    examples, velocities, growth, shape_rates, flux_rates, penalties = fields
    if len(examples) == 0 or method == "persistence":
        return state
    distances = distance(state, examples) + penalties
    weights = np.exp(-(distances - distances.min()) / bandwidth)
    weights /= weights.sum()
    if method == "separate":
        # Independent local relative shape rates and scalar log-flux evolution.
        shape = state * np.exp(dt * (weights @ shape_rates))
        return shape / shape.sum() * (state.sum() * np.exp(dt * (weights @ flux_rates)))
    velocity = weights @ velocities
    # Implicit upwind transport with zero boundary flux and exact frozen reaction.
    right = dt / dx * np.maximum(velocity, 0.0)
    left = dt / dx * np.maximum(-velocity, 0.0)
    diagonal = 1 + np.r_[right, 0.0] + np.r_[0.0, left]
    matrix = np.array([np.r_[0.0, -left], diagonal, np.r_[-right, 0.0]])
    return solve_banded((1, 1), matrix, state * np.exp(dt * (weights @ growth)))


def spectra_at(initial_mass, initial_age, ages, dx, library, variants, max_fraction=0.025, prior=None):
    """Integrate once on an age grid independent of the requested observation times."""
    ages = np.asarray(ages, dtype=float)
    if (initial_age <= 0 or max_fraction <= 0 or np.any(~np.isfinite(ages))
            or np.any(ages < initial_age) or np.any(np.diff(ages) < 0)):
        raise ValueError("Expected sorted output ages at or after a positive initial age")
    mass = np.asarray(initial_mass, dtype=float)
    if mass.ndim != 1 or not np.isfinite(mass).all() or mass.min() <= 0:
        raise ValueError("Expected positive finite integrated bin fluxes")
    left = right = initial_age
    before = after = {label:mass.copy() for label in variants}
    for age in ages:
        while right < age:
            left, before = right, after
            dt = max_fraction*left
            right = left+dt
            fields = library_at(library, left+dt/2, prior)
            after = {label:advance(before[label],dt,dx,fields,method,bw)
                     for label,(method,bw) in variants.items()}
        fraction = (age-left)/(right-left) if right > left else 0.
        estimates = {label:(1-fraction)*before[label]+fraction*after[label] for label in variants}
        if any(not np.isfinite(x).all() or x.min() < 0 for x in estimates.values()):
            raise RuntimeError(f"Invalid spectrum at age {age}")
        yield estimates


def simulate(name, series, library, variants, start=0, max_fraction=0.025, prior=None):
    time, truth = series["time"], series["mass"]
    prediction = spectra_at(truth[start],time[start],time[start+1:],series["dx"],library,
                            variants,max_fraction,prior)
    for i, estimates in enumerate(prediction,start+1):
        target = truth[i]
        for label, estimate in estimates.items():
            yield dict(
                model=name,
                method=label,
                age=time[i],
                horizon=time[i] - time[start],
                relative_l1=abs(estimate - target).sum() / target.sum(),
                brightness=abs(estimate.sum() / target.sum() - 1),
                shape_l1=abs(estimate / estimate.sum() - target / target.sum()).sum(),
            )


def write(path, rows):
    with path.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean_error(rows, method, kinds):
    by_type = []
    for kind in ("Ia", "II"):
        names = {r["model"] for r in rows if kinds[r["model"]] == kind}
        by_type.append(
            np.mean(
                [
                    np.mean(
                        [
                            r["relative_l1"]
                            for r in rows
                            if r["model"] == n and r["method"] == method
                        ]
                    )
                    for n in names
                ]
            )
        )
    return float(np.mean(by_type))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("benchmark", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    cfg = json.loads((args.benchmark / "config.json").read_text())
    ell = json.loads((args.benchmark / "summary.json").read_text())["selected_length"]
    reader = ModelDataset(cfg["dataset"])
    dev, held = cfg["development"], cfg["heldout"]
    # A distinct model is the unit of validation, including for local regression.
    series = {n: add_tangents(load_series(reader, n), ell) for n in dev}
    kinds = {n: reader.info(n)["type"] for n in dev + held}
    candidates = {
        f"{method}_{bw}": (method, bw)
        for method in ("wfr", "separate")
        for bw in (0.1, 0.4)
    }
    validation = []
    for n in dev:
        validation.extend(
            simulate(n, series[n], [series[k] for k in dev if k != n], candidates)
        )
    scores = {k: mean_error(validation, k, kinds) for k in candidates}
    variants = {
        m: candidates[min((k for k in scores if k.startswith(m)), key=scores.get)]
        for m in ("wfr", "separate")
    }
    variants.update(persistence=("persistence", 1.0), age_only=("wfr", np.inf))
    rows = []
    refinement = []
    diagnostic = []
    library = list(series.values())
    for n in held:
        # Only the initial density is used to advance; later truth is for scoring.
        s = load_series(reader, n)
        rows.extend(simulate(n, s, library, variants))
        refinement.extend(
            simulate(n, s, library, {"wfr": variants["wfr"]}, max_fraction=0.0125)
        )
        # Condition the neighbour weights on measured early log-growth profiles.
        t0, t1 = s["time"][:2]
        obs_rate = np.log(s["mass"][1] / s["mass"][0]) / (t1 - t0)
        penalties = []
        for reference in library:
            t, flux = reference["time"], reference["mass"]
            k = np.clip(np.searchsorted(t, (t0 + t1) / 2) - 1, 0, len(t) - 2)
            rate = np.log(flux[k + 1] / flux[k]) / (t[k + 1] - t[k])
            penalties.append(float(np.mean(abs(rate - obs_rate)) * (t1 - t0)))
        diagnostic.extend(
            simulate(
                n,
                s,
                library,
                {"two_spectra": variants["wfr"]},
                start=1,
                prior=penalties,
            )
        )
        diagnostic.extend(
            simulate(n, s, library, {"second_only": variants["wfr"]}, start=1)
        )
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "heldout.csv", rows)
    write(args.output / "validation.csv", validation)
    write(args.output / "initialization.csv", diagnostic)
    write(args.output / "refinement.csv", refinement)
    fig, axes = plt.subplots(
        2, 3, figsize=(12, 6), sharey=True, constrained_layout=True
    )
    for name, ax in zip(held, axes.flat):
        for method in variants:
            run = [r for r in rows if r["model"] == name and r["method"] == method]
            ax.plot(
                [r["horizon"] for r in run],
                [100 * r["relative_l1"] for r in run],
                label=method,
            )
        ax.set(
            title=name, xlabel="Days since first spectrum", xscale="log", yscale="log"
        )
    for ax in axes[:, 0]:
        ax.set_ylabel("Integrated absolute flux error (%)")
    axes[0, 0].legend(fontsize=8)
    fig.savefig(args.output / "horizons.png", dpi=150)
    plt.close(fig)
    result = dict(
        refinement_score=mean_error(refinement, "wfr", kinds),
        initialization={
            m: mean_error(diagnostic, m, kinds) for m in ("two_spectra", "second_only")
        },
        length=ell,
        bin_width=20,
        max_fraction=0.025,
        development=dev,
        heldout=held,
        bandwidth={m: variants[m][1] for m in ("wfr", "separate")},
        validation=scores,
        test={m: mean_error(rows, m, kinds) for m in variants},
        seed=None,
        job=os.getenv("SLURM_JOB_ID"),
    )
    (args.output / "summary.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
