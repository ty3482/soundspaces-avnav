"""Fit the heavy-tailed belief step likelihood (study.localise, --belief-robust) on aux rows.

Input: evaluate.py result files whose episodes carry per-step "aux" rows
[l_hat, cos_hat, sin_hat, d_true, bearing_true, ...] (written with --aux-diag or --planner belief).
Per bin of the predicted log1p distance l_hat (upper bounds 0.7, 1.2, 1.7, 2.2, inf), maximum likelihood
(Nelder-Mead) of
    bearing: log((1 - w) VM(err; kappa) + w / 2pi),          err = atan2(sin_hat, cos_hat) - bearing_true
    distance: log((1 - wd) N(r; sigma) + wd / 4),             r = log1p(d_true) - l_hat
over steps with d_true >= 0.25 m (the acting head only; member columns are ignored).
Output JSON: list of {lo, hi, kappa, w, sigma, wd, n} (the format of runs/diag-loc-v1/robust-fit-valU.json),
read by evaluate.py --belief-robust-table.
Usage: python -m study.robust_fit OUT.json METRICS.json [METRICS.json ...]
"""

import json
import math
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import i0e

EDGES = (-1.0, 0.7, 1.2, 1.7, 2.2, 9.0)


def rows(paths):
    out = []
    for p in paths:
        for e in json.load(open(p))["episodes"]:
            for r in e.get("aux") or []:
                out.append(r[:5])
    return np.asarray(out, float)


def fit_bin(err, res):
    def nll_b(t):
        k, w = math.exp(t[0]), 1 / (1 + math.exp(-t[1]))
        vm = np.exp(k * (np.cos(err) - 1)) / (2 * math.pi * i0e(k))
        return -np.mean(np.log((1 - w) * vm + w / (2 * math.pi)))

    def nll_d(t):
        s, wd = math.exp(t[0]), 1 / (1 + math.exp(-t[1]))
        g = np.exp(-res ** 2 / (2 * s * s)) / (math.sqrt(2 * math.pi) * s)
        return -np.mean(np.log((1 - wd) * g + wd / 4.0))

    b = minimize(nll_b, [math.log(5.0), 0.0], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 4000})
    d = minimize(nll_d, [math.log(0.3), -2.0], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 4000})
    return (math.exp(b.x[0]), 1 / (1 + math.exp(-b.x[1])), math.exp(d.x[0]), 1 / (1 + math.exp(-d.x[1])),
            -b.fun - d.fun)


def main():
    out, paths = sys.argv[1], sys.argv[2:]
    a = rows(paths)
    a = a[a[:, 3] >= 0.25]
    l_hat = a[:, 0]
    err = np.angle(np.exp(1j * (np.arctan2(a[:, 2], a[:, 1]) - a[:, 4])))
    res = np.log1p(a[:, 3]) - l_hat
    table = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = (l_hat >= lo) & (l_hat < hi)
        k, w, s, wd, ll = fit_bin(err[m], res[m])
        table.append({"lo": lo, "hi": hi, "kappa": k, "w": w, "sigma": s, "wd": wd, "n": int(m.sum()),
                      "mean_loglik": ll, "median_abs_err_deg": float(np.degrees(np.median(np.abs(err[m]))))})
        print(json.dumps(table[-1]))
    json.dump({"sources": paths, "steps": int(len(a)), "bins": table}, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
