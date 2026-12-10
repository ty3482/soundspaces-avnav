"""Fit the level model L_i = a_episode - 20 alpha log10(max(d_i, 0.5)) + noise on TRAINING-scene traces (leveldiag train run):
alpha by within-episode least squares, sigma = residual sd, rho = lag-1 residual autocorrelation within episodes,
sigma_eff = sigma * sqrt((1 + rho) / (1 - rho)) (AR(1) variance inflation; pre-registered as the candidate's sigma)."""
import json, sys, collections, importlib.util, numpy as np
from pathlib import Path
D = Path(__file__).resolve().parent / "leveldiag-ea2b07b"
def eps(name, sp):
    return json.load(open(D / name / sp / "metrics.json"))["episodes"]
tr = eps("train-edge4", "trainT")
xs, ys, res_pairs = [], [], []
per_scene = collections.defaultdict(lambda: [[], []])
for e in tr:
    t = np.array(e["planner"]["level_trace"], float)
    if len(t) < 3: continue
    L, ld = t[:, 2], np.log10(np.maximum(t[:, 3], 0.5))
    xs.append(ld - ld.mean()); ys.append(L - L.mean())
    per_scene[e["scene"]][0].append(ld - ld.mean()); per_scene[e["scene"]][1].append(L - L.mean())
x, y = np.concatenate(xs), np.concatenate(ys)
slope = (x @ y) / (x @ x); alpha = -slope / 20.0
r = [yy - slope * xx for xx, yy in zip(xs, ys)]
sigma = float(np.sqrt(np.mean(np.concatenate(r) ** 2)))
rho = float(np.mean(np.concatenate([a[1:] * a[:-1] for a in r])) / np.mean(np.concatenate([a ** 2 for a in r])))
sigma_eff = sigma * np.sqrt((1 + rho) / (1 - rho))
print(f"TRAIN n_eps={len(xs)} n_steps={len(x)} alpha={alpha:.3f} sigma={sigma:.2f} dB rho={rho:.2f} sigma_eff={sigma_eff:.2f} dB R2={1 - np.sum(np.concatenate(r)**2)/np.sum(y**2):.3f}")
for sc, (a, b) in sorted(per_scene.items()):
    a, b = np.concatenate(a), np.concatenate(b); sl = (a @ b) / (a @ a)
    print(f"  {sc:16s} alpha={-sl/20:.3f} R2={1 - np.sum((b - sl*a)**2)/np.sum(b**2):.3f}")
json.dump({"alpha": alpha, "sigma": sigma, "rho": rho, "sigma_eff": float(sigma_eff)}, open(D.parent / "level_fit_train.json", "w"), indent=1)
