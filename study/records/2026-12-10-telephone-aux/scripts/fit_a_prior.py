"""Source-level prior for --level-a-prior (Replica heard round 16), TRAINING-scene traces only (leveldiag train run,
360 episodes of train_telephone_sub360): per episode a_hat = mean_i(L_i + 20 alpha log10(max(d_i, 0.5))) with alpha from
level_fit_train.json; mu = mean, tau = sd over episodes. tau is the raw spread (it still contains each episode's own
estimation noise), i.e. a deliberately wide prior; not tuned on validation."""
import json, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent
alpha = json.load(open(H / "level_fit_train.json"))["alpha"]
ep = json.load(open(H / "leveldiag-ea2b07b" / "train-edge4" / "trainT" / "metrics.json"))["episodes"]
a = []
for e in ep:
    t = np.array(e["planner"]["level_trace"], float)
    if len(t) < 3: continue
    a.append(float(np.mean(t[:, 2] + 20 * alpha * np.log10(np.maximum(t[:, 3], 0.5)))))
a = np.array(a)
out = {"alpha": alpha, "n_episodes": int(len(a)), "mu_db": round(float(a.mean()), 2), "tau_db": round(float(a.std()), 2)}
print(out); json.dump(out, open(H / "level_a_prior_train.json", "w"), indent=1)
