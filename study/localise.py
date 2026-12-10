"""Localise-then-plan evaluation controller (2026-12-09; evaluate --planner).

Why: on MP3D heard sounds the whole gap to AV-WaN is on long routes, the end-to-end policy
fails them by wandering, and the auxiliary goal head (study.train.AuxPPO) shows the policy's
memory already knows the source bearing (median error about 18 deg at 6-15 m) while its
single-step distance estimate is poor at range (study.aux_diag, 2026-12-09). So: keep the
learned policy for hearing and the final approach / STOP, and hand long-range navigation to
the shortest-path planner on the agent's own map (study.waypoints._plan), aimed at an
estimate of the source position.

Per step and environment, before the action is sent:
  - the policy is run as usual (its recurrent state always advances; prev_actions are not
    read by our nets, so overriding the action does not change the policy's inputs);
  - a goal estimate g (world x, z) is formed:
      true:   the simulator's source position (privileged ceiling: how far planning on the
              agent's own map + the policy's final approach can go with perfect localisation);
      belief: the maximum of a grid posterior over world cells (BeliefGrid) that accumulates
              the aux head's bearing and log-distance predictions from every new (cell,
              heading) pose, so bearings from different places triangulate the source;
  - with --belief-confidence c (2026-12-09), the planner acts only while the posterior mass
    within 3 m of the estimate is at least c (early, unlocalised steps stay with the policy);
  - if the episode has run more than --engage-after steps (0 = from the start; 2026-12-09: the
    policy alone is efficient on short and straight routes, its failures are long wanders) and
    |agent - g| >= handover radius, the action is the planner's next low-level step
    towards g (FORWARD / LEFT / RIGHT; the planner never stops); otherwise, or when the
    planner returns no step (already in g's cell, or no path), the policy's own action.

Bearing convention (habitat PointGoalWithGPSCompass, POLAR): phi > 0 means the source is to
the agent's left. With our map heading h (forward = (cos h, sin h) in world x, z; right =
(cos(h+90), sin(h+90))), the source lies at world angle h - phi. evaluate checks this on every
step with the privileged sensor and stores the reconstruction error per episode.
"""

import math

import numpy as np

HALF_EXTENT_M = 60.0

# --belief-calibrated (2026-12-09): bearing concentration kappa as a function of the predicted
# log1p distance, (upper bound of predicted l, kappa), fitted (von Mises MLE from the mean resultant
# length) on MP3D val_multiple_unheard steps of the aux1 checkpoints 101@3M, 202@2M, 303@3M
# (runs/diag-loc-v1/val7-6d383f2, 146954 steps); the conditional sd of the true log1p distance given
# the prediction was 0.43-0.65 there (sigma 0.55). Conditional means matched the predictions (MSE
# regression), so distances are used as predicted.
KAPPA_BY_PRED_L = ((1.0, 6.6), (1.5, 3.6), (2.0, 2.7), (2.5, 2.0), (3.0, 1.7), (float("inf"), 1.1))
SIGMA_CALIBRATED = 0.55

# --belief-robust (2026-12-09, Replica): heavy-tailed likelihood. On Replica val the aux bearing error
# is a mixture of a sharp component and ~60% near-uniform outliers (unseen scene apartment_2: 26-60% of
# steps off by > 90 deg), so a thin-tailed von Mises lets every wrong bearing veto the true cell. Per
# predicted log1p distance bin (upper bound of l_hat, kappa, bearing outlier weight w, log-distance
# sigma, distance outlier weight wd), fitted by maximum likelihood (Nelder-Mead) on Replica
# val_multiple_unheard steps (d >= 0.25 m) of the aux1 Replica final best.pth, seeds 101/202/303, belief
# runs (runs/diag-loc-v1/final-replica-83a74d4; fit in runs/diag-loc-v1/robust-fit-valU.json).
# Out-of-sample (val heard) mean log-likelihood per step: -2.87 (kappa 3, sigma 0.5) -> -1.93.
# Step term: log((1-w) VM(err; kappa) + w / 2pi) + log((1-wd) N(r; sigma) + wd / 4), r = log1p d - l_hat.
ROBUST_BY_PRED_L = ((0.7, 478.67, 0.620, 0.165, 0.416), (1.2, 76.02, 0.625, 0.653, 0.0),
                    (1.7, 83.18, 0.569, 0.435, 0.0), (2.2, 50.73, 0.637, 0.304, 0.057),
                    (float("inf"), 38.53, 0.303, 0.174, 0.047))


def _log_i0e(k):
    """log(I0(k) exp(-k)), stable for large k."""
    if k < 50:
        return math.log(float(np.i0(k))) - k
    return -0.5 * math.log(2 * math.pi * k) + math.log1p(1 / (8 * k))


def goal_world(x, z, heading_deg, rho, phi):
    a = math.radians(heading_deg) - phi
    return x + rho * math.cos(a), z + rho * math.sin(a)


class BeliefGrid:
    """Log posterior over world cell centres (episode origin + integer multiples of the cell),
    within HALF_EXTENT_M of the origin.

    Each new (cell, heading) pose adds, for every grid cell c,
        kappa * cos(angle(c - agent) - (h - phi_hat))  -  (log1p|c - agent| - l_hat)^2 / (2 sigma^2)
    where l_hat = predicted log1p distance and phi_hat = atan2(sin_hat, cos_hat) from the aux
    head. kappa and sigma are fixed beforehand from study.aux_diag on validation at 1M steps
    (not tuned on the evaluation episodes)."""

    def __init__(self, origin, cell, kappa, sigma, decay=1.0, calibrated=False, robust=False):
        self.origin, self.cell, self.kappa, self.sigma = np.asarray(origin, float), float(cell), kappa, sigma
        self.decay = decay  # < 1: older poses' evidence fades (logp *= decay before each update)
        self.calibrated = calibrated
        self.robust = robust
        if calibrated:
            self.sigma = SIGMA_CALIBRATED
        n = int(HALF_EXTENT_M / cell)
        ij = np.arange(-n, n + 1)
        self.gx, self.gz = np.meshgrid(self.origin[0] + ij * cell, self.origin[1] + ij * cell, indexing="ij")
        self.logp = np.zeros_like(self.gx)
        self.level_model = None  # (alpha, sigma_db, min_dist_m): set_level_model (2026-12-10)
        self.lev_n = 0.0
        self.lev_s1 = np.zeros_like(self.gx)
        self.lev_s2 = np.zeros_like(self.gx)
        self.seen = set()
        self.updates = 0

    def update(self, x, z, heading_deg, pred):
        key = (int(round((x - self.origin[0]) / self.cell)), int(round((z - self.origin[1]) / self.cell)),
               int(heading_deg) % 360)
        if key in self.seen:
            return
        self.seen.add(key)
        self.updates += 1
        if self.decay < 1.0:
            self.logp *= self.decay
        dx, dz = self.gx - x, self.gz - z
        dist = np.hypot(dx, dz)
        # pred: one aux prediction (l, cos, sin) or, with --aux-members, a list of them whose
        # log-likelihood terms are summed (independent-evidence localisation ensemble)
        for one in (pred if isinstance(pred[0], (list, tuple)) else [pred]):
            self._add(one, x, z, heading_deg, dx, dz, dist)

    def _add(self, pred, x, z, heading_deg, dx, dz, dist):
        l_hat, c_hat, s_hat = (float(v) for v in pred)
        bearing = math.radians(heading_deg) - math.atan2(s_hat, c_hat)
        kappa = self.kappa
        if self.calibrated:
            kappa = next(k for bound, k in KAPPA_BY_PRED_L if l_hat < bound)
        if self.robust:
            _, k, w, sig, wd = next(row for row in ROBUST_BY_PRED_L if l_hat < row[0])
            wd = max(wd, 1e-3)  # floor: a fitted 0 would let one distance outlier give a cell -inf forever
            vm = np.exp(k * (np.cos(np.arctan2(dz, dx) - bearing) - 1) - _log_i0e(k)) / (2 * math.pi)
            r = np.log1p(dist) - l_hat
            gauss = np.exp(-r ** 2 / (2 * sig ** 2)) / (math.sqrt(2 * math.pi) * sig)
            self.logp += np.log((1 - w) * vm + w / (2 * math.pi)) + np.log((1 - wd) * gauss + wd / 4.0)
            return
        self.logp += kappa * np.cos(np.arctan2(dz, dx) - bearing)
        self.logp -= (np.log1p(dist) - l_hat) ** 2 / (2 * self.sigma ** 2)

    def set_level_model(self, alpha, sigma_db, min_dist_m=0.5):
        """Level evidence (2026-12-10, evaluate --level-model): every step's broadband level L_i at
        agent position p_i is modelled as L_i = a - 20 alpha log10(max(|p_i - c|, min_dist)) + N(0,
        sigma^2) for a source at cell c with unknown source level a. Profiling a out gives
        log-lik(c) = -(sum_i w_i r_i^2 - (sum_i w_i r_i)^2 / sum_i w_i) / (2 sigma^2), r_i = L_i +
        20 alpha log10(...), with the belief's decay on the weights w_i. alpha and sigma are fitted
        on training scenes only (study.records level fit)."""
        # alpha may be a sequence (2026-12-10, --level-alphas): per cell, the alpha with the smallest residual is used
        # (profile likelihood over the episode's unknown attenuation slope as well as its source level)
        alphas = tuple(float(a) for a in np.atleast_1d(alpha))
        self.level_model = (alphas, float(sigma_db), float(min_dist_m))
        self.level_a_prior = None
        self.lev_s1 = np.zeros((len(alphas),) + self.gx.shape)
        self.lev_s2 = np.zeros((len(alphas),) + self.gx.shape)

    def set_level_a_prior(self, mu_db, tau_db):
        """Source-level prior (2026-12-10, evaluate --level-a-prior): the episode source level a ~ N(mu, tau^2) instead of
        flat. Marginalising a adds -(m_c - mu)^2 / (2 (sigma^2 / n + tau^2)) per cell c, m_c = the decayed mean of
        r_i = L_i + 20 alpha log10(d_ic) (the profiled estimate of a for a source at c) and n = the decayed count; sigma
        is the level model's (AR(1)-inflated) sigma. mu, tau fitted on training episodes only (runs/level-v1/fit_a_prior.py)."""
        assert self.level_model is not None and len(self.level_model[0]) == 1, "single alpha only"
        self.level_a_prior = (float(mu_db), float(tau_db))

    def _level_term(self):
        sigma = self.level_model[1]
        ssr = (self.lev_s2 - self.lev_s1 ** 2 / self.lev_n).min(axis=0)
        out = -ssr / (2.0 * sigma ** 2)
        if getattr(self, "level_a_prior", None) is not None:
            mu, tau = self.level_a_prior
            m = self.lev_s1[0] / self.lev_n
            out = out - (m - mu) ** 2 / (2.0 * (sigma ** 2 / self.lev_n + tau ** 2))
        return out

    def add_level(self, x, z, level):
        if self.level_model is None:
            return
        alphas, _, dmin = self.level_model
        logd = np.log10(np.maximum(np.hypot(self.gx - x, self.gz - z), dmin))
        r = level + 20.0 * np.asarray(alphas)[:, None, None] * logd[None]
        if self.decay < 1.0:
            self.lev_n *= self.decay
            self.lev_s1 *= self.decay
            self.lev_s2 *= self.decay
        self.lev_n += 1.0
        self.lev_s1 += r
        self.lev_s2 += r * r

    def set_prior(self, edges, log_area_density):
        """Source-location prior (2026-12-10, evaluate --belief-prior): log density per unit area as a function of the
        distance from the episode start (= the grid origin), fitted on training episodes only (runs/prior-v1/fit_prior.py).
        Not decayed: it is added to the posterior at read-out."""
        r = np.hypot(self.gx - self.origin[0], self.gz - self.origin[1])
        idx = np.clip(np.searchsorted(np.asarray(edges), r, side="right") - 1, 0, len(log_area_density) - 1)
        self.prior = np.asarray(log_area_density, dtype=np.float64)[idx]

    def posterior_log(self):
        lp = self.logp if getattr(self, "prior", None) is None else self.logp + self.prior
        if self.level_model is None or self.lev_n <= 1.0:
            return lp
        return lp + self._level_term()

    def log_scores(self, gx, gz, sigmas):
        """Diagnostic (evaluate --level-score): log posterior probability of the cell nearest the TRUE source
        (gx, gz) with the level term at each sigma in sigmas (0 = no level term); never used for acting."""
        k = np.unravel_index(int(np.argmin(np.hypot(self.gx - gx, self.gz - gz))), self.gx.shape)
        ssr = None
        if self.level_model is not None and self.lev_n > 1.0:
            ssr = (self.lev_s2 - self.lev_s1 ** 2 / self.lev_n).min(axis=0)
        out = []
        for sigma in sigmas:
            lp = self.logp if (ssr is None or sigma <= 0) else self.logp - ssr / (2.0 * sigma ** 2)
            m = lp.max()
            out.append(round(float(lp[k] - m - np.log(np.exp(lp - m).sum())), 3))
        return out

    def confidence(self, radius_m=3.0):
        """Posterior mass (softmax of logp over the grid) within radius_m of the maximum."""
        lp = self.posterior_log()
        p = np.exp(lp - lp.max())
        p /= p.sum()
        gx, gz = self.estimate()
        return float(p[np.hypot(self.gx - gx, self.gz - gz) <= radius_m].sum())

    def estimate(self):
        k = np.unravel_index(int(np.argmax(self.posterior_log())), self.logp.shape)
        return float(self.gx[k]), float(self.gz[k])

    def estimate_median(self, temper=1.0, mass=0.99, max_cells=400):
        """Bayes point estimate under absolute-distance loss (2026-12-10, --belief-target median):
        the cell minimising the expected Euclidean distance to the source under the posterior
        softmax(logp / temper), both restricted to the highest-probability cells holding `mass`
        (at most max_cells). temper > 1 flattens a posterior that sums correlated members' evidence."""
        lp = self.posterior_log().ravel() / temper
        p = np.exp(lp - lp.max())
        p /= p.sum()
        order = np.argsort(-p)
        n = int(min(np.searchsorted(np.cumsum(p[order]), mass) + 1, max_cells, len(order)))
        top = order[:n]
        w = p[top] / p[top].sum()
        cx, cz = self.gx.ravel()[top], self.gz.ravel()[top]
        expected = np.hypot(cx[:, None] - cx[None, :], cz[:, None] - cz[None, :]) @ w
        j = int(np.argmin(expected))
        return float(cx[j]), float(cz[j])
