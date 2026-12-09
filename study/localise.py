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

    def __init__(self, origin, cell, kappa, sigma, decay=1.0, calibrated=False):
        self.origin, self.cell, self.kappa, self.sigma = np.asarray(origin, float), float(cell), kappa, sigma
        self.decay = decay  # < 1: older poses' evidence fades (logp *= decay before each update)
        self.calibrated = calibrated
        if calibrated:
            self.sigma = SIGMA_CALIBRATED
        n = int(HALF_EXTENT_M / cell)
        ij = np.arange(-n, n + 1)
        self.gx, self.gz = np.meshgrid(self.origin[0] + ij * cell, self.origin[1] + ij * cell, indexing="ij")
        self.logp = np.zeros_like(self.gx)
        self.seen = set()
        self.updates = 0

    def update(self, x, z, heading_deg, pred):
        key = (int(round((x - self.origin[0]) / self.cell)), int(round((z - self.origin[1]) / self.cell)),
               int(heading_deg) % 360)
        if key in self.seen:
            return
        self.seen.add(key)
        self.updates += 1
        l_hat, c_hat, s_hat = (float(v) for v in pred)
        bearing = math.radians(heading_deg) - math.atan2(s_hat, c_hat)
        kappa = self.kappa
        if self.calibrated:
            kappa = next(k for bound, k in KAPPA_BY_PRED_L if l_hat < bound)
        if self.decay < 1.0:
            self.logp *= self.decay
        dx, dz = self.gx - x, self.gz - z
        dist = np.hypot(dx, dz)
        self.logp += kappa * np.cos(np.arctan2(dz, dx) - bearing)
        self.logp -= (np.log1p(dist) - l_hat) ** 2 / (2 * self.sigma ** 2)

    def confidence(self, radius_m=3.0):
        """Posterior mass (softmax of logp over the grid) within radius_m of the maximum."""
        p = np.exp(self.logp - self.logp.max())
        p /= p.sum()
        gx, gz = self.estimate()
        return float(p[np.hypot(self.gx - gx, self.gz - gz) <= radius_m].sum())

    def estimate(self):
        k = np.unravel_index(int(np.argmax(self.logp)), self.logp.shape)
        return float(self.gx[k]), float(self.gz[k])
