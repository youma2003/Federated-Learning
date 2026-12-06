"""Reputation-weighted aggregation recorded on a consortium blockchain (the method proposed in the report).

Road Side Units (RSU) act as validators. Each one holds a small, clean validation set of traffic signs
(the road operator knows its own signs). Every round:

  1. each RSU scores every vehicle update  q[v][k] in [0, 1]
  2. the score kept for vehicle k is the MEDIAN over RSUs  (a minority of compromised RSUs cannot bias it)
  3. reputation is an asymmetric moving average: slow to gain, fast to lose
         R <- lam_up * R + (1 - lam_up) * s     if s >= R
         R <- lam_down * R + (1 - lam_down) * s otherwise          (lam_up > lam_down)
  0. every update is clipped to the round's median norm (a huge random update cannot dominate)
  4. aggregation weight  w_k  ~  n_k * R_k^gamma * s_k * 1[R_k >= theta]
     (s_k = this round's score: a vehicle that harms this round loses its weight at once, before its
      reputation has fallen below theta)
  5. scores, reputations and weights go into the round's block, so any RSU can recompute the aggregation

Two scoring functions are implemented:

  * "acc_ratio" : accuracy of (global + update_k) on the RSU set, divided by the best vehicle of the round.
                  This is the first design of the report (section 3.3).
  * "loo"       : leave-one-out influence. How much does including vehicle k lower the validation loss of the
                  aggregate?  u_k = L(agg without k) - L(agg with k). Positive = k helps.
                  z = u / median|u| of the round, q = sigmoid(k z) with k = 3: a vehicle that lowers the loss
                  (z > 0) scores high, one that raises it (z < 0) scores low. A first, one-sided transform
                  sigmoid(2 (z + 2)) was too lenient: attackers sat at z ~ -1.5 and kept q ~ 0.6 (pilot runs).
                  Unlike acc_ratio, it does not punish an honest non-IID vehicle whose local model is
                  specialised: removing that vehicle hurts the aggregate, so it scores well.
"""
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from .model import TrafficSignCNN, set_weights, unflatten


class RSUValidator:
    """A road side unit with its own small validation set. honest=False -> returns inverted scores."""

    def __init__(self, name: str, x: torch.Tensor, y: torch.Tensor, honest: bool = True):
        self.name, self.x, self.y, self.honest = name, x, y, honest

    @torch.no_grad()
    def loss_acc(self, model: nn.Module) -> tuple[float, float]:
        model.eval()
        out = model(self.x)
        loss = nn.functional.cross_entropy(out, self.y).item()
        acc = (out.argmax(1) == self.y).float().mean().item()
        return loss, acc


def _weighted_mean(deltas, sizes, idx):
    w = torch.tensor([float(sizes[i]) for i in idx])
    w = w / w.sum()
    return sum(wi * deltas[i] for wi, i in zip(w, idx))


@dataclass
class ReputationConfig:
    score: str = "loo"          # "loo" | "acc_ratio"
    k: float = 3.0              # slope of q = sigmoid(k z) for "loo"
    clip: bool = True           # clip every update to the round's median norm before scoring and aggregating
    score_gate: bool = True     # weight also multiplied by the current round's score s (immediate reaction)
    lam_up: float = 0.9
    lam_down: float = 0.5
    gamma: float = 2.0
    theta: float = 0.2
    r0: float = 0.5


@dataclass
class ReputationAggregator:
    validators: list
    cfg: ReputationConfig = field(default_factory=ReputationConfig)
    R: dict = field(default_factory=dict)

    def __post_init__(self):
        # all RSU sets are evaluated in one forward pass, then split per RSU
        self._x = torch.cat([v.x for v in self.validators])
        self._y = torch.cat([v.y for v in self.validators])
        self._seg = torch.cat([torch.full((len(v.y),), i) for i, v in enumerate(self.validators)])
        self._model = TrafficSignCNN()

    @torch.no_grad()
    def _eval(self, global_flat, delta, like):
        """-> (loss per RSU, accuracy per RSU) of the model global + delta."""
        set_weights(self._model, unflatten(global_flat + delta, like))
        self._model.eval()
        out = self._model(self._x)
        loss = nn.functional.cross_entropy(out, self._y, reduction="none")
        corr = (out.argmax(1) == self._y).float()
        V = len(self.validators)
        return ([loss[self._seg == v].mean().item() for v in range(V)],
                [corr[self._seg == v].mean().item() for v in range(V)])

    # ---------- scoring: returns q[v][k] ----------
    def _scores_acc_ratio(self, global_flat, deltas, like):
        accs = [self._eval(global_flat, d, like)[1] for d in deltas]          # [k][v]
        V = len(self.validators)
        q = []
        for v in range(V):
            best = max(a[v] for a in accs) + 1e-12
            q.append([a[v] / best for a in accs])
        return q

    def _scores_loo(self, global_flat, deltas, sizes, cids, like):
        trusted = [i for i, c in enumerate(cids) if self.R.get(c, self.cfg.r0) >= self.cfg.theta]
        if len(trusted) < 2:
            trusted = list(range(len(cids)))
        base = self._eval(global_flat, _weighted_mean(deltas, sizes, trusted), like)[0]
        U = []                                    # U[k][v]
        for i in range(len(cids)):
            if i in trusted:      # how much worse is the aggregate without i?
                rest = [j for j in trusted if j != i]
                l = self._eval(global_flat, _weighted_mean(deltas, sizes, rest), like)[0]
                U.append([lw - lb for lw, lb in zip(l, base)])
            else:                 # how much worse does adding i make it?
                l = self._eval(global_flat, _weighted_mean(deltas, sizes, trusted + [i]), like)[0]
                U.append([lb - lw for lw, lb in zip(l, base)])
        U = torch.tensor(U).T                     # [v][k]
        q, self._last_z = [], []
        for u in U:
            z = u / (u.abs().median() + 1e-8)     # influence, in units of the round's typical influence
            self._last_z.append(z.tolist())
            q.append(torch.sigmoid(self.cfg.k * z).tolist())
        return q

    def score_round(self, global_flat, deltas, sizes, cids, like):
        """Returns q[v][k] (per RSU, per vehicle) after each RSU applied its own honesty."""
        self._last_z = None
        q = (self._scores_loo(global_flat, deltas, sizes, cids, like) if self.cfg.score == "loo"
             else self._scores_acc_ratio(global_flat, deltas, like))
        return [s if v.honest else [1.0 - x for x in s]   # compromised RSU inverts its scores
                for s, v in zip(q, self.validators)]

    # ---------- reputation + weights (deterministic: any RSU can recompute them from the block) ----------
    @staticmethod
    def update_reputation(R_prev, s, cfg: ReputationConfig):
        lam = cfg.lam_up if s >= R_prev else cfg.lam_down
        return lam * R_prev + (1 - lam) * s

    @staticmethod
    def weights_from(reps: list, sizes: list, cfg: ReputationConfig, scores: list | None = None):
        gate = scores if (cfg.score_gate and scores is not None) else [1.0] * len(reps)
        raw = [n * (r ** cfg.gamma) * g * (1.0 if r >= cfg.theta else 0.0) for n, r, g in zip(sizes, reps, gate)]
        tot = sum(raw)
        return [x / tot for x in raw] if tot > 0 else None

    def aggregate(self, global_flat, deltas, sizes, cids, like):
        if self.cfg.clip:   # norm clipping (deterministic: every RSU can redo it from the committed updates)
            norms = torch.stack([d.norm() for d in deltas])
            med = norms.median()
            deltas = [d * min(1.0, (med / (n + 1e-12)).item()) for d, n in zip(deltas, norms)]
        q = self.score_round(global_flat, deltas, sizes, cids, like)
        # everything is computed from the values published in the block (rounded), exactly as the RSUs
        # recompute them before voting; otherwise rounding can flip 1[R >= theta] and the block is rejected
        q = [[round(x, 4) for x in qv] for qv in q]
        s = [round(x, 4) for x in torch.tensor(q).median(dim=0).values.tolist()]   # median over RSUs
        reps = []
        for c, sk in zip(cids, s):
            self.R[c] = round(self.update_reputation(self.R.get(c, self.cfg.r0), sk, self.cfg), 4)
            reps.append(self.R[c])
        w = self.weights_from(reps, sizes, self.cfg, s)
        if w is None:                                               # everybody excluded: fall back to median
            agg = torch.stack(deltas).median(dim=0).values
            w = [0.0] * len(cids)
        else:
            agg = sum(wi * d for wi, d in zip(w, deltas))
        info = {
            "scores": {f"vehicle-{c}": [round(qv[i], 4) for qv in q] for i, c in enumerate(cids)},
            "score": {f"vehicle-{c}": round(sk, 4) for c, sk in zip(cids, s)},
            "reputation": {f"vehicle-{c}": round(r, 4) for c, r in zip(cids, reps)},
            "weights": {f"vehicle-{c}": round(wi, 6) for c, wi in zip(cids, w)},
            "excluded": [f"vehicle-{c}" for c, r in zip(cids, reps) if r < self.cfg.theta],
        }
        if self._last_z is not None:   # leave-one-out influence z per RSU (for analysis; not used by the vote)
            info["influence"] = {f"vehicle-{c}": [round(zv[i], 3) for zv in self._last_z] for i, c in enumerate(cids)}
        return agg, info


def make_validators(x, y, n_validators=3, per_class=20, n_bad=0, seed=0, num_classes=43):
    """Split a held-out pool into disjoint, class-balanced RSU validation sets. Returns (validators, used_idx)."""
    g = torch.Generator().manual_seed(seed + 1234)
    sets = [[] for _ in range(n_validators)]
    for c in range(num_classes):
        idx = torch.where(y == c)[0]
        idx = idx[torch.randperm(len(idx), generator=g)]
        for v in range(n_validators):
            sets[v].extend(idx[v * per_class:(v + 1) * per_class].tolist())
    vals = [RSUValidator(f"RSU-{v}", x[s], y[s], honest=(v >= n_bad)) for v, s in enumerate(sets)]
    return vals, [i for s in sets for i in s]


def check_block(prev_reps: dict, info: dict, sizes: dict, cfg: ReputationConfig, tol=1e-3) -> tuple[bool, str]:
    """What an RSU does before voting: recompute median scores, reputations and weights from the block.

    prev_reps : reputation of each vehicle in the previous block (missing -> cfg.r0)
    info      : the block's reputation section
    sizes     : number of local samples of each vehicle (public, announced at registration)
    """
    names = list(info["scores"])
    reps = []
    for n in names:
        s = torch.tensor(info["scores"][n]).median().item()
        if abs(s - info["score"][n]) > tol:
            return False, f"{n} : le score médian ne correspond pas aux scores des RSU"
        r = round(ReputationAggregator.update_reputation(prev_reps.get(n, cfg.r0), info["score"][n], cfg), 4)
        if abs(r - info["reputation"][n]) > tol:
            return False, f"{n} : réputation {info['reputation'][n]} au lieu de {r:.4f}"
        reps.append(r)
    w = ReputationAggregator.weights_from(reps, [sizes[n] for n in names], cfg,
                                          [info["score"][n] for n in names]) or [0.0] * len(names)
    for n, wi in zip(names, w):
        if abs(wi - info["weights"][n]) > tol:
            return False, f"{n} : poids {info['weights'][n]} au lieu de {wi:.4f}"
    return True, "scores, réputations et poids recalculés : cohérents"
