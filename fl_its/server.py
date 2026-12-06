"""FL server (the "cloud" / MEC server) + centralized baseline.

run_federated() implements the 4 FL steps of the survey (Fig. 5):
  1. initialise a global model and send it to the selected vehicles
  2. each vehicle trains locally on its own data
  3. vehicles send back only their model update
  4. the server aggregates the updates into a new global model -> repeat
Every round is recorded on the blockchain ledger.
"""
import hashlib
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .aggregation import RULES, fltrust, krum
from .blockchain import Ledger
from .client import TARGET_DST, TARGET_SRC, Vehicle, hash_update
from .data import NUM_CLASSES, partition_dirichlet, partition_iid
from .reputation import ReputationAggregator, ReputationConfig, check_block, make_validators
from .model import TrafficSignCNN, evaluate, flatten, get_weights, model_size_bytes, set_weights, unflatten


@dataclass
class FLConfig:
    name: str = "fedavg"
    n_clients: int = 10
    rounds: int = 20
    local_epochs: int = 1
    client_fraction: float = 1.0        # client selection (communication-efficient FL)
    partition: str = "iid"              # "iid" | "dirichlet"
    alpha: float = 0.5                  # Dirichlet concentration (non-IID level)
    aggregation: str = "fedavg"         # fedavg | median | trimmed_mean | krum | fltrust | reputation
    n_malicious: int = 0
    attack: str = "label_flip"          # label_flip | targeted | sleeper | noise
    dp_clip: float | None = None
    dp_sigma: float = 0.0
    lr: float = 1e-3
    batch_size: int = 32
    seed: int = 0
    use_blockchain: bool = True
    pow_difficulty: int = 3
    # RSU validators (reputation) / root dataset (FLTrust): class-balanced sets held out from training
    n_validators: int = 3
    val_per_class: int = 20
    n_bad_validators: int = 0
    train_pool: int | None = None       # vehicles share a random subset of this size (None = all the rest)
    eval_subset: int | None = None      # per-round curves on the first N test images (final metrics: full test)
    rep: ReputationConfig = field(default_factory=ReputationConfig)
    extra: dict = field(default_factory=dict)


def model_hash(weights) -> str:
    return hashlib.sha256(flatten(weights).numpy().tobytes()).hexdigest()


@torch.no_grad()
def detailed_metrics(model, test_ds):
    """accuracy, balanced accuracy, per-class recall, and the targeted attack success rate (30 -> 80)."""
    model.eval()
    x, y = test_ds.tensors
    pred = torch.cat([model(x[i:i + 1024]).argmax(1) for i in range(0, len(y), 1024)])
    recall = [((pred == c) & (y == c)).sum().item() / max(1, (y == c).sum().item()) for c in range(NUM_CLASSES)]
    src = y == TARGET_SRC
    return {"accuracy": (pred == y).float().mean().item(),
            "balanced_accuracy": float(np.mean(recall)),
            "per_class_recall": recall,
            "asr_30_to_80": (pred[src] == TARGET_DST).float().mean().item()}


def _server_update(global_w, root_x, root_y, lr, batch_size, seed):
    """FLTrust: the server trains one epoch on its own small root dataset."""
    m = TrafficSignCNN()
    set_weights(m, global_w)
    m.train()
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(root_y), generator=g)
    for i in range(0, len(perm), batch_size):
        b = perm[i:i + batch_size]
        opt.zero_grad()
        nn.functional.cross_entropy(m(root_x[b]), root_y[b]).backward()
        opt.step()
    return flatten(get_weights(m)) - flatten(global_w)


def run_federated(cfg: FLConfig, train_ds, test_ds, log=print, on_round=None):
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    x_all, y_all = train_ds.tensors

    # RSU validation sets are held out of the vehicles' data (same split for every aggregation rule)
    validators, val_idx = make_validators(x_all, y_all, cfg.n_validators, cfg.val_per_class,
                                          cfg.n_bad_validators, cfg.seed, NUM_CLASSES)
    keep = np.setdiff1d(np.arange(len(y_all)), np.array(val_idx))
    if cfg.train_pool and cfg.train_pool < len(keep):
        keep = np.sort(np.random.default_rng(cfg.seed + 99).permutation(keep)[:cfg.train_pool])
    labels = y_all.numpy()[keep]
    parts = (partition_iid(labels, cfg.n_clients, cfg.seed) if cfg.partition == "iid"
             else partition_dirichlet(labels, cfg.n_clients, cfg.alpha, cfg.seed))
    parts = [keep[p].tolist() for p in parts]

    malicious_ids = set(range(cfg.n_malicious))   # first k vehicles are attackers
    vehicles = [Vehicle(i, train_ds, parts[i], cfg.batch_size, cfg.lr,
                        malicious=cfg.attack if i in malicious_ids else None,
                        dp_clip=cfg.dp_clip, dp_sigma=cfg.dp_sigma)
                for i in range(cfg.n_clients)]
    sizes_by_name = {f"vehicle-{i}": v.n_samples for i, v in enumerate(vehicles)}

    global_model = TrafficSignCNN()
    global_w = get_weights(global_model)
    full_test = test_ds
    if cfg.eval_subset:
        test_ds = torch.utils.data.TensorDataset(*(t[:cfg.eval_subset] for t in test_ds.tensors))
    test_loader = DataLoader(test_ds, batch_size=512)
    rep_agg = ReputationAggregator(validators, cfg.rep) if cfg.aggregation == "reputation" else None
    ledger = Ledger(cfg.pow_difficulty, n_validators=cfg.n_validators) if cfg.use_blockchain else None
    msize = model_size_bytes(global_model)

    hist = {"round": [], "accuracy": [], "loss": [], "comm_MB": [], "time_s": [], "agg_time_s": [],
            "asr_30_to_80": [], "weights": [], "reputation": [], "excluded": [],
            "malicious": sorted(f"vehicle-{i}" for i in malicious_ids),
            "client_sizes": [len(p) for p in parts],
            "client_class_counts": [np.bincount(y_all.numpy()[p], minlength=43).tolist() for p in parts]}
    comm, t0 = 0.0, time.time()
    prev_reps = {}
    for rnd in range(1, cfg.rounds + 1):
        m = max(1, int(round(cfg.client_fraction * cfg.n_clients)))
        selected = sorted(rng.choice(cfg.n_clients, m, replace=False).tolist())

        deltas, sizes, hashes = [], [], {}
        for cid in selected:
            d = vehicles[cid].fit(global_w, cfg.local_epochs, rnd)
            deltas.append(d)
            sizes.append(vehicles[cid].n_samples)
            hashes[f"vehicle-{cid}"] = hash_update(d)
        comm += 2 * m * msize / 1e6      # download global model + upload update

        g_flat = flatten(global_w)
        ta = time.time()
        rep_info, weights = {}, None
        if cfg.aggregation == "reputation":
            agg_delta, rep_info = rep_agg.aggregate(g_flat, deltas, sizes, selected, global_w)
            weights = rep_info["weights"]
        elif cfg.aggregation == "fltrust":
            root = validators[0]
            g0 = _server_update(global_w, root.x, root.y, cfg.lr, cfg.batch_size, cfg.seed + rnd)
            agg_delta, w = fltrust(deltas, g0)
            weights = {f"vehicle-{c}": round(wi, 6) for c, wi in zip(selected, w)}
        elif cfg.aggregation == "krum":
            agg_delta = krum(deltas, sizes, f=max(1, cfg.n_malicious))
            pick = next(i for i, d in enumerate(deltas) if d is agg_delta)
            weights = {f"vehicle-{c}": float(i == pick) for i, c in enumerate(selected)}
        else:
            agg_delta = RULES[cfg.aggregation](deltas, sizes)
        agg_time = time.time() - ta

        global_w = unflatten(g_flat + agg_delta, global_w)
        set_weights(global_model, global_w)
        acc, loss = evaluate(global_model, test_loader)
        dm = detailed_metrics(global_model, test_ds)

        if ledger:
            received = dict(zip([f"vehicle-{c}" for c in selected], deltas))

            def validate(v, _rec=received, _h=hashes, _info=rep_info, _prev=dict(prev_reps)):
                if not all(hash_update(_rec[k]) == h for k, h in _h.items()):
                    return False
                if _info:   # each RSU recomputes the reputation-weighted aggregation from the block content
                    return check_block(_prev, _info, sizes_by_name, cfg.rep)[0]
                return True

            ledger.add_round(rnd, hashes, model_hash(global_w), acc, validate_fn=validate,
                             aggregation=cfg.aggregation, reputation=rep_info)
        if rep_info:
            prev_reps.update(rep_info["reputation"])

        hist["round"].append(rnd)
        hist["accuracy"].append(acc)
        hist["loss"].append(loss)
        hist["comm_MB"].append(comm)
        hist["time_s"].append(time.time() - t0)
        hist["agg_time_s"].append(agg_time)
        hist["asr_30_to_80"].append(dm["asr_30_to_80"])
        hist["weights"].append(weights)
        hist["reputation"].append(rep_info.get("reputation"))
        hist["excluded"].append(rep_info.get("excluded"))
        log(f"[{cfg.name}] round {rnd:2d}/{cfg.rounds}  acc={acc:.4f}  asr={dm['asr_30_to_80']:.3f}  "
            f"loss={loss:.3f}  clients={len(selected)}  comm={comm:.1f}MB"
            + (f"  excluded={rep_info['excluded']}" if rep_info else ""))
        if on_round:
            on_round(rnd, hist, rep_info)
    final = detailed_metrics(global_model, full_test)
    hist["final"] = {k: v for k, v in final.items()}
    return global_model, hist, ledger


def run_centralized(train_ds, test_ds, epochs=10, lr=1e-3, batch_size=64, seed=0, log=print):
    """Baseline: all vehicles upload raw images to the cloud (what FL tries to avoid)."""
    torch.manual_seed(seed)
    model = TrafficSignCNN()
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=512)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    raw_mb = train_ds.tensors[0].shape[0] * 3 * 32 * 32 / 1e6   # uint8 images uploaded once
    hist = {"round": [], "accuracy": [], "loss": [], "comm_MB": [], "time_s": []}
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        for x, y in loader:
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()
        acc, loss = evaluate(model, test_loader)
        hist["round"].append(ep)
        hist["accuracy"].append(acc)
        hist["loss"].append(loss)
        hist["comm_MB"].append(raw_mb)
        hist["time_s"].append(time.time() - t0)
        log(f"[centralized] epoch {ep:2d}/{epochs}  acc={acc:.4f}  loss={loss:.3f}")
    return model, hist


