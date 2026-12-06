"""Experiments of the research report (chapter 4.4): reputation-weighted aggregation on a blockchain.

  python run_research.py --list                         # show the experiment plan
  python run_research.py --workers 4                    # run everything not done yet (resumable)
  python run_research.py --only main --workers 4        # one group
  python run_research.py --exp lf30_iid_reputation --seed 0 --rounds 6   # a single run, printed live
  python run_research.py --report                       # aggregate results -> results/research/summary.*

One JSON per (experiment, seed) in results/research/runs/. Seed 0 also keeps the ledger and the model.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "research"
RUNS = OUT / "runs"

AGGS = ["fedavg", "median", "trimmed_mean", "krum", "fltrust", "reputation"]
SEEDS = [0, 1, 2]
TRAIN_POOL = 15000      # images shared by the 10 vehicles (the RSU sets are held out from the full train set)
EVAL_SUBSET = 3000      # per-round curves; final metrics use the full 12,630-image test set
ROUNDS = 15


def _exp(attack, n_mal, part, agg, **kw):
    return dict(attack=attack, n_malicious=n_mal, partition=part, aggregation=agg,
                alpha=0.3 if part == "dirichlet" else 0.5, **kw)


def plan():
    """group -> {name: (config overrides, seeds)}. Ordered by priority."""
    P = {}
    pt = {"iid": "iid", "noniid": "dirichlet"}
    # H1: 30% label flipping, IID and non-IID, every aggregation rule
    P["main"] = {f"lf30_{p}_{a}": (_exp("label_flip", 3, pt[p], a), SEEDS) for p in pt for a in AGGS}
    # H2 / cost of the defence: no attacker
    P["clean"] = {f"clean_{p}_{a}": (_exp("label_flip", 0, pt[p], a), SEEDS[:2])
                  for p, aggs in [("iid", ["fedavg", "reputation"]),
                                  ("noniid", ["fedavg", "median", "krum", "fltrust", "reputation"])] for a in aggs}
    # targeted attack: Speed limit 30 -> Speed limit 80
    P["targeted"] = {f"tg30_iid_{a}": (_exp("targeted", 3, "iid", a), SEEDS[:2]) for a in ["fedavg", "median", "fltrust", "reputation"]}
    # first design of the report (acc_ratio score) vs final (leave-one-out)
    P["ablation"] = {f"{s}_noniid_reputation_accratio": (_exp("label_flip", k, "dirichlet", "reputation", rep_score="acc_ratio"), SEEDS[:2])
                     for s, k in [("lf30", 3), ("clean", 0)]}
    # sleeper: honest for 7 rounds, then attacks
    P["sleeper"] = {f"sl30_iid_{a}": (_exp("sleeper", 3, "iid", a), SEEDS[:2]) for a in ["fedavg", "reputation"]}
    # one compromised RSU out of 3
    P["badrsu"] = {"lf30_iid_reputation_badrsu": (_exp("label_flip", 3, "iid", "reputation", n_bad_validators=1), SEEDS[:2])}
    # random updates (the attack the median already handles)
    P["noise"] = {f"nz20_iid_{a}": (_exp("noise", 2, "iid", a), SEEDS[:1]) for a in ["fedavg", "median", "krum", "fltrust", "reputation"]}
    # proportion of attackers
    P["sweep"] = {f"lf{10 * k}_iid_{a}": (_exp("label_flip", k, "iid", a), SEEDS[:1])
                  for k in (1, 2, 4) for a in ["fedavg", "median", "reputation"]}
    # ablation: same score, without norm clipping and without the per-round score gate (version 2 of the method)
    P["noclip"] = {f"{n}_noclip": (dict(c, rep_clip=False), seeds) for g in ("main", "clean")
                   for n, (c, seeds) in P[g].items() if c["aggregation"] == "reputation"}
    # showcase models for the demo: all training data, 20 rounds (suffix _full)
    P["showcase"] = {f"{s}_{p}_{a}_full": (_exp(atk, 3, pt[p], a, train_pool=None, rounds=20), SEEDS[:1])
                     for s, atk, p in [("lf30", "label_flip", "noniid"), ("tg30", "targeted", "iid")]
                     for a in ["fedavg", "median", "reputation"]}
    return P


def all_runs(groups=None):
    out = []
    for g, exps in plan().items():
        if groups and g not in groups:
            continue
        for name, (cfg, seeds) in exps.items():
            out += [(g, name, cfg, s) for s in seeds]
    return out


def run_path(name, seed):
    return RUNS / f"{name}__s{seed}.json"


def run_one(name, seed, rounds):
    import torch
    from fl_its.data import load_gtsrb
    from fl_its.reputation import ReputationConfig
    from fl_its.server import FLConfig, run_federated

    cfg_over = next(c for _, n, c, _ in all_runs() if n == name)
    cfg_over = dict(cfg_over)
    clip = cfg_over.pop("rep_clip", True)
    rep = ReputationConfig(score=cfg_over.pop("rep_score", "loo"), clip=clip, score_gate=clip)
    rounds = cfg_over.pop("rounds", rounds)
    pool = cfg_over.pop("train_pool", TRAIN_POOL)
    cfg = FLConfig(name=name, rounds=rounds, seed=seed, rep=rep, train_pool=pool, eval_subset=EVAL_SUBSET, **cfg_over)
    train_ds, test_ds = load_gtsrb()
    model, hist, ledger = run_federated(cfg, train_ds, test_ds)
    hist.pop("client_class_counts", None)
    hist["config"] = {**cfg_over, "seed": seed, "rounds": rounds, "rep": rep.__dict__,
                      "train_pool": pool, "eval_subset": EVAL_SUBSET, "val_per_class": cfg.val_per_class}
    RUNS.mkdir(parents=True, exist_ok=True)
    if seed == 0:
        (OUT / "ledgers").mkdir(exist_ok=True)
        (OUT / "models").mkdir(exist_ok=True)
        ledger.to_json(OUT / "ledgers" / f"{name}.json")
        torch.save(model.state_dict(), OUT / "models" / f"{name}.pt")
    run_path(name, seed).write_text(json.dumps(hist))


def run_pool(todo, workers, rounds, threads):
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)}
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    queue, active, t0 = list(todo), [], time.time()
    done = 0
    while queue or active:
        while queue and len(active) < workers:
            g, name, _, seed = queue.pop(0)
            log = open(OUT / "logs" / f"{name}__s{seed}.log", "w")
            p = subprocess.Popen([sys.executable, __file__, "--exp", name, "--seed", str(seed),
                                  "--rounds", str(rounds), "--threads", str(threads)],
                                 stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
            active.append((p, name, seed, log))
        time.sleep(2)
        for item in list(active):
            p, name, seed, log = item
            if p.poll() is not None:
                log.close()
                active.remove(item)
                done += 1
                status = "ok" if p.returncode == 0 else f"FAILED ({p.returncode})"
                print(f"[{time.time() - t0:6.0f}s] {done}/{len(todo)} {name} seed {seed}: {status}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--exp")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--archive-pilot", action="store_true",
                    help="move reputation runs made with the first (one-sided) LOO transform to runs_pilot/")
    args = ap.parse_args()

    if args.exp:
        import torch
        torch.set_num_threads(args.threads)
        run_one(args.exp, args.seed, args.rounds)
        return
    if args.archive_pilot:
        pilot = OUT / "runs_pilot"
        pilot.mkdir(exist_ok=True)
        for p in RUNS.glob("*.json"):
            rep = json.loads(p.read_text())["config"].get("rep", {})
            if "reputation" in p.stem and rep.get("score") == "loo" and "k" not in rep:
                p.rename(pilot / p.name)
                print("archived", p.name)
        return
    if args.report:
        from research_report import build_report
        build_report()
        return
    runs = all_runs(args.only)
    if args.list:
        for g, n, c, s in runs:
            print(f"{g:9s} {n:40s} seed {s}  {'done' if run_path(n, s).exists() else ''}")
        print(len(runs), "runs")
        return
    todo = [r for r in runs if not run_path(r[1], r[3]).exists()]
    todo.sort(key=lambda r: r[3])          # every configuration's seed 0 first, then seed 1, ...
    print(f"{len(todo)} runs to do ({len(runs) - len(todo)} already done), {args.workers} workers")
    run_pool(todo, args.workers, args.rounds, args.threads)


if __name__ == "__main__":
    main()
