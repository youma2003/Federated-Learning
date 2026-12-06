"""Run the experiment suite and save results + figures to results/.

  python run_experiments.py                # full suite (~1h on a laptop CPU)
  python run_experiments.py --quick        # small subset, few rounds (~5 min) to test everything
  python run_experiments.py --only fedavg_iid dp_strong
"""
import argparse
import copy
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from fl_its.blockchain import Ledger
from fl_its.data import load_gtsrb
from fl_its.server import FLConfig, run_centralized, run_federated

RESULTS = Path(__file__).resolve().parent / "results"
FIG = RESULTS / "figures"

# name -> config overrides (everything else = FLConfig defaults)
EXPERIMENTS = {
    "fedavg_iid":        dict(),
    "fedavg_noniid":     dict(partition="dirichlet", alpha=0.3),
    "fedavg_noniid_e3":  dict(partition="dirichlet", alpha=0.3, local_epochs=3),
    "client_sel_50":     dict(client_fraction=0.5),
    "dp_weak":           dict(dp_clip=2.0, dp_sigma=0.002),
    "dp_medium":         dict(dp_clip=2.0, dp_sigma=0.005),
    "dp_strong":         dict(dp_clip=2.0, dp_sigma=0.01),
    "attack_fedavg":     dict(n_malicious=3, attack="label_flip", aggregation="fedavg"),
    "attack_median":     dict(n_malicious=3, attack="label_flip", aggregation="median"),
    "attack_trimmed":    dict(n_malicious=3, attack="label_flip", aggregation="trimmed_mean"),
    "noise_fedavg":      dict(n_malicious=2, attack="noise", aggregation="fedavg"),
    "noise_median":      dict(n_malicious=2, attack="noise", aggregation="median"),
}

COMPARISONS = {
    "1_fl_vs_centralized": (["centralized", "fedavg_iid"], "FL vs centralized training"),
    "2_non_iid":           (["fedavg_iid", "fedavg_noniid", "fedavg_noniid_e3"], "Effect of non-IID data across vehicles"),
    "3_client_selection":  (["fedavg_iid", "client_sel_50"], "Client selection (communication efficiency)"),
    "4_privacy":           (["fedavg_iid", "dp_weak", "dp_medium", "dp_strong"], "Differential privacy: privacy vs accuracy"),
    "5_label_flip":        (["fedavg_iid", "attack_fedavg", "attack_median", "attack_trimmed"], "3/10 malicious vehicles (label flipping)"),
    "6_noise_attack":      (["fedavg_iid", "noise_fedavg", "noise_median"], "2/10 malicious vehicles (random-update poisoning)"),
}


def plot_comparison(key, names, title, results):
    names = [n for n in names if n in results]
    if len(names) < 2:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for n in names:
        h = results[n]
        ax[0].plot(h["round"], h["accuracy"], marker="o", ms=3, label=n)
        ax[1].plot(h["comm_MB"], h["accuracy"], marker="o", ms=3, label=n)
    ax[0].set(xlabel="round (epoch for centralized)", ylabel="test accuracy", title=title)
    ax[1].set(xlabel="cumulative data sent over network (MB)", ylabel="test accuracy", title="Accuracy vs communication")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / f"{key}.png", dpi=130)
    plt.close(fig)


def plot_partition(hist, name):
    counts = torch.tensor(hist["client_class_counts"]).float()
    fig, ax = plt.subplots(figsize=(10, 3.5))
    im = ax.imshow(counts / counts.sum(1, keepdim=True), aspect="auto", cmap="viridis")
    ax.set(xlabel="traffic sign class", ylabel="vehicle (client)", title=f"Data distribution per vehicle ({name})")
    fig.colorbar(im, label="share of the vehicle's data")
    fig.tight_layout()
    fig.savefig(FIG / f"partition_{name}.png", dpi=130)
    plt.close(fig)


def blockchain_tamper_demo(ledger_path):
    led = Ledger.from_json(ledger_path)
    report = {"before": led.verify()[1]}
    forged = copy.deepcopy(led)
    forged.chain[3].accuracy = 0.99                      # attacker rewrites history
    forged.chain[3].update_hashes["vehicle-0"] = "f" * 64
    report["after_tampering_block_3"] = forged.verify()[1]
    forged.chain[3].hash = forged.chain[3].compute_hash()  # attacker even recomputes the hash
    report["after_recomputing_hash"] = forged.verify()[1]
    return report


def summary_table(results):
    rows = ["| experiment | final acc | best acc | comm (MB) | time (s) |", "|---|---|---|---|---|"]
    for n, h in results.items():
        rows.append(f"| {n} | {h['accuracy'][-1]:.4f} | {max(h['accuracy']):.4f} | "
                    f"{h['comm_MB'][-1]:.1f} | {h['time_s'][-1]:.0f} |")
    return "\n".join(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--only", nargs="*", help="subset of experiment names (and/or 'centralized')")
    p.add_argument("--rounds", type=int, default=None)
    args = p.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)

    max_train = 6000 if args.quick else None
    rounds = args.rounds or (5 if args.quick else 20)
    train_ds, test_ds = load_gtsrb(max_train=max_train)
    if args.quick:
        test_ds = torch.utils.data.TensorDataset(*(t[:3000] for t in test_ds.tensors))
    print(f"train={len(train_ds)}  test={len(test_ds)}  rounds={rounds}")

    res_file = RESULTS / ("results_quick.json" if args.quick else "results.json")
    results = json.loads(res_file.read_text()) if res_file.exists() else {}
    todo = args.only or (["centralized"] + list(EXPERIMENTS))

    for name in todo:
        if name == "centralized":
            _, h = run_centralized(train_ds, test_ds, epochs=max(3, rounds // 2))
        else:
            cfg = FLConfig(name=name, rounds=rounds, **EXPERIMENTS[name])
            model, h, ledger = run_federated(cfg, train_ds, test_ds)
            torch.save(model.state_dict(), RESULTS / f"model_{name}.pt")
            if ledger:
                ledger.to_json(RESULTS / f"ledger_{name}.json")
            if name in ("fedavg_iid", "fedavg_noniid"):
                plot_partition(h, name)
        h.pop("client_class_counts", None)
        results[name] = h
        res_file.write_text(json.dumps(results, indent=1))   # save after each run

    for key, (names, title) in COMPARISONS.items():
        plot_comparison(key, names, title, results)

    if (RESULTS / "ledger_fedavg_iid.json").exists():
        demo = blockchain_tamper_demo(RESULTS / "ledger_fedavg_iid.json")
        (RESULTS / "blockchain_tamper_demo.json").write_text(json.dumps(demo, indent=1))
        print("\nBlockchain integrity demo:", json.dumps(demo, indent=1))

    table = summary_table(results)
    (RESULTS / "summary.md").write_text(table + "\n")
    print("\n" + table)


if __name__ == "__main__":
    main()

