"""Aggregate results/research/runs/*.json -> summary tables (mean +/- std over seeds) and figures (French labels).

  python run_research.py --report
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "results" / "research"
RUNS = OUT / "runs"
FIG = OUT / "figures"

AGG_FR = {"fedavg": "FedAvg", "median": "Médiane", "trimmed_mean": "Moyenne tronquée", "krum": "Krum",
          "fltrust": "FLTrust", "reputation": "Réputation (proposée)"}
AGGS = list(AGG_FR)
GREY, ACCENT = "#9a9a9a", "#2f6fd6"


def load_runs():
    runs = defaultdict(list)
    for p in sorted(RUNS.glob("*.json")):
        name, seed = p.stem.rsplit("__s", 1)
        runs[name].append(json.loads(p.read_text()))
    return runs


def run_metrics(h):
    mal = set(h["malicious"])
    reps = [r for r in h["reputation"] if r]
    exc = [set(e or []) for e in h["excluded"]]
    honest = {f"vehicle-{i}" for i in range(len(h["client_sizes"]))} - mal
    out = {"accuracy": h["final"]["accuracy"], "balanced_accuracy": h["final"]["balanced_accuracy"],
           "asr": h["final"]["asr_30_to_80"], "agg_time": float(np.mean(h["agg_time_s"])),
           "round_time": h["time_s"][-1] / len(h["round"])}
    if reps:
        out["false_positive"] = len({v for e in exc for v in e} & honest) / max(1, len(honest))
        out["fp_rounds"] = float(np.mean([len(e & honest) / max(1, len(honest)) for e in exc]))
        delays = []
        for m in mal:
            first = next((h["round"][i] for i, e in enumerate(exc) if m in e), None)
            delays.append(first if first is not None else np.nan)
        out["detection_round"] = float(np.nanmean(delays)) if mal and not np.all(np.isnan(delays)) else np.nan
        out["detected_share"] = float(np.mean([not np.isnan(d) for d in delays])) if mal else np.nan
        out["final_weight_attackers"] = sum(w for v, w in h["weights"][-1].items() if v in mal)
    return out


def summarise(runs):
    S = {}
    for name, hs in runs.items():
        ms = [run_metrics(h) for h in hs]
        keys = set().union(*ms)
        S[name] = {"n_seeds": len(ms)}
        for k in keys:
            vals = np.array([m.get(k, np.nan) for m in ms], dtype=float)
            S[name][k] = (float(np.nanmean(vals)) if not np.all(np.isnan(vals)) else None,
                          float(np.nanstd(vals)) if not np.all(np.isnan(vals)) else None)
    return S


def pm(S, name, key, pct=True, digits=1):
    if name not in S or S[name].get(key) is None or S[name][key][0] is None:
        return "—"
    m, s = S[name][key]
    f = 100 if pct else 1
    txt = f"{m * f:.{digits}f}"
    if S[name]["n_seeds"] > 1:
        txt += f" ± {s * f:.{digits}f}"
    return txt


def table_main(S):
    rows = ["| Agrégation | Sans attaque IID | Sans attaque non-IID | Retournement 30 % IID | Retournement 30 % non-IID | "
            "Ciblée 30→80 : précision | Ciblée 30→80 : taux de réussite |", "|---|---|---|---|---|---|---|"]
    for a in AGGS:
        rows.append(f"| {AGG_FR[a]} | {pm(S, f'clean_iid_{a}', 'accuracy')} | {pm(S, f'clean_noniid_{a}', 'accuracy')} | "
                    f"{pm(S, f'lf30_iid_{a}', 'accuracy')} | {pm(S, f'lf30_noniid_{a}', 'accuracy')} | "
                    f"{pm(S, f'tg30_iid_{a}', 'accuracy')} | {pm(S, f'tg30_iid_{a}', 'asr')} |")
    return "\n".join(rows)


def fig_main(S):
    groups = [("clean_iid", "Sans attaque\nIID"), ("clean_noniid", "Sans attaque\nnon-IID"),
              ("lf30_iid", "Retournement 30 %\nIID"), ("lf30_noniid", "Retournement 30 %\nnon-IID"),
              ("tg30_iid", "Ciblée 30→80\nIID"), ("nz20_iid", "Bruit 20 %\nIID")]
    fig, ax = plt.subplots(figsize=(12, 4.6))
    width = 0.13
    for j, a in enumerate(AGGS):
        means, errs, xs = [], [], []
        for i, (g, _) in enumerate(groups):
            n = f"{g}_{a}"
            if n in S and S[n].get("accuracy"):
                xs.append(i + (j - 2.5) * width)
                means.append(S[n]["accuracy"][0] * 100)
                errs.append(S[n]["accuracy"][1] * 100)
        col = ACCENT if a == "reputation" else plt.cm.Greys(0.3 + 0.1 * j)
        ax.bar(xs, means, width, yerr=errs, capsize=2, color=col, label=AGG_FR[a], edgecolor="white")
    ax.set_xticks(range(len(groups)), [g[1] for g in groups])
    ax.set_ylabel("Précision sur le test GTSRB (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=6, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "r1_precision_par_scenario.png", dpi=150)
    plt.close(fig)


def fig_curves(runs, prefix, title, fname, key="accuracy"):
    fig, ax = plt.subplots(figsize=(7, 4))
    for a in AGGS:
        hs = runs.get(f"{prefix}_{a}")
        if not hs:
            continue
        Y = np.array([h[key] for h in hs]) * 100
        x = hs[0]["round"]
        col = ACCENT if a == "reputation" else None
        ax.plot(x, Y.mean(0), label=AGG_FR[a], color=col, lw=2.5 if a == "reputation" else 1.3)
        if len(hs) > 1:
            ax.fill_between(x, Y.mean(0) - Y.std(0), Y.mean(0) + Y.std(0), alpha=0.15, color=col)
    ax.set(xlabel="Tour de FL", ylabel="Précision (%)" if key == "accuracy" else "Taux de réussite de l'attaque (%)",
           title=title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=150)
    plt.close(fig)


def fig_reputation(runs, name, title, fname):
    hs = runs.get(name)
    if not hs:
        return
    h = hs[0]
    mal = set(h["malicious"])
    fig, ax = plt.subplots(figsize=(7, 4))
    vehicles = sorted(h["reputation"][0], key=lambda v: int(v.split("-")[1]))
    for v in vehicles:
        ys = [r.get(v) for r in h["reputation"]]
        bad = v in mal
        ax.plot(h["round"], ys, color="#d64545" if bad else ACCENT, alpha=0.9 if bad else 0.5,
                lw=2 if bad else 1.2, label=("attaquant" if bad else "honnête"))
    ax.axhline(h["config"]["rep"]["theta"], ls="--", color="#555", lw=1)
    ax.text(h["round"][-1], h["config"]["rep"]["theta"] + 0.02, "seuil θ", ha="right", fontsize=8)
    hnd, lab = ax.get_legend_handles_labels()
    uniq = dict(zip(lab, hnd))
    ax.legend(uniq.values(), uniq.keys(), fontsize=8)
    ax.set(xlabel="Tour de FL", ylabel="Réputation R", ylim=(0, 1), title=title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=150)
    plt.close(fig)


def fig_sweep(S):
    # the 10/20/40 % points have one seed: every point of the curve uses seed 0, so they are comparable
    fig, ax = plt.subplots(figsize=(7, 4))
    for a in ["fedavg", "median", "reputation"]:
        xs, ys = [], []
        for k, pre in [(0, "clean_iid"), (10, "lf10_iid"), (20, "lf20_iid"), (30, "lf30_iid"), (40, "lf40_iid")]:
            p = RUNS / f"{pre}_{a}__s0.json"
            if p.exists():
                xs.append(k)
                ys.append(json.loads(p.read_text())["final"]["accuracy"] * 100)
        ax.plot(xs, ys, marker="o", label=AGG_FR[a], color=ACCENT if a == "reputation" else None,
                lw=2.5 if a == "reputation" else 1.3)
    ax.set(xlabel="Proportion de véhicules malveillants (%)", ylabel="Précision finale (%)",
           title="Robustesse selon la proportion d'attaquants (retournement, IID, graine 0)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "r5_proportion_attaquants.png", dpi=150)
    plt.close(fig)


def build_report():
    FIG.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    S = summarise(runs)
    (OUT / "summary.json").write_text(json.dumps(S, indent=1))
    fig_main(S)
    fig_curves(runs, "lf30_iid", "Retournement d'étiquettes, 30 % d'attaquants, IID", "r2_courbes_retournement_iid.png")
    fig_curves(runs, "lf30_noniid", "Retournement d'étiquettes, 30 % d'attaquants, non-IID", "r3_courbes_retournement_noniid.png")
    fig_curves(runs, "tg30_iid", "Attaque ciblée 30 → 80 : taux de réussite", "r4_attaque_ciblee_asr.png", key="asr_30_to_80")
    fig_sweep(S)
    fig_reputation(runs, "lf30_iid_reputation", "Réputation des véhicules (retournement, IID)", "r6_reputation_iid.png")
    fig_reputation(runs, "lf30_noniid_reputation", "Réputation des véhicules (retournement, non-IID)", "r7_reputation_noniid.png")
    fig_reputation(runs, "sl30_iid_reputation", "Attaquants dormants (honnêtes jusqu'au tour 8)", "r8_reputation_dormants.png")
    fig_reputation(runs, "tg30_iid_reputation", "Réputation des véhicules (attaque ciblée 30 → 80)", "r9_reputation_ciblee.png")

    lines = ["# Résultats de la phase applicative", "",
             "Précision finale sur le test GTSRB (%), moyenne ± écart-type sur les graines.", "", table_main(S), ""]
    lines += ["## Détection par la réputation", "",
              "| Expérience | Précision | Attaquants détectés | Tour moyen de détection | Honnêtes exclus au moins une fois | Tours-véhicules honnêtes exclus | Poids final des attaquants |",
              "|---|---|---|---|---|---|---|"]
    for n in sorted(S):
        if "reputation" in n and S[n].get("false_positive"):
            lines.append(f"| {n} | {pm(S, n, 'accuracy')} | {pm(S, n, 'detected_share', digits=0)} % | "
                         f"{pm(S, n, 'detection_round', pct=False)} | {pm(S, n, 'false_positive', digits=0)} % | "
                         f"{pm(S, n, 'fp_rounds', digits=1)} % | "
                         f"{pm(S, n, 'final_weight_attackers')} % |")
    lines += ["", "## Ablation de la méthode de réputation", "",
              "Finale = influence leave-one-out + écrêtage des normes + poids multiplié par le score du tour. "
              "Sans écrêtage ni porte = même score, poids n·R^γ seulement. Score par précision = premier design du rapport (§3.3).", "",
              "| Scénario | Finale | Sans écrêtage ni porte | Score par précision |", "|---|---|---|---|"]
    for sc, lab in [("lf30_iid", "Retournement 30 %, IID"), ("lf30_noniid", "Retournement 30 %, non-IID"),
                    ("clean_noniid", "Sans attaque, non-IID"), ("tg30_iid", "Ciblée 30→80, IID"),
                    ("nz20_iid", "Bruit aléatoire 20 %, IID"), ("sl30_iid", "Dormante 30 %, IID")]:
        lines.append(f"| {lab} | {pm(S, f'{sc}_reputation', 'accuracy')} | {pm(S, f'{sc}_reputation_noclip', 'accuracy')} | "
                     f"{pm(S, f'{sc}_reputation_accratio', 'accuracy')} |")
    lines += ["", "## Toutes les expériences", "", "| Expérience | graines | précision | précision équilibrée | taux 30→80 | temps d'agrégation (s/tour) | temps total (s/tour) |",
              "|---|---|---|---|---|---|---|"]
    for n in sorted(S):
        lines.append(f"| {n} | {S[n]['n_seeds']} | {pm(S, n, 'accuracy')} | {pm(S, n, 'balanced_accuracy')} | "
                     f"{pm(S, n, 'asr')} | {pm(S, n, 'agg_time', pct=False, digits=2)} | {pm(S, n, 'round_time', pct=False)} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"summary written to {OUT / 'summary.md'} ({len(S)} configurations)")


if __name__ == "__main__":
    build_report()
