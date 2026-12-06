"""Write the LaTeX tables of the Overleaf report from results/research/runs/*.json.

    C:\\Python312\\python.exe export_latex_tables.py

Rule: in every comparison, all methods are averaged over the SAME seeds (the seeds that every
experiment of the comparison has). Output: rapport_overleaf/tables/*.tex and a seed check printed here.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from research_report import run_metrics

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "results" / "research" / "runs"
OUT = ROOT / "rapport_overleaf" / "tables"

AGG_FR = {"fedavg": "FedAvg", "median": "Médiane", "trimmed_mean": "Moyenne tronquée", "krum": "Krum",
          "fltrust": "FLTrust", "reputation": "Réputation (proposée)"}


def load():
    runs = defaultdict(dict)
    for p in RUNS.glob("*.json"):
        name, seed = p.stem.rsplit("__s", 1)
        runs[name][int(seed)] = run_metrics(json.loads(p.read_text()))
    return runs


R = load()


def common(names):
    sets = [set(R[n]) for n in names if n in R]
    return sorted(set.intersection(*sets)) if sets else []


def vals(name, key, seeds, scale=100.0):
    return np.array([R[name][s].get(key, np.nan) * scale for s in seeds if s in R.get(name, {})], dtype=float)


def fmt(v, dec=1, pm=True):
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return "--"
    m = f"{v.mean():.{dec}f}".replace(".", "{,}")
    if pm and len(v) > 1:
        return f"{m} $\\pm$ " + f"{v.std(ddof=1):.{dec}f}".replace(".", "{,}")
    return m


def mean(name, key, seeds, scale=100.0):
    v = vals(name, key, seeds, scale)
    v = v[~np.isnan(v)]
    return v.mean() if len(v) else np.nan


report = []


def write(fname, text):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / fname).write_text(text, encoding="utf-8")


# ---------- Table 1: main comparison ----------
cols = [("clean_iid", "accuracy", False), ("clean_noniid", "accuracy", False),
        ("lf30_iid", "accuracy", True), ("lf30_noniid", "accuracy", True),
        ("tg30_iid", "accuracy", True), ("tg30_iid", "asr", True)]
col_seeds, cells = [], {a: [] for a in AGG_FR}
for prefix, key, attacked in cols:
    names = [f"{prefix}_{a}" for a in AGG_FR if f"{prefix}_{a}" in R]
    seeds = common(names)
    col_seeds.append(len(seeds))
    report.append(f"{prefix}/{key}: seeds {seeds} for {names}")
    means = {a: mean(f"{prefix}_{a}", key, seeds) for a in AGG_FR if f"{prefix}_{a}" in R}
    best = None
    if attacked and means:
        best = (min if key == "asr" else max)(means, key=means.get)
    for a in AGG_FR:
        n = f"{prefix}_{a}"
        if n not in R:
            cells[a].append("--")
            continue
        s = fmt(vals(n, key, seeds))
        cells[a].append(f"\\textbf{{{s}}}" if a == best else s)
rows = []
for a, c in cells.items():
    pre = "\\rowcolor{bleuclair}\n" if a == "reputation" else ""
    rows.append(pre + f"{AGG_FR[a]} & " + " & ".join(c) + " \\\\")
seed_row = "\\textit{graines} & " + " & ".join(f"\\textit{{{n}}}" for n in col_seeds) + " \\\\"
write("tab_main.tex", "\n".join([
    r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
    r"& \multicolumn{2}{c}{\textbf{Sans attaque}} & \multicolumn{2}{c}{\textbf{Retournement 30\,\%}} & \multicolumn{2}{c}{\textbf{Ciblée 30$\to$80, IID}} \\",
    r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
    r"\textbf{Agrégation} & IID & non-IID & IID & non-IID & précision & réussite \\", r"\midrule",
    *rows, r"\midrule", seed_row, r"\bottomrule", r"\end{tabular}"]))

# ---------- Table 2: proportion of attackers (seed 0 for every point: the sweep has one seed) ----------
sw = []
for k, label in [(0, "0"), (1, "1 (10\\,\\%)"), (2, "2 (20\\,\\%)"), (3, "3 (30\\,\\%)"), (4, "4 (40\\,\\%)")]:
    pre = "clean_iid" if k == 0 else f"lf{10 * k}_iid"
    c = []
    for a in ["fedavg", "median", "reputation"]:
        n = f"{pre}_{a}"
        c.append(fmt(vals(n, "accuracy", [0])) if n in R and 0 in R[n] else "--")
    sw.append(f"{label} & " + " & ".join(c) + " \\\\")
write("tab_sweep.tex", "\n".join([
    r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
    r"\textbf{Attaquants} & \textbf{FedAvg} & \textbf{Médiane} & \textbf{Réputation} \\", r"\midrule",
    *sw, r"\bottomrule", r"\end{tabular}"]))

# ---------- Table 3: other attacks ----------
oth = []
for label, names in [("Bruit, 2 sur 10", [f"nz20_iid_{a}" for a in ["fedavg", "median", "krum", "fltrust", "reputation"]]),
                     ("Dormante, 3 sur 10", ["sl30_iid_fedavg", "sl30_iid_reputation"]),
                     ("Une RSU compromise", ["lf30_iid_reputation", "lf30_iid_reputation_badrsu"])]:
    names = [n for n in names if n in R]
    seeds = common(names)
    report.append(f"{label}: seeds {seeds}")
    parts = []
    for n in names:
        lab = "3 RSU honnêtes" if n == "lf30_iid_reputation" else (
            "1 RSU compromise" if n.endswith("badrsu") else AGG_FR[n.split("_", 2)[2]].replace(" (proposée)", ""))
        parts.append(f"{lab} {fmt(vals(n, 'accuracy', seeds))}")
    oth.append(f"{label} & {len(seeds)} & " + " ; ".join(parts) + " \\\\")
write("tab_autres.tex", "\n".join([
    r"\begin{tabularx}{\linewidth}{@{}l c X@{}}", r"\toprule",
    r"\textbf{Scénario (IID)} & \textbf{graines} & \textbf{Précision finale (\%)} \\", r"\midrule",
    *oth, r"\bottomrule", r"\end{tabularx}"]))

# ---------- Table 4: detection ----------
det = []
for label, n in [("Retournement 30\\,\\%, IID", "lf30_iid_reputation"),
                 ("Retournement 30\\,\\%, non-IID", "lf30_noniid_reputation"),
                 ("Retournement 40\\,\\%, IID", "lf40_iid_reputation"),
                 ("Ciblée 30\\,\\%, IID", "tg30_iid_reputation"),
                 ("Dormante 30\\,\\%, IID", "sl30_iid_reputation"),
                 ("Sans attaque, IID", "clean_iid_reputation"),
                 ("Sans attaque, non-IID", "clean_noniid_reputation")]:
    if n not in R:
        continue
    seeds = sorted(R[n])
    attacked = not n.startswith("clean")
    det.append(" & ".join([label, str(len(seeds)),
                           fmt(vals(n, "detected_share", seeds), 0) if attacked else "--",
                           fmt(vals(n, "detection_round", seeds, 1.0)) if attacked else "--",
                           fmt(vals(n, "false_positive", seeds), 0),
                           fmt(vals(n, "fp_rounds", seeds)),
                           fmt(vals(n, "final_weight_attackers", seeds)) if attacked else "--"]) + " \\\\")
write("tab_detection.tex", "\n".join([
    r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
    r"& & \textbf{Attaquants} & \textbf{Tour de} & \textbf{Honnêtes exclus} & \textbf{Tours-véh.} & \textbf{Poids final} \\",
    r"\textbf{Scénario} & \textbf{gr.} & \textbf{exclus (\%)} & \textbf{détection} & \textbf{au moins 1 fois (\%)} & \textbf{honnêtes exclus (\%)} & \textbf{attaquants (\%)} \\",
    r"\midrule", *det, r"\bottomrule", r"\end{tabular}"]))

# ---------- Table 5: ablation (same seeds on each row) ----------
ab = []
for label, base in [("Retournement 30\\,\\%, IID", "lf30_iid_reputation"),
                    ("Retournement 30\\,\\%, non-IID", "lf30_noniid_reputation"),
                    ("Sans attaque, IID", "clean_iid_reputation"),
                    ("Sans attaque, non-IID", "clean_noniid_reputation"),
                    ("Bruit 20\\,\\%, IID", "nz20_iid_reputation")]:
    names = [n for n in [base, base + "_noclip", base + "_accratio"] if n in R]
    seeds = common(names)
    report.append(f"ablation {label}: seeds {seeds} for {names}")
    c = [fmt(vals(n, "accuracy", seeds)) if n in R else "--"
         for n in [base, base + "_noclip", base + "_accratio"]]
    ab.append(f"{label} & {len(seeds)} & " + " & ".join(c) + " \\\\")
write("tab_ablation.tex", "\n".join([
    r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
    r"\textbf{Scénario} & \textbf{gr.} & \textbf{Finale} & \textbf{Sans écrêtage ni $s_k$} & \textbf{Score par précision} \\",
    r"\midrule", *ab, r"\bottomrule", r"\end{tabular}"]))

# ---------- cost ----------
cost = {a: mean(f"lf30_iid_{a}", "agg_time", common([f"lf30_iid_{x}" for x in AGG_FR]), 1.0) for a in AGG_FR}
report.append("aggregation time s/round: " + ", ".join(f"{a} {v:.2f}" for a, v in cost.items()))

print("\n".join(report))
print("tables written to", OUT)
