"""Tableau de bord de démonstration :  streamlit run dashboard.py

Pages : présentation, résultats, réputation, blockchain, simulation en direct, prédictions.
"""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch

from fl_its.blockchain import Ledger
from fl_its.data import MEAN, STD, load_gtsrb, load_split
from fl_its.model import TrafficSignCNN
from fl_its.reputation import ReputationConfig, check_block
from fl_its.signs import SIGN_NAMES_FR

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
RR = R / "research"
ACCENT, RED, GREY = "#2f6fd6", "#d64545", "#a8a8a8"
AGG_FR = {"fedavg": "FedAvg", "median": "Médiane", "trimmed_mean": "Moyenne tronquée", "krum": "Krum",
          "fltrust": "FLTrust", "reputation": "Réputation (proposée)"}
ATTACK_FR = {"label_flip": "Retournement d'étiquettes (y → 42 − y)", "targeted": "Ciblée : Limitation 30 → Limitation 80",
             "sleeper": "Dormante (honnête puis retournement au tour 8)", "noise": "Mises à jour aléatoires"}
SCEN_FR = {"clean": "Sans attaque", "lf10": "Retournement 10 %", "lf20": "Retournement 20 %", "lf30": "Retournement 30 %",
           "lf40": "Retournement 40 %", "tg30": "Ciblée 30→80, 30 %", "nz20": "Bruit aléatoire 20 %", "sl30": "Dormante 30 %"}

st.set_page_config(page_title="FL + blockchain · panneaux", layout="wide", page_icon="🚦")


# ---------------------------------------------------------------- data
@st.cache_data
def load_runs():
    runs = {}
    for p in sorted((RR / "runs").glob("*.json")):
        name, seed = p.stem.rsplit("__s", 1)
        runs.setdefault(name, {})[int(seed)] = json.loads(p.read_text())
    return runs


@st.cache_data
def load_summary():
    p = RR / "summary.json"
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_resource
def test_split():
    return load_split("test")


def parse(name):
    """lf30_iid_reputation[_suffix] -> scenario, partition, aggregation, suffix"""
    parts = name.split("_")
    scen, part = parts[0], parts[1]
    rest = "_".join(parts[2:])
    agg = next((a for a in sorted(AGG_FR, key=len, reverse=True) if rest.startswith(a)), rest)
    return scen, part, agg, rest[len(agg):].strip("_")


def mean_std(S, name, key):
    v = S.get(name, {}).get(key)
    return (None, None) if not v or v[0] is None else v


runs, S = load_runs(), load_summary()

page = st.sidebar.radio("Navigation", ["Présentation", "Résultats", "Réputation des véhicules", "Blockchain",
                                       "Simulation en direct", "Prédictions"])
st.sidebar.markdown("---")
st.sidebar.caption(f"{sum(len(v) for v in runs.values())} exécutions chargées · {len(runs)} configurations")

# ---------------------------------------------------------------- 1. présentation
if page == "Présentation":
    st.title("Apprentissage fédéré sécurisé par blockchain")
    st.subheader("Reconnaissance des panneaux de signalisation · agrégation pondérée par la réputation")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("""
**Problème.** Les véhicules entraînent ensemble un modèle de reconnaissance de panneaux sans partager leurs images
(apprentissage fédéré). Un véhicule malveillant peut empoisonner le modèle en **retournant ses étiquettes**.
La médiane et la moyenne tronquée écartent les mises à jour *aberrantes*, mais pas les mises à jour *plausibles*.

**Méthode proposée.**
1. Chaque mise à jour est **écrêtée** à la norme médiane du tour, puis trois **RSU** (unités de bord de route)
   la notent sur un petit jeu de validation propre (influence *leave-one-out*).
2. Le score retenu est la **médiane** des trois notes : une RSU compromise ne suffit pas.
3. La **réputation** cumule les scores : elle se gagne lentement et se perd vite.
4. Le poids d'agrégation d'un véhicule est proportionnel à **n·R^γ·s** (s = score du tour), et il est exclu si **R < θ**.
5. Scores, réputations et poids sont écrits dans un **bloc** que chaque RSU recalcule avant de voter.
""")
    with c2:
        st.graphviz_chart("""
digraph G { rankdir=TB; node [shape=box, style="rounded,filled", fillcolor="#f4f4f4", color="#888", fontname="Helvetica", fontsize=11];
  edge [color="#888", fontname="Helvetica", fontsize=9];
  V [label="Véhicules 1..K\\nentraînement local\\n(images privées)"];
  subgraph cluster_rsu { label="Consortium de RSU"; style="rounded"; color="#aaa"; fontname="Helvetica";
    R1 [label="RSU 1\\nscore q"]; R2 [label="RSU 2\\nscore q"]; R3 [label="RSU 3\\nscore q"]; }
  A [label="Médiane des scores → réputation R\\npoids ω ∝ n·R^γ·s · 1[R ≥ θ]\\nagrégation w(t+1)", fillcolor="#dfe9fb", color="#2f6fd6"];
  B [label="Bloc t\\nempreintes · scores · R · ω · hash(w)\\nvote des RSU", fillcolor="#dfe9fb", color="#2f6fd6"];
  V -> R1 [label="Δk"]; V -> R2; V -> R3; R1 -> A; R2 -> A; R3 -> A; A -> B; B -> V [label="w(t+1)", constraint=false];
}""")

    def metric(col, label, name, key="accuracy", ref=None):
        m, s = mean_std(S, name, key)
        if m is None:
            col.metric(label, "—")
            return
        delta = None
        if ref:
            mr, _ = mean_std(S, ref, key)
            if mr is not None:
                delta = f"{(m - mr) * 100:+.1f} pts vs FedAvg"
        col.metric(label, f"{m * 100:.1f} %", delta)

    if S:
        st.markdown("#### Résultats clés (précision finale, moyenne sur 3 graines)")
        a, b, c, d = st.columns(4)
        metric(a, "Retournement 30 %, IID · réputation", "lf30_iid_reputation", ref="lf30_iid_fedavg")
        metric(b, "Retournement 30 %, non-IID · réputation", "lf30_noniid_reputation", ref="lf30_noniid_fedavg")
        metric(c, "Retournement 30 %, non-IID · médiane", "lf30_noniid_median", ref="lf30_noniid_fedavg")
        m1, _ = mean_std(S, "tg30_iid_reputation", "asr")
        m0, _ = mean_std(S, "tg30_iid_fedavg", "asr")
        d.metric("Attaque ciblée 30→80 réussie", "—" if m1 is None else f"{m1 * 100:.1f} %",
                 None if m1 is None or m0 is None else f"{(m1 - m0) * 100:+.1f} pts vs FedAvg", delta_color="inverse")
    else:
        st.info("Aucun résultat de recherche : lancez `python run_research.py --workers 4` puis `python run_research.py --report`.")

    st.markdown("#### Données : GTSRB (43 classes)")
    x, y = test_split()
    idx = [int(torch.where(y == c)[0][0]) for c in range(0, 43, 3)]
    imgs = ((x[idx] * STD + MEAN).clamp(0, 1).permute(0, 2, 3, 1).numpy())
    cols = st.columns(len(idx))
    for c, i, im in zip(cols, idx, imgs):
        c.image(im, width=64)
        c.caption(SIGN_NAMES_FR[int(y[i])])

# ---------------------------------------------------------------- 2. résultats
elif page == "Résultats":
    st.title("Résultats expérimentaux")
    if not S:
        st.warning("Lancez d'abord les expériences et `python run_research.py --report`.")
        st.stop()
    rows = []
    for n, v in S.items():
        scen, part, agg, suf = parse(n)
        if suf or agg not in AGG_FR:
            continue
        m, s = v.get("accuracy", (None, None))
        a, sa = v.get("asr", (None, None))
        rows.append({"scénario": SCEN_FR.get(scen, scen), "données": "IID" if part == "iid" else "non-IID (α = 0,3)",
                     "agrégation": AGG_FR[agg], "précision (%)": None if m is None else m * 100,
                     "écart-type": None if s is None else s * 100, "taux 30→80 (%)": None if a is None else a * 100,
                     "graines": v["n_seeds"], "_agg": agg, "_scen": scen, "_part": part})
    df = pd.DataFrame(rows)

    st.markdown("#### Précision finale par scénario")
    part_sel = st.radio("Données", ["IID", "non-IID (α = 0,3)"], horizontal=True)
    d = df[df["données"] == part_sel]
    order = [SCEN_FR[k] for k in SCEN_FR if SCEN_FR[k] in set(d["scénario"])]
    fig = px.bar(d, x="scénario", y="précision (%)", color="agrégation", barmode="group", error_y="écart-type",
                 category_orders={"scénario": order, "agrégation": list(AGG_FR.values())},
                 color_discrete_map={AGG_FR[a]: c for a, c in zip(AGG_FR, ["#cfcfcf", "#b5b5b5", "#9b9b9b", "#818181", "#5f5f5f", ACCENT])})
    fig.update_layout(yaxis_range=[0, 100], height=430, legend_title=None, margin=dict(t=10))
    st.plotly_chart(fig, width="stretch")

    st.markdown("#### Courbes d'apprentissage (moyenne ± écart-type)")
    scen_names = sorted({(r["_scen"], r["_part"]) for r in rows}, key=lambda t: (list(SCEN_FR).index(t[0]) if t[0] in SCEN_FR else 99, t[1]))
    pick = st.selectbox("Scénario", scen_names, format_func=lambda t: f"{SCEN_FR.get(t[0], t[0])} · {'IID' if t[1] == 'iid' else 'non-IID'}")
    metric_key = st.radio("Mesure", ["accuracy", "asr_30_to_80"], horizontal=True,
                          format_func=lambda k: "Précision" if k == "accuracy" else "Taux de réussite 30 → 80")
    fig = go.Figure()
    for a in AGG_FR:
        hs = list(runs.get(f"{pick[0]}_{pick[1]}_{a}", {}).values())
        if not hs:
            continue
        Y = np.array([h[metric_key] for h in hs]) * 100
        x = hs[0]["round"]
        col = ACCENT if a == "reputation" else None
        fig.add_trace(go.Scatter(x=x, y=Y.mean(0), name=AGG_FR[a], line=dict(width=4 if a == "reputation" else 2, color=col),
                                 error_y=dict(type="data", array=Y.std(0), visible=len(hs) > 1, thickness=1)))
    fig.update_layout(xaxis_title="Tour de FL", yaxis_title="%", height=420, margin=dict(t=10))
    st.plotly_chart(fig, width="stretch")

    st.markdown("#### Proportion d'attaquants (retournement, IID)")
    sw = []
    for a in ["fedavg", "median", "fltrust", "reputation"]:
        for k, pre in [(0, "clean"), (10, "lf10"), (20, "lf20"), (30, "lf30"), (40, "lf40")]:
            m, _ = mean_std(S, f"{pre}_iid_{a}", "accuracy")
            if m is not None:
                sw.append({"attaquants (%)": k, "précision (%)": m * 100, "agrégation": AGG_FR[a]})
    if sw:
        fig = px.line(pd.DataFrame(sw), x="attaquants (%)", y="précision (%)", color="agrégation", markers=True,
                      color_discrete_map={AGG_FR["reputation"]: ACCENT})
        fig.update_layout(height=380, margin=dict(t=10), legend_title=None)
        st.plotly_chart(fig, width="stretch")

    with st.expander("Tableau complet"):
        st.dataframe(df.drop(columns=[c for c in df if c.startswith("_")]).round(2), width="stretch", hide_index=True)
    md = RR / "summary.md"
    if md.exists():
        with st.expander("Résumé généré (summary.md)"):
            st.markdown(md.read_text(encoding="utf-8"))
    prelim = R / "results.json"
    if prelim.exists():
        with st.expander("Résultats préliminaires (avant la méthode proposée)"):
            pr = json.loads(prelim.read_text())
            st.dataframe(pd.DataFrame([{"expérience": n, "précision finale": round(h["accuracy"][-1] * 100, 1),
                                        "données envoyées (Mo)": round(h["comm_MB"][-1], 1)} for n, h in pr.items()]),
                         hide_index=True, width="stretch")

# ---------------------------------------------------------------- 3. réputation
elif page == "Réputation des véhicules":
    st.title("Réputation des véhicules au fil des tours")
    rep_names = sorted(n for n in runs if parse(n)[2] == "reputation")
    if not rep_names:
        st.warning("Aucune exécution avec la méthode de réputation.")
        st.stop()
    default = rep_names.index("lf30_noniid_reputation") if "lf30_noniid_reputation" in rep_names else 0
    c1, c2 = st.columns([3, 1])
    name = c1.selectbox("Expérience", rep_names, index=default)
    seed = c2.selectbox("Graine", sorted(runs[name]))
    h = runs[name][seed]
    mal = set(h["malicious"])
    cfg = h["config"]
    st.caption(f"Attaque : {ATTACK_FR.get(cfg['attack'], cfg['attack'])} · {len(mal)} attaquants sur {len(h['client_sizes'])} · "
               f"données {'IID' if cfg['partition'] == 'iid' else 'non-IID'} · score « {cfg['rep']['score']} » · "
               f"γ = {cfg['rep']['gamma']}, θ = {cfg['rep']['theta']}"
               + (f" · {cfg.get('n_bad_validators')} RSU compromise" if cfg.get("n_bad_validators") else ""))

    vehicles = sorted(h["reputation"][0], key=lambda v: int(v.split("-")[1]))
    long = [{"tour": r, "véhicule": v, "réputation": h["reputation"][i][v], "poids": h["weights"][i][v],
             "rôle": "attaquant" if v in mal else "honnête"}
            for i, r in enumerate(h["round"]) for v in vehicles]
    dl = pd.DataFrame(long)
    fig = px.line(dl, x="tour", y="réputation", color="véhicule", line_dash="rôle",
                  color_discrete_map={v: (RED if v in mal else ACCENT) for v in vehicles})
    fig.add_hline(y=cfg["rep"]["theta"], line_dash="dot", annotation_text="seuil d'exclusion θ")
    fig.update_layout(yaxis_range=[0, 1], height=420, margin=dict(t=10))
    st.plotly_chart(fig, width="stretch")

    st.markdown("#### Poids d'agrégation de chaque véhicule (part du modèle global)")
    piv = dl.pivot(index="véhicule", columns="tour", values="poids").loc[vehicles]
    piv.index = [f"{v} {'⚠' if v in mal else ''}" for v in piv.index]
    fig = px.imshow(piv * 100, aspect="auto", color_continuous_scale="Blues", labels=dict(color="poids (%)"))
    fig.update_layout(height=360, margin=dict(t=10))
    st.plotly_chart(fig, width="stretch")

    a, b, c = st.columns(3)
    exc = [set(e or []) for e in h["excluded"]]
    honest = set(vehicles) - mal
    det = {m: next((h["round"][i] for i, e in enumerate(exc) if m in e), None) for m in mal}
    a.metric("Attaquants exclus", f"{sum(v is not None for v in det.values())} / {len(mal)}")
    b.metric("Honnêtes exclus au moins une fois", f"{len({v for e in exc for v in e} & honest)} / {len(honest)}")
    c.metric("Poids final des attaquants", f"{sum(h['weights'][-1][m] for m in mal) * 100:.1f} %")
    if det:
        st.caption("Tour d'exclusion : " + ", ".join(f"{m} → {r if r else 'jamais'}" for m, r in sorted(det.items())))

    lp = RR / "ledgers" / f"{name}.json"
    if lp.exists() and seed == 0:
        st.markdown("#### Scores des trois RSU pour un tour donné (lus dans la blockchain)")
        led = Ledger.from_json(lp)
        t = st.slider("Tour", 1, len(led.chain) - 1, 1)
        info = led.chain[t].reputation
        rows = [{"véhicule": v, "RSU": f"RSU-{j}", "score q": q} for v in vehicles for j, q in enumerate(info["scores"][v])]
        fig = px.bar(pd.DataFrame(rows), x="véhicule", y="score q", color="RSU", barmode="group",
                     color_discrete_sequence=["#9ab6e8", "#5b8ee0", "#2f6fd6"])
        for v in vehicles:
            if v in mal:
                fig.add_annotation(x=v, y=1.05, text="attaquant", showarrow=False, font=dict(color=RED, size=10))
        fig.update_layout(yaxis_range=[0, 1.12], height=360, margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- 4. blockchain
elif page == "Blockchain":
    st.title("Registre blockchain des tours de FL")
    ledgers = sorted((RR / "ledgers").glob("*.json")) or sorted(R.glob("ledger_*.json"))
    if not ledgers:
        st.warning("Aucun registre.")
        st.stop()
    default = next((i for i, p in enumerate(ledgers) if p.stem == "lf30_iid_reputation"), 0)
    lp = st.selectbox("Registre", ledgers, index=default, format_func=lambda p: p.stem.replace("ledger_", ""))
    led = Ledger.from_json(lp)
    ok, msg = led.verify()
    (st.success if ok else st.error)("Vérification de la chaîne : " + msg)
    st.dataframe(pd.DataFrame([{"bloc": b.index, "tour": b.round, "précision": b.accuracy, "agrégation": b.aggregation,
                                "exclus": ", ".join(b.reputation.get("excluded", [])) if b.reputation else "",
                                "validateurs": ", ".join(b.validators), "nonce": b.nonce,
                                "hash": b.hash[:16] + "…", "précédent": b.prev_hash[:16] + "…"} for b in led.chain]),
                 width="stretch", hide_index=True)
    bi = st.number_input("Afficher le contenu du bloc", 1, len(led.chain) - 1, min(3, len(led.chain) - 1))
    with st.expander(f"Bloc {bi} (JSON)"):
        st.json(led.chain[bi].__dict__)

    st.markdown("### Démonstration 1 : réécrire l'historique")
    c1, c2 = st.columns(2)
    tb = c1.number_input("Bloc à falsifier", 1, len(led.chain) - 1, 3, key="tb")
    fake = c2.slider("Fausse précision à écrire", 0.0, 1.0, 0.99)
    if st.button("Falsifier et vérifier"):
        forged = copy.deepcopy(led)
        forged.chain[tb].accuracy = fake
        st.error("Après modification : " + forged.verify()[1])
        forged.chain[tb].hash = forged.chain[tb].compute_hash()
        st.error("Même en recalculant l'empreinte du bloc : " + forged.verify()[1])

    rep_blocks = [b for b in led.chain if b.reputation]
    if rep_blocks:
        st.markdown("### Démonstration 2 : un agrégateur malhonnête gonfle le poids d'un attaquant")
        st.caption("Avant de voter, chaque RSU recalcule médianes, réputations et poids à partir du bloc précédent.")
        run = runs.get(lp.stem, {}).get(0)
        sizes = ({f"vehicle-{i}": n for i, n in enumerate(run["client_sizes"])} if run else None)
        rcfg = ReputationConfig(**run["config"]["rep"]) if run else ReputationConfig()
        c1, c2, c3 = st.columns(3)
        tb2 = c1.number_input("Bloc", 2, len(led.chain) - 1, 5, key="tb2")
        vnames = list(led.chain[tb2].reputation["weights"])
        victim = c2.selectbox("Véhicule à favoriser", vnames)
        neww = c3.slider("Poids falsifié", 0.0, 1.0, 0.5)
        if sizes and st.button("Proposer le bloc falsifié aux RSU"):
            prev = led.chain[tb2 - 1].reputation.get("reputation", {})
            honest_ok, honest_msg = check_block(prev, led.chain[tb2].reputation, sizes, rcfg)
            st.success(f"Bloc original : {honest_msg}" if honest_ok else f"Bloc original : {honest_msg}")
            forged = copy.deepcopy(led.chain[tb2].reputation)
            forged["weights"][victim] = neww
            ok2, msg2 = check_block(prev, forged, sizes, rcfg)
            (st.success if ok2 else st.error)(("Bloc falsifié accepté : " if ok2 else "Bloc falsifié REJETÉ par les 3 RSU : ") + msg2)

# ---------------------------------------------------------------- 5. simulation
elif page == "Simulation en direct":
    from fl_its.server import FLConfig, run_federated
    st.title("Simulation en direct")
    st.caption("Version réduite pour la démonstration : 10 000 images d'entraînement, 3 000 de test.")
    c1, c2, c3 = st.columns(3)
    agg = c1.selectbox("Agrégation", list(AGG_FR), index=5, format_func=AGG_FR.get)
    attack = c2.selectbox("Attaque", list(ATTACK_FR), format_func=ATTACK_FR.get)
    n_mal = c3.slider("Véhicules malveillants (sur 10)", 0, 4, 3)
    c4, c5, c6 = st.columns(3)
    part = c4.selectbox("Données", ["iid", "dirichlet"], format_func=lambda p: "IID" if p == "iid" else "non-IID (α = 0,3)")
    rounds = c5.slider("Tours", 3, 15, 12)
    gamma = c6.slider("Sévérité γ (réputation)", 0.0, 4.0, 2.0, 0.5)
    if st.button("Lancer", type="primary"):
        @st.cache_resource
        def small_data():
            tr, te = load_gtsrb(max_train=10000, seed=0)
            te = torch.utils.data.TensorDataset(*(t[:3000] for t in te.tensors))
            return tr, te
        tr, te = small_data()
        cfg = FLConfig(name="demo", rounds=rounds, aggregation=agg, attack=attack, n_malicious=n_mal, partition=part,
                       alpha=0.3, val_per_class=10, rep=ReputationConfig(gamma=gamma))
        prog = st.progress(0.0)
        cA, cB = st.columns(2)
        ph_acc, ph_rep = cA.empty(), cB.empty()
        ph_log = st.empty()
        logs = []

        def on_round(rnd, hist, info):
            prog.progress(rnd / rounds, text=f"Tour {rnd}/{rounds}")
            f = go.Figure(go.Scatter(x=hist["round"], y=np.array(hist["accuracy"]) * 100, name="précision", line=dict(color=ACCENT, width=3)))
            f.add_trace(go.Scatter(x=hist["round"], y=np.array(hist["asr_30_to_80"]) * 100, name="30 → 80", line=dict(color=RED, dash="dot")))
            f.update_layout(title="Précision du modèle global (%)", yaxis_range=[0, 100], height=340, margin=dict(t=40))
            ph_acc.plotly_chart(f, width="stretch", key=f"acc{rnd}")
            mal = set(hist["malicious"])
            if hist["weights"][-1]:
                w = hist["weights"][-1]
                vs = sorted(w, key=lambda v: int(v.split("-")[1]))
                y_ = [hist["reputation"][-1][v] for v in vs] if hist["reputation"][-1] else [w[v] for v in vs]
                f2 = go.Figure(go.Bar(x=vs, y=y_, marker_color=[RED if v in mal else ACCENT for v in vs]))
                f2.update_layout(title="Réputation" if hist["reputation"][-1] else "Poids d'agrégation",
                                 yaxis_range=[0, 1], height=340, margin=dict(t=40))
                ph_rep.plotly_chart(f2, width="stretch", key=f"rep{rnd}")

        model, hist, ledger = run_federated(cfg, tr, te, log=lambda s: (logs.append(s), ph_log.code("\n".join(logs[-6:]))),
                                            on_round=on_round)
        ok, msg = ledger.verify()
        st.success(f"Terminé : précision finale {hist['final']['accuracy'] * 100:.1f} %, "
                   f"Limitation 30 lue Limitation 80 : {hist['final']['asr_30_to_80'] * 100:.1f} % · blockchain : {msg}")

# ---------------------------------------------------------------- 6. prédictions
elif page == "Prédictions":
    st.title("Prédictions des modèles finaux")
    models = sorted((RR / "models").glob("*.pt"))
    if not models:
        st.warning("Aucun modèle sauvegardé.")
        st.stop()
    names = [p.stem for p in models]
    def pick_default(cands, fallback):
        return next((names.index(c) for c in cands if c in names), fallback)
    dA = pick_default(["lf30_noniid_median_full", "lf30_noniid_median", "lf30_noniid_fedavg"], 0)
    dB = pick_default(["lf30_noniid_reputation_full", "lf30_noniid_reputation"], min(1, len(names) - 1))
    c1, c2 = st.columns(2)
    mA = c1.selectbox("Modèle A", names, index=dA)
    mB = c2.selectbox("Modèle B", names, index=dB)
    only30 = st.checkbox("Uniquement des panneaux « Limitation 30 » (cible de l'attaque ciblée)", value=False)
    x, y = test_split()

    def load(n):
        m = TrafficSignCNN()
        m.load_state_dict(torch.load(RR / "models" / f"{n}.pt"))
        return m.eval()

    pool = torch.where(y == 1)[0] if only30 else torch.arange(len(y))
    if st.button("Tirer 8 panneaux") or "pidx" not in st.session_state or st.session_state.get("pool") != only30:
        st.session_state.pidx = pool[torch.randperm(len(pool))[:8]].tolist()
        st.session_state.pool = only30
    idx = st.session_state.pidx
    with torch.no_grad():
        pa, pb = load(mA)(x[idx]).softmax(1), load(mB)(x[idx]).softmax(1)
        full = {n: (load(n)(x[pool]).argmax(1) == y[pool]).float().mean().item() for n in (mA, mB)}
    c1.metric(f"Bonne lecture sur ce type de panneaux", f"{full[mA] * 100:.1f} %")
    c2.metric(f"Bonne lecture sur ce type de panneaux", f"{full[mB] * 100:.1f} %")
    imgs = ((x[idx] * STD + MEAN).clamp(0, 1).permute(0, 2, 3, 1).numpy())
    cols = st.columns(8)
    for c, (k, i) in zip(cols, enumerate(idx)):
        c.image(imgs[k], width=90)
        for lab, p in (("A", pa), ("B", pb)):
            j = p[k].argmax().item()
            mark = "✅" if j == y[i].item() else "❌"
            c.caption(f"{lab} {mark} {SIGN_NAMES_FR[j]} ({p[k, j]:.0%})")
        c.caption(f"vrai : {SIGN_NAMES_FR[int(y[i])]}")
