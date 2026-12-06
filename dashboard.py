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
ACCENT, RED, GREY = "#4f46e5", "#e11d48", "#94a3b8"
INK, MUTED, GRID = "#0f172a", "#64748b", "#eef2f7"
AGG_COLORS = ["#cbd5e1", "#94a3b8", "#64748b", "#0ea5e9", "#f59e0b", ACCENT]
AGG_FR = {"fedavg": "FedAvg", "median": "Médiane", "trimmed_mean": "Moyenne tronquée", "krum": "Krum",
          "fltrust": "FLTrust", "reputation": "Réputation (proposée)"}
ATTACK_FR = {"label_flip": "Retournement d'étiquettes (y → 42 − y)", "targeted": "Ciblée : Limitation 30 → Limitation 80",
             "sleeper": "Dormante (honnête puis retournement au tour 8)", "noise": "Mises à jour aléatoires"}
SCEN_FR = {"clean": "Sans attaque", "lf10": "Retournement 10 %", "lf20": "Retournement 20 %", "lf30": "Retournement 30 %",
           "lf40": "Retournement 40 %", "tg30": "Ciblée 30→80, 30 %", "nz20": "Bruit aléatoire 20 %", "sl30": "Dormante 30 %"}

st.set_page_config(page_title="FL + blockchain · panneaux", layout="wide", page_icon="🚦")

# ---------------------------------------------------------------- style
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, select, textarea { font-family: 'Inter', sans-serif; }
code, pre, .mono { font-family: 'JetBrains Mono', monospace !important; }
.block-container { padding-top: 2rem; padding-bottom: 4rem; max-width: 1400px; }
header[data-testid="stHeader"] { background: transparent; }
h1, h2, h3, h4 { letter-spacing: -0.02em; color: #0f172a; }

/* hero */
.hero { position: relative; overflow: hidden; border-radius: 20px; padding: 28px 32px; margin-bottom: 1.6rem;
  background: radial-gradient(circle at 85% 20%, rgba(99,102,241,.55), transparent 45%),
              radial-gradient(circle at 10% 110%, rgba(14,165,233,.45), transparent 50%),
              linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
  color: #fff; box-shadow: 0 12px 32px -12px rgba(30,27,75,.45); }
.hero .eyebrow { text-transform: uppercase; letter-spacing: .14em; font-size: .72rem; font-weight: 600; color: #a5b4fc; }
.hero h1 { color: #fff; font-size: 2rem; font-weight: 800; margin: .25rem 0 .35rem 0; padding: 0; }
.hero p { color: #cbd5e1; margin: 0; font-size: 1rem; max-width: 820px; }

/* section titles */
.section { display: flex; align-items: center; gap: .6rem; margin: 1.8rem 0 .6rem 0; }
.section .bar { width: 4px; height: 22px; border-radius: 4px; background: linear-gradient(#6366f1, #0ea5e9); }
.section h3 { font-size: 1.12rem; font-weight: 700; margin: 0; padding: 0; }
.section-cap { color: #64748b; font-size: .88rem; margin: -.3rem 0 .6rem 1rem; }

/* metric cards */
div[data-testid="stMetric"] { background: #fff; border: 1px solid #e2e8f0; border-radius: 16px; padding: 18px 20px;
  box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 8px 24px -16px rgba(15,23,42,.18); transition: transform .15s, box-shadow .15s; }
div[data-testid="stMetric"]:hover { transform: translateY(-2px); box-shadow: 0 14px 30px -16px rgba(79,70,229,.35); }
div[data-testid="stMetricLabel"] p { color: #64748b; font-size: .82rem; font-weight: 500; }
div[data-testid="stMetricValue"] { font-weight: 750; color: #0f172a; font-size: 1.9rem; }

/* bordered containers / charts */
div[data-testid="stVerticalBlockBorderWrapper"] { background: #fff; border-radius: 16px;
  box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 8px 24px -18px rgba(15,23,42,.2); }
div[data-testid="stPlotlyChart"] { background: #fff; border: 1px solid #e2e8f0; border-radius: 16px; padding: 10px 6px 4px 6px;
  box-shadow: 0 1px 2px rgba(15,23,42,.04), 0 8px 24px -18px rgba(15,23,42,.2); }
div[data-testid="stExpander"] details { background: #fff; border-radius: 14px; }
div[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }
.stButton > button { border-radius: 10px; font-weight: 600; padding: .5rem 1.1rem; transition: all .15s; }
.stButton > button[kind="primary"] { background: linear-gradient(135deg, #6366f1, #4f46e5); border: none;
  box-shadow: 0 6px 16px -6px rgba(79,70,229,.6); }
.stButton > button:hover { transform: translateY(-1px); }
div[data-testid="stImage"] img { border-radius: 10px; box-shadow: 0 4px 12px -6px rgba(15,23,42,.35); }

/* sidebar */
section[data-testid="stSidebar"] { border-right: none; }
section[data-testid="stSidebar"] .brand { display: flex; gap: .7rem; align-items: center; padding: .2rem 0 1.2rem 0; }
section[data-testid="stSidebar"] .brand .logo { width: 40px; height: 40px; border-radius: 12px; display: grid; place-items: center;
  background: linear-gradient(135deg, #6366f1, #0ea5e9); font-size: 1.3rem; }
section[data-testid="stSidebar"] .brand b { color: #fff; font-size: 1rem; display: block; line-height: 1.2; }
section[data-testid="stSidebar"] .brand span { color: #94a3b8; font-size: .75rem; }
section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 4px; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label { padding: .55rem .75rem; border-radius: 10px; width: 100%;
  transition: background .15s; margin: 0; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover { background: rgba(148,163,184,.12); }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) { background: linear-gradient(90deg, rgba(99,102,241,.35), rgba(99,102,241,.08)); }
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child { display: none; }
section[data-testid="stSidebar"] div[role="radiogroup"] p { font-size: .93rem; font-weight: 500; color: #e2e8f0; }
.side-stat { background: #1e293b; border-radius: 12px; padding: 12px 14px; margin-top: .4rem; }
.side-stat b { color: #fff; font-size: 1.25rem; } .side-stat span { color: #94a3b8; font-size: .78rem; display: block; }

/* badges & chain */
.badge { display: inline-flex; align-items: center; gap: .45rem; padding: .45rem .9rem; border-radius: 999px; font-weight: 600; font-size: .88rem; }
.badge.ok { background: #ecfdf5; color: #047857; border: 1px solid #a7f3d0; }
.badge.ko { background: #fff1f2; color: #be123c; border: 1px solid #fecdd3; }
.chain { display: flex; align-items: center; gap: 0; overflow-x: auto; padding: 8px 2px 16px 2px; }
.blk { flex: 0 0 auto; min-width: 128px; background: #fff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 10px 12px;
  box-shadow: 0 6px 18px -14px rgba(15,23,42,.4); }
.blk .n { font-size: .7rem; font-weight: 700; color: #6366f1; text-transform: uppercase; letter-spacing: .08em; }
.blk .acc { font-size: 1.15rem; font-weight: 750; color: #0f172a; }
.blk .h { font-family: 'JetBrains Mono', monospace; font-size: .68rem; color: #94a3b8; }
.blk.genesis { background: linear-gradient(135deg, #eef2ff, #e0f2fe); }
.blk .ex { font-size: .68rem; color: #e11d48; font-weight: 600; }
.link { flex: 0 0 22px; height: 2px; background: linear-gradient(90deg, #a5b4fc, #7dd3fc); }
.sign-card { text-align: center; font-size: .72rem; color: #475569; line-height: 1.2; }
</style>
""", unsafe_allow_html=True)


def hero(eyebrow, title, subtitle=""):
    st.markdown(f'<div class="hero"><div class="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{subtitle}</p></div>',
                unsafe_allow_html=True)


def section(title, caption=None):
    st.markdown(f'<div class="section"><div class="bar"></div><h3>{title}</h3></div>'
                + (f'<div class="section-cap">{caption}</div>' if caption else ""), unsafe_allow_html=True)


def style(fig, height=None):
    fig.update_layout(template="plotly_white", font=dict(family="Inter, sans-serif", color=INK, size=13),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(t=fig.layout.margin.t if fig.layout.margin.t is not None else 20, l=10, r=10, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None, font=dict(size=12)),
                      hoverlabel=dict(bgcolor="#0f172a", font_color="#fff", bordercolor="#0f172a"),
                      title_font=dict(size=15, color=INK))
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor="#e2e8f0", tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="#e2e8f0", tickfont=dict(color=MUTED))
    if height:
        fig.update_layout(height=height)
    return fig


def show(fig, target=st, **kw):
    target.plotly_chart(style(fig), width="stretch", theme=None, **kw)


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

PAGES = {"Présentation": ":material/home:", "Résultats": ":material/bar_chart:",
         "Réputation des véhicules": ":material/directions_car:", "Blockchain": ":material/link:",
         "Simulation en direct": ":material/play_circle:", "Prédictions": ":material/traffic:"}
st.sidebar.markdown('<div class="brand"><div class="logo">🚦</div><div><b>FL · Blockchain</b>'
                    '<span>Panneaux de signalisation</span></div></div>', unsafe_allow_html=True)
page = st.sidebar.radio("Navigation", list(PAGES), format_func=lambda p: f"{PAGES[p]}  {p}",
                        label_visibility="collapsed")
st.sidebar.markdown(f'<div style="height:1.2rem"></div>'
                    f'<div class="side-stat"><b>{sum(len(v) for v in runs.values())}</b><span>exécutions chargées</span></div>'
                    f'<div class="side-stat"><b>{len(runs)}</b><span>configurations</span></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- 1. présentation
if page == "Présentation":
    hero("Recherche · Systèmes de transport intelligents", "Apprentissage fédéré sécurisé par blockchain",
         "Reconnaissance des panneaux de signalisation · agrégation pondérée par la réputation des véhicules")
    c1, c2 = st.columns([3, 2], gap="large")
    with c1.container(border=True):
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
    with c2.container(border=True):
        st.graphviz_chart("""
digraph G { rankdir=TB; bgcolor="transparent"; node [shape=box, style="rounded,filled", fillcolor="#f1f5f9", color="#cbd5e1", fontcolor="#0f172a", fontname="Helvetica", fontsize=11, penwidth=1.2];
  edge [color="#94a3b8", fontcolor="#64748b", fontname="Helvetica", fontsize=9, penwidth=1.3];
  V [label="Véhicules 1..K\\nentraînement local\\n(images privées)"];
  subgraph cluster_rsu { label="Consortium de RSU"; style="rounded,dashed"; color="#a5b4fc"; fontcolor="#4f46e5"; fontname="Helvetica";
    R1 [label="RSU 1\\nscore q"]; R2 [label="RSU 2\\nscore q"]; R3 [label="RSU 3\\nscore q"]; }
  A [label="Médiane des scores → réputation R\\npoids ω ∝ n·R^γ·s · 1[R ≥ θ]\\nagrégation w(t+1)", fillcolor="#e0e7ff", color="#6366f1"];
  B [label="Bloc t\\nempreintes · scores · R · ω · hash(w)\\nvote des RSU", fillcolor="#e0f2fe", color="#0ea5e9"];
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
        section("Résultats clés", "Précision finale, moyenne sur 3 graines")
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

    section("Données : GTSRB", "43 classes de panneaux — un exemple sur trois")
    x, y = test_split()
    idx = [int(torch.where(y == c)[0][0]) for c in range(0, 43, 3)]
    imgs = ((x[idx] * STD + MEAN).clamp(0, 1).permute(0, 2, 3, 1).numpy())
    with st.container(border=True):
        cols = st.columns(len(idx))
        for c, i, im in zip(cols, idx, imgs):
            c.image(im, width="stretch")
            c.markdown(f'<div class="sign-card">{SIGN_NAMES_FR[int(y[i])]}</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- 2. résultats
elif page == "Résultats":
    hero("Évaluation", "Résultats expérimentaux", "Comparaison des méthodes d'agrégation sous différentes attaques et répartitions des données")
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

    section("Précision finale par scénario")
    part_sel = st.radio("Données", ["IID", "non-IID (α = 0,3)"], horizontal=True)
    d = df[df["données"] == part_sel]
    order = [SCEN_FR[k] for k in SCEN_FR if SCEN_FR[k] in set(d["scénario"])]
    fig = px.bar(d, x="scénario", y="précision (%)", color="agrégation", barmode="group", error_y="écart-type",
                 category_orders={"scénario": order, "agrégation": list(AGG_FR.values())},
                 color_discrete_map={AGG_FR[a]: c for a, c in zip(AGG_FR, AGG_COLORS)})
    fig.update_traces(marker_line_width=0)
    fig.update_layout(yaxis_range=[0, 100], height=440, bargap=0.25, bargroupgap=0.08)
    show(fig)

    section("Courbes d'apprentissage", "Moyenne ± écart-type sur les graines")
    scen_names = sorted({(r["_scen"], r["_part"]) for r in rows}, key=lambda t: (list(SCEN_FR).index(t[0]) if t[0] in SCEN_FR else 99, t[1]))
    cs1, cs2 = st.columns([2, 1])
    pick = cs1.selectbox("Scénario", scen_names, format_func=lambda t: f"{SCEN_FR.get(t[0], t[0])} · {'IID' if t[1] == 'iid' else 'non-IID'}")
    metric_key = cs2.radio("Mesure", ["accuracy", "asr_30_to_80"], horizontal=True,
                          format_func=lambda k: "Précision" if k == "accuracy" else "Taux de réussite 30 → 80")
    fig = go.Figure()
    for a in AGG_FR:
        hs = list(runs.get(f"{pick[0]}_{pick[1]}_{a}", {}).values())
        if not hs:
            continue
        Y = np.array([h[metric_key] for h in hs]) * 100
        x = hs[0]["round"]
        col = dict(zip(AGG_FR, AGG_COLORS))[a]
        fig.add_trace(go.Scatter(x=x, y=Y.mean(0), name=AGG_FR[a], mode="lines+markers",
                                 marker=dict(size=6 if a == "reputation" else 4),
                                 line=dict(width=4 if a == "reputation" else 2, color=col, shape="spline"),
                                 error_y=dict(type="data", array=Y.std(0), visible=len(hs) > 1, thickness=1)))
    fig.update_layout(xaxis_title="Tour de FL", yaxis_title="%", height=420, hovermode="x unified")
    show(fig)

    section("Robustesse à la proportion d'attaquants", "Retournement d'étiquettes, données IID")
    sw = []
    for a in ["fedavg", "median", "fltrust", "reputation"]:
        for k, pre in [(0, "clean"), (10, "lf10"), (20, "lf20"), (30, "lf30"), (40, "lf40")]:
            m, _ = mean_std(S, f"{pre}_iid_{a}", "accuracy")
            if m is not None:
                sw.append({"attaquants (%)": k, "précision (%)": m * 100, "agrégation": AGG_FR[a]})
    if sw:
        fig = px.line(pd.DataFrame(sw), x="attaquants (%)", y="précision (%)", color="agrégation", markers=True,
                      color_discrete_map=dict(zip(AGG_FR.values(), AGG_COLORS)))
        fig.update_traces(line=dict(width=3), marker=dict(size=9, line=dict(width=2, color="#fff")))
        fig.update_layout(height=380, hovermode="x unified")
        show(fig)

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
    hero("Confiance", "Réputation des véhicules", "Évolution de la réputation et des poids d'agrégation au fil des tours")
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
    fig.add_hline(y=cfg["rep"]["theta"], line_dash="dot", line_color=RED, annotation_text="seuil d'exclusion θ",
                  annotation_font_color=RED)
    fig.update_traces(line=dict(width=2.5))
    fig.update_layout(yaxis_range=[0, 1], height=420, legend=dict(font=dict(size=10)))
    show(fig)

    section("Poids d'agrégation de chaque véhicule", "Part du modèle global — ⚠ = attaquant")
    piv = dl.pivot(index="véhicule", columns="tour", values="poids").loc[vehicles]
    piv.index = [f"{v} {'⚠' if v in mal else ''}" for v in piv.index]
    fig = px.imshow(piv * 100, aspect="auto", color_continuous_scale=["#f8fafc", "#c7d2fe", "#6366f1", "#312e81"],
                    labels=dict(color="poids (%)"))
    fig.update_traces(xgap=2, ygap=2)
    fig.update_layout(height=380)
    show(fig)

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
        section("Scores des trois RSU pour un tour donné", "Valeurs lues directement dans la blockchain")
        led = Ledger.from_json(lp)
        t = st.slider("Tour", 1, len(led.chain) - 1, 1)
        info = led.chain[t].reputation
        rows = [{"véhicule": v, "RSU": f"RSU-{j}", "score q": q} for v in vehicles for j, q in enumerate(info["scores"][v])]
        fig = px.bar(pd.DataFrame(rows), x="véhicule", y="score q", color="RSU", barmode="group",
                     color_discrete_sequence=["#c7d2fe", "#818cf8", "#4f46e5"])
        for v in vehicles:
            if v in mal:
                fig.add_annotation(x=v, y=1.05, text="attaquant", showarrow=False, font=dict(color=RED, size=10))
        fig.update_traces(marker_line_width=0)
        fig.update_layout(yaxis_range=[0, 1.12], height=360)
        show(fig)

# ---------------------------------------------------------------- 4. blockchain
elif page == "Blockchain":
    hero("Traçabilité", "Registre blockchain des tours de FL",
         "Un bloc par tour : empreintes des mises à jour, scores, réputations, poids et votes des RSU")
    ledgers = sorted((RR / "ledgers").glob("*.json")) or sorted(R.glob("ledger_*.json"))
    if not ledgers:
        st.warning("Aucun registre.")
        st.stop()
    default = next((i for i, p in enumerate(ledgers) if p.stem == "lf30_iid_reputation"), 0)
    lp = st.selectbox("Registre", ledgers, index=default, format_func=lambda p: p.stem.replace("ledger_", ""))
    led = Ledger.from_json(lp)
    ok, msg = led.verify()
    st.markdown(f'<span class="badge {"ok" if ok else "ko"}">{"✔" if ok else "✖"} Vérification de la chaîne : {msg}</span>',
                unsafe_allow_html=True)
    st.markdown("")
    k1, k2, k3, k4 = st.columns(4)
    accs = [b.accuracy for b in led.chain[1:] if b.accuracy is not None]
    k1.metric("Blocs", len(led.chain))
    k2.metric("Précision finale", f"{accs[-1] * 100:.1f} %" if accs else "—")
    k3.metric("Validateurs", len(led.chain[-1].validators))
    k4.metric("Agrégation", AGG_FR.get(led.chain[-1].aggregation, led.chain[-1].aggregation or "—"))

    section("Chaîne de blocs", "Chaque bloc référence l'empreinte du précédent")
    cells = []
    for b in led.chain:
        exc = (b.reputation or {}).get("excluded") or []
        acc = "genèse" if b.index == 0 else f"{(b.accuracy or 0) * 100:.1f} %"
        cells.append(f'<div class="blk{" genesis" if b.index == 0 else ""}"><div class="n">Bloc {b.index}</div>'
                     f'<div class="acc">{acc}</div><div class="h">#{b.hash[:10]}</div>'
                     + (f'<div class="ex">{len(exc)} exclu(s)</div>' if exc else "") + "</div>")
    st.markdown('<div class="chain">' + '<div class="link"></div>'.join(cells) + "</div>", unsafe_allow_html=True)

    section("Détail des blocs")
    st.dataframe(pd.DataFrame([{"bloc": b.index, "tour": b.round, "précision": b.accuracy, "agrégation": b.aggregation,
                                "exclus": ", ".join(b.reputation.get("excluded", [])) if b.reputation else "",
                                "validateurs": ", ".join(b.validators), "nonce": b.nonce,
                                "hash": b.hash[:16] + "…", "précédent": b.prev_hash[:16] + "…"} for b in led.chain]),
                 width="stretch", hide_index=True)
    bi = st.number_input("Afficher le contenu du bloc", 1, len(led.chain) - 1, min(3, len(led.chain) - 1))
    with st.expander(f"Bloc {bi} (JSON)"):
        st.json(led.chain[bi].__dict__)

    section("Démonstration 1 : réécrire l'historique", "Modifier un bloc casse le chaînage des empreintes")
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
        section("Démonstration 2 : un agrégateur malhonnête gonfle le poids d'un attaquant")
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
    hero("Démonstration", "Simulation en direct",
         "Version réduite : 10 000 images d'entraînement, 3 000 de test. Configurez puis lancez l'entraînement fédéré.")
    box = st.container(border=True)
    c1, c2, c3 = box.columns(3)
    agg = c1.selectbox("Agrégation", list(AGG_FR), index=5, format_func=AGG_FR.get)
    attack = c2.selectbox("Attaque", list(ATTACK_FR), format_func=ATTACK_FR.get)
    n_mal = c3.slider("Véhicules malveillants (sur 10)", 0, 4, 3)
    c4, c5, c6 = box.columns(3)
    part = c4.selectbox("Données", ["iid", "dirichlet"], format_func=lambda p: "IID" if p == "iid" else "non-IID (α = 0,3)")
    rounds = c5.slider("Tours", 3, 15, 12)
    gamma = c6.slider("Sévérité γ (réputation)", 0.0, 4.0, 2.0, 0.5)
    if box.button("Lancer la simulation", type="primary", icon=":material/play_arrow:"):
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
            f = go.Figure(go.Scatter(x=hist["round"], y=np.array(hist["accuracy"]) * 100, name="précision", line=dict(color=ACCENT, width=3, shape="spline"),
                                       fill="tozeroy", fillcolor="rgba(99,102,241,.12)"))
            f.add_trace(go.Scatter(x=hist["round"], y=np.array(hist["asr_30_to_80"]) * 100, name="30 → 80", line=dict(color=RED, dash="dot")))
            f.update_layout(title="Précision du modèle global (%)", yaxis_range=[0, 100], height=340, margin=dict(t=70))
            show(f, ph_acc, key=f"acc{rnd}")
            mal = set(hist["malicious"])
            if hist["weights"][-1]:
                w = hist["weights"][-1]
                vs = sorted(w, key=lambda v: int(v.split("-")[1]))
                y_ = [hist["reputation"][-1][v] for v in vs] if hist["reputation"][-1] else [w[v] for v in vs]
                f2 = go.Figure(go.Bar(x=vs, y=y_, marker_color=[RED if v in mal else ACCENT for v in vs], marker_line_width=0))
                f2.update_layout(title="Réputation" if hist["reputation"][-1] else "Poids d'agrégation",
                                 yaxis_range=[0, 1], height=340, margin=dict(t=70))
                show(f2, ph_rep, key=f"rep{rnd}")

        model, hist, ledger = run_federated(cfg, tr, te, log=lambda s: (logs.append(s), ph_log.code("\n".join(logs[-6:]))),
                                            on_round=on_round)
        ok, msg = ledger.verify()
        st.success(f"Terminé : précision finale {hist['final']['accuracy'] * 100:.1f} %, "
                   f"Limitation 30 lue Limitation 80 : {hist['final']['asr_30_to_80'] * 100:.1f} % · blockchain : {msg}")

# ---------------------------------------------------------------- 6. prédictions
elif page == "Prédictions":
    hero("Inférence", "Prédictions des modèles finaux", "Comparez deux modèles sur des panneaux tirés au hasard du jeu de test")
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
    if st.button("Tirer 8 panneaux", icon=":material/casino:") or "pidx" not in st.session_state or st.session_state.get("pool") != only30:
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
