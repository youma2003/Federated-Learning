# Blockchain-secured Federated Learning for Traffic Sign Recognition

Implementation project based on *"A Survey on Federated Learning in Intelligent Transportation Systems"*
(Zhang et al., arXiv:2403.07444, 2024) — scenario **IV. Traffic target recognition** (traffic sign recognition, ref. [32]),
with the improvements discussed in **Section V** (communication efficiency, security, privacy) and the
**blockchain-based FL** idea from refs. [15], [16], [27], [63].

## Problem

Connected vehicles film traffic signs with their cameras. A good recognition model needs data from many vehicles,
but uploading raw images to a cloud server is (survey §I):
* a **privacy** risk (images contain faces, plates, locations),
* **expensive** in bandwidth and slow for real-time use,
* blocked by **data silos** (car makers / fleets don't share their data).

## Solution

**Federated Learning**: each vehicle trains the model locally and sends only its *model update*.
A server (MEC / cloud) aggregates the updates with **FedAvg**, and the loop repeats (survey Fig. 5).

```
            ┌──────────── global model w_t ─────────────┐
            ▼                    ▼                      ▼
     vehicle 1 (local imgs)  vehicle 2   …   vehicle K        ← raw images never leave the car
            │ Δ1                 │ Δ2               │ ΔK
            └────────────► aggregation (FedAvg / median / trimmed mean)
                                  │
                     w_{t+1} = w_t + Σ (n_k/n) Δk
                                  │
                 block t  ← hash(Δ1..ΔK), hash(w_{t+1}), accuracy, prev_hash, PoW, RSU votes
```

Extensions implemented (each one answers a challenge listed in the survey):

| Survey challenge | What we implement | File |
|---|---|---|
| Non-IID data across vehicles (§III-C, ref [22]) | Dirichlet partition of classes over vehicles | `fl_its/data.py` |
| Communication overhead (§V-B, client selection [52–56]) | Only a fraction of vehicles per round; MB counted | `fl_its/server.py` |
| Privacy leakage from gradients (§V-D-2, [65–67]) | Client-side differential privacy (clipping + Gaussian noise) | `fl_its/client.py` |
| Malicious vehicles / poisoning (§V-D-1) | Label-flip and random-update attackers; robust aggregation (median, trimmed mean) | `fl_its/client.py`, `fl_its/aggregation.py` |
| Single point of failure / trust in the server ([15],[16],[27]) | Blockchain ledger: one block per round, update commitments, PoW, RSU validator votes, tamper detection | `fl_its/blockchain.py` |

## Project structure

```
fl_its/
  data.py         GTSRB loading (43 sign classes), IID / non-IID partitioning
  model.py        small CNN (193k parameters, 0.77 MB)
  client.py       Vehicle: local training, DP, attacks
  aggregation.py  FedAvg, median, trimmed mean
  blockchain.py   Block, Ledger (PoW, validators, verify)
  server.py       FL loop + centralized baseline
  signs.py        class names
run_experiments.py  all experiments -> results/ (json, figures, ledgers, models)
dashboard.py        Streamlit demo (results, blockchain explorer, live predictions)
```

## How to run

```bash
pip install -r requirements.txt
python run_experiments.py --quick     # ~5 min sanity run (subset of the data)
python run_experiments.py             # full suite (downloads GTSRB ~300 MB the first time)
python run_experiments.py --only fedavg_iid dp_strong    # a subset
streamlit run dashboard.py            # interactive demo
```

## Experiments

| # | Question | Experiments |
|---|---|---|
| 1 | Does FL reach centralized accuracy without sharing images? | `centralized` vs `fedavg_iid` |
| 2 | What happens when vehicles see different sign types (non-IID)? | `fedavg_iid`, `fedavg_noniid`, `fedavg_noniid_e3` |
| 3 | Can we cut communication with client selection? | `fedavg_iid` vs `client_sel_50` |
| 4 | What does differential privacy cost in accuracy? | `dp_weak`, `dp_strong` |
| 5 | Can 3/10 label-flipping vehicles poison the model? Does robust aggregation help? | `attack_fedavg`, `attack_median`, `attack_trimmed` |
| 6 | Same with 2/10 vehicles sending random updates | `noise_fedavg`, `noise_median` |
| 7 | Can someone rewrite the training history? | blockchain tamper demo |

Default setup: 10 vehicles, 20 rounds, 1 local epoch, Adam lr 1e-3 (fresh optimizer each round), batch 32,
CNN with GroupNorm (BatchNorm's running statistics do not average well across non-IID clients).
DP: update clipped to L2 norm 2.0, Gaussian noise std = σ·2.0 with σ ∈ {0.002, 0.005, 0.01}.
Attackers are the first k vehicles. Blockchain: PoW difficulty 3 (hash starts with "000"), 3 RSU validators.

## Results

Full GTSRB (39,209 train / 12,630 test images), laptop CPU. Figures in `results/figures/`, raw numbers in `results/results.json`.

| experiment | final acc | data sent (MB) | time (s) |
|---|---|---|---|
| centralized (10 epochs) | 0.940 (best 0.953) | 81.8 (raw images) | 91 |
| fedavg_iid | **0.947** | 309.4 | 204 |
| fedavg_noniid (α=0.3) | 0.935 | 309.4 | 205 |
| fedavg_noniid, 3 local epochs | **0.958** | 309.4 | 540 |
| client_sel_50 (5/10 vehicles per round) | 0.946 | **154.7** | 119 |
| dp_weak (σ=0.002) | 0.948 | 309.4 | 206 |
| dp_medium (σ=0.005) | 0.947 | 309.4 | 206 |
| dp_strong (σ=0.01) | 0.938 | 309.4 | 220 |
| 3 label-flippers, FedAvg | 0.909 | 309.4 | 206 |
| 3 label-flippers, median | 0.876 | 309.4 | 203 |
| 3 label-flippers, trimmed mean | 0.901 | 309.4 | 203 |
| 2 random-update attackers, FedAvg | **0.028** (model destroyed) | 309.4 | 204 |
| 2 random-update attackers, median | **0.941** | 309.4 | 206 |

**Findings**
1. **FL matches centralized accuracy (94.7% vs 94.0–95.3%) without any image leaving a vehicle.**
   The price is slower convergence (≈10 rounds to reach 90%) and more traffic over the network (309 MB of model
   updates vs 82 MB of raw images uploaded once). That trade-off flips with more data per vehicle, because the
   update size is fixed (0.77 MB) while raw video grows without limit.
2. **Non-IID data costs ~1.2 points** (94.7 → 93.5%). More local work per round (3 epochs) more than compensates (95.8%).
3. **Client selection halves the communication** (309 → 155 MB) at almost no accuracy cost (−0.1 pt).
4. **Differential privacy**: weak/medium noise is free, strong noise costs ~1 point. The noise levels are given as
   a noise multiplier σ; we do not compute a formal (ε, δ) budget.
5. **Poisoning**: random-update attackers make plain FedAvg collapse to 2.8% (worse than guessing), and the
   coordinate-wise **median completely neutralises them (94.1%)**. Label flipping by 30% of vehicles is subtler:
   it costs FedAvg ~4 points, and median / trimmed mean do **not** help here (they also throw away honest
   information when the data is IID). Robust aggregation defends against outliers, not against plausible-looking lies.
6. **Blockchain**: modifying any past round is detected (`block 3: content was modified`). Recomputing that
   block's hash is also detected (invalid proof-of-work / broken link to the next block), so rewriting history
   requires re-mining every following block *and* winning the RSU validators' vote.

**Limitations (worth saying in the presentation)**: everything is simulated in one process (no real network or
vehicles); the PoW chain is a teaching-scale ledger, not Ethereum/Hyperledger; DP has no formal ε accounting;
one seed per experiment, so differences under ~0.5 point are within noise.
