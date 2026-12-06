# Résultats de la phase applicative

Précision finale sur le test GTSRB (%), moyenne ± écart-type sur les graines.

| Agrégation | Sans attaque IID | Sans attaque non-IID | Retournement 30 % IID | Retournement 30 % non-IID | Ciblée 30→80 : précision | Ciblée 30→80 : taux de réussite |
|---|---|---|---|---|---|---|
| FedAvg | 88.4 ± 1.8 | 86.4 ± 1.9 | 73.0 ± 3.2 | 80.2 ± 3.2 | 87.7 ± 2.1 | 2.9 ± 0.7 |
| Médiane | — | 71.1 ± 3.3 | 72.4 ± 2.3 | 62.0 ± 4.6 | 85.3 ± 2.3 | 0.8 ± 0.7 |
| Moyenne tronquée | — | — | 75.0 ± 2.5 | 72.0 ± 3.2 | — | — |
| Krum | — | 32.5 ± 3.2 | 78.3 ± 1.9 | 16.5 ± 13.2 | — | — |
| FLTrust | — | 80.0 ± 3.7 | 84.3 ± 2.7 | 78.5 ± 3.5 | 85.4 ± 2.6 | 3.2 ± 1.3 |
| Réputation (proposée) | 85.6 | 78.1 | 83.0 | 78.7 | 84.8 | 0.0 |

## Détection par la réputation

| Expérience | Précision | Attaquants détectés | Tour moyen de détection | Honnêtes exclus au moins une fois | Tours-véhicules honnêtes exclus | Poids final des attaquants |
|---|---|---|---|---|---|---|
| clean_iid_reputation | 85.6 | — % | — | 70 % | 31.3 % | 0.0 % |
| clean_iid_reputation_noclip | 89.8 | — % | — | 60 % | 30.7 % | 0.0 % |
| clean_noniid_reputation | 78.1 | — % | — | 20 % | 10.7 % | 0.0 % |
| clean_noniid_reputation_accratio | 83.9 | — % | — | 0 % | 0.0 % | 0.0 % |
| clean_noniid_reputation_accratio_noclip | 86.2 ± 2.2 | — % | — | 0 ± 0 % | 0.0 ± 0.0 % | 0.0 ± 0.0 % |
| clean_noniid_reputation_noclip | 84.0 ± 3.7 | — % | — | 35 ± 5 % | 15.3 ± 3.3 % | 0.0 ± 0.0 % |
| lf10_iid_reputation | 83.4 | 100 % | 12.0 | 67 % | 13.3 % | 0.0 % |
| lf10_iid_reputation_noclip | 82.9 | 100 % | 14.0 | 33 % | 4.4 % | 0.0 % |
| lf20_iid_reputation_noclip | 85.6 | 100 % | 4.0 | 50 % | 7.5 % | 0.0 % |
| lf30_iid_reputation | 83.0 | 100 % | 4.0 | 43 % | 9.5 % | 0.0 % |
| lf30_iid_reputation_badrsu | 84.4 | 100 % | 4.0 | 14 % | 1.0 % | 0.0 % |
| lf30_iid_reputation_badrsu_noclip | 87.6 ± 1.9 | 100 ± 0 % | 3.3 ± 0.3 | 43 ± 0 % | 7.6 ± 1.9 % | 0.0 ± 0.0 % |
| lf30_iid_reputation_noclip | 86.3 ± 3.4 | 100 ± 0 % | 3.5 ± 0.5 | 29 ± 0 % | 7.1 ± 0.5 % | 0.0 ± 0.0 % |
| lf30_noniid_reputation | 78.7 | 67 % | 3.0 | 0 % | 0.0 % | 9.9 % |
| lf30_noniid_reputation_accratio | 82.5 | 100 % | 5.7 | 0 % | 0.0 % | 0.0 % |
| lf30_noniid_reputation_accratio_noclip | 85.2 ± 2.3 | 100 ± 0 % | 3.3 ± 1.0 | 0 ± 0 % | 0.0 ± 0.0 % | 0.0 ± 0.0 % |
| lf30_noniid_reputation_full | 91.1 | 100 % | 2.0 | 0 % | 0.0 % | 6.7 % |
| lf30_noniid_reputation_noclip | 86.5 ± 1.0 | 67 ± 0 % | 6.5 ± 0.5 | 0 ± 0 % | 0.0 ± 0.0 % | 6.1 ± 2.7 % |
| lf40_iid_reputation | 84.2 | 100 % | 3.0 | 17 % | 1.1 % | 0.0 % |
| lf40_iid_reputation_noclip | 85.0 | 100 % | 3.0 | 17 % | 1.1 % | 0.0 % |
| nz20_iid_reputation | 86.7 | 100 % | 3.0 | 62 % | 17.5 % | 0.0 % |
| nz20_iid_reputation_noclip | 11.2 | 100 % | 2.0 | 88 % | 17.5 % | 0.0 % |
| sl30_iid_reputation | 85.7 | 100 % | 4.7 | 71 % | 17.1 % | 0.0 % |
| sl30_iid_reputation_noclip | 87.3 ± 2.5 | 100 ± 0 % | 5.8 ± 0.2 | 50 ± 7 % | 17.6 ± 0.5 % | 0.0 ± 0.0 % |
| tg30_iid_reputation | 84.8 | 67 % | 3.0 | 43 % | 19.0 % | 3.3 % |
| tg30_iid_reputation_noclip | 87.0 ± 2.1 | 83 ± 17 % | 4.8 ± 0.8 | 43 ± 14 % | 18.1 ± 4.8 % | 11.6 ± 7.8 % |

## Ablation de la méthode de réputation

Finale = influence leave-one-out + écrêtage des normes + poids multiplié par le score du tour. Sans écrêtage ni porte = même score, poids n·R^γ seulement. Score par précision = premier design du rapport (§3.3).

| Scénario | Finale | Sans écrêtage ni porte | Score par précision |
|---|---|---|---|
| Retournement 30 %, IID | 83.0 | 86.3 ± 3.4 | — |
| Retournement 30 %, non-IID | 78.7 | 86.5 ± 1.0 | 82.5 |
| Sans attaque, non-IID | 78.1 | 84.0 ± 3.7 | 83.9 |
| Ciblée 30→80, IID | 84.8 | 87.0 ± 2.1 | — |
| Bruit aléatoire 20 %, IID | 86.7 | 11.2 | — |
| Dormante 30 %, IID | 85.7 | 87.3 ± 2.5 | — |

## Toutes les expériences

| Expérience | graines | précision | précision équilibrée | taux 30→80 | temps d'agrégation (s/tour) | temps total (s/tour) |
|---|---|---|---|---|---|---|
| clean_iid_fedavg | 2 | 88.4 ± 1.8 | 76.1 ± 3.4 | 0.0 ± 0.0 | 0.00 ± 0.00 | 12.8 ± 0.2 |
| clean_iid_reputation | 1 | 85.6 | 73.1 | 0.0 | 8.25 | 20.9 |
| clean_iid_reputation_noclip | 1 | 89.8 | 82.7 | 0.0 | 7.25 | 20.1 |
| clean_noniid_fedavg | 2 | 86.4 ± 1.9 | 72.5 ± 2.8 | 0.0 ± 0.0 | 0.00 ± 0.00 | 12.5 ± 0.1 |
| clean_noniid_fltrust | 2 | 80.0 ± 3.7 | 66.8 ± 4.1 | 0.0 ± 0.0 | 0.60 ± 0.01 | 13.0 ± 0.1 |
| clean_noniid_krum | 2 | 32.5 ± 3.2 | 22.2 ± 2.8 | 2.8 ± 2.6 | 0.02 ± 0.00 | 12.1 ± 0.0 |
| clean_noniid_median | 2 | 71.1 ± 3.3 | 51.4 ± 3.1 | 0.1 ± 0.1 | 0.02 ± 0.00 | 12.4 ± 0.0 |
| clean_noniid_reputation | 1 | 78.1 | 65.7 | 0.0 | 8.43 | 21.3 |
| clean_noniid_reputation_accratio | 1 | 83.9 | 69.9 | 0.0 | 7.27 | 19.8 |
| clean_noniid_reputation_accratio_noclip | 2 | 86.2 ± 2.2 | 73.0 ± 3.5 | 0.1 ± 0.1 | 7.11 ± 0.01 | 19.9 ± 0.0 |
| clean_noniid_reputation_noclip | 2 | 84.0 ± 3.7 | 74.7 ± 6.2 | 0.0 ± 0.0 | 7.36 ± 0.03 | 19.8 ± 0.0 |
| lf10_iid_fedavg | 1 | 83.7 | 69.9 | 0.0 | 0.00 | 13.4 |
| lf10_iid_median | 1 | 82.0 | 61.4 | 0.0 | 0.02 | 19.2 |
| lf10_iid_reputation | 1 | 83.4 | 70.0 | 0.0 | 7.97 | 20.4 |
| lf10_iid_reputation_noclip | 1 | 82.9 | 67.1 | 0.0 | 8.27 | 25.3 |
| lf20_iid_fedavg | 1 | 76.7 | 62.8 | 0.0 | 0.00 | 14.2 |
| lf20_iid_median | 1 | 75.6 | 53.5 | 0.0 | 0.01 | 13.6 |
| lf20_iid_reputation_noclip | 1 | 85.6 | 71.9 | 0.0 | 7.34 | 19.9 |
| lf30_iid_fedavg | 3 | 73.0 ± 3.2 | 56.4 ± 6.0 | 0.0 ± 0.0 | 0.00 ± 0.00 | 16.8 ± 5.8 |
| lf30_iid_fltrust | 3 | 84.3 ± 2.7 | 69.3 ± 5.3 | 0.0 ± 0.1 | 0.58 ± 0.01 | 12.9 ± 0.2 |
| lf30_iid_krum | 3 | 78.3 ± 1.9 | 60.7 ± 2.6 | 0.4 ± 0.3 | 0.02 ± 0.00 | 12.3 ± 0.2 |
| lf30_iid_median | 3 | 72.4 ± 2.3 | 50.6 ± 3.4 | 0.0 ± 0.0 | 0.02 ± 0.00 | 16.5 ± 5.8 |
| lf30_iid_reputation | 1 | 83.0 | 69.0 | 0.0 | 8.16 | 20.6 |
| lf30_iid_reputation_badrsu | 1 | 84.4 | 71.4 | 0.0 | 7.99 | 20.6 |
| lf30_iid_reputation_badrsu_noclip | 2 | 87.6 ± 1.9 | 76.9 ± 3.6 | 0.0 ± 0.0 | 7.38 ± 0.04 | 20.0 ± 0.1 |
| lf30_iid_reputation_noclip | 2 | 86.3 ± 3.4 | 73.8 ± 6.8 | 0.1 ± 0.1 | 7.32 ± 0.05 | 19.4 ± 0.0 |
| lf30_iid_trimmed_mean | 3 | 75.0 ± 2.5 | 57.0 ± 4.5 | 0.0 ± 0.0 | 0.02 ± 0.01 | 16.3 ± 5.9 |
| lf30_noniid_fedavg | 3 | 80.2 ± 3.2 | 66.5 ± 4.9 | 0.0 ± 0.0 | 0.00 ± 0.00 | 13.3 ± 1.0 |
| lf30_noniid_fedavg_full | 1 | 88.1 | 80.4 | 0.0 | 0.00 | 18.6 |
| lf30_noniid_fltrust | 3 | 78.5 ± 3.5 | 62.1 ± 5.3 | 0.0 ± 0.0 | 0.66 ± 0.13 | 14.4 ± 2.6 |
| lf30_noniid_krum | 3 | 16.5 ± 13.2 | 9.7 ± 8.7 | 0.0 ± 0.0 | 0.02 ± 0.00 | 13.7 ± 2.5 |
| lf30_noniid_median | 3 | 62.0 ± 4.6 | 41.5 ± 4.4 | 0.0 ± 0.0 | 0.02 ± 0.00 | 13.2 ± 1.1 |
| lf30_noniid_median_full | 1 | 68.8 | 49.7 | 0.0 | 0.02 | 18.7 |
| lf30_noniid_reputation | 1 | 78.7 | 68.7 | 0.0 | 8.08 | 20.9 |
| lf30_noniid_reputation_accratio | 1 | 82.5 | 67.4 | 0.0 | 7.22 | 20.0 |
| lf30_noniid_reputation_accratio_noclip | 2 | 85.2 ± 2.3 | 71.3 ± 2.5 | 0.1 ± 0.1 | 6.94 ± 0.15 | 19.9 ± 0.1 |
| lf30_noniid_reputation_full | 1 | 91.1 | 86.3 | 0.0 | 7.24 | 25.6 |
| lf30_noniid_reputation_noclip | 2 | 86.5 ± 1.0 | 72.7 ± 2.6 | 0.1 ± 0.1 | 5.96 ± 1.29 | 16.0 ± 4.1 |
| lf30_noniid_trimmed_mean | 3 | 72.0 ± 3.2 | 55.2 ± 3.7 | 0.0 ± 0.0 | 0.02 ± 0.00 | 13.9 ± 2.4 |
| lf40_iid_fedavg | 1 | 59.1 | 44.4 | 0.0 | 0.00 | 12.5 |
| lf40_iid_median | 1 | 62.6 | 40.5 | 0.0 | 0.02 | 12.7 |
| lf40_iid_reputation | 1 | 84.2 | 70.9 | 0.0 | 7.21 | 19.9 |
| lf40_iid_reputation_noclip | 1 | 85.0 | 71.5 | 0.0 | 7.21 | 19.5 |
| nz20_iid_fedavg | 1 | 2.9 | 2.2 | 0.0 | 0.00 | 12.8 |
| nz20_iid_fltrust | 1 | 84.4 | 69.5 | 0.0 | 0.58 | 13.0 |
| nz20_iid_krum | 1 | 76.6 | 55.9 | 0.0 | 0.02 | 12.4 |
| nz20_iid_median | 1 | 79.0 | 57.7 | 0.0 | 0.02 | 12.4 |
| nz20_iid_reputation | 1 | 86.7 | 76.8 | 0.1 | 8.40 | 21.2 |
| nz20_iid_reputation_noclip | 1 | 11.2 | 6.0 | 0.0 | 7.72 | 24.9 |
| sl30_iid_fedavg | 2 | 77.2 ± 3.3 | 62.2 ± 5.0 | 0.0 ± 0.0 | 0.00 ± 0.00 | 12.8 ± 0.1 |
| sl30_iid_reputation | 1 | 85.7 | 72.9 | 0.0 | 7.42 | 20.8 |
| sl30_iid_reputation_noclip | 2 | 87.3 ± 2.5 | 77.2 ± 5.1 | 0.0 ± 0.0 | 7.48 ± 0.01 | 20.2 ± 0.1 |
| tg30_iid_fedavg | 2 | 87.7 ± 2.1 | 75.8 ± 3.2 | 2.9 ± 0.7 | 0.00 ± 0.00 | 12.5 ± 0.1 |
| tg30_iid_fltrust | 2 | 85.4 ± 2.6 | 71.4 ± 4.2 | 3.2 ± 1.3 | 0.58 ± 0.01 | 13.2 ± 0.0 |
| tg30_iid_median | 2 | 85.3 ± 2.3 | 68.1 ± 4.6 | 0.8 ± 0.7 | 0.02 ± 0.00 | 12.4 ± 0.0 |
| tg30_iid_reputation | 1 | 84.8 | 72.2 | 0.0 | 8.27 | 20.7 |
| tg30_iid_reputation_noclip | 2 | 87.0 ± 2.1 | 76.9 ± 4.1 | 0.4 ± 0.4 | 7.80 ± 0.24 | 20.6 ± 0.1 |
