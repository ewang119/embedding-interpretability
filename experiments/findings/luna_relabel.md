# Probe vs bag-of-words: significance, and a GPT-6 Luna relabel

Paired across anchors (each anchor gives one probe score and one bag-of-words score on the same test split). Paired t-test plus a Wilcoxon signed-rank test, since 40 differences need not be normal. CI is the 95% t-interval for the mean difference (probe minus bag-of-words).

| labels | metric | n_anchors | mean_probe | mean_bow | mean_diff | ci95_low | ci95_high | t | p_ttest | p_wilcoxon | probe_wins | bow_wins |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gpt-5-mini (current labels) | avg_precision | 40 | 0.677 | 0.555 | 0.122 | 0.09 | 0.154 | 7.7 | 2.4e-09 | 2.7e-09 | 37 | 3 |
| gpt-5-mini (current labels) | f1 | 40 | 0.559 | 0.487 | 0.072 | 0.031 | 0.113 | 3.53 | 0.0011 | 0.00081 | 31 | 8 |
| gpt-6-luna | avg_precision | 37 | 0.596 | 0.467 | 0.128 | 0.092 | 0.165 | 7.07 | 2.6e-08 | 3.8e-07 | 34 | 3 |
| gpt-6-luna | f1 | 37 | 0.463 | 0.374 | 0.09 | 0.047 | 0.133 | 4.22 | 0.00016 | 0.00018 | 29 | 7 |

The gpt-5-mini rows retrain the probe and baseline on the current labels (`wwii_per_anchor_current.csv`). The committed `wwii_per_anchor.csv` predates the Dec 9 relabel of A31-A40, so its numbers for those ten anchors are out of date; A01-A30 match.

## Relabel with GPT-6 Luna

All 10698 passages relabeled with `gpt-6-luna` using the same prompt, schema and 40 definitions as the original gpt-5-mini run (wwii_corpus/label_api.py, prompt version 5, reasoning effort low). Embeddings and the source-grouped split are unchanged. Labeling cost $0.36.

Median Cohen's kappa between the two labelers: 0.693 (range 0.171 to 0.874). Agreement is not accuracy: neither label set is human-verified.

Lowest-agreement anchors:

| index | positives_gpt5mini | positives_luna | both_positive | percent_agree | cohen_kappa |
|---|---|---|---|---|---|
| eastern_front_attrition_logistics | 195 | 23 | 19 | 98.32 | 0.171 |
| allied_coalition_diplomacy | 271 | 295 | 126 | 97.06 | 0.43 |
| japanese_expansionism | 274 | 118 | 100 | 98.21 | 0.503 |
| mobilization_industry | 165 | 105 | 69 | 98.77 | 0.505 |
| aircraft_shipbuilding_output | 112 | 63 | 45 | 99.21 | 0.511 |
| nazi_soviet_pact_fallout | 106 | 47 | 40 | 99.32 | 0.52 |
| stalin_purges_red_army | 98 | 35 | 35 | 99.41 | 0.524 |
| oil_fuel_constraints | 77 | 40 | 31 | 99.49 | 0.528 |
| siege_encirclement_warfare | 136 | 184 | 88 | 98.65 | 0.543 |
| civilian_bombing_sheltering | 139 | 76 | 61 | 99.13 | 0.563 |

Per-anchor results with Luna labels: `luna_per_anchor.csv`. Full agreement table: `luna_label_agreement.csv`.
