# First run on the WWII data

**The embeddings carry the anchors, but not in particular positions.** On
2,247 held-out test passages the probe beats bag-of-words on 35 of 40
anchors (mean average precision 0.67 vs 0.55; chance 0.02). But a randomly
rotated copy of the embeddings gives the same concentration, stability and
ablation results as the original axes, so no individual dimension is
special for this model. Anchors should be described as directions.

![probe vs bag-of-words](wwii_probe_vs_bow.png)

## Setup

- Data: `data/updated_chunks/training` (Eric's export, Nov 27): 10,698
  passages, 40 anchors, 77 to 640 yes-labels each, OpenAI
  `text-embedding-3-small` (1,536 dimensions).
- Split as given in `meta.csv`: 7,228 train, 1,223 val, 2,247 test passages,
  each of 300 sources in one split only.
- Labels are AI drafts (`gpt-5-mini`, cross-checked by a second model,
  which disagreed on 4,644 passages). No human review yet, and A31 to A40
  use provisional definitions. Treat these as exploratory numbers.
- Run: `python -m experiments.wwii_run` (probe with frozen ablation and 10
  random draws; bag-of-words on the same split; rotation control with
  retrained ablation at k = 10, 50 and 5 random draws). Raw outputs go to
  `experiments/data/wwii/`.

## Probe vs bag-of-words

| | Probe | Bag-of-words |
|---|---|---|
| Mean average precision | 0.67 | 0.55 |
| Mean F1 (val-tuned cutoff) | 0.55 | 0.48 |
| Overall (micro) F1 | 0.45 | 0.37 |
| Anchors won | 35 | 3 (2 ties) |

Chance average precision 0.02; shuffled-label control 0.03.

- Strongest: Japanese American internment, V-weapons, codebreaking,
  rationing (0.95 to 0.96).
- Weakest: occupation reprisals (0.31), Axis exploitation of occupied
  economies (0.37), industrial mobilization (0.42).
- Bag-of-words wins: Atlantic convoy warfare, Axis exploitation of occupied
  economies, Munich Agreement. Convoy warfare and Munich have very
  distinctive keywords (U-boat, convoy, Sudeten).
- Biggest probe gains: Stalin's purges (+0.42), Hitler's interference in
  command (+0.25), Churchill's rhetoric (+0.29), industrial mobilization
  (+0.23). These are about ideas more than keywords.

Per-anchor table: `wwii_per_anchor.csv`.

## Positions

| | Result | For comparison |
|---|---|---|
| Weight share in an anchor's top 10 of 1,536 positions | 0.06 | even spread: 0.007 |
| Top-10 overlap across 3 retrains | 0.25 | random lists: 0.003 |
| Score drop, top 100 positions removed (frozen probe) | 0.030 | 100 random: 0.005 |

## Rotation control (`wwii_rotation.csv`)

| | Original axes | Rotated axes | Ratio |
|---|---|---|---|
| Median average precision | 0.689 | 0.680 | 1.01 |
| Weight share in top 10 | 0.060 | 0.058 | 1.03 |
| Top-10 overlap across retrains | 0.253 | 0.256 | 0.99 |
| Score drop, top 10 removed (retrained) | 0.048 | 0.045 | 1.07 |
| Score drop, top 50 removed (retrained) | 0.047 | 0.038 | 1.24 |

On Reuters stand-in embeddings the same test gave ratios of 3 to 5. Here
they are about 1: whatever the probe finds in the original positions, it
finds just as well in an arbitrary rotation of them.

## What this means for us

1. The headline claim holds: the embedding knows more about these anchors
   than word counts do, especially for conceptual anchors.
2. "Anchor X lives in dimensions 12, 40, 301" is not a finding for this
   model. Frame anchors as directions in the embedding space;
   `experiments/directions.py` follows this up.
3. Every number here is measured against AI-draft labels. Checking the
   1,936 yes-labels in the test set is the most valuable review left.
