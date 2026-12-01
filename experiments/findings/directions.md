# Anchors as directions

**Each anchor lives in a small space of roughly 10 to 30 directions, not in
individual positions and not in a single direction.** The rotation control
(`wwii_first_run.md`) showed raw positions are not special for
`text-embedding-3-small`. This follows up on what does carry the anchors.

Data and split as in `wwii_first_run.md` (10,698 passages, 40 anchors, AI-draft
labels, source-grouped split). Run: `python -m experiments.directions`
(`--only removal|similarity|pca` runs one part).

## 1. Removing an anchor's own directions

![direction removal](directions_removal.png)

Fit a probe for one anchor, project its weight direction out of every
embedding, refit, and repeat. Control: remove the same number of random
directions. Median over 40 anchors (`directions_removal.csv`):

| Directions removed | 0 | 1 | 2 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|
| Anchor's own directions | 0.64 | 0.63 | 0.56 | 0.45 | 0.31 | 0.18 |
| Random directions | 0.64 | 0.65 | 0.65 | 0.65 | 0.65 | 0.65 |

Chance is 0.02. Removing one direction barely matters: the refit probe finds
the anchor again in other directions. Each further removal takes more out,
and 20 removals cut the score by about three-quarters. Random removals do
nothing. Anchors with very distinctive content hold up longest (rationing
0.44, codebreaking 0.38 after 20 removals); oil and fuel constraints is gone
after 5 (0.08).

This part refits about 1,100 times, so it uses scikit-learn's logistic
regression with the probe's L2 strength (0.4 s per fit instead of ~40 s).
Starting scores (0.64) are close to the main probe's (0.69).

## 2. Principal components carry the anchors

Principal components of the training embeddings are the directions along
which passages vary most. A probe given only the first k of them, against k
random original positions (`directions_pca.csv`, median AP):

| k | 5 | 10 | 25 | 50 | 100 | 250 | 500 |
|---|---|---|---|---|---|---|---|
| First k principal components | 0.19 | 0.41 | 0.59 | 0.65 | 0.67 | 0.69 | 0.68 |
| k random positions (mean of 5) | 0.05 | 0.08 | 0.22 | 0.36 | 0.50 | 0.62 | 0.68 |

50 principal components give 94% of the full-embedding score (0.69); 50
random positions give 53%. So there is a meaningful basis for this model;
it just is not the raw positions.

## 3. Which anchors point the same way

Cosine similarity between the 40 probe directions (`directions_similarity.csv`,
heatmap `directions_similarity.png`). Nearly all pairs are close to 0 (mean
-0.01, range -0.18 to 0.19): each anchor gets its own direction.

- Most aligned: Normandy and espionage/deception (0.19, the D-Day deception
  plan), POW treatment and forced labor (0.08), occupation reprisals and
  collaboration/resistance (0.08).
- Most opposed: Pacific amphibious campaigns vs Atlantic convoy warfare
  (-0.18), atomic bomb development vs radar (-0.12) and V-weapons (-0.11).
  These are neighbouring topics the probe has to tell apart.
- Shared labels do not explain the directions: anchors rarely label the same
  passage here (Jaccard at most 0.13), and the rank correlation between
  label overlap and direction similarity is weak (Spearman 0.11).

## What this means for us

1. The paper's claim becomes: each anchor corresponds to a small subspace
   (tens of directions) of the embedding, concentrated in its main
   principal components, rather than to particular dimensions.
2. "How many directions until the anchor is gone" is a per-anchor number we
   can report next to the probe score.
3. All labels are AI drafts; rerun after the test labels are checked.
