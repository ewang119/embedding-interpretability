"""Anchors as directions, not positions.

The rotation control on the WWII embeddings came out even (ratio ~1.0): an
arbitrary rotation of the 1,536 axes gives the same concentration, stability
and ablation as the original axes, so individual positions are not special
for this model. This script asks the questions that still make sense:

1. How many directions hold an anchor?
   Fit a probe for one anchor, remove its weight direction from every
   embedding (project it out), refit, and repeat. (This part uses
   scikit-learn's logistic regression with the probe's L2 strength, because
   it needs ~1,000 refits.) If one removal sends the
   anchor to chance, it lives in one direction; if the probe keeps recovering,
   the information is spread over many. Control: remove the same number of
   random directions.

2. Do related anchors point the same way?
   Cosine similarity between the 40 probe directions, compared with how
   often the anchors label the same passages.

3. Is there a meaningful basis after all?
   Rotate to the principal components of the training embeddings (ordered by
   variance) and ask how many leading components the probe needs, compared
   with the same number of random original positions.

    python -m experiments.directions                     # all three parts
    python -m experiments.directions --only removal      # just one part (removal is the slow one)

Writes to experiments/findings/: directions_removal.csv, directions_similarity.csv,
directions_pca.csv, directions_removal.png, directions_similarity.png.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from probe.data import Standardizer, load, split_from_meta
from probe.evaluate import average_precision
from probe.train import TrainConfig, predict_proba, train_probe, tune_regularization

DATA = Path("data/updated_chunks/training")


def unit(v: np.ndarray) -> np.ndarray:
    return v / max(np.linalg.norm(v), 1e-12)


def project_out(Z: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Remove the span of `directions` (rows, orthonormal) from every row of Z."""
    if len(directions) == 0:
        return Z
    return (Z - (Z @ directions.T) @ directions).astype(np.float32)


def orthonormal_add(basis: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Add v to an orthonormal basis (Gram-Schmidt)."""
    v = v - (basis.T @ (basis @ v) if len(basis) else 0)
    return np.vstack([basis, unit(v)[None, :]]) if len(basis) else unit(v)[None, :]


def fit_one(Ztr, ytr, Zte, yte, C):
    """One anchor, one fit. Uses scikit-learn's logistic regression: the same model as the
    probe (one weight per position, class-balanced, L2), but a fit takes ~0.4 s instead of
    ~40 s, which makes hundreds of refits affordable on a laptop."""
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=500).fit(Ztr, ytr)
    ap = average_precision(m.predict_proba(Zte)[:, 1:], yte[:, None])[0]
    return m.coef_[0], float(ap)


def direction_removal(S, concepts, cfg, steps, rng):
    """AP after iteratively removing an anchor's own probe direction, vs random directions.

    Own: fit, remove that weight direction from every embedding, refit, repeat.
    Random: remove the same number of random orthonormal directions, refit.
    """
    Ztr, Ytr, _, _, Zte, Yte = S
    n, d = Ztr.shape
    C = 1.0 / (2 * cfg.l2 * n) if cfg.l2 > 0 else 1.0   # same L2 strength as the probe
    R = np.linalg.qr(rng.normal(size=(d, max(steps))))[0].T.astype(np.float32)
    rows = []
    for c, name in enumerate(concepts):
        basis = np.zeros((0, d), dtype=np.float32)
        own = {}
        for k in range(max(steps) + 1):
            w, ap = fit_one(project_out(Ztr, basis), Ytr[:, c], project_out(Zte, basis), Yte[:, c], C)
            if k in steps:
                own[k] = ap
            basis = orthonormal_add(basis, w.astype(np.float32))
        for k in steps:
            _, rand_ap = fit_one(project_out(Ztr, R[:k]), Ytr[:, c], project_out(Zte, R[:k]), Yte[:, c], C)
            rows.append({"anchor": name, "removed": k, "kind": "own direction", "avg_precision": own[k]})
            rows.append({"anchor": name, "removed": k, "kind": "random directions", "avg_precision": rand_ap})
        print(f"{name:45s} " + " ".join(f"{own[k]:.2f}" for k in steps), flush=True)
    return pd.DataFrame(rows)


def similarity(S, concepts, cfg):
    Ztr, Ytr, Zva, Yva, _, _ = S
    m, _ = train_probe(Ztr, Ytr, Zva, Yva, cfg)
    W = m.weight_matrix()
    U = W / np.linalg.norm(W, axis=1, keepdims=True)
    cos = U @ U.T
    Y = Ytr > 0
    both = Y.T.astype(int) @ Y.astype(int)
    either = Y.sum(0)[:, None] + Y.sum(0)[None, :] - both
    jac = both / np.maximum(either, 1)
    iu = np.triu_indices(len(concepts), 1)
    pairs = pd.DataFrame({"anchor_a": np.array(concepts)[iu[0]], "anchor_b": np.array(concepts)[iu[1]],
                          "direction_cosine": cos[iu], "label_jaccard": jac[iu]})
    return cos, pairs


def pca_check(S, cfg, ks, rng, n_random=5):
    """AP using only the first k principal components vs k random original positions."""
    Ztr, Ytr, Zva, Yva, Zte, Yte = S
    _, _, Vt = np.linalg.svd(Ztr - Ztr.mean(0), full_matrices=False)
    P = lambda Z: (Z @ Vt.T).astype(np.float32)
    Ptr, Pva, Pte = P(Ztr), P(Zva), P(Zte)
    rows = []
    for k in ks:
        m, _ = train_probe(Ptr[:, :k], Ytr, Pva[:, :k], Yva, cfg)
        pc = float(np.nanmedian(average_precision(predict_proba(m, Pte[:, :k]), Yte)))
        rand = []
        for r in range(n_random):
            idx = rng.choice(Ztr.shape[1], size=k, replace=False)
            m, _ = train_probe(Ztr[:, idx], Ytr, Zva[:, idx], Yva, cfg)
            rand.append(float(np.nanmedian(average_precision(predict_proba(m, Zte[:, idx]), Yte))))
        rows.append({"k": k, "first_k_principal_components": pc, "k_random_positions": float(np.mean(rand)),
                     "k_random_positions_std": float(np.std(rand))})
        print(f"k={k}: PCs {pc:.3f} vs random positions {np.mean(rand):.3f}", flush=True)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--findings", default="experiments/findings")
    ap.add_argument("--steps", type=int, nargs="+", default=(0, 1, 2, 5, 10, 20))
    ap.add_argument("--only", choices=("similarity", "pca", "removal"), nargs="+",
                    default=("similarity", "pca", "removal"), help="run only these parts")
    ap.add_argument("--pca-ks", type=int, nargs="+", default=(5, 10, 25, 50, 100, 250, 500))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    data, findings = Path(args.data), Path(args.findings)
    rng = np.random.default_rng(args.seed)

    d = load(data / "embeddings.npy", data / "labels.csv")
    (tr, va, te), mode = split_from_meta(pd.read_csv(data / "meta.csv"), d.ids, d.Y)
    Z = Standardizer.fit(d.X[tr]).transform(d.X)
    S = (Z[tr], d.Y[tr], Z[va], d.Y[va], Z[te], d.Y[te])
    cfg, _ = tune_regularization(Z[tr], d.Y[tr], Z[va], d.Y[va], TrainConfig(seed=args.seed))
    cfg = replace(cfg, max_epochs=1000, patience=50)
    print(f"{d.n} passages, d={d.d}, {d.n_concepts} anchors, split {mode}; l2={cfg.l2} l1={cfg.l1}", flush=True)

    summary = {}
    # 2. similarity (fast, first)
    if "similarity" in args.only:
        summary.update(run_similarity(S, d.concepts, cfg, findings))
    # 3. principal components vs random positions
    if "pca" in args.only:
        pca = pca_check(S, cfg, args.pca_ks, rng)
        pca.round(3).to_csv(findings / "directions_pca.csv", index=False)
        summary["pca"] = pca.round(3).to_dict("records")
    # 1. direction removal (slowest)
    if "removal" in args.only:
        summary.update(run_removal(S, d, te, cfg, sorted(args.steps), rng, findings))
    print(json.dumps(summary, indent=1, default=float))
    return summary


def run_similarity(S, concepts, cfg, findings):
    cos, pairs = similarity(S, concepts, cfg)
    pairs.sort_values("direction_cosine", ascending=False).round(3).to_csv(findings / "directions_similarity.csv",
                                                                             index=False)
    corr = float(pd.Series(pairs.direction_cosine).corr(pd.Series(pairs.label_jaccard), method="spearman"))
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(cos, cmap="RdBu_r", vmin=-0.2, vmax=0.2)
    ax.set_xticks(range(len(concepts)), [f"A{i + 1:02d}" for i in range(len(concepts))], fontsize=6, rotation=90)
    ax.set_yticks(range(len(concepts)), [c.replace("_", " ")[:34] for c in concepts], fontsize=6)
    ax.set_title("Cosine similarity between anchor directions", fontsize=11)
    fig.colorbar(im, ax=ax, shrink=0.7)
    fig.tight_layout()
    fig.savefig(findings / "directions_similarity.png", dpi=150)

    return {"similarity_spearman_cosine_vs_label_jaccard": corr,
            "top_similar_pairs": pairs.sort_values("direction_cosine", ascending=False).head(8).round(3).to_dict("records")}


def plot_removal(rem: pd.DataFrame, chance: float, path) -> pd.DataFrame:
    curve = rem.groupby(["kind", "removed"]).avg_precision.median().unstack(0)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(curve.index, curve["own direction"], "o-", color="#2a6fdb", label="remove the anchor's own directions")
    ax.plot(curve.index, curve["random directions"], "s--", color="#999999", label="remove random directions")
    ax.axhline(chance, ls=":", color="grey", lw=1)
    ax.text(curve.index.max(), chance + 0.015, "chance", color="grey", fontsize=9, ha="right")
    ax.set_xticks(list(curve.index))
    ax.set(xlabel="directions removed, then probe refit", ylabel="median test average precision", ylim=(0, 1))
    ax.set_title("An anchor fades only after 10-20 of its own directions are removed", fontsize=10.5)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return curve


def run_removal(S, d, te, cfg, steps, rng, findings):
    rem = direction_removal(S, d.concepts, cfg, steps, rng)
    rem.to_csv(findings / "directions_removal.csv", index=False)
    chance = float(np.median(d.Y[te].mean(0)))
    curve = plot_removal(rem, chance, findings / "directions_removal.png")
    return {"removal_median_ap": curve.round(3).to_dict(), "chance_ap": chance}


if __name__ == "__main__":
    main()
