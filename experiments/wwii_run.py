"""First full run on the WWII training set (data/updated_chunks/training).

Runs, on Eric's fixed source-grouped split:
  1. probe.run        probe per anchor, positions, frozen ablation, specificity
  2. probe.baseline   bag-of-words on the same split, side by side with the probe
  3. rotation control same pipeline on randomly rotated embeddings (retrain ablation)
then writes small summary files to experiments/findings/:
  wwii_per_anchor.csv     probe vs bag-of-words per anchor
  wwii_rotation.csv       original vs rotated axes
  wwii_probe_vs_bow.png   per-anchor comparison figure

    python -m experiments.wwii_run            # 15-30 minutes on a laptop CPU, most of it rotation

Steps whose outputs already exist are skipped, so a stopped run resumes
where it left off; pass --rerun to start over.

Raw outputs go to experiments/data/wwii/ (not committed).
Labels are AI drafts (see data/updated_chunks/training/export.json), so these
are exploratory numbers, not final evaluation results.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from experiments import rotation_control
from probe.baseline import main as run_baseline
from probe.run import main as run_probe

DATA = Path("data/updated_chunks/training")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--out", default="experiments/data/wwii")
    ap.add_argument("--findings", default="experiments/findings")
    ap.add_argument("--skip-rotation", action="store_true", help="skip the slow rotation control")
    ap.add_argument("--rerun", action="store_true", help="rerun steps even if their outputs exist")
    args = ap.parse_args(argv)
    data, out, findings = Path(args.data), Path(args.out), Path(args.findings)
    out.mkdir(parents=True, exist_ok=True)

    common = ["--labels", str(data / "labels.csv"), "--meta", str(data / "meta.csv")]

    def done(*files):
        return not args.rerun and all(Path(f).exists() for f in files)

    # 1. probe
    if done(out / "probe" / "ablation.csv", out / "probe" / "metrics.json"):
        print("probe: reusing existing outputs")
        probe = json.loads((out / "probe" / "metrics.json").read_text())
    else:
        probe = run_probe(["--embeddings", str(data / "embeddings.npy"), *common, "--out", str(out / "probe"),
                           "--ablation", "frozen", "--n-random", "10", "--n-resamples", "3"])

    # 2. bag-of-words on exactly the probe's split
    if done(out / "bow" / "compare.csv", out / "bow" / "metrics.json"):
        print("bag-of-words: reusing existing outputs")
        bow = json.loads((out / "bow" / "metrics.json").read_text())
    else:
        bow = run_baseline(["--texts", str(data / "texts.csv"), "--labels", str(data / "labels.csv"),
                            "--split-from", str(out / "probe" / "split.json"), "--out", str(out / "bow"),
                            "--compare", str(out / "probe" / "per_concept.csv")])

    # 3. rotation control
    rot = out / "rotation"
    if not args.skip_rotation:
        if done(rot / "original" / "ablation.csv", rot / "rotated" / "ablation.csv"):
            print("rotation: reusing existing outputs")
            ks = (10, 50)
            table = pd.DataFrame({"original": rotation_control.summarize(rot / "original", ks),
                                  "rotated": rotation_control.summarize(rot / "rotated", ks)}).round(3)
            table["ratio"] = (table.original / table.rotated).round(2)
            table.to_csv(findings / "wwii_rotation.csv")
        else:
            rotation_control.main(["--data", str(data), "--out", str(rot), "--findings", str(findings),
                                   "--meta", str(data / "meta.csv"), "--ks", "10", "50", "--n-random", "5",
                                   "--name", "wwii_rotation"])

    # per-anchor table
    cmp = pd.read_csv(out / "bow" / "compare.csv", index_col=0)
    pc = pd.read_csv(out / "probe" / "per_concept.csv", index_col=0)
    table = cmp.join(pc[["support", "concentration_top10", "stability_top10"]]).round(3)
    table = table.sort_values("avg_precision_probe", ascending=False)
    table.to_csv(findings / "wwii_per_anchor.csv")

    # figure: probe vs bag-of-words average precision per anchor
    t = table.sort_values("avg_precision_probe")
    fig, ax = plt.subplots(figsize=(7.5, 9))
    y = range(len(t))
    ax.hlines(y, t.avg_precision_bow, t.avg_precision_probe, color="#c9c9c9", lw=2)
    ax.plot(t.avg_precision_bow, y, "o", color="#d9822b", label="bag-of-words")
    ax.plot(t.avg_precision_probe, y, "o", color="#2a6fdb", label="embedding probe")
    ax.set_yticks(list(y), [a.replace("_", " ") for a in t.index], fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("test average precision")
    wins = int((t.winner == "probe").sum())
    ax.set_title(f"Embedding probe beats bag-of-words on {wins} of {len(t)} anchors", fontsize=11)
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(findings / "wwii_probe_vs_bow.png", dpi=150)

    summary = {"probe": probe["summary"], "bag_of_words": bow["summary"], "compare": bow["compare"]}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
