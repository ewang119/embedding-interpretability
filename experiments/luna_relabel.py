"""Relabel the WWII passages with GPT-6 Luna, retrain the probes, and compare.

The TA suggested GPT-6 Luna as a cheaper, stronger labeler than the
gpt-5-mini labels in data/updated_chunks. Embeddings do not change, so only
the labels are redone. The prompt, schema and cost ledger come from
wwii_corpus/label_api.py unchanged; only the model is new.

Steps (run from the repo root; OPENAI_API_KEY must be set for labeling):

    python3 -m experiments.luna_relabel smoke     # 40 passages, checks the model works (~1 cent)
    python3 -m experiments.luna_relabel all       # label -> train -> report

or one step at a time: label, train, report. Labeling resumes from its
checkpoint, so rerun the same command if it stops (rate limits, network).
`report` needs no API key and also works for the old labels alone.

Outputs
  experiments/data/luna/            raw: ledger, Luna judgments, labels, probe/bow runs (not committed)
  experiments/findings/luna_per_anchor.csv        probe vs bag-of-words per anchor, Luna labels
  experiments/findings/luna_label_agreement.csv   gpt-5-mini vs Luna labels per anchor (Cohen's kappa)
  experiments/findings/probe_vs_bow_stats.csv     paired tests, old and Luna labels
  experiments/findings/luna_relabel.md            write-up
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np
import pandas as pd

MODEL = "gpt-6-luna"
RATES = {"input": 0.10, "cached_input": 0.01, "output": 0.50}  # USD per 1M tokens, Sept 2026 pricing

DATA = Path("data/updated_chunks")
TRAIN = DATA / "training"
OUT = Path("experiments/data/luna")
FINDINGS = Path("experiments/findings")
OLD_TABLE = FINDINGS / "wwii_per_anchor.csv"  # committed; predates the Dec 9 A31-A40 relabel
CURRENT_TABLE = OUT / "current_per_anchor.csv"  # current gpt-5-mini labels, retrained in this run


# ---------------------------------------------------------------- labeling

def _label_api():
    from wwii_corpus import label_api as L
    L.RATES.setdefault(MODEL, RATES)
    return L


def _anchors():
    return json.loads((DATA / "anchors.json").read_text())["anchors"]


def _passages():
    rows = []
    with open(DATA / "passages.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows.append({"chunk_id": r["chunk_id"], "chunk_text": r["chunk_text"]})
    return rows


def label(budget: float, workers: int, batch_size: int, limit: int | None = None) -> dict:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        sys.exit("OPENAI_API_KEY is not set. In this terminal run: export OPENAI_API_KEY=\"sk-...\"")
    L = _label_api()
    anchors = _anchors()
    anchors_hash = hashlib.sha256((DATA / "anchors.json").read_bytes()).hexdigest()
    rows = _passages()
    if limit:
        rows = rows[:limit]
    OUT.mkdir(parents=True, exist_ok=True)
    ledger = L.Ledger(OUT / "ledger.sqlite3", budget)
    keyof = lambda r: L.cache_key(r, anchors_hash, MODEL)
    missing = [r for r in rows if ledger.get(keyof(r)) is None]
    batches = [missing[i:i + batch_size] for i in range(0, len(missing), batch_size)]
    done_n, started, stopped = len(rows) - len(missing), time.time(), None
    print(f"{done_n}/{len(rows)} already labeled; {len(batches)} requests to go", flush=True)

    def process(batch):
        for attempt in range(2):  # one paid retry for a malformed response
            try:
                decisions, response_id = L.request_labels(key, batch, anchors, ledger, MODEL)
                break
            except ValueError:
                if attempt:
                    raise
        for row, d in zip(batch, decisions):
            ledger.put(keyof(row), row["chunk_id"], {
                "chunk_id": row["chunk_id"], "model": MODEL, "positive_codes": d["positive"],
                "uncertain_codes": d["uncertain"], "positive_evidence": d["evidence"],
                "usable": d["usable"], "quality_reason": d["reason"], "response_id": response_id})
        return len(batch)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        it = iter(batches)
        pending = {ex.submit(process, b) for b in (next(it, None) for _ in range(workers)) if b}
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in finished:
                try:
                    done_n += fut.result()
                except Exception as e:  # stop handing out work, let in-flight requests finish
                    stopped = stopped or f"{type(e).__name__}: {e}"
                if stopped is None and (b := next(it, None)):
                    pending.add(ex.submit(process, b))
            s = ledger.summary()
            print(f"  {done_n}/{len(rows)} labeled | ${s['accounted_usd']:.3f} of ${budget:.2f} "
                  f"| {time.time() - started:.0f}s" + (f" | stopping: {stopped}" if stopped else ""), flush=True)

    results = [ledger.get(keyof(r)) for r in rows]
    complete = all(results)
    if complete and not limit:
        with open(OUT / "luna_reviews.jsonl", "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"labeled": sum(r is not None for r in results), "of": len(rows), "complete": complete,
               "cost": ledger.summary(), "stopped_reason": stopped}
    print(json.dumps(summary, indent=1))
    if stopped:
        print("\nStopped early. Completed batches are saved; rerun the same command to resume.")
    return summary


def write_labels() -> Path:
    """Luna judgments -> labels.csv in the same row and column order as training/labels.csv."""
    old = pd.read_csv(TRAIN / "labels.csv")
    code_to_id = {a["code"]: a["id"] for a in _anchors()}
    judgments = {}
    with open(OUT / "luna_reviews.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            judgments[r["chunk_id"]] = r
    missing = [i for i in old.id if i not in judgments]
    if missing:
        sys.exit(f"{len(missing)} passages have no Luna label yet; run the label step again.")
    new = pd.DataFrame(0, index=old.index, columns=old.columns[1:])
    for row, pid in enumerate(old.id):
        for code in judgments[pid]["positive_codes"]:
            new.loc[row, code_to_id[code]] = 1
    new.insert(0, "id", old.id)
    path = OUT / "labels.csv"
    new.to_csv(path, index=False)
    unusable = sum(not judgments[i]["usable"] for i in old.id)
    print(f"wrote {path} ({len(new)} passages; Luna flagged {unusable} as unusable, kept them all "
          f"so rows stay aligned with the embeddings)")
    return path


# ---------------------------------------------------------------- training

def train(labels_path: Path, out: Path) -> pd.DataFrame:
    """Same settings as experiments/wwii_run.py, without the rotation control."""
    from probe.baseline import main as run_baseline
    from probe.run import main as run_probe

    common = ["--labels", str(labels_path), "--meta", str(TRAIN / "meta.csv")]
    run_probe(["--embeddings", str(TRAIN / "embeddings.npy"), *common, "--out", str(out / "probe"),
               "--ablation", "frozen", "--n-random", "10", "--n-resamples", "3"])
    run_baseline(["--texts", str(TRAIN / "texts.csv"), "--labels", str(labels_path),
                  "--split-from", str(out / "probe" / "split.json"), "--out", str(out / "bow"),
                  "--compare", str(out / "probe" / "per_concept.csv")])
    cmp = pd.read_csv(out / "bow" / "compare.csv", index_col=0)
    pc = pd.read_csv(out / "probe" / "per_concept.csv", index_col=0)
    table = cmp.join(pc[["support", "concentration_top10", "stability_top10"]]).round(3)
    return table.sort_values("avg_precision_probe", ascending=False)


# ---------------------------------------------------------------- report

def md_table(df: pd.DataFrame, index: bool = True) -> str:
    """Markdown table without the optional `tabulate` dependency."""
    if index:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def agreement(old_path: Path, new_path: Path) -> pd.DataFrame:
    from sklearn.metrics import cohen_kappa_score

    old, new = pd.read_csv(old_path), pd.read_csv(new_path)
    assert (old.id == new.id).all(), "row order differs between label files"
    rows = {}
    for a in old.columns[1:]:
        o, n = old[a].to_numpy(), new[a].to_numpy()
        rows[a] = {"positives_gpt5mini": int(o.sum()), "positives_luna": int(n.sum()),
                   "both_positive": int((o & n).sum()), "percent_agree": round(100 * float((o == n).mean()), 2),
                   "cohen_kappa": round(float(cohen_kappa_score(o, n)), 3)}
    return pd.DataFrame.from_dict(rows, orient="index").sort_values("cohen_kappa")


def paired_tests(table: pd.DataFrame, labels: str) -> list[dict]:
    """Probe vs bag-of-words across anchors, paired by anchor."""
    from scipy import stats

    out = []
    for metric in ("avg_precision", "f1"):
        p, b = table[f"{metric}_probe"].to_numpy(float), table[f"{metric}_bow"].to_numpy(float)
        d = p - b
        n = len(d)
        t = stats.ttest_rel(p, b)
        half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
        w = stats.wilcoxon(p, b)
        out.append({"labels": labels, "metric": metric, "n_anchors": n,
                    "mean_probe": round(p.mean(), 3), "mean_bow": round(b.mean(), 3),
                    "mean_diff": round(d.mean(), 3), "ci95_low": round(d.mean() - half, 3),
                    "ci95_high": round(d.mean() + half, 3), "t": round(float(t.statistic), 2),
                    "p_ttest": float(f"{t.pvalue:.2g}"), "p_wilcoxon": float(f"{w.pvalue:.2g}"),
                    "probe_wins": int((d > 0).sum()), "bow_wins": int((d < 0).sum())})
    return out


def report(luna_table: pd.DataFrame | None) -> None:
    FINDINGS.mkdir(parents=True, exist_ok=True)
    if not CURRENT_TABLE.exists():
        CURRENT_TABLE.parent.mkdir(parents=True, exist_ok=True)
        train(TRAIN / "labels.csv", OUT / "current").to_csv(CURRENT_TABLE)
    current = pd.read_csv(CURRENT_TABLE, index_col=0)
    current.to_csv(FINDINGS / "wwii_per_anchor_current.csv")
    rows = paired_tests(current, "gpt-5-mini (current labels)")
    agree = None
    if luna_table is not None:
        luna_table.to_csv(FINDINGS / "luna_per_anchor.csv")
        rows += paired_tests(luna_table, "gpt-6-luna")
        agree = agreement(TRAIN / "labels.csv", OUT / "labels.csv")
        agree.to_csv(FINDINGS / "luna_label_agreement.csv")
    stats_df = pd.DataFrame(rows)
    stats_df.to_csv(FINDINGS / "probe_vs_bow_stats.csv", index=False)

    md = ["# Probe vs bag-of-words: significance, and a GPT-6 Luna relabel", "",
          "Paired across anchors (each anchor gives one probe score and one bag-of-words score on the same "
          "test split). Paired t-test plus a Wilcoxon signed-rank test, since 40 differences need not be "
          "normal. CI is the 95% t-interval for the mean difference (probe minus bag-of-words).", "",
          md_table(stats_df, index=False), "",
          "The gpt-5-mini rows retrain the probe and baseline on the current labels "
          "(`wwii_per_anchor_current.csv`). The committed `wwii_per_anchor.csv` predates the Dec 9 "
          "relabel of A31-A40, so its numbers for those ten anchors are out of date; A01-A30 match.", ""]
    if luna_table is not None:
        cost = json.loads((OUT / "label_summary.json").read_text())["cost"] if (OUT / "label_summary.json").exists() else {}
        md += ["## Relabel with GPT-6 Luna", "",
               f"All {len(pd.read_csv(OUT / 'labels.csv'))} passages relabeled with `{MODEL}` using the same prompt, "
               "schema and 40 definitions as the original gpt-5-mini run (wwii_corpus/label_api.py, prompt "
               f"version 5, reasoning effort low). Embeddings and the source-grouped split are unchanged. "
               + (f"Labeling cost ${cost.get('accounted_usd', float('nan')):.2f}." if cost else ""), "",
               f"Median Cohen's kappa between the two labelers: {agree.cohen_kappa.median():.3f} "
               f"(range {agree.cohen_kappa.min():.3f} to {agree.cohen_kappa.max():.3f}). "
               "Agreement is not accuracy: neither label set is human-verified.", "",
               "Lowest-agreement anchors:", "", md_table(agree.head(10)), "",
               "Per-anchor results with Luna labels: `luna_per_anchor.csv`. Full agreement table: "
               "`luna_label_agreement.csv`.", ""]
    (FINDINGS / "luna_relabel.md").write_text("\n".join(md))
    print("\n".join(md))


# ---------------------------------------------------------------- cli

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=["smoke", "label", "train", "report", "all"])
    ap.add_argument("--budget", type=float, default=4.50, help="hard cap in USD for all Luna calls in the ledger")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=40)
    args = ap.parse_args(argv)

    if args.step == "smoke":
        s = label(args.budget, workers=1, batch_size=40, limit=40)
        ok = s["complete"]
        print("\nSmoke test " + ("passed. Next: python3 -m experiments.luna_relabel all" if ok else "FAILED (see above)."))
        return
    if args.step in ("label", "all"):
        s = label(args.budget, args.workers, args.batch_size)
        (OUT / "label_summary.json").write_text(json.dumps(s, indent=1))
        if not s["complete"]:
            sys.exit(1)
    table = None
    if args.step in ("train", "all"):
        train(TRAIN / "labels.csv", OUT / "current").to_csv(CURRENT_TABLE)
        table = train(write_labels(), OUT)
        table.to_csv(OUT / "per_anchor.csv")
    if args.step == "report" and (OUT / "per_anchor.csv").exists():
        table = pd.read_csv(OUT / "per_anchor.csv", index_col=0)
    if args.step in ("train", "report", "all"):
        report(table)


if __name__ == "__main__":
    main()
