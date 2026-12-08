"""Export Smithi's Wikipedia chunk set (data/chunks/chunks.jsonl) for probe training.

Writes the same three files as Eric's export, in one row order, so probe.run,
probe.baseline and the experiments read both sets the same way:

  labels.csv  id + one 0/1 column per anchor, using Eric's anchor ids
              (data/updated_chunks/anchors.json), matched by anchor name
  texts.csv   id, text
  meta.csv    id, source_id (the Wikipedia page), source_url, split
  split.json  the same split as id lists, for `probe.baseline --split-from`

A chunk is positive for an anchor when Smithi's keyword tagger put the anchor in
its "anchors" list. Hard negatives and untagged chunks are 0.

The split (70/10/20, stratified by anchor, fixed seed) keeps every chunk of a
page in one split, so a probe can't score well by recognizing a page it saw.
It is written into meta.csv, so `probe.run --meta` and `probe.baseline
--split-from` score on exactly the same test chunks.

    python -m probe.export_wikipedia                      # -> data/chunks/training/
    python -m probe.export_wikipedia --out somewhere/

Embeddings are made separately (probe/embed_openai.py), in the same row order.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from probe.data import save_split, stratified_split

CHUNKS = Path("data/chunks/chunks.jsonl")
ANCHORS = Path("data/updated_chunks/anchors.json")
OUT = Path("data/chunks/training")


def name_key(name: str) -> str:
    """Anchor names differ only in punctuation and case between the two sets."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def anchor_columns(anchors_path=ANCHORS) -> list[dict]:
    """Eric's anchors in his column order: [{id, name}, ...]."""
    anchors = json.loads(Path(anchors_path).read_text(encoding="utf-8"))["anchors"]
    return [{"id": a["id"], "name": a["name"]} for a in anchors]


def load_chunks(path=CHUNKS) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def label_rows(chunks: list[dict], columns: list[dict]) -> list[list[int]]:
    """0/1 matrix, one row per chunk, one column per anchor in `columns` order.

    Tags are matched to columns by anchor name. A tag whose name matches no
    column raises, so a renamed anchor can't silently become all zeros.
    """
    col_of = {name_key(c["name"]): i for i, c in enumerate(columns)}
    rows = []
    for ch in chunks:
        row = [0] * len(columns)
        for tag in ch["anchors"]:
            key = name_key(tag["name"])
            if key not in col_of:
                raise ValueError(f"chunk {ch['id']}: anchor {tag['name']!r} matches no column in anchors.json")
            row[col_of[key]] = 1
        rows.append(row)
    return rows


def export(chunks_path=CHUNKS, anchors_path=ANCHORS, out=OUT, fracs=(0.7, 0.1, 0.2), seed=0) -> dict:
    chunks = load_chunks(chunks_path)
    columns = anchor_columns(anchors_path)
    ids = [c["id"] for c in chunks]
    if len(set(ids)) != len(ids):
        raise ValueError("chunk ids are not unique")
    rows = label_rows(chunks, columns)
    pages = [c["page"] for c in chunks]
    splits = stratified_split(np.array(rows), fracs=fracs, seed=seed, groups=pages)
    split_of = {}
    for name, idx in zip(("train", "val", "test"), splits):
        for i in idx:
            split_of[i] = name

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id"] + [c["id"] for c in columns])
        w.writerows([cid] + row for cid, row in zip(ids, rows))
    with open(out / "texts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "text"])
        w.writerows([c["id"], c["text"]] for c in chunks)
    with open(out / "meta.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "source_id", "source_url", "split"])
        w.writerows([c["id"], c["page"], c["url"], split_of[i]] for i, c in enumerate(chunks))
    save_split(out / "split.json", splits, ids)

    positives = {c["id"]: sum(r[i] for r in rows) for i, c in enumerate(columns)}
    summary = {
        "chunks": len(chunks),
        "pages": len({c["page"] for c in chunks}),
        "chunks_with_an_anchor": sum(any(r) for r in rows),
        "split_sizes": {name: len(idx) for name, idx in zip(("train", "val", "test"), splits)},
        "split_seed": seed,
        "positives_per_anchor": positives,
        "labeler": "keyword tagger (data/code/chunk_wikipedia.py), not reviewed",
    }
    (out / "export.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--chunks", default=str(CHUNKS))
    ap.add_argument("--anchors", default=str(ANCHORS))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    summary = export(args.chunks, args.anchors, args.out, seed=args.seed)
    p = summary["positives_per_anchor"]
    print(f"{summary['chunks']} chunks from {summary['pages']} pages, "
          f"{summary['chunks_with_an_anchor']} with an anchor; "
          f"{min(p.values())} to {max(p.values())} positives per anchor; split {summary['split_sizes']} -> {args.out}")
    return summary


if __name__ == "__main__":
    main()
