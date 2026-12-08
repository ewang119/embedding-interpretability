"""Tests for probe/export_wikipedia.py, using tiny invented chunks (not real
Wikipedia text). Run: python -m pytest tests -q"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from probe.export_wikipedia import export, label_rows, name_key

ANCHORS = {"schema_version": 1, "anchors": [
    {"id": "convoys", "name": "Atlantic convoy warfare"},
    {"id": "bombing", "name": "Strategic bombing campaigns"},
]}


def chunk(cid, page, tags):
    return {"id": cid, "page": page, "url": f"https://example.org/{page}", "section": "Lead",
            "word_count": 5, "text": f"Text of chunk {cid}.",
            "anchors": [{"anchor": "X", "name": t} for t in tags], "hard_negative_anchors": []}


def write(tmp_path, chunks):
    (tmp_path / "anchors.json").write_text(json.dumps(ANCHORS))
    with open(tmp_path / "chunks.jsonl", "w") as f:
        f.writelines(json.dumps(c) + "\n" for c in chunks)
    return tmp_path / "chunks.jsonl", tmp_path / "anchors.json"


def test_name_key_ignores_case_and_punctuation():
    assert name_key("Nazi-Soviet Pact (Molotov–Ribbentrop)") == name_key("nazi soviet pact molotovribbentrop")


def test_label_rows_match_tags_to_columns_by_name():
    cols = ANCHORS["anchors"]
    rows = label_rows([chunk("a", "P", ["Strategic Bombing Campaigns"]), chunk("b", "P", [])], cols)
    assert rows == [[0, 1], [0, 0]]


def test_label_rows_reject_an_unknown_anchor():
    with pytest.raises(ValueError, match="matches no column"):
        label_rows([chunk("a", "P", ["Renamed anchor"])], ANCHORS["anchors"])


def test_export_writes_aligned_files(tmp_path):
    chunks = [chunk(f"c{i}", f"page{i % 10}", ["Atlantic convoy warfare"] if i % 3 == 0 else [])
              for i in range(60)]
    cpath, apath = write(tmp_path, chunks)
    summary = export(cpath, apath, tmp_path / "out")
    labels = pd.read_csv(tmp_path / "out" / "labels.csv")
    texts = pd.read_csv(tmp_path / "out" / "texts.csv")
    meta = pd.read_csv(tmp_path / "out" / "meta.csv")
    assert list(labels.columns) == ["id", "convoys", "bombing"]
    assert labels.id.tolist() == texts.id.tolist() == meta.id.tolist() == [c["id"] for c in chunks]
    assert labels.convoys.sum() == 20 and labels.bombing.sum() == 0
    assert summary["chunks"] == 60 and summary["pages"] == 10


def test_export_keeps_each_page_in_one_split(tmp_path):
    chunks = [chunk(f"c{i}", f"page{i % 12}", ["Atlantic convoy warfare"] if i % 2 else [])
              for i in range(96)]
    cpath, apath = write(tmp_path, chunks)
    export(cpath, apath, tmp_path / "out")
    meta = pd.read_csv(tmp_path / "out" / "meta.csv")
    assert meta.groupby("source_id").split.nunique().max() == 1
    assert set(meta.split) == {"train", "val", "test"}
    split = json.loads((tmp_path / "out" / "split.json").read_text())
    assert split["test"] == meta.loc[meta.split == "test", "id"].tolist()


def test_export_rejects_duplicate_ids(tmp_path):
    cpath, apath = write(tmp_path, [chunk("same", "P", []), chunk("same", "Q", [])])
    with pytest.raises(ValueError, match="not unique"):
        export(cpath, apath, tmp_path / "out")
