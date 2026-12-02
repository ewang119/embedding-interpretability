
"""Evaluate chunk_wikipedia.score_chunk on the labelled excerpt files (batch 1 + batch 2).

On-topic excerpts (1-12) should be positive for their own anchor; hard negatives (13-15) should not.
Also probes length sensitivity (joining excerpts into longer chunks) and spurious tags on mixed chunks.

  python eval_scoring.py ww2_anchor_excerpts_batch1.md ww2_anchor_excerpts_batch2_human_rights.md \
      [--min-score X] [--min-distinct N]
Caveat: the keyword lists were written with these excerpts in mind, so recall is optimistic.
"""
import argparse
import random
import re
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import chunk_wikipedia as cw 
from anchor_keywords import ANCHOR_META 


def load_excerpts(paths):
    """-> {anchor_id: {"pos": [text], "neg": [text]}}"""
    name2id = {cw.norm(k): v[0] for k, v in ANCHOR_META.items()}
    data, cur = {}, None
    for p in paths:
        for ln in Path(p).read_text(encoding="utf-8").splitlines():
            m = re.match(r"^### \d+\. (.+)$", ln)
            if m:
                cur = name2id[cw.norm(m.group(1).strip())]
                data[cur] = {"pos": [], "neg": []}
                continue
            m = re.match(r"^(\d+)\. (.+)$", ln)
            if m and cur:
                data[cur]["pos" if int(m.group(1)) <= 12 else "neg"].append(m.group(2))
    return data


def tagged(text, anchors, ms, md, extra):
    pos, _ = cw.score_chunk(text, "", anchors, ms, md, **extra)
    return {t["anchor"]: t["score"] for t in pos}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--min-score", type=float, default=cw.DEFAULT_MIN_SCORE)
    ap.add_argument("--min-distinct", type=int, default=2)
    ap.add_argument("--legacy", action="store_true", help="old raw scoring (no normalisation)")
    a = ap.parse_args()
    extra = {"legacy": True} if a.legacy else {}
    anchors = cw.load_anchors(HERE / "anchors.txt")
    cw.compile_patterns(anchors)
    data = load_excerpts(a.files)
    ms, md = a.min_score, a.min_distinct

    tp = fn = fp = tn = 0
    cross = []
    per = {}
    for aid, d in data.items():
        r = sum(aid in tagged(t, anchors, ms, md, extra) for t in d["pos"])
        f = sum(aid in tagged(t, anchors, ms, md, extra) for t in d["neg"])
        per[aid] = (r, len(d["pos"]), f, len(d["neg"]))
        tp += r; fn += len(d["pos"]) - r; fp += f; tn += len(d["neg"]) - f
        for t in d["pos"]:
            cross.append(len([x for x in tagged(t, anchors, ms, md, extra) if x != aid]))
    print(f"[single excerpts] recall {tp}/{tp+fn} = {tp/(tp+fn):.0%}   hard-neg false positives {fp}/{fp+tn} = {fp/(fp+tn):.0%}"
          f"   other-anchor tags per on-topic excerpt {st.mean(cross):.2f}")
    bad = [(k, v) for k, v in per.items() if v[0] < v[1] * 0.6 or v[2] > 0]
    for k, (r, n, f, nn) in sorted(bad):
        print(f"   {k}: recall {r}/{n}, hard-neg FP {f}/{nn}")

    tp3 = n3 = fp3 = nn3 = 0
    for aid, d in data.items():
        for i in range(0, len(d["pos"]) - 2, 3):
            n3 += 1; tp3 += aid in tagged(" ".join(d["pos"][i:i + 3]), anchors, ms, md, extra)
        nn3 += 1; fp3 += aid in tagged(" ".join(d["neg"]), anchors, ms, md, extra)
    print(f"[~150-word chunks] recall {tp3}/{n3} = {tp3/n3:.0%}   hard-neg false positives {fp3}/{nn3} = {fp3/nn3:.0%}")
    ratios = []
    for aid, d in data.items():
        two = [tagged(" ".join(d["pos"][i:i + 2]), anchors, 0, 1, extra).get(aid, 0) for i in range(0, 12, 2)]
        four = [tagged(" ".join(d["pos"][i:i + 4]), anchors, 0, 1, extra).get(aid, 0) for i in range(0, 12, 4)]
        if st.mean(two) > 0:
            ratios.append(st.mean(four) / st.mean(two))
    print(f"[length] own-anchor score, 4 joined excerpts / 2 joined: median {st.median(ratios):.2f}x "
          f"(1.0 = no length bias; ~2.0 = score simply doubles with length)")

    rnd2 = random.Random(11)
    off = {x["id"]: [] for x in anchors}
    for _ in range(600):
        src = rnd2.sample(ids_all := list(data), 4)
        text = " ".join(rnd2.choice(data[s]["pos"]) for s in src)
        got = tagged(text, anchors, 0, 1, extra)
        for x in anchors:
            if x["id"] not in src:
                off[x["id"]].append(got.get(x["id"], 0))
    xs = [len(x["pos_keywords"]) for x in anchors]
    ys = [st.mean(off[x["id"]]) for x in anchors]
    mx, my = st.mean(xs), st.mean(ys)
    r = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (
        (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5 or 1)
    print(f"[keyword-count] correlation between an anchor's keyword count and its mean score on off-topic text: r = {r:+.2f}")

    rnd = random.Random(7)
    ids = list(data)
    spurious, total, n_chunks = 0, 0, 300
    for _ in range(n_chunks):
        src = rnd.sample(ids, 4)
        text = " ".join(rnd.choice(data[s]["pos"]) for s in src)
        tg = tagged(text, anchors, ms, md, extra)
        total += len(tg); spurious += len([x for x in tg if x not in src])
    print(f"[mixed 4-excerpt chunks, {n_chunks}] tags/chunk {total/n_chunks:.2f}, of which spurious "
          f"(anchor not among the 4 sources) {spurious/n_chunks:.2f}/chunk")


if __name__ == "__main__":
    main()
