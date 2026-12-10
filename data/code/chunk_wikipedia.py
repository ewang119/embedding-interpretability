"""Chunk Wikipedia pages and tag each chunk with the WWII research anchors it fits.
Separates successful matches from partial/rejected matches (the "no batch").

Usage:
  python chunk_wikipedia.py --urls-file wikipedia_sources.txt --out out/
"""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)) 
from anchor_keywords import ANCHOR_META, DRAFT_DESCRIPTIONS
from anchor_negatives import NEG_KEYWORDS, NEG_PENALTY, NEG_CAP

API = "https://en.wikipedia.org/w/api.php"
UA = "wwii-anchor-chunker/1.0 (research use; contact: your-email@example.com)"
SKIP_SECTIONS = {
    "references", "see also", "external links", "notes", "further reading", "bibliography",
    "sources", "citations", "footnotes", "explanatory notes", "works cited", "gallery",
}

def norm(s):
    return s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
def load_anchors(path):
    anchors, category = [], None
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("Research Anchors") or line.startswith("Narrow Focus"):
            continue
        m = re.match(r"^(.+?)\s*\((\d+)\)$", line)
        if m:
            category = m.group(1).strip()
            continue
        line = re.sub(r"^→\s*", "", line)
        line = re.sub(r"\s*\(K\)\s*$", "", line)
        name, desc = line, ""
        if ": " in line and re.search(r"chunk is substantially", line, re.I):
            name, desc = line.split(": ", 1)
        name = name.strip()
        key = norm(name)
        meta_key = next((k for k in ANCHOR_META if norm(k) == key), None)
        if meta_key is None:
            raise SystemExit(f"No entry in anchor_keywords.py for anchor: {name!r}")
        
        meta_val = ANCHOR_META[meta_key]
        aid = meta_val[0]
        pos_kws = meta_val[1]
        neg_kws = NEG_KEYWORDS.get(aid, [])
        
        drafted = not desc
        if drafted:
            desc = DRAFT_DESCRIPTIONS.get(meta_key, "")
            
        anchors.append({
            "id": aid, "category": category, "name": name, "description": desc.strip(),
            "description_is_draft": drafted, "pos_keywords": pos_kws, "neg_keywords": neg_kws
        })
    return anchors

def compile_patterns(anchors):
    for a in anchors:
        a["_pos_pats"] = []
        for kw in a["pos_keywords"]:
            weight = 2 if (" " in kw or "-" in kw) else 1
            a["_pos_pats"].append((re.compile(r"(?<!\w)" + re.escape(norm(kw)) + r"(?!\w)", re.I), weight, kw))
        a["_neg_pats"] = [(re.compile(r"(?<!\w)" + re.escape(norm(kw)) + r"(?!\w)", re.I), kw) for kw in a["neg_keywords"]]
        a["_max_raw"] = max(sum(w for _, w, _ in a["_pos_pats"]) * 3, 1)

class PageNotFound(Exception):
    pass


def _cache_path(cache_dir, title):
    return Path(cache_dir) / (re.sub(r"[^\w.-]+", "_", title) + ".json")


def fetch_extract(title, cache_dir=None, retries=4, refresh=False):
    """Return (resolved_title, text, from_cache). Cached pages are reused; network errors are retried."""
    cp = _cache_path(cache_dir, title) if cache_dir else None
    if cp and cp.exists() and not refresh:
        d = json.loads(cp.read_text(encoding="utf-8"))
        return d["title"], d["text"], True
    params = {"action": "query", "prop": "extracts", "explaintext": 1, "exsectionformat": "wiki",
              "titles": title, "format": "json", "redirects": 1, "formatversion": 2}
    req = urllib.request.Request(API + "?" + urllib.parse.urlencode(params), headers={"User-Agent": UA})
    delay = 2.0
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                page = json.load(r)["query"]["pages"][0]
            break
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == retries:
                raise
            delay = max(delay, float(e.headers.get("Retry-After", 0) or 0))
        except (OSError, ValueError): 
            if attempt == retries:
                raise
        print(f"  network error on {title!r}; retry {attempt}/{retries - 1} in {delay:.0f}s", file=sys.stderr)
        time.sleep(delay)
        delay *= 2
    if page.get("missing"):
        raise PageNotFound(title)
    text = page.get("extract", "")
    if cp:
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(json.dumps({"title": page["title"], "text": text}, ensure_ascii=False), encoding="utf-8")
    return page["title"], text, False

def title_from_url(u):
    m = re.search(r"/wiki/([^#?]+)", u)
    return urllib.parse.unquote(m.group(1)).replace("_", " ") if m else u.strip()

CODE_STOPWORDS = {"of", "the", "in", "and", "for", "on", "at", "to", "a", "an", "during", "by"}


def page_code(title):
    """First two significant words, e.g. 'Battle of Moscow' -> BATTLEMOSCOW (stopwords skipped)."""
    words = re.findall(r"[A-Za-z0-9]+", title)
    sig = [w for w in words if w.lower() not in CODE_STOPWORDS] or words
    return "".join(w.upper() for w in sig[:2])[:14] or "PAGE"


def unique_code(title, used):
    """page_code, with a numeric suffix if a different page already took it (keeps chunk IDs unique)."""
    base, code, n = page_code(title), page_code(title), 2
    while code in used and used[code] != title:
        code, n = f"{base}{n}", n + 1
    used[code] = title
    return code
HEAD = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*$")

def split_sections(text):
    sections, path, buf = [], ["Lead"], []
    for line in text.splitlines():
        m = HEAD.match(line.strip())
        if m:
            sections.append((path, "\n".join(buf).strip()))
            level, name = len(m.group(1)), m.group(2)
            path = (path if path != ["Lead"] else [])[: level - 2] + [name]
            buf = []
        else:
            buf.append(line)
    sections.append((path, "\n".join(buf).strip()))
    return [(p, b) for p, b in sections if b]

def words(s): return len(s.split())
def sentences(par): return re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", par)

def make_chunks(body, target, maxw, minw):
    pars = [p.strip() for p in re.split(r"\n\s*\n|\n(?=\S)", body) if p.strip()]
    units = []
    for p in pars:
        if words(p) <= maxw:
            units.append(p)
        else:
            cur = []
            for s in sentences(p):
                if cur and words(" ".join(cur + [s])) > maxw:
                    units.append(" ".join(cur))
                    cur = []
                cur.append(s)
            if cur:
                units.append(" ".join(cur))
    chunks, cur = [], []
    for u in units:
        if cur and words(" ".join(cur)) >= target:
            chunks.append(" ".join(cur))
            cur = []
        if cur and words(" ".join(cur + [u])) > maxw:
            chunks.append(" ".join(cur))
            cur = []
        cur.append(u)
    if cur:
        tail = " ".join(cur)
        if chunks and words(tail) < minw:
            chunks[-1] += " " + tail
        else:
            chunks.append(tail)
    return chunks

REF_WORDS = 140        
FLOOR_WORDS = 70      
DEFAULT_MIN_SCORE = 0.06
STRONG, MODERATE = 0.20, 0.10  


def score_chunk(text, heading, anchors, min_score, min_distinct, legacy=False):
    """Returns (positives, hard_negatives). Anchors in neither list are easy negatives.

    Normalised score (default) = (raw hits - negative penalty) / anchor's max possible raw score
                                 * REF_WORDS / max(chunk words, FLOOR_WORDS), clipped to 0..1.
      - dividing by the anchor's max removes the advantage of anchors with longer keyword lists;
      - the length factor stops long chunks winning just by containing more words.
    legacy=True gives the old raw-sum behaviour (min_score / confidence cut-offs are then raw units).
    """
    t, h = norm(text), norm(heading)
    positives, hard_negs = [], []
    length_factor = REF_WORDS / max(len(t.split()), FLOOR_WORDS)

    for a in anchors:
        score, matched, neg_matched = 0.0, [], []

        for rx, w, kw in a["_pos_pats"]:
            n = len(rx.findall(t))
            if n:
                score += w * min(n, 3)
                matched.append(kw)
            if rx.search(h):
                score += 2

        for rx, kw in a["_neg_pats"]:
            if rx.search(t) or rx.search(h):
                neg_matched.append(kw)

        if not matched:
            continue 

        penalty = min(NEG_PENALTY * len(neg_matched), NEG_CAP)
        raw = score
        adj = raw - penalty
        if legacy:
            score = adj
            strong, moderate, nd = (adj >= 14 and len(matched) >= 5), adj >= 8, 1
        else:
            score = max(0.0, min(1.0, adj / a["_max_raw"] * length_factor))
            strong, moderate, nd = (score >= STRONG and len(matched) >= 4), score >= MODERATE, 3
        tag = {"anchor": a["id"], "name": a["name"], "score": round(score, nd),
               "raw_score": round(raw, 1), "penalty": penalty, "matched": matched,
               "neg_matched": neg_matched}

        if len(matched) >= min_distinct and score >= min_score:
            tag["confidence"] = "strong" if strong else "moderate" if moderate else "weak"
            positives.append(tag)
        else:
            reasons = []
            if neg_matched:
                reasons.append(f"negative keywords {neg_matched} (-{penalty:g} raw)")
            if len(matched) < min_distinct:
                reasons.append(f"only {len(matched)} distinct keyword(s)")
            if score < min_score:
                reasons.append(f"score {score:.{nd}f} < {min_score}")
            tag["reason"] = "; ".join(reasons)
            hard_negs.append(tag)

    positives.sort(key=lambda d: -d["score"])
    hard_negs.sort(key=lambda d: -d["score"])
    return positives, hard_negs


def process_page(title, text, anchors, prefix, args):
    code = prefix or page_code(title)
    base = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
    records, sec_no = [], 0
    for path, body in split_sections(text):
        if path[-1].lower() in SKIP_SECTIONS or path[0].lower() in SKIP_SECTIONS:
            continue
        sec_no += 1
        heading = " > ".join(path)
        frag = urllib.parse.quote(path[-1].replace(" ", "_")) if path != ["Lead"] else ""
        for i, ch in enumerate(make_chunks(body, args.target_words, args.max_words, args.min_words), 1):
            pos, hard = score_chunk(ch, heading, anchors, args.min_score, args.min_distinct,
                                    legacy=args.legacy_scoring)
            records.append({
                "id": f"{code}.s{sec_no:02d}.c{i:02d}", "page": title,
                "url": base + ("#" + frag if frag else ""), "section": heading,
                "word_count": words(ch), "text": ch,
                "anchors": pos,                 
                "hard_negative_anchors": hard,  
            })
    return records

def write_outputs(records, anchors, out, top_k):
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "chunks.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    
    index = {a["id"]: {"name": a["name"], "positive": [], "hard_negative": [], "easy_negative": []}
             for a in anchors}
    for r in records:
        pos = {t["anchor"]: t["score"] for t in r["anchors"]}
        hard = {t["anchor"]: t["score"] for t in r["hard_negative_anchors"]}
        for aid in index:
            if aid in pos:
                index[aid]["positive"].append((pos[aid], r["id"]))
            elif aid in hard:
                index[aid]["hard_negative"].append((hard[aid], r["id"]))
            else:
                index[aid]["easy_negative"].append((0, r["id"]))
    for aid, d in index.items():
        for k in ("positive", "hard_negative", "easy_negative"):
            d[k] = [cid for _, cid in sorted(d[k], key=lambda x: -x[0])]
        d["counts"] = {k: len(d[k]) for k in ("positive", "hard_negative", "easy_negative")}
    (out / "anchor_index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    yes_lines, no_lines, last_yes, last_no = [], [], None, None
    for r in records:
        if r["anchors"]:
            if r["page"] != last_yes:
                yes_lines.append(f"\n# {r['page']}\n{r['url'].split('#')[0]}\n")
                last_yes = r["page"]
            tags = ", ".join(f"{t['anchor']} ({t['score']}, {t['confidence']})" for t in r["anchors"][:top_k])
            yes_lines.append(f"### {r['id']}  |  {r['section']}\nAnchors: {tags}\nSource: {r['url']}\n\n{r['text']}\n")
        else:
            if r["page"] != last_no:
                no_lines.append(f"\n# {r['page']}\n{r['url'].split('#')[0]}\n")
                last_no = r["page"]
            if r["hard_negative_anchors"]:
                near = ", ".join(f"{t['anchor']} ({t['score']}: {t['reason']})"
                                 for t in r["hard_negative_anchors"])
                label = f"Near-miss (hard negative) for: {near}"
            else:
                label = "No anchor keywords matched (negative for all anchors)"
            no_lines.append(f"### {r['id']}  |  {r['section']}\n{label}\nSource: {r['url']}\n\n{r['text']}\n")

    (out / "chunks.md").write_text("\n".join(yes_lines), encoding="utf-8")
    (out / "chunks_no_batch.md").write_text("\n".join(no_lines), encoding="utf-8")

    n_pos = sum(1 for r in records if r["anchors"])
    print(f"{len(records)} total chunks -> {out}/")
    print(f"  - {n_pos} positive for at least one anchor (chunks.md)")
    print(f"  - {len(records) - n_pos} positive for none (chunks_no_batch.md)")
    print("  - per-anchor positive / hard-negative / easy-negative lists in anchor_index.json") 

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("titles", nargs="*", help="Wikipedia page titles or URLs")
    ap.add_argument("--urls-file", help="text file with one title or URL per line")
    ap.add_argument("--file", help="local text file instead of fetching")
    ap.add_argument("--title", help="page title to use with --file")
    ap.add_argument("--prefix", help="chunk-ID prefix (single page only)")
    ap.add_argument("--anchors", default=str(HERE / "anchors.txt"))
    ap.add_argument("--out", default="out")
    ap.add_argument("--cache-dir", default="wiki_cache", help="downloaded pages are cached here; reruns skip them")
    ap.add_argument("--refresh", action="store_true", help="ignore the cache and re-download every page")
    ap.add_argument("--sleep", type=float, default=0.5, help="seconds to pause after each download")
    ap.add_argument("--target-words", type=int, default=140)
    ap.add_argument("--max-words", type=int, default=260)
    ap.add_argument("--min-words", type=int, default=40)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--min-score", type=float, default=None,
                    help=f"minimum score to tag (default {DEFAULT_MIN_SCORE} normalised 0-1; 4.0 with --legacy-scoring)")
    ap.add_argument("--min-distinct", type=int, default=2)
    ap.add_argument("--legacy-scoring", action="store_true",
                    help="old raw keyword-sum scoring (no anchor-size or chunk-length normalisation)")
    args = ap.parse_args()
    if args.min_score is None:
        args.min_score = 4.0 if args.legacy_scoring else DEFAULT_MIN_SCORE

    anchors = load_anchors(args.anchors)
    compile_patterns(anchors)

    titles = list(args.titles)
    if args.urls_file:
        for ln in Path(args.urls_file).read_text(encoding="utf-8").splitlines():
            ln = ln.split("#", 1)[0].strip() if not ln.strip().startswith("http") else ln.strip()
            if ln: titles.append(ln)
            
    records, failed, seen, used = [], [], set(), {}
    if args.file:
        title = args.title or Path(args.file).stem
        records += process_page(title, Path(args.file).read_text(encoding="utf-8"), anchors, args.prefix, args)
    else:
        for t in titles:
            req_title = title_from_url(t)
            try:
                title, text, cached = fetch_extract(req_title, args.cache_dir, refresh=args.refresh)
            except PageNotFound:
                failed.append((req_title, "page not found"))
                print(f"FAILED {req_title}: page not found", file=sys.stderr)
                continue
            except Exception as e:  
                failed.append((req_title, f"{type(e).__name__}: {e}"))
                print(f"FAILED {req_title}: {type(e).__name__}: {e}", file=sys.stderr)
                continue
            if title in seen: 
                continue
            seen.add(title)
            print(f"{'cached ' if cached else 'fetched'} {title}: {len(text):,} chars", file=sys.stderr)
            code = args.prefix if (args.prefix and len(titles) == 1) else unique_code(title, used)
            records += process_page(title, text, anchors, code, args)
            if not cached:
                time.sleep(args.sleep)
    write_outputs(records, anchors, Path(args.out), args.top_k)
    if failed:
        out = Path(args.out)
        (out / "failed_titles.txt").write_text("\n".join(f"{t}\t{why}" for t, why in failed) + "\n", encoding="utf-8")
        print(f"\n{len(failed)} page(s) failed (listed in {out}/failed_titles.txt). Fetched pages are cached in "
              f"{args.cache_dir}/, so just rerun the same command to retry only the failures.", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
