"""Check that every title in wikipedia_sources.txt exists on English Wikipedia.

  python check_titles.py [wikipedia_sources.txt]

Prints missing titles and notes redirects (the chunker follows redirects, so those are fine).
Exit code 1 if anything is missing.
"""
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://en.wikipedia.org/w/api.php"
UA = "wwii-anchor-chunker/1.0 (research use; contact: your-email@example.com)"


def titles_from(path):
    out = []
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        ln = ln.split("#", 1)[0].strip()
        if ln:
            out.append(ln)
    return list(dict.fromkeys(out))


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).with_name("wikipedia_sources.txt"))
    titles, missing = titles_from(path), []
    for i in range(0, len(titles), 50):
        batch = titles[i:i + 50]
        q = urllib.parse.urlencode({"action": "query", "titles": "|".join(batch), "redirects": 1,
                                    "format": "json", "formatversion": 2})
        req = urllib.request.Request(API + "?" + q, headers={"User-Agent": UA})
        data = json.load(urllib.request.urlopen(req, timeout=60))["query"]
        redirects = {r["from"]: r["to"] for r in data.get("redirects", [])}
        norm = {n["from"]: n["to"] for n in data.get("normalized", [])}
        found = {p["title"]: not p.get("missing") for p in data["pages"]}
        for t in batch:
            t1 = norm.get(t, t)
            t2 = redirects.get(t1, t1)
            if not found.get(t2, False):
                missing.append(t)
            elif t2 != t1:
                print(f"redirect: {t} -> {t2}")
    print(f"{len(titles)} titles checked, {len(missing)} missing")
    for t in missing:
        print("MISSING:", t)
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
