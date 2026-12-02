"""Turn wikipedia_sources.txt into wikipedia_sources.md: clickable links grouped by anchor."""
import re
import urllib.parse
from pathlib import Path

here = Path(__file__).parent
lines = (here / "wikipedia_sources.txt").read_text(encoding="utf-8").splitlines()
out = ["# Wikipedia pages likely to yield good chunks, by anchor\n"]
for ln in lines:
    m = re.match(r"^# \[(\w+)\] (.+)$", ln)
    if m:
        out.append(f"\n## {m.group(1)} — {m.group(2)}\n")
    elif ln.strip() and not ln.startswith("#"):
        title = ln.strip()
        url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"), safe="_(),:'")
        out.append(f"- [{title}]({url})")
(here / "wikipedia_sources.md").write_text("\n".join(out) + "\n", encoding="utf-8")
print("wrote wikipedia_sources.md")
