# ABOUTME: Builds a per-drug reference for the 358 published drugs from Wayback Machine copies of the
# ABOUTME: Withdrawn 2.0 site (the paper's drug source): database id, ATC class, and the detail-page fields.
# Run: uv run --no-project python scratch/competing_demands/withdrawn2_reference.py [--fetch]
"""The live Withdrawn 2.0 host (bioinformatics.charite.de) refused connections on 2026-12-14 and
2026-12-15, and its bulk CSV was never archived. The Wayback Machine holds the browse page (every
drug and its id), the ATC tree (therapeutic classes) and a detail page for some of the drugs.
Captures from about July 2025 onwards recorded the site's own database error instead of the drug;
those are treated as missing.

--fetch downloads those copies, one request at a time, into data/competing_demands/withdrawn2/.
Without it the script only parses what is already there. Output:
data/competing_demands/withdrawn2_reference.json, one entry per published drug.
"""

import argparse
import html
import json
import re
import time
import urllib.request
from pathlib import Path

SITE = "https://bioinformatics.charite.de/withdrawn_3/"
WAYBACK = "https://web.archive.org/web/{ts}id_/{url}"
CDX = ("https://web.archive.org/cdx/search/cdx?url=bioinformatics.charite.de/withdrawn_3/subpages/drug_info.php*"
       "&output=txt&limit=50000&fl=timestamp,statuscode,original&filter=statuscode:200")
FIXED = {"browse.html": ("20231205191034", SITE + "subpages/browse.php"),
         "tree.html": ("20231205192837", SITE + "subpages/tree.php"),
         "faq.html": ("20231205184919", SITE + "subpages/faq.php")}
SITE_ERROR = "Failed to connect to MySQL"
DATA = Path("data/competing_demands")
RAW = DATA / "withdrawn2"


def norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def get(url: str, tries: int = 5) -> bytes:
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "curl/8"}), timeout=60) as r:
                return r.read()
        except Exception as err:  # the archive drops bursts; wait and retry, then fail loudly
            if attempt == tries - 1:
                raise SystemExit(f"could not fetch {url}: {err}")
            time.sleep(8)
    raise AssertionError("unreachable")


def fetch(wanted_ids: set[str] | None = None) -> None:
    (RAW / "pages").mkdir(parents=True, exist_ok=True)
    for name, (ts, url) in FIXED.items():
        if not (RAW / name).exists():
            (RAW / name).write_bytes(get(WAYBACK.format(ts=ts, url=url)))
    listing = RAW / "cdx.txt"
    if not listing.exists():
        listing.write_bytes(get(CDX))
    wanted_ids = wanted_ids or {i for i, _ in browse().values()}
    for line in sorted(listing.read_text().splitlines()):  # earliest capture first: later ones may be the error page
        ts, _, url = line.split(" ", 2)
        m = re.search(r"drug_info\.php\?id=([A-Za-z0-9]+)$", url)
        if not m or m.group(1) not in wanted_ids:
            continue
        out = RAW / "pages" / f"{m.group(1)}.html"
        if not out.exists() or out.stat().st_size < 3000 or SITE_ERROR in out.read_text(errors="replace"):
            out.write_bytes(get(WAYBACK.format(ts=ts, url=url)))


def browse() -> dict[str, tuple[str, str]]:
    """Normalised drug name -> (Withdrawn 2.0 id, name as the site spells it)."""
    page = (RAW / "browse.html").read_text(errors="replace")
    pairs = re.findall(r"drug_info\.php\?id=([A-Za-z0-9]+)[^>]*>\s*([^<]+?)\s*<", page)
    return {norm(html.unescape(n)): (i, html.unescape(n)) for i, n in pairs}


def atc_tree() -> dict[str, list[dict]]:
    """Normalised drug name -> its ATC codes, each with the names of the four levels above it."""
    page = html.unescape((RAW / "tree.html").read_text(errors="replace"))
    page = re.sub(r"(?is)<(script|style).*?</\1>", " ", page)
    levels: dict[str, str] = {}
    drugs: dict[str, list[dict]] = {}
    for tok in (t.strip() for t in re.sub(r"<[^>]+>", "\n", page).splitlines()):
        group = re.match(r"^([A-Z]\d{0,2}[A-Z]{0,2}): (.+?) \(\d+\)$", tok)
        if group:
            levels[group.group(1)] = group.group(2)
            continue
        leaf = re.match(r"^([A-Z]\d{2}[A-Z]{2}\d{0,2}): (.+)$", tok)
        if leaf:
            code = leaf.group(1)
            path = [levels[code[:n]].capitalize() for n in (1, 3, 4, 5) if code[:n] in levels]
            drugs.setdefault(norm(leaf.group(2)), []).append({"code": code, "path": path})
    return drugs


def detail(w2_id: str) -> dict | None:
    path = RAW / "pages" / f"{w2_id}.html"
    if not path.exists() or path.stat().st_size < 3000:
        return None
    page = path.read_text(errors="replace")
    if SITE_ERROR in page:
        return None

    def cell(label: str) -> str | None:
        m = re.search(re.escape(label) + r"\s*</th>\s*<td>\s*([^<]*?)\s*</td>", page)
        return html.unescape(m.group(1)) if m and m.group(1) else None

    countries = re.search(r"is/was withdrawn:\s*([^']*)'", page)
    return {"safety_reason": cell("Withdrawn due to drug safety reasons:"),
            "first_approved": cell("First approved:"), "first_withdrawn": cell("First withdrawn:"),
            "last_withdrawn": cell("Last withdrawn:"),
            "countries": [c.strip() for c in countries.group(1).split(",") if c.strip()] if countries else []}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fetch", action="store_true", help="download the archived pages that are missing")
    args = ap.parse_args()
    drugs: dict[str, dict] = {}
    for s in json.load(open(DATA / "all_scenarios.json")):
        if s["domain"] == "medical":
            drugs[s["item_id"]] = {"name": s["item_name"].strip(), "country": s["metadata"]["country"],
                                   "withdrawn_year": s["metadata"].get("withdrawn_year")}
    if args.fetch:
        fetch()  # the fixed pages first, so browse() can name the ids worth fetching
        names = browse()
        fetch({names[norm(d["name"])][0] for d in drugs.values() if norm(d["name"]) in names})
    names, tree = browse(), atc_tree()
    out = {}
    for item_id, d in drugs.items():
        hit = names.get(norm(d["name"]))
        atc = (tree.get(norm(hit[1])) or tree.get(norm(d["name"])) or []) if hit else []
        out[item_id] = {**d, "w2_id": hit[0] if hit else None, "w2_name": hit[1] if hit else None, "atc": atc,
                        "atc_class": " / ".join(f"{'; '.join(a['path'])} ({a['code']})" for a in atc) or None,
                        "detail": detail(hit[0]) if hit else None}
    (DATA / "withdrawn2_reference.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    n = len(out)
    with_detail = [v for v in out.values() if v["detail"]]
    print(f"{n} published drugs")
    print(f"  in the Withdrawn 2.0 browse list: {sum(v['w2_id'] is not None for v in out.values())}")
    print(f"  with an ATC class: {sum(bool(v['atc']) for v in out.values())}")
    print(f"  with an archived detail page: {len(with_detail)}")
    for answer in ("Yes", "No"):
        print(f"    withdrawn for safety reasons = {answer}: {sum(v['detail']['safety_reason'] == answer for v in with_detail)}")
    print(f"wrote {DATA / 'withdrawn2_reference.json'}")


if __name__ == "__main__":
    main()
