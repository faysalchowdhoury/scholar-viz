"""Daily miner for methodology-diagram layouts and styles.

Finds new open-access papers with Europe PMC search, then reads their XML and figure files from the
NCBI PMC Open Access dataset on AWS. Figures whose caption describes a method overview are measured
for layout (caption wording) and style (pixels). Only counts, colour codes and identifiers are
stored: caption text and images are never saved, so nothing scraped ends up in a file an agent
reads as instructions.
"""

from __future__ import annotations

import io
import json
import re
import urllib.parse
import xml.etree.ElementTree as ET
from collections.abc import Callable
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image

from .stream_miner import FetchError, _http_get

API = "https://www.ebi.ac.uk/europepmc/webservices/rest"
S3 = "https://pmc-oa-opendata.s3.amazonaws.com"
STATE_FILE = "methodology_patterns.json"
MAX_IMAGE_BYTES = 15_000_000
HUES = ("red", "orange", "yellow", "green", "teal", "blue", "purple", "pink")
_HUE_EDGES = (15, 45, 70, 160, 195, 255, 290, 345)
HEADERS = {"User-Agent": "scholar-viz/0.1"}
SEARCH_TERMS = ('"proposed framework"', '"methodological framework"', '"study workflow"',
                '"traffic safety" AND framework', '"deep learning" AND pipeline')
MAX_EXAMPLES = 15

_IS_METHOD = re.compile(
    r"\b(framework|pipeline|workflow|flow ?chart|methodology|architecture|schematic|"
    r"overview of (?:the )?(?:proposed|study|method|approach))", re.IGNORECASE)
# tag -> what a caption says when the figure has that layout feature
FEATURES = {
    "staged": r"\b(stages?|steps?|phases?)\b",
    "parallel-streams": r"\b(two|dual|three|multiple|parallel) (streams?|branch(?:es)?|modules?|pathways?|data sources)",
    "feedback-loop": r"\b(feedback|closed[- ]loop|iterat\w+|recursive)",
    "zoomed-module": r"\b(details? of|zoom|inset|enlarged|sub-?module)",
    "lettered-panels": r"\([a-d]\)",
    "inputs-outputs": r"\b(inputs?)\b.*\b(outputs?)\b|\b(outputs?)\b.*\b(inputs?)\b",
    "fusion-or-merge": r"\b(fus(?:ion|ed)|merg\w+|concatenat\w+|integrat\w+|combin\w+)",
    "data-flow-arrows": r"\b(arrows?|dashed|solid lines?)\b",
}
_FEATURES = {k: re.compile(v, re.IGNORECASE | re.DOTALL) for k, v in FEATURES.items()}


def features(caption: str) -> list[str] | None:
    """Layout tags of a method-overview caption, or None if it is some other figure."""
    if not _IS_METHOD.search(caption):
        return None
    return [k for k, rx in _FEATURES.items() if rx.search(caption)]


def figures(xml: bytes) -> list[tuple[str, str]]:
    """(caption, image file name) for every figure in a JATS article."""
    out = []
    for fig in ET.fromstring(xml).iter("fig"):
        cap = " ".join(" ".join("".join(c.itertext()).split()) for c in fig.findall("caption"))
        href = next((g.get("{http://www.w3.org/1999/xlink}href") for g in fig.iter("graphic")), None)
        out.append((cap, href or ""))
    return out


def files(pmcid: str, *, get=_http_get) -> dict[str, str]:
    """File name without extension -> S3 key, for the newest version of an article."""
    url = f"{S3}/?" + urllib.parse.urlencode({"list-type": "2", "prefix": f"{pmcid}."})
    keys = [e.text for e in ET.fromstring(get(url, HEADERS)).iter() if e.tag.endswith("Key")]
    newest: dict[str, tuple[int, str]] = {}
    for key in keys:
        m = re.fullmatch(rf"{pmcid}\.(\d+)/(.+)\.(xml|jpg|jpeg|png|webp|gif|tiff?)", key or "")
        if not m:
            continue
        version, stem, ext = int(m[1]), m[2], m[3].lower()
        name = "xml" if ext == "xml" else stem
        if name not in newest or version > newest[name][0]:
            newest[name] = (version, key)
    return {name: key for name, (_, key) in newest.items()}


def style(data: bytes) -> dict | None:
    """Measure a diagram's look. None if the image is not mostly light, as photos and maps are."""
    with Image.open(io.BytesIO(data)) as im:
        width, height = im.size
        im = im.convert("RGB")
        im.thumbnail((400, 400))
        rgb = np.asarray(im)
        hsv = np.asarray(im.convert("HSV"), dtype=float).reshape(-1, 3)
    flat = rgb.reshape(-1, 3)
    white = float((flat.min(axis=1) >= 245).mean())
    if white < 0.35:
        return None
    hue, sat, val = hsv[:, 0] * 360 / 256, hsv[:, 1] / 255, hsv[:, 2] / 255
    colored = (sat >= 0.08) & (val >= 0.35)
    pale = colored & (sat < 0.35) & (val >= 0.8)
    index = np.searchsorted(_HUE_EDGES, hue, side="right") % len(HUES)
    used = [h for i, h in enumerate(HUES) if ((index == i) & colored).mean() >= 0.01]
    top = []
    if colored.any():
        codes, counts = np.unique(flat[colored] // 32, axis=0, return_counts=True)
        for i in np.argsort(-counts, kind="stable")[:5]:
            if counts[i] / len(flat) >= 0.01:
                top.append("#" + "".join(f"{int(v) * 32 + 16:02x}" for v in codes[i]))
    ratio = width / height
    shape = ("wide" if ratio >= 1.6 else "landscape" if ratio >= 1.15
             else "square" if ratio >= 0.87 else "tall")
    fills = ("none" if not colored.any() else
             "pale" if pale.sum() / colored.sum() >= 0.5 else "saturated")
    return {"shape": shape, "fills": fills, "hues": used, "colors": top}


def search(term: str, limit: int, *, get=_http_get) -> list[dict]:
    query = f"({term}) AND OPEN_ACCESS:Y AND HAS_FT:Y sort_date:y"
    url = f"{API}/search?" + urllib.parse.urlencode(
        {"query": query, "format": "json", "pageSize": limit, "resultType": "lite"})
    hits = json.loads(get(url, HEADERS)).get("resultList", {}).get("result", [])
    return [h for h in hits if re.fullmatch(r"PMC\d+", h.get("pmcid") or "")]


def _load(path: Path) -> dict:
    state = {"schema": 2, "figures": 0, "seen": [], "features": {}, "combinations": {},
             "examples": {}, "styles": {"measured": 0, "shape": {}, "fills": {},
                                        "hues_per_figure": {}, "hues": {}, "colors": {}}}
    if path.exists():
        state.update(json.loads(path.read_text(encoding="utf-8")))
    return state


def _count(table: dict, key: str) -> None:
    table[key] = table.get(key, 0) + 1


def _add_style(styles: dict, st: dict) -> None:
    styles["measured"] += 1
    _count(styles["shape"], st["shape"])
    _count(styles["fills"], st["fills"])
    _count(styles["hues_per_figure"], str(len(st["hues"])))
    for h in st["hues"]:
        _count(styles["hues"], h)
    for c in st["colors"]:
        _count(styles["colors"], c)


def mine(state_dir: str | Path = "state", *, per_term: int = 100, max_papers: int = 60,
         get: Callable = _http_get) -> dict:
    """One daily step: read up to ``max_papers`` unseen papers and update the counts."""
    path = Path(state_dir) / STATE_FILE
    state = _load(path)
    seen = set(state["seen"])
    queues = []
    for term in SEARCH_TERMS:
        try:
            queues.append([h for h in search(term, per_term, get=get) if h["pmcid"] not in seen])
        except (FetchError, ValueError):
            continue
    if not queues:
        raise FetchError("every Europe PMC search failed")
    picked: dict[str, dict] = {}
    for rank in range(per_term):  # take terms in turn so one topic cannot fill the budget
        for q in queues:
            if rank < len(q) and len(picked) < max_papers:
                picked.setdefault(q[rank]["pmcid"], q[rank])
    read = added = styled = 0
    for pmcid, hit in picked.items():
        try:
            keys = files(pmcid, get=get)
            if "xml" not in keys:
                continue  # not in the open-access dataset yet; try again another day
            figs = figures(get(f"{S3}/{keys['xml']}", HEADERS))
        except (FetchError, ET.ParseError):
            continue
        read += 1
        seen.add(pmcid)
        for caption, href in figs:
            tags = features(caption)
            if tags is None:
                continue
            added += 1
            for tag in tags:
                _count(state["features"], tag)
                ex = [e for e in state["examples"].get(tag, []) if e["pmcid"] != pmcid]
                state["examples"][tag] = ([{"pmcid": pmcid, "doi": hit.get("doi", "")}]
                                          + ex)[:MAX_EXAMPLES]
            _count(state["combinations"], " + ".join(tags) or "plain")
            key = keys.get(href) or keys.get(href.rsplit(".", 1)[0])
            if not key:
                continue
            try:
                data = get(f"{S3}/{urllib.parse.quote(key)}", HEADERS)
                st = style(data) if len(data) <= MAX_IMAGE_BYTES else None
            except (FetchError, OSError, ValueError, Image.DecompressionBombError):
                continue
            if st:
                styled += 1
                _add_style(state["styles"], st)
    state["figures"] += added
    state["seen"] = sorted(seen)
    state["updated_on"] = date.today().isoformat()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8", newline="\n")
    return {"papers_read": read, "figures_added": added, "figures_styled": styled,
            "figures_total": state["figures"]}


if __name__ == "__main__":
    import sys

    print(json.dumps(mine(sys.argv[1] if len(sys.argv) > 1 else "state")))
