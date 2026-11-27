"""Keyless multi-source literature miner for visual-representation idioms.

Sources (all free, public, stdlib-only clients):

* OpenAlex Works API      - ~250k journals, open-access works, newest first
* Crossref REST API       - journal articles with abstracts, polite User-Agent
* Semantic Scholar Graph  - cross-disciplinary paper search
* arXiv Atom API          - strict 1 request / 3 s, exponential backoff on 429/5xx
* Local JSONL file        - deterministic offline stream for CI and tests

What is mined: titles and abstracts are scanned with a curated lexicon of
figure, diagram and table idioms (e.g. "raincloud plot", "Pareto front",
"ablation table").  Each hit becomes a *candidate visual representation*
with its chart type, encoding channels, panel topology and provenance
(journal, DOI, source API).  Figure images themselves are not downloaded.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

USER_AGENT = "scholar-viz/0.1 (+https://github.com/faysalchowdhoury/scholar-viz)"
ARXIV_MIN_INTERVAL_S = 3.2
SOURCES = ("openalex", "crossref", "semanticscholar", "arxiv")

#: Rotating search phrases that steer each batch toward papers about figures/tables.
VIZ_QUERIES = (
    "visualization", "ablation study", "heatmap", "Pareto front", "Sankey diagram",
    "violin plot", "confusion matrix", "architecture diagram", "phase portrait",
    "small multiples", "chord diagram", "raincloud plot", "forest plot",
    "uncertainty visualization", "embedding visualization", "benchmark comparison table",
    "attention map", "multi-objective trade-off", "latency breakdown", "dual-stream network",
    "feedback control loop", "ridgeline plot", "parallel coordinates", "calibration curve",
)


@dataclass
class Paper:
    title: str
    abstract: str = ""
    venue: str = ""
    doi: str = ""
    year: int | None = None
    source: str = ""
    url: str = ""

    def text(self) -> str:
        return f"{self.title}. {self.abstract}"


@dataclass
class Idiom:
    kind: str            # plot | diagram | table
    family: str
    chart_type: str
    renderer: str        # plot_recipes / diagram pattern / table layout used to synthesise
    encodings: list[str] = field(default_factory=list)
    topology: str = "single-panel"
    journal: str = ""
    doi: str = ""
    source: str = ""
    year: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- lexicon
# (regex, kind, family, chart_type, renderer)
LEXICON: tuple[tuple[str, str, str, str, str], ...] = (
    (r"rain ?cloud", "plot", "distribution", "raincloud plot", "raincloud"),
    (r"violin plot", "plot", "distribution", "half-violin plot", "raincloud"),
    (r"box ?(?:and[- ]whisker )?plots?", "plot", "distribution", "box plot with jitter",
     "raincloud"),
    (r"beeswarm|swarm plot|strip plot", "plot", "distribution", "beeswarm plot", "raincloud"),
    (r"ridgeline|joy ?plot", "plot", "distribution", "ridgeline plot", "ridgeline"),
    (r"kernel density|density estimate", "plot", "distribution", "density ridges", "ridgeline"),
    (r"histograms?", "plot", "distribution", "histogram", "ridgeline"),
    (r"pareto[- ](?:front|frontier|optimal)", "plot", "trade-off", "Pareto frontier",
     "pareto_frontier"),
    (r"multi-?objective|trade-?offs?", "plot", "trade-off", "multi-objective trade-off plot",
     "pareto_frontier"),
    (r"accuracy[- ](?:vs\.?|versus)[- ]latency|accuracy[- ]efficiency", "plot", "trade-off",
     "accuracy-efficiency scatter", "pareto_frontier"),
    (r"ablation", "plot", "ablation", "ablation waterfall", "ablation_waterfall"),
    (r"waterfall (?:chart|plot)", "plot", "ablation", "waterfall chart", "ablation_waterfall"),
    (r"lollipop", "plot", "comparison", "lollipop chart", "lollipop"),
    (r"bar (?:chart|plot|graph)s?", "plot", "comparison", "sorted lollipop (bar replacement)",
     "lollipop"),
    (r"feature importance|shap", "plot", "comparison", "feature-importance lollipop", "lollipop"),
    (r"confusion matri(?:x|ces)", "plot", "matrix", "annotated confusion matrix",
     "annotated_heatmap"),
    (r"correlation matri(?:x|ces)|correlogram", "plot", "matrix", "clustered correlation heatmap",
     "annotated_heatmap"),
    (r"heat ?maps?", "plot", "matrix", "annotated heatmap", "annotated_heatmap"),
    (r"attention (?:map|weights|matri)", "plot", "matrix", "attention heatmap",
     "annotated_heatmap"),
    (r"saliency|grad-?cam", "plot", "matrix", "saliency map", "annotated_heatmap"),
    (r"small multiples|facet(?:ed)? (?:grid|plot)", "plot", "trajectory", "small multiples",
     "trajectory_panel"),
    (r"learning curves?|training curves?|convergence (?:plot|curve)", "plot", "trajectory",
     "direct-labelled learning curves", "trajectory_panel"),
    (r"time[- ]series", "plot", "trajectory", "time-series small multiples", "trajectory_panel"),
    (r"roc curves?|precision[- ]recall", "plot", "trajectory", "ROC / PR curves",
     "trajectory_panel"),
    (r"calibration (?:curve|plot)|reliability diagram", "plot", "trajectory",
     "reliability diagram", "trajectory_panel"),
    (r"phase (?:portrait|plane|space)", "plot", "dynamics", "phase portrait", "phase_portrait"),
    (r"vector field|stream ?lines?", "plot", "dynamics", "streamline field", "phase_portrait"),
    (r"limit cycle|attractor|bifurcation", "plot", "dynamics", "attractor phase portrait",
     "phase_portrait"),
    (r"sankey", "plot", "flow", "Sankey diagram", "sankey"),
    (r"alluvial", "plot", "flow", "alluvial diagram", "sankey"),
    (r"flow diagram|energy flow|material flow", "plot", "flow", "flow diagram", "sankey"),
    (r"chord diagram|circos", "plot", "flow", "chord diagram", "chord"),
    (r"interaction network|co-?occurrence", "plot", "flow", "co-occurrence chord", "chord"),
    (r"forest plot", "plot", "effect", "forest plot", "forest_plot"),
    (r"meta-?analysis|effect sizes?|odds ratio", "plot", "effect", "effect-size forest plot",
     "forest_plot"),
    (r"confidence intervals?", "plot", "effect", "interval plot", "forest_plot"),
    (r"t-?sne|umap|embedding (?:space|visuali)", "plot", "embedding", "2-D embedding scatter",
     "pareto_frontier"),
    (r"scatter ?plots?", "plot", "embedding", "annotated scatter", "pareto_frontier"),
    # diagrams
    (r"architecture|network design|block diagram", "diagram", "architecture",
     "architecture block diagram", "pipeline"),
    (r"pipeline|workflow|framework overview", "diagram", "pipeline", "end-to-end pipeline",
     "pipeline"),
    (r"encoder[- ]decoder|u-?net|transformer", "diagram", "architecture",
     "encoder-decoder schematic", "pipeline"),
    (r"dual[- ]stream|two[- ]stream|multi[- ]modal fusion|cross[- ]modal", "diagram",
     "architecture", "dual-stream fusion network", "dual_stream"),
    (r"multi[- ]head|multi[- ]task", "diagram", "architecture", "multi-head network",
     "dual_stream"),
    (r"feedback (?:control|loop)|closed[- ]loop|pid controller|model predictive",
     "diagram", "control", "closed-loop block diagram", "feedback_loop"),
    (r"latency|real[- ]time|timing analysis|end-to-end delay", "diagram", "timing",
     "latency budget timeline", "latency_timeline"),
    (r"intrusion detection|anomaly detection|threat model", "diagram", "security",
     "detection pipeline", "pipeline"),
    # tables
    (r"benchmark|state[- ]of[- ]the[- ]art comparison|leaderboard", "table", "benchmark",
     "benchmark table (best bold / second underlined)", "benchmark"),
    (r"ablation (?:table|study|studies|experiments?)", "table", "ablation",
     "ablation table with component check-marks", "ablation"),
    (r"hyper-?parameters?", "table", "configuration", "hyper-parameter table", "configuration"),
    (r"mean (?:±|\+/-|and standard deviation)|standard deviations?", "table", "statistics",
     "mean ± std results table", "benchmark"),
    (r"statistical(?:ly)? significan|p[- ]values?|wilcoxon|t-test", "table", "statistics",
     "significance-annotated table", "benchmark"),
    (r"computational cost|flops|parameter count|inference time", "table", "efficiency",
     "efficiency table with sparkbars", "benchmark"),
)
_COMPILED = [(re.compile(rf"\b(?:{p})", re.IGNORECASE), *rest) for p, *rest in LEXICON]

ENCODINGS = (
    (r"colou?r", "color"), (r"\bsize\b|bubble", "size"), (r"shape|marker", "shape"),
    (r"uncertaint|confidence|error bars?|credible", "uncertainty-band"),
    (r"annotat|label", "annotation"), (r"log(?:arithmic)?[- ]scale", "log-scale"),
    (r"significan|p[- ]value", "significance-marker"), (r"cluster|dendrogram", "clustering"),
    (r"interactiv", "interactive"), (r"animat|temporal|over time|dynamic", "temporal"),
    (r"spatial|geograph|map\b", "spatial"), (r"hierarch", "hierarchy"),
    (r"distribution", "distribution"), (r"rank", "ranking"),
)
_ENC_COMPILED = [(re.compile(p, re.IGNORECASE), name) for p, name in ENCODINGS]
_TOPOLOGY = (
    (re.compile(r"small multiples|facet|grid of|panel(?:s)? \(?[a-f]\)?|multi[- ]panel",
                re.IGNORECASE), "multi-panel grid"),
    (re.compile(r"inset", re.IGNORECASE), "inset"),
    (re.compile(r"side[- ]by[- ]side|paired|twin", re.IGNORECASE), "paired panels"),
)


def extract_idioms(paper: Paper) -> list[Idiom]:
    """Candidate visual representations mentioned in a paper's title/abstract."""
    text = paper.text()
    encs = sorted({name for rx, name in _ENC_COMPILED if rx.search(text)})
    topology = next((name for rx, name in _TOPOLOGY if rx.search(text)), "single-panel")
    found: dict[str, Idiom] = {}
    for rx, kind, family, chart_type, renderer in _COMPILED:
        if rx.search(text) and chart_type not in found:
            found[chart_type] = Idiom(kind, family, chart_type, renderer, encs, topology,
                                      paper.venue, paper.doi, paper.source, paper.year)
    return list(found.values())


# --------------------------------------------------------------------------- http
class FetchError(RuntimeError):
    pass


def _http_get(url: str, headers: dict | None = None, *, retries: int = 3, backoff: float = 2.0,
              timeout: float = 20.0, sleep: Callable[[float], None] = time.sleep) -> bytes:
    """GET with exponential backoff on HTTP 429/5xx and transient network errors."""
    hdrs = {"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"}
    hdrs.update(headers or {})
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers=hdrs)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
                if resp.headers.get("Content-Encoding") == "gzip":
                    data = gzip.decompress(data)
                return data
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code != 429 and exc.code < 500:
                break
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            delay = float(retry_after) if retry_after and retry_after.isdigit() else \
                backoff * (2 ** attempt)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last = exc
            delay = backoff * (2 ** attempt)
        if attempt < retries:
            sleep(min(delay, 30.0))
    raise FetchError(f"GET failed for {url.split('?')[0]}: {last}")


def _strip_tags(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s or "")).strip()


# --------------------------------------------------------------------------- sources
def fetch_openalex(query: str, limit: int = 40, *, get=_http_get) -> list[Paper]:
    params = {
        "filter": "is_oa:true,has_abstract:true",
        "sort": "publication_date:desc",
        "search": query,
        "per-page": str(min(limit, 200)),
        "select": "id,doi,title,publication_year,primary_location,abstract_inverted_index",
    }
    key = os.environ.get("OPENALEX_API_KEY")
    if key:
        params["api_key"] = key
    data = json.loads(get("https://api.openalex.org/works?" + urllib.parse.urlencode(params)))
    papers = []
    for w in data.get("results", []):
        inv = w.get("abstract_inverted_index") or {}
        pos = sorted((i, word) for word, idx in inv.items() for i in idx)
        src = ((w.get("primary_location") or {}).get("source") or {})
        papers.append(Paper(
            title=w.get("title") or "", abstract=" ".join(word for _, word in pos),
            venue=src.get("display_name") or "", doi=(w.get("doi") or "").replace(
                "https://doi.org/", ""), year=w.get("publication_year"), source="openalex",
            url=w.get("id") or ""))
    return papers


def fetch_crossref(query: str, limit: int = 40, *, get=_http_get) -> list[Paper]:
    params = {
        "query": query, "filter": "type:journal-article,has-abstract:true",
        "sort": "published", "order": "desc", "rows": str(min(limit, 100)),
        "select": "DOI,title,abstract,container-title,publisher,published,URL",
    }
    mailto = os.environ.get("CROSSREF_MAILTO")
    if mailto:
        params["mailto"] = mailto
    data = json.loads(get("https://api.crossref.org/works?" + urllib.parse.urlencode(params)))
    papers = []
    for it in data.get("message", {}).get("items", []):
        parts = (it.get("published") or {}).get("date-parts") or [[None]]
        papers.append(Paper(
            title=" ".join(it.get("title") or []), abstract=_strip_tags(it.get("abstract", "")),
            venue=" ".join(it.get("container-title") or []) or it.get("publisher", ""),
            doi=it.get("DOI", ""), year=parts[0][0] if parts and parts[0] else None,
            source="crossref", url=it.get("URL", "")))
    return papers


def fetch_semanticscholar(query: str, limit: int = 40, *, get=_http_get) -> list[Paper]:
    params = {"query": query, "limit": str(min(limit, 100)),
              "fields": "title,abstract,venue,year,externalIds,journal,url"}
    headers = {}
    key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
    if key:
        headers["x-api-key"] = key
    url = "https://api.semanticscholar.org/graph/v1/paper/search?" + urllib.parse.urlencode(params)
    # keyless requests share a global pool and are often throttled: fail fast and fall back
    data = json.loads(get(url, headers, retries=3 if key else 1, backoff=1.5))
    papers = []
    for p in data.get("data", []) or []:
        venue = p.get("venue") or ((p.get("journal") or {}).get("name") or "")
        papers.append(Paper(
            title=p.get("title") or "", abstract=p.get("abstract") or "", venue=venue,
            doi=(p.get("externalIds") or {}).get("DOI", "") or "", year=p.get("year"),
            source="semanticscholar", url=p.get("url") or ""))
    return papers


_ATOM = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
_last_arxiv_call = [0.0]


def fetch_arxiv(query: str, limit: int = 40, *, get=_http_get,
                sleep: Callable[[float], None] = time.sleep,
                clock: Callable[[], float] = time.monotonic) -> list[Paper]:
    wait = ARXIV_MIN_INTERVAL_S - (clock() - _last_arxiv_call[0])
    if _last_arxiv_call[0] and wait > 0:
        sleep(wait)
    params = {"search_query": f'all:"{query}"', "sortBy": "submittedDate",
              "sortOrder": "descending", "start": "0", "max_results": str(min(limit, 100))}
    try:
        raw = get("https://export.arxiv.org/api/query?" + urllib.parse.urlencode(params))
    finally:
        _last_arxiv_call[0] = clock()
    root = ET.fromstring(raw)
    papers = []
    for e in root.findall("a:entry", _ATOM):
        cat = e.find("arxiv:primary_category", _ATOM)
        doi = e.find("arxiv:doi", _ATOM)
        jref = e.find("arxiv:journal_ref", _ATOM)
        published = (e.findtext("a:published", "", _ATOM) or "")[:4]
        venue = (jref.text.strip() if jref is not None and jref.text else
                 f"arXiv {cat.get('term')}" if cat is not None else "arXiv")
        papers.append(Paper(
            title=" ".join((e.findtext("a:title", "", _ATOM) or "").split()),
            abstract=" ".join((e.findtext("a:summary", "", _ATOM) or "").split()),
            venue=venue, doi=doi.text if doi is not None and doi.text else "",
            year=int(published) if published.isdigit() else None, source="arxiv",
            url=e.findtext("a:id", "", _ATOM) or ""))
    return papers


def read_jsonl(path: str | Path) -> list[Paper]:
    papers = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        d = json.loads(line)
        papers.append(Paper(**{k: d.get(k) for k in Paper.__dataclass_fields__ if k in d}))
        papers[-1].source = papers[-1].source or "file"
    return papers


FETCHERS: dict[str, Callable[..., list[Paper]]] = {
    "openalex": fetch_openalex,
    "crossref": fetch_crossref,
    "semanticscholar": fetch_semanticscholar,
    "arxiv": fetch_arxiv,
}


@dataclass
class BatchLog:
    source: str
    query: str
    papers: int = 0
    error: str = ""


def stream_batches(source: str = "auto", *, path: str | Path | None = None, max_batches: int = 3,
                   per_batch: int = 40, step: int = 0,
                   fetchers: dict[str, Callable[..., list[Paper]]] | None = None,
                   ) -> Iterator[tuple[BatchLog, list[Paper]]]:
    """Yield ``(log, papers)`` batches.

    ``auto`` rotates the starting source by ``step`` and, if a source fails or is
    throttled, falls back through the remaining sources for that batch.
    """
    fetchers = fetchers or FETCHERS
    if source == "file":
        if path is None:
            raise ValueError("--source file requires --path")
        papers = read_jsonl(path)
        for b in range(max_batches):
            chunk = papers[b * per_batch:(b + 1) * per_batch]
            if not chunk:
                break
            yield BatchLog("file", str(path), len(chunk)), chunk
        return
    order = list(SOURCES) if source == "auto" else [source]
    for b in range(max_batches):
        query = VIZ_QUERIES[(step * 5 + b) % len(VIZ_QUERIES)]
        start = (step + b) % len(order)
        rotation = order[start:] + order[:start] if source == "auto" else order
        for name in rotation:
            log = BatchLog(name, query)
            try:
                papers = fetchers[name](query, per_batch)
            except (FetchError, ValueError, ET.ParseError, KeyError) as exc:
                log.error = str(exc)[:200]
                yield log, []
                continue
            log.papers = len(papers)
            yield log, papers
            if papers:
                break
