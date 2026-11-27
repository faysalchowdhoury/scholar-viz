import json
import urllib.error
from pathlib import Path

import pytest

from scholar_viz import stream_miner as sm

EX = Path(__file__).resolve().parents[1] / "examples" / "sample_viz_stream.jsonl"

OPENALEX = {"results": [{
    "id": "https://openalex.org/W1", "doi": "https://doi.org/10.1/abc", "title": "Raincloud plots",
    "publication_year": 2026,
    "primary_location": {"source": {"display_name": "Nature Methods"}},
    "abstract_inverted_index": {"We": [0], "use": [1], "violin": [2], "plots": [3]},
}]}
CROSSREF = {"message": {"items": [{
    "DOI": "10.2/xyz", "title": ["A Sankey diagram study"],
    "abstract": "<jats:p>We draw an alluvial diagram.</jats:p>",
    "container-title": ["IEEE Transactions on Visualization"],
    "published": {"date-parts": [[2025, 4]]},
}]}}
S2 = {"data": [{"title": "Pareto front of models", "abstract": "multi-objective trade-off",
                "venue": "NeurIPS", "year": 2024, "externalIds": {"DOI": "10.3/s2"}}]}
ARXIV = (
    b'<?xml version="1.0" encoding="UTF-8"?>'
    b'<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">'
    b"<entry><id>http://arxiv.org/abs/2601.00001v1</id>"
    b"<published>2026-01-02T00:00:00Z</published>"
    b"<title>Phase portrait   analysis</title><summary>We show a confusion matrix.</summary>"
    b'<arxiv:primary_category term="cs.LG"/></entry></feed>'
)


def fake_get(payload):
    def get(url, headers=None, **kw):
        get.calls.append((url, headers))
        return payload if isinstance(payload, bytes) else json.dumps(payload).encode()

    get.calls = []
    return get


def test_openalex_parsing_and_key(monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", "k123")
    get = fake_get(OPENALEX)
    p = sm.fetch_openalex("heatmap", 5, get=get)[0]
    assert p.abstract == "We use violin plots"
    assert p.venue == "Nature Methods" and p.doi == "10.1/abc"
    url = get.calls[0][0]
    assert "is_oa%3Atrue" in url and "publication_date%3Adesc" in url and "api_key=k123" in url


def test_crossref_parsing():
    get = fake_get(CROSSREF)
    p = sm.fetch_crossref("sankey", 5, get=get)[0]
    assert p.abstract == "We draw an alluvial diagram." and p.year == 2025
    assert "type%3Ajournal-article" in get.calls[0][0]


def test_semanticscholar_key_header(monkeypatch):
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "s2key")
    get = fake_get(S2)
    p = sm.fetch_semanticscholar("pareto", 5, get=get)[0]
    assert p.doi == "10.3/s2" and get.calls[0][1] == {"x-api-key": "s2key"}


def test_arxiv_parsing_and_rate_limit(monkeypatch):
    slept = []
    ticks = iter([100.0, 100.5, 101.0, 101.2])
    monkeypatch.setattr(sm, "_last_arxiv_call", [0.0])
    get = fake_get(ARXIV)
    kw = dict(get=get, sleep=slept.append, clock=lambda: next(ticks))
    p = sm.fetch_arxiv("phase", 5, **kw)[0]
    assert p.title == "Phase portrait analysis" and p.venue == "arXiv cs.LG"
    sm.fetch_arxiv("phase", 5, **kw)
    assert slept and slept[0] == pytest.approx(sm.ARXIV_MIN_INTERVAL_S - 0.5)


def test_http_backoff_on_429(monkeypatch):
    calls, sleeps = [], []

    def fake_urlopen(req, timeout):
        calls.append(req.full_url)
        raise urllib.error.HTTPError(req.full_url, 429, "Too Many", {}, None)

    monkeypatch.setattr(sm.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(sm.FetchError):
        sm._http_get("https://x.test/a", retries=2, backoff=1.0, sleep=sleeps.append)
    assert len(calls) == 3 and sleeps == [1.0, 2.0]


def test_http_no_retry_on_404(monkeypatch):
    calls = []

    def fake_urlopen(req, timeout):
        calls.append(1)
        raise urllib.error.HTTPError(req.full_url, 404, "nf", {}, None)

    monkeypatch.setattr(sm.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(sm.FetchError):
        sm._http_get("https://x.test/a", retries=3, sleep=lambda s: None)
    assert len(calls) == 1


def test_auto_falls_back_across_sources():
    def broken(q, n):
        raise sm.FetchError("throttled")

    def ok(q, n):
        return [sm.Paper("Sankey diagram", source="crossref", venue="J")]

    fetchers = {"openalex": broken, "crossref": ok, "semanticscholar": ok, "arxiv": ok}
    out = list(sm.stream_batches("auto", max_batches=1, step=0, fetchers=fetchers))
    assert [log.source for log, _ in out] == ["openalex", "crossref"]
    assert out[0][0].error and len(out[1][1]) == 1


def test_file_source_and_extraction():
    batches = list(sm.stream_batches("file", path=EX, max_batches=3, per_batch=4))
    papers = [p for _, b in batches for p in b]
    assert len(papers) == 6
    idioms = [i for p in papers for i in sm.extract_idioms(p)]
    assert {i.kind for i in idioms} == {"plot", "diagram", "table"}
    types = {i.chart_type for i in idioms}
    assert {"raincloud plot", "Pareto frontier", "Sankey diagram", "forest plot",
            "dual-stream fusion network", "closed-loop block diagram"} <= types
    first = sm.extract_idioms(papers[0])[0]
    assert first.doi == "10.0000/example.0001" and first.topology == "multi-panel grid"
