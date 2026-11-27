"""Novelty- and critic-guided cookbook trainer.

One ``run_live`` call is one *step*: mine a few batches of papers, turn every
visual idiom found into a concrete template (Matplotlib, TikZ or booktabs),
render it, pass it through the critic, and persist only recipes that are
aesthetically sound, layout-clean and genuinely new.  All state lives in
plain JSON/JSONL files so a stateless CI runner can commit it back to git.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from . import diagram_engine as de
from . import plot_recipes as pr
from . import stream_miner as sm
from . import table_engine as te
from . import viz_critic as vc
from .journal_styles import add_panel_labels, get_style, journal_context

CAP = 500
JOURNAL_LIST_CAP = 5000
FILES = {
    "plot": ("viz_cookbook.json", "recipes"),
    "diagram": ("diagram_patterns.json", "patterns"),
    "table": ("table_templates.json", "templates"),
}

PLOT_INPUTS = {
    "raincloud": '{"groups": {"<condition>": [<values>], ...}, "ylabel": "<quantity (unit)>"}',
    "ridgeline": '{"groups": {"<condition>": [<values>], ...}, "xlabel": "<quantity (unit)>"}',
    "pareto_frontier": '{"points": [[x, y], ...], "maximize": [false, false], '
                       '"xlabel": "<cost (unit)>", "ylabel": "<error (unit)>"}',
    "ablation_waterfall": '{"baseline": <value>, "deltas": {"+<component>": <delta>, ...}, '
                          '"ylabel": "<metric (unit)>"}',
    "lollipop": '{"values": {"<item>": <value>, ...}, "xlabel": "<metric (unit)>"}',
    "annotated_heatmap": '{"matrix": [[...]], "row_labels": [...], "pvalues": [[...]], '
                         '"cbar_label": "<quantity>"}',
    "trajectory_panel": '{"series": {"<name>": [[x...], [y...]], ...}, '
                        '"xlabel": "<x (unit)>", "ylabel": "<y (unit)>"}',
    "phase_portrait": '{"trajectories": {"<name>": [[x...], [dx...]]}, '
                      '"xlabel": "<state (unit)>", "ylabel": "<rate (unit/s)>"}',
    "sankey": '{"flows": [["<source>", "<target>", <amount>], ...]}',
    "chord": '{"matrix": [[...]], "labels": [...]}',
    "forest_plot": '{"estimates": {"<study>": [<est>, <lo>, <hi>], ...}, '
                   '"xlabel": "<effect (unit)>"}',
}


def _now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48]


def recipe_id(idiom: dict) -> str:
    sig = json.dumps([idiom["kind"], idiom["chart_type"], idiom.get("topology"),
                      sorted(idiom.get("encodings") or [])])
    return f"{idiom['kind']}-{_slug(idiom['chart_type'])}-{hashlib.sha1(sig.encode()).hexdigest()[:6]}"


# --------------------------------------------------------------------------- state io
def _read_json(path: Path, default):
    if path.exists() and path.stat().st_size:
        return json.loads(path.read_text(encoding="utf-8"))
    return default


def _write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def load_state(state_dir: str | Path) -> dict:
    d = Path(state_dir)
    meta = _read_json(d / FILES["plot"][0], {})
    state = {
        "meta": {k: v for k, v in meta.items() if k != "recipes"},
        "plot": meta.get("recipes", []),
        "diagram": _read_json(d / FILES["diagram"][0], {}).get("patterns", []),
        "table": _read_json(d / FILES["table"][0], {}).get("templates", []),
    }
    m = state["meta"]
    m.setdefault("schema", 1)
    m.setdefault("step", 0)
    m.setdefault("journals", [])
    m.setdefault("journals_sampled", len(m["journals"]))
    m.setdefault("papers_seen", 0)
    m.setdefault("sources", {})
    m.setdefault("flows", {})
    m.setdefault("cooccurrence", {})
    return state


def all_recipes(state: dict) -> list[dict]:
    return state["plot"] + state["diagram"] + state["table"]


def _summary(state: dict) -> dict:
    recs = all_recipes(state)
    mean = float(np.mean([r["aesthetic"] for r in recs])) if recs else 0.0
    return {
        "total_recipes": len(recs),
        "plot_recipes": len(state["plot"]),
        "diagram_patterns": len(state["diagram"]),
        "table_templates": len(state["table"]),
        "mean_aesthetic_score": round(mean, 1),
    }


def save_state(state: dict, state_dir: str | Path) -> None:
    d = Path(state_dir)
    d.mkdir(parents=True, exist_ok=True)
    m = state["meta"]
    m.update(_summary(state))
    m["updated_at"] = _now()
    head = {k: m[k] for k in ("schema", "step", "updated_at", "total_recipes", "plot_recipes",
                              "diagram_patterns", "table_templates", "journals_sampled",
                              "papers_seen", "mean_aesthetic_score")}
    rest = {k: v for k, v in m.items() if k not in head}
    _write_json(d / FILES["plot"][0], {**head, **rest, "recipes": state["plot"]})
    for kind in ("diagram", "table"):
        fname, key = FILES[kind]
        _write_json(d / fname, {"schema": 1, "step": m["step"], "updated_at": m["updated_at"],
                                "total": len(state[kind]), key: state[kind]})


# --------------------------------------------------------------------------- synthesis
def _plot_template(idiom: dict) -> str:
    r = idiom["renderer"]
    multi = idiom.get("topology") == "multi-panel grid"
    extra = []
    if "log-scale" in (idiom.get("encodings") or []):
        extra.append('    ax.set_yscale("log")  # log-scale encoding reported by the source')
    if multi:
        body = [
            "    fig, axes = plt.subplots(1, len(panels), figsize=style.figsize(columns=2, "
            "aspect=0.32))",
            "    for ax, kwargs in zip(axes, panels):",
            f"        pr.{r}(ax=ax, **kwargs)",
            "    js.add_panel_labels(axes, style)",
        ]
        load = "panels = json.load(fh)  # list of per-panel argument objects"
    else:
        body = [
            "    fig, ax = plt.subplots(figsize=style.figsize(columns=1, aspect=0.7))",
            f"    pr.{r}(ax=ax, **kwargs)",
            *extra,
            "    js.add_panel_labels([ax], style)",
        ]
        load = "kwargs = json.load(fh)"
    src = idiom.get("journal") or "seed"
    doi = f" (doi:{idiom['doi']})" if idiom.get("doi") else ""
    return "\n".join([
        f'"""{idiom["chart_type"]} - scholar-viz recipe ({idiom["family"]}).',
        f"Encodings: {', '.join(idiom.get('encodings') or []) or 'position'}; "
        f"topology: {idiom.get('topology')}.",
        f"Idiom observed in: {src}{doi}.",
        "Populate INPUT only from your own experiment files or a verified public dataset.",
        '"""',
        "import json",
        "",
        "import matplotlib",
        "",
        'matplotlib.use("Agg")',
        "import matplotlib.pyplot as plt",
        "",
        "from scholar_viz import journal_styles as js",
        "from scholar_viz import plot_recipes as pr",
        "",
        f'INPUT = "{r}_input.json"  # {PLOT_INPUTS.get(r, "keyword arguments")}',
        'with open(INPUT, encoding="utf-8") as fh:',
        f"    {load}",
        'with js.journal_context("nature") as style:',
        *body,
        f'    fig.savefig("{_slug(idiom["chart_type"])}.pdf")',
        f'    fig.savefig("{_slug(idiom["chart_type"])}.png", dpi=style.clamp_dpi(600))',
        "",
    ])


_DUAL = dict(
    stream_a=[de.Stage("Modality A", "input", "B×T×d_a", "data"),
              de.Stage("Encoder A", "", "B×d", "model")],
    stream_b=[de.Stage("Modality B", "input", "B×T×d_b", "data"),
              de.Stage("Encoder B", "", "B×d", "model")],
    fusion=de.Stage("Fusion", "cross-attention", "B×2d", "fusion"),
    heads=[de.Stage("Task head 1", "", "", "safety"), de.Stage("Task head 2", "", "", "deploy")],
)
_TIMELINE_PROBE = [("Sense", 0.0, 2.0), ("Infer", 2.0, 6.0), ("Verify", 8.0, 1.5),
                   ("Actuate", 9.5, 1.0)]


def _diagram_assets(idiom: dict):
    """Return (tikz_template, python_snippet, preview_fn, tikz_for_scoring)."""
    r, fam = idiom["renderer"], idiom["family"]
    if r == "dual_stream":
        tikz = de.tikz_dual_stream(**_DUAL)
        py = "de.tikz_dual_stream(stream_a, stream_b, fusion, heads)  # Stage lists"
        return tikz, py, lambda ax: de.render_dual_stream(**_DUAL, ax=ax), tikz
    if r == "feedback_loop":
        tikz = de.tikz_feedback_loop()
        return tikz, "de.tikz_feedback_loop(controller=..., plant=..., sensor=...)", \
            lambda ax: de.render_feedback_loop(ax=ax), tikz
    if r == "latency_timeline":
        py = ("events = [(name, start, duration) for name, start, duration in "
              "csv.reader(open('latency_events.csv'))]  # measured, not assumed\n"
              "tikz = de.tikz_latency_timeline(events, unit='ms', deadline=<budget>)")
        probe = de.tikz_latency_timeline(_TIMELINE_PROBE, deadline=12.0)
        return "% data-driven: generate with the python snippet below\n" + py, py, \
            lambda ax: de.render_timeline(_TIMELINE_PROBE, ax=ax, deadline=12.0), probe
    preset = "cyber_pipeline" if fam == "security" else \
        "control_pipeline" if fam == "control" else "ml_pipeline"
    stages = de.PRESETS[preset]
    tikz = de.tikz_pipeline(stages)
    return tikz, f"de.tikz_pipeline(de.PRESETS['{preset}'])", \
        lambda ax: de.render_pipeline(stages, ax=ax), tikz


_TABLE_PROBE_ROWS = [
    {"method": "A", "m1": 0.812, "m1_std": 0.004, "m2": 71.2, "m3": 12.5},
    {"method": "B", "m1": 0.845, "m1_std": 0.006, "m2": 69.8, "m3": 9.1},
    {"method": "C", "m1": 0.861, "m1_std": 0.003, "m2": 73.4, "m3": 15.7},
]


def _table_assets(idiom: dict):
    layout = idiom["renderer"]
    metrics = [te.MetricSpec("m1", "Metric 1", "up"), te.MetricSpec("m2", "Metric 2", "up", "%"),
               te.MetricSpec("m3", "Latency", "down", "ms")]
    spark = "m1" if "sparkbar" in idiom["chart_type"] or idiom["family"] == "efficiency" else None
    probe = te.to_booktabs(_TABLE_PROBE_ROWS, metrics, sparkbar_metric=spark)
    skel = te.skeleton(["Metric 1", "Metric 2", "Latency (ms)"],
                       layout="ablation" if layout == "ablation" else "benchmark",
                       directions={"Metric 1": "up", "Metric 2": "up", "Latency (ms)": "down"})
    py = ("rows = te.load_results('results.csv')  # your measured results\n"
          "tex = te.to_booktabs(rows, [te.MetricSpec('acc', 'Acc.', 'up', '%'), ...]"
          + (f", sparkbar_metric='{spark}'" if spark else "") + ")")
    return skel, py, probe


class _ProbeCache:
    def __init__(self) -> None:
        self.cache: dict[str, tuple[vc.AestheticReport, vc.LayoutReport]] = {}

    def get(self, key: str, draw: Callable, journal: str = "nature", figsize=None):
        if key not in self.cache:
            with journal_context(journal) as style:
                fig, ax = plt.subplots(figsize=figsize or style.figsize(1, 0.7))
                draw(ax)
                if ax.axison:
                    add_panel_labels([ax], style)
                rep = vc.score_figure(fig, journal)
                lay = vc.layout_check(fig)
                plt.close(fig)
            self.cache[key] = (rep, lay)
        return self.cache[key]


def synthesize(idiom: dict, probes: _ProbeCache) -> tuple[dict, list, vc.LayoutReport]:
    """Turn an idiom into a recipe record plus its critic inputs."""
    kind = idiom["kind"]
    rec = {
        "id": recipe_id(idiom), "kind": kind, "family": idiom["family"],
        "chart_type": idiom["chart_type"], "renderer": idiom["renderer"],
        "encodings": sorted(idiom.get("encodings") or []),
        "topology": idiom.get("topology") or "single-panel",
    }
    if kind == "plot":
        rec["template_language"] = "python"
        rec["template"] = _plot_template(idiom)
        fig_rep, lay = probes.get(f"plot:{idiom['renderer']}",
                                  lambda ax: pr.layout_probe(idiom["renderer"], ax))
        reports = [vc.score_matplotlib_source(rec["template"]), fig_rep]
    elif kind == "diagram":
        tikz, py, preview, scored = _diagram_assets(idiom)
        rec["template_language"] = "latex-tikz"
        rec["template"] = tikz
        rec["python"] = py
        w = get_style("nature").double_col_in
        fig_rep, lay = probes.get(f"diagram:{idiom['renderer']}:{idiom['family']}", preview,
                                  figsize=(w, 1.0 if idiom["renderer"] == "pipeline" else 1.7))
        reports = [vc.score_tikz(scored), fig_rep]
    else:
        skel, py, probe_tex = _table_assets(idiom)
        rec["template_language"] = "latex-booktabs"
        rec["template"] = skel
        rec["python"] = py
        lay = vc.LayoutReport()
        reports = [vc.score_latex_table(probe_tex), vc.score_latex_table(skel)]
    return rec, reports, lay


def _provenance(idiom: dict) -> dict:
    return {k: idiom.get(k) for k in ("journal", "doi", "source", "year") if idiom.get(k)}


def _merge_support(target: dict, idiom: dict, step: int) -> None:
    target["support"] = target.get("support", 0) + 1
    target["last_seen_step"] = step
    prov = _provenance(idiom)
    srcs = target.setdefault("sources", [])
    if prov and prov not in srcs:
        srcs.append(prov)
        del srcs[:-5]


def _cap(items: list[dict]) -> list[dict]:
    if len(items) <= CAP:
        return items
    keep = sorted(items, key=lambda r: (r.get("origin") == "seed", r["aesthetic"] *
                                        (1 + np.log1p(r.get("support", 1))), r["novelty"]),
                  reverse=True)[:CAP]
    ids = {r["id"] for r in keep}
    return [r for r in items if r["id"] in ids]


def train_on_idioms(state: dict, idioms: Iterable[dict], *, step: int, origin: str = "mined",
                    probes: _ProbeCache | None = None,
                    aesthetic_min: float = vc.AESTHETIC_MIN,
                    novelty_min: float = vc.NOVELTY_MIN) -> Counter:
    """Critic-gate each idiom into the cookbook; returns outcome counts."""
    probes = probes or _ProbeCache()
    counts: Counter = Counter()
    by_id = {r["id"]: r for r in all_recipes(state)}
    for idiom in idioms:
        counts["candidates"] += 1
        rid = recipe_id(idiom)
        if rid in by_id:
            _merge_support(by_id[rid], idiom, step)
            counts["duplicate"] += 1
            continue
        rec, reports, lay = synthesize(idiom, probes)
        verdict = vc.critique(rec, all_recipes(state), source_reports=reports, layout=lay,
                              aesthetic_min=aesthetic_min, novelty_min=novelty_min)
        if not verdict.passed:
            counts[verdict.reason] += 1
            if verdict.reason == "duplicate" and verdict.nearest in by_id:
                _merge_support(by_id[verdict.nearest], idiom, step)
            continue
        rec.update({
            "aesthetic": round(verdict.aesthetic, 1), "novelty": round(verdict.novelty, 3),
            "support": 1, "sources": [p for p in [_provenance(idiom)] if p],
            "first_seen_step": step, "last_seen_step": step, "origin": origin,
        })
        state[rec["kind"]].append(rec)
        by_id[rec["id"]] = rec
        counts["promoted"] += 1
    for kind in ("plot", "diagram", "table"):
        state[kind] = _cap(state[kind])
    return counts


def bootstrap(state: dict, seed_path: Path) -> Counter:
    seeds = [json.loads(x) for x in seed_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return train_on_idioms(state, seeds, step=0, origin="seed")


# --------------------------------------------------------------------------- live loop
def run_live(source: str = "auto", *, state_dir: str | Path = "state", path: str | None = None,
             max_batches: int = 3, per_batch: int = 40, seed_path: str | Path | None = None,
             fetchers: dict | None = None, render: bool = True) -> dict:
    """One self-training step. Returns the metrics record appended to live_metrics.jsonl."""
    t0 = time.monotonic()
    sdir = Path(state_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    state = load_state(sdir)
    meta = state["meta"]
    probes = _ProbeCache()
    seed = Path(seed_path) if seed_path else sdir / "seed_cookbook.jsonl"
    boot = Counter()
    if not all_recipes(state) and seed.exists():
        boot = bootstrap(state, seed)
    meta["step"] += 1
    step = meta["step"]
    journals = list(meta["journals"])
    known = set(journals)
    counts: Counter = Counter()
    batch_logs = []
    run_journals: list[str] = []
    papers_seen = 0
    for log, papers in sm.stream_batches(source, path=path, max_batches=max_batches,
                                         per_batch=per_batch, step=step, fetchers=fetchers):
        batch_logs.append({"source": log.source, "query": log.query, "papers": log.papers,
                           **({"error": log.error} if log.error else {})})
        idioms = []
        for paper in papers:
            papers_seen += 1
            meta["sources"][paper.source] = meta["sources"].get(paper.source, 0) + 1
            venue = (paper.venue or "").strip()
            if venue:
                run_journals.append(venue)
                if venue not in known:
                    known.add(venue)
                    journals.append(venue)
                    meta["journals_sampled"] += 1
            found = sm.extract_idioms(paper)
            fams = sorted({i.family for i in found})
            for a, b in combinations(fams, 2):
                key = f"{a}|{b}"
                meta["cooccurrence"][key] = meta["cooccurrence"].get(key, 0) + 1
            for i in found:
                fk = f"{paper.source}|{i.kind}"
                meta["flows"][fk] = meta["flows"].get(fk, 0) + 1
            idioms += [i.to_dict() for i in found]
        counts += train_on_idioms(state, idioms, step=step, probes=probes)
    meta["journals"] = journals[-JOURNAL_LIST_CAP:]
    meta["papers_seen"] += papers_seen
    meta["last_run"] = {"batches": batch_logs,
                        "journals": list(dict.fromkeys(run_journals))[:60]}
    save_state(state, sdir)
    summary = _summary(state)
    record = {
        "step": step, "timestamp": _now(), "source": source, "batches": len(batch_logs),
        "sources_ok": sorted({b["source"] for b in batch_logs if b["papers"]}),
        "papers_seen": papers_seen, "candidates": counts["candidates"],
        "promoted": counts["promoted"], "rejected_duplicate": counts["duplicate"],
        "rejected_aesthetic": counts["aesthetic"], "rejected_layout": counts["layout"],
        "bootstrap_promoted": boot["promoted"], "journals_sampled": meta["journals_sampled"],
        **summary,
    }
    record["duration_s"] = round(time.monotonic() - t0, 2)
    with (sdir / "live_metrics.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    if render:  # after the metrics line so the growth panel includes this step
        render_showcase(sdir)
        write_gallery(sdir)
    return record


# --------------------------------------------------------------------------- showcase
def _read_metrics(sdir: Path) -> list[dict]:
    p = sdir / "live_metrics.jsonl"
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def _short(name: str, width: int = 26) -> str:
    """Drop parenthetical qualifiers and ellipsise long idiom names for axis labels."""
    name = re.sub(r"\s*\(.*?\)", "", name).strip()
    return name if len(name) <= width else name[: width - 1].rstrip() + "…"


def _empty(ax, msg: str) -> None:
    ax.text(0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes, fontsize=5.5,
            color="#555555")
    ax.set_xticks([])
    ax.set_yticks([])


def render_showcase(state_dir: str | Path, out: str | Path | None = None) -> Path:
    """2×3 grid of the novel recipes, drawn from the pipeline's own real state data."""
    sdir = Path(state_dir)
    state = load_state(sdir)
    meta = state["meta"]
    recs = all_recipes(state)
    metrics = _read_metrics(sdir)
    out = Path(out) if out else sdir / "showcase_grid.png"
    with journal_context("nature") as style:
        fig, axes = plt.subplots(2, 3, figsize=style.figsize(2, height_in=4.3))
        a, b, c, d, e, f = axes.ravel()
        # a: raincloud of novelty per recipe kind
        groups = {k.capitalize() + "s": [r["novelty"] for r in recs if r["kind"] == k]
                  for k in ("plot", "diagram", "table")}
        groups = {k: v for k, v in groups.items() if v}
        if groups:
            pr.raincloud(groups, a, ylabel="Novelty score (1 − max cos)")
        else:
            _empty(a, "no recipes yet")
        a.set_title("Novelty by recipe kind", loc="left")
        # b: pareto of literature support vs novelty
        if len(recs) >= 3:
            pts = np.array([[r.get("support", 1), r["novelty"]] for r in recs], float)
            pr.pareto_frontier(pts, b, maximize=(True, True), xlabel="Literature support (papers)",
                               ylabel="Novelty score (–)")
            b.set_xscale("symlog", linthresh=1)
        else:
            _empty(b, "need ≥3 recipes")
        b.set_title("Support–novelty frontier", loc="left")
        # c: lollipop of most-supported chart types
        sup = Counter()
        for r in recs:
            if r.get("origin") != "seed" or r.get("support", 1) > 1:
                sup[_short(r["chart_type"])] += r.get("support", 1)
        if sup:
            pr.lollipop(dict(sup.most_common(8)), c, xlabel="Papers mentioning idiom (count)",
                        max_items=8)
        else:
            _empty(c, "awaiting mined papers")
        c.set_title("Most-cited visual idioms", loc="left")
        # d: clustered co-occurrence heatmap of idiom families
        co = meta.get("cooccurrence", {})
        fams = Counter()
        for k, v in co.items():
            for fam in k.split("|"):
                fams[fam] += v
        top = [x for x, _ in fams.most_common(6)]
        if len(top) >= 3:
            m = np.zeros((len(top), len(top)))
            for k, v in co.items():
                x, y = k.split("|")
                if x in top and y in top:
                    m[top.index(x), top.index(y)] = m[top.index(y), top.index(x)] = v
            pr.annotated_heatmap(np.log10(1 + m), top, ax=d, cmap="cividis", fmt="{:.1f}",
                                 cbar_label="log10(1 + co-mentions)")
        else:
            _empty(d, "co-occurrence data pending")
        d.set_title("Idiom-family co-occurrence", loc="left")
        # e: cumulative cookbook growth per kind
        if metrics:
            steps = [m["step"] for m in metrics]
            series = {
                "plots": (steps, [m.get("plot_recipes", 0) for m in metrics]),
                "diagrams": (steps, [m.get("diagram_patterns", 0) for m in metrics]),
                "tables": (steps, [m.get("table_templates", 0) for m in metrics]),
            }
            pr.trajectory_panel(series, e, xlabel="Training step (runs)",
                                ylabel="Curated recipes (count)", markers=len(steps) < 12)
            e.xaxis.set_major_locator(MaxNLocator(integer=True))
            lo, hi = e.get_xlim()
            e.set_xlim(lo, hi + (hi - lo) * 0.3)
        else:
            _empty(e, "first run pending")
        e.set_title("Cookbook growth", loc="left")
        # f: sankey of source API -> recipe kind
        flows = [(k.split("|")[0], k.split("|")[1] + "s", v)
                 for k, v in sorted(meta.get("flows", {}).items())]
        if flows:
            names = {"openalex": "OpenAlex", "crossref": "Crossref",
                     "semanticscholar": "Sem. Scholar", "arxiv": "arXiv", "file": "Seed file"}
            pr.sankey([(names.get(s, s), t, v) for s, t, v in flows], f)
        else:
            _empty(f, "no mined flows yet")
        f.set_title("Source API → idiom kind", loc="left")
        add_panel_labels([a, b, c, d, e, f], style)
        fig.savefig(out, dpi=300)
        plt.close(fig)
    return out


def write_gallery(state_dir: str | Path) -> Path:
    sdir = Path(state_dir)
    state = load_state(sdir)
    meta = state["meta"]
    s = _summary(state)
    recs = sorted(all_recipes(state), key=lambda r: (r.get("first_seen_step", 0),
                                                     r.get("novelty", 0)), reverse=True)
    lines = [
        "# scholar-viz gallery",
        "",
        f"_Auto-generated at step {meta.get('step', 0)} ({meta.get('updated_at', '')})._",
        "",
        "![showcase](showcase_grid.png)",
        "",
        "| step | curated recipes | plots | diagrams | tables | journals sampled | "
        "papers seen | mean aesthetic |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| {meta.get('step', 0)} | {s['total_recipes']} | {s['plot_recipes']} | "
        f"{s['diagram_patterns']} | {s['table_templates']} | {meta.get('journals_sampled', 0)} | "
        f"{meta.get('papers_seen', 0)} | {s['mean_aesthetic_score']} |",
        "",
        "## Newest recipes",
        "",
        "| kind | chart type | encodings | topology | aesthetic | novelty | first seen in |",
        "|---|---|---|---|---:|---:|---|",
    ]
    for r in recs[:30]:
        src = (r.get("sources") or [{}])[0]
        where = src.get("journal", "seed")
        if src.get("doi"):
            where += f" ([doi](https://doi.org/{src['doi']}))"
        where = where.replace("|", "/")
        lines.append(f"| {r['kind']} | {r['chart_type']} | {', '.join(r['encodings']) or '—'} | "
                     f"{r['topology']} | {r['aesthetic']} | {r['novelty']} | {where} |")
    last = meta.get("last_run", {})
    lines += ["", "## Last run", ""]
    for bl in last.get("batches", []):
        status = f"{bl['papers']} papers" + (f" — error: {bl['error']}" if bl.get("error") else "")
        lines.append(f"- `{bl['source']}` query “{bl['query']}”: {status}")
    if last.get("journals"):
        lines += ["", "### Journals sampled in the last run", ""]
        lines += [f"- {j}" for j in last["journals"][:40]]
    out = sdir / "GALLERY.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
