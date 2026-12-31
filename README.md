# scholar-viz

[![ci](https://github.com/faysalchowdhoury/scholar-viz/actions/workflows/ci.yml/badge.svg)](https://github.com/faysalchowdhoury/scholar-viz/actions/workflows/ci.yml)
[![continual-train](https://github.com/faysalchowdhoury/scholar-viz/actions/workflows/continual_train.yml/badge.svg)](https://github.com/faysalchowdhoury/scholar-viz/actions/workflows/continual_train.yml)
![step](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2Ffaysalchowdhoury%2Fscholar-viz%2Fmain%2Fstate%2Fviz_cookbook.json&query=%24.step&label=training%20step&color=0072B2)
![recipes](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2Ffaysalchowdhoury%2Fscholar-viz%2Fmain%2Fstate%2Fviz_cookbook.json&query=%24.total_recipes&label=curated%20recipes&color=009E73)
![journals](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2Ffaysalchowdhoury%2Fscholar-viz%2Fmain%2Fstate%2Fviz_cookbook.json&query=%24.journals_sampled&label=journals%20sampled&color=E69F00)
![aesthetic](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2Ffaysalchowdhoury%2Fscholar-viz%2Fmain%2Fstate%2Fviz_cookbook.json&query=%24.mean_aesthetic_score&label=mean%20aesthetic%20score&color=CC79A7)
![license](https://img.shields.io/badge/license-MIT-black)

Publication-grade **figures**, **TikZ diagrams** and **booktabs tables** for Q1 journals, plus a
cookbook of visual idioms that **retrains itself on GitHub Actions every 6 hours** by mining new
papers from OpenAlex, Crossref, Semantic Scholar and arXiv.

![showcase grid](state/showcase_grid.png)

*The showcase grid is redrawn on every training run from the pipeline's own state: (a) novelty
by recipe kind, (b) literature-support vs. novelty Pareto frontier, (c) most-cited idioms,
(d) clustered idiom-family co-occurrence, (e) cookbook growth, (f) source API → idiom flows.
The full log is in [`state/GALLERY.md`](state/GALLERY.md).*

## What's inside

| Module | What it does |
|---|---|
| `journal_styles` | Exact column widths for Nature/Springer (89/183 mm), IEEE (3.5/7.16 in), Elsevier (90/190 mm), ACM (3.33/7.0 in) and arXiv; 5–7 pt sans-serif text, 0.25–1 pt strokes, white background, 300 DPI minimum and a per-publisher maximum, bold lower-case panel labels. Okabe-Ito palette and viridis/cividis by default; flags rainbow maps, low-contrast colours and red/green pairs. |
| `plot_recipes` | Raincloud (half-violin + box + jitter), Pareto frontier with knee and confidence band, ablation waterfall, lollipop, clustered annotated heatmap with significance stars, direct-labelled small multiples, phase portraits, Bezier Sankey/alluvial, chord diagram, ridgeline, forest plot. |
| `diagram_engine` | TikZ for ML, control and cybersecurity pipelines, dual-stream/multi-head networks with tensor-shape callouts, closed-loop block diagrams and latency timelines, each with a matching Matplotlib vector preview. Also PGFPlots. |
| `table_engine` | CSV/JSON → `booktabs` + `siunitx` tables: best result in bold, second-best underlined, `mean ± std` or `[95 % CI]`, ↑/↓ arrows, inline `\rule` sparkbars. A linter flags vertical rules, `\hline\hline`, unaligned decimals and missing units. |
| `viz_critic` | 0–100 aesthetic score for scripts, figures, TikZ and tables; renders figures and rejects any text overlap or clipping (`get_window_extent`); cosine-similarity novelty filter against the whole cookbook. |
| `stream_miner` | Standard-library clients for the four APIs with keyless defaults, optional API keys, exponential backoff on 429/5xx, a 3.2 s spacing for arXiv, and automatic fallback between sources. |
| `continual_trainer` | One self-training step: mine → synthesise template → critic gate (aesthetic ≥ 85, no overlaps or clipping, novelty ≥ 0.12) → persist (capped at 500 per file) → redraw showcase and gallery. |

## Install

```bash
pip install git+https://github.com/faysalchowdhoury/scholar-viz
```

## Use

```bash
scholar-viz styles                                   # journal profiles
scholar-viz table results.csv --higher accuracy,f1 --lower latency_ms \
    --units accuracy=%,latency_ms=ms --sparkbar accuracy --out table.tex
scholar-viz lint-table old_table.tex                 # vertical rules, \hline\hline, decimals, units
scholar-viz plot raincloud --data my_groups.json --out fig.pdf --journal nature
scholar-viz diagram pipeline --preset cyber_pipeline --standalone --out arch.tex --preview arch.pdf
scholar-viz critique make_figure.py                  # aesthetic score + issues
scholar-viz live --source auto --max-batches 3 --state-dir state   # one training step
```

```python
from scholar_viz import journal_styles as js, plot_recipes as pr
import matplotlib.pyplot as plt

with js.journal_context("nature") as style:
    fig, ax = plt.subplots(figsize=style.figsize(columns=1, aspect=0.7))
    pr.raincloud(my_groups, ax, ylabel="Latency (ms)")   # my_groups: your measured data
    js.add_panel_labels([ax], style)
    fig.savefig("fig1.pdf")                              # vector; PNG at style.clamp_dpi(600)
```

`examples/sample_results.csv` and `examples/sample_viz_stream.jsonl` hold **illustrative,
synthetic** values used only to exercise the tools and the offline CI stream. They are not
results.

## How the self-training works (and its limits)

Every 6 hours `continual_train.yml` runs `scholar-viz live`. Each step:

1. **Mine.** Each of 3 batches searches one API with a rotating visualization-related query (for
   example "Pareto front" or "ablation study") for recent papers, falling back to the next API if
   one is throttled.
2. **Extract.** Titles and abstracts are matched against a curated lexicon of ~55 figure, diagram
   and table idioms, plus encoding channels (colour, uncertainty bands, log scale, significance
   markers…) and panel topology. **Figure images are not downloaded or analysed**: the miner
   learns which representations the literature reports using, and with which encodings, together
   with the journal and DOI for each.
3. **Synthesise and gate.** Each new idiom becomes a concrete template: a Matplotlib script, a
   TikZ diagram or a booktabs skeleton. The template is rendered and passed through the critic.
   Duplicates are not added; they increase the support count and provenance of the closest
   existing recipe.
4. **Persist.** The bot commits the updated `state/` with `[skip ci]`.

Templates never contain data. They read your values from a JSON or CSV file. The probe inputs the
critic uses to check layout stay internal and never ship.

Optional repository secrets `OPENALEX_API_KEY` and `SEMANTIC_SCHOLAR_API_KEY` reduce throttling
on shared runner IPs. Without them, Semantic Scholar often returns 429 and the miner moves on to
the next source.

## Methodology diagrams

`methodology-diagram/` holds the Figure 1 workflow, adapted from
[PaperVizAgent](https://github.com/google-research/papervizagent) (Apache 2.0, see its NOTICE).
A daily GitHub Action takes new open-access papers from Europe PMC and the NCBI PMC Open Access
dataset, and updates `state/methodology_patterns.json` with layout counts (from captions), style
counts (shape, fills, colours, measured from the figures) and DOIs. No caption text or images are stored.

## For AI coding agents

See [`skill/SKILL.md`](skill/SKILL.md). Agents fetch the skill and the live cookbook from
`raw.githubusercontent.com/faysalchowdhoury/scholar-viz/main/...`.

## Development

```bash
pip install -e ".[dev]"
ruff check . && pytest -v
scholar-viz live --source file --path examples/sample_viz_stream.jsonl --state-dir /tmp/sv
```

MIT © faysalchowdhoury
