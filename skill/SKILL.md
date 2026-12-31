---
name: scholar-viz
description: Produce Q1-journal figures (Matplotlib, 300+ DPI PDF/PNG), TikZ architecture/pipeline diagrams and booktabs LaTeX tables from the user's real experimental data, using a cookbook that is retrained from the literature every 6 hours. Use when a user asks for a paper figure, plot, schematic, results table, methodology or framework diagram, or a figure/table review.
---

# scholar-viz skill

## 1. Load the live cookbook

Fetch these before choosing a representation. They change every 6 hours.

```
https://raw.githubusercontent.com/faysalchowdhoury/scholar-viz/main/skill/SKILL.md
https://raw.githubusercontent.com/faysalchowdhoury/scholar-viz/main/state/viz_cookbook.json
https://raw.githubusercontent.com/faysalchowdhoury/scholar-viz/main/state/diagram_patterns.json
https://raw.githubusercontent.com/faysalchowdhoury/scholar-viz/main/state/table_templates.json
```

Each recipe has `kind`, `chart_type`, `encodings`, `topology`, `template` (Python, TikZ or
booktabs), `aesthetic`, `novelty`, `support` (how many mined papers mention it) and `sources`
(journal and DOI). Prefer recipes with high `support` that fit the data's structure:

| Data / claim | Recipe |
|---|---|
| distributions across conditions | `raincloud`, `ridgeline` |
| accuracy vs. cost, multi-objective | `pareto_frontier` |
| component contributions | `ablation_waterfall`, ablation table |
| ranked scores (instead of grouped bars) | `lollipop` |
| confusion / correlation / attention | `annotated_heatmap` (clustered, significance stars) |
| curves over time, many conditions | `trajectory_panel` / `small_multiples` (direct labels) |
| dynamical systems | `phase_portrait` |
| flows between categories | `sankey`, `chord` |
| effect sizes with CIs | `forest_plot` |
| model / system overview | `diagram_engine` pipeline, dual-stream or feedback loop |

## Methodology diagrams (Figure 1)

For a pipeline, framework or method overview figure, read and follow
[methodology-diagram/METHODOLOGY.md](../methodology-diagram/METHODOLOGY.md): plan, style, draw with
code, then critique the rendered image. Layout and style counts are refreshed daily in
`state/methodology_patterns.json`. Its style guide comes from PaperVizAgent (Apache 2.0).

## 2. Install

```bash
pip install git+https://github.com/faysalchowdhoury/scholar-viz
```

## 3. Data integrity (non-negotiable)

- Populate figures and tables **only** from files the user supplied (CSV/JSON/logs) or from a
  verified public dataset that you cite. Never type in, estimate or "illustrate" numbers.
- If data is missing, stop and ask for it. Do not draw a placeholder figure.
- Keep the provenance: write the input file path or dataset DOI into the script header.
- Report what the data shows, including results where the user's method is not the best.

## 4. Produce

```python
from scholar_viz import journal_styles as js, plot_recipes as pr
with js.journal_context("<nature|springer|ieee|elsevier|acm|arxiv>") as style:
    fig, ax = plt.subplots(figsize=style.figsize(columns=1))
    pr.<recipe>(ax=ax, **kwargs_from_user_file)
    js.add_panel_labels([ax], style)
    fig.savefig("figN.pdf"); fig.savefig("figN.png", dpi=style.clamp_dpi(600))
```

- Tables: `scholar-viz table results.csv --higher ... --lower ... --units ...` (booktabs,
  siunitx, best in bold, second underlined, ↑/↓, optional `--sparkbar`).
- Diagrams: `diagram_engine.tikz_*` plus `standalone_document()` and a Matplotlib preview.
- Axis labels always carry units, for example `Latency (ms)`.

## 5. Verify before delivery

```python
from scholar_viz import viz_critic as vc
assert vc.layout_check(fig).ok                     # no overlapping or clipped text
assert vc.score_figure(fig).score >= 85
assert vc.score_matplotlib_source(open("make_fig.py").read()).score >= 85
```

```bash
scholar-viz lint-table table.tex      # must report 0 errors
scholar-viz critique table.tex        # score >= 85
```

Deliver the vector PDF, the 300+ DPI PNG, the generating script, and the critic output.
