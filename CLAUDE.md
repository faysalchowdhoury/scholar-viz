# CLAUDE.md

Guidance for AI coding agents (Claude Code, Gemini in Antigravity and similar) working in or with
this repository.

## Using scholar-viz for someone's paper

1. Fetch the skill and the live cookbook:
   - `https://raw.githubusercontent.com/faysalchowdhoury/scholar-viz/main/skill/SKILL.md`
   - `https://raw.githubusercontent.com/faysalchowdhoury/scholar-viz/main/state/viz_cookbook.json`
   - `https://raw.githubusercontent.com/faysalchowdhoury/scholar-viz/main/state/diagram_patterns.json`
   - `https://raw.githubusercontent.com/faysalchowdhoury/scholar-viz/main/state/table_templates.json`
2. Build figures and tables **only from the user's own experiment files or a cited, verified
   public dataset**. Never fabricate, estimate or use placeholder numbers. If data is missing,
   ask for it.
3. Export vector PDF plus PNG at 300 DPI or more with `journal_styles.journal_context(...)`, and
   LaTeX tables with `table_engine.to_booktabs`.
4. Before delivery, run `viz_critic.layout_check` (must be clean), `viz_critic.score_figure` /
   `score_matplotlib_source` (≥ 85) and `scholar-viz lint-table` (0 errors).

## Developing this repository

- Python ≥ 3.12. Runtime dependencies: numpy, matplotlib and scipy only. Network clients use the
  standard library (`urllib`, `json`, `xml.etree`).
- Run `ruff check .` and `pytest -v`. Tests must stay offline: mock HTTP with the `get=`
  parameter or `fetchers=`.
- `state/` is written by the `continual-train` workflow. Do not hand-edit it except
  `state/seed_cookbook.jsonl`.
- New plot recipes: add the function and a `layout_probe` branch, register it in `RECIPES`, map
  lexicon entries in `stream_miner.LEXICON`, and document the input in
  `continual_trainer.PLOT_INPUTS`. The parametrised test then checks that it renders cleanly.
