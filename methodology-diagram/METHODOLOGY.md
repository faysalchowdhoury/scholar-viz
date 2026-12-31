# Methodology diagram (usually Figure 1)

Adapted from PaperVizAgent / PaperBanana (see NOTICE). Upstream runs five agents and renders with
an image model. Here you play the same roles in turn and **draw with code** (Matplotlib or TikZ),
so every label, equation and count is exact and the figure stays editable. Do not use an image
generation model for a manuscript figure: many publishers, Elsevier among them, do not allow it.

## Inputs
The methodology text, the intended caption, and the result files the figure may draw on.

## 1. Retrieve
Pick the closest layout: horizontal pipeline, two parallel streams that merge (two data sources),
feedback loop, or macro view with a zoomed module. Check `state/diagram_patterns.json`, and fetch the
daily layout counts:

```
https://raw.githubusercontent.com/faysalchowdhoury/scholar-viz/main/state/methodology_patterns.json
```

`features` and `combinations` count what captions of recent method-overview figures mention;
`examples` lists papers (PMCID, DOI) to open for a look. The counts come from caption wording,
not from the images, and mostly from biomedical and engineering papers, so treat them as hints.
`styles` in the same file is measured from the figure images (see step 3).

## 2. Plan
Before any code, write a description listing:
- zones (stages or data streams), their order and titles;
- every node: heading, one thumbnail, at most two short lines;
- every arrow: source, target, what flows along it.
Use only steps that appear in the methodology text.

## 3. Style
Revise the description against `style_guide.md`: pale zone fills, rounded process nodes, solid
lines for data flow, dashed for auxiliary flow, a restrained palette with one accent for the
output. Change appearance only, never content. A font rule from the user or the journal overrides
the guide (the guide suggests sans-serif labels).

Then compare with `styles` in the daily file: `shape` (aspect), `fills` (pale or saturated),
`hues_per_figure`, `hues` and the most frequent `colors`. These are measurements of recently
published method figures; use them to choose among the guide's options, not to override the user.

## 4. Draw
- One script function, vector PDF and 300+ DPI PNG, sized at the final print width.
- Thumbnails show real results (the fitted curve, the mapped data) wherever a node has them.
  A thumbnail that is only a schematic must not look like data.
- Counts and parameters are read from the result files or copied exactly from the text.
- No figure title or caption inside the image.

## 5. Critique (up to three rounds)
Open the PNG and look at it. Check:
- fidelity: nothing missing, nothing invented, arrows match the text;
- text: no typos, no overlap or clipping, readable after scaling to the column;
- flow: one reading direction, no crossing arrows, no redundant legend.
Fix and re-render until nothing is left to change, then report what you changed.
