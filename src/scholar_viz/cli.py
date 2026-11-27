"""``scholar-viz`` command-line interface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from . import __version__  # noqa: E402
from . import continual_trainer as ct  # noqa: E402
from . import diagram_engine as de  # noqa: E402
from . import plot_recipes as pr  # noqa: E402
from . import table_engine as te  # noqa: E402
from . import viz_critic as vc  # noqa: E402
from .journal_styles import STYLES  # noqa: E402


def _cmd_styles(args) -> int:
    for k, s in STYLES.items():
        print(f"{k:9s} {s.name:38s} single {s.single_col_in:.2f} in ({s.single_col_in * 25.4:.0f} mm)"
              f"  double {s.double_col_in:.2f} in ({s.double_col_in * 25.4:.0f} mm)"
              f"  dpi {s.min_dpi}-{s.max_dpi}  panel '{s.panel_label(0)}'")
    return 0


def _cmd_plot(args) -> int:
    out = pr.render_from_json(args.recipe, args.data, args.out, journal=args.journal,
                              columns=args.columns, aspect=args.aspect, dpi=args.dpi)
    print(f"wrote {out}")
    return 0


def _cmd_table(args) -> int:
    rows = te.load_results(args.results)
    up = set(filter(None, (args.higher or "").split(",")))
    down = set(filter(None, (args.lower or "").split(",")))
    units = dict(u.split("=", 1) for u in (args.units or "").split(",") if "=" in u)
    names = te.detect_metrics(rows, args.method_key)
    specs = [te.MetricSpec(n, direction="up" if n in up else "down" if n in down else None,
                           unit=units.get(n, "")) for n in names]
    tex = te.to_booktabs(rows, specs, method_key=args.method_key, caption=args.caption,
                         label=args.label, sparkbar_metric=args.sparkbar)
    _emit(tex, args.out)
    return 0


def _emit(text: str, out: str | None) -> None:
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")
        print(f"wrote {out}")
    else:
        print(text)


def _cmd_lint_table(args) -> int:
    issues = te.lint_table(Path(args.tex).read_text(encoding="utf-8"))
    for i in issues:
        print(f"{args.tex}:{i.line}: {i.severity.upper()} {i.code}: {i.message}")
    print(f"{len(issues)} issue(s)")
    return 1 if any(i.severity == "error" for i in issues) else 0


def _cmd_critique(args) -> int:
    p = Path(args.path)
    src = p.read_text(encoding="utf-8")
    if p.suffix == ".py":
        rep = vc.score_matplotlib_source(src)
    elif r"\begin{tikzpicture}" in src:
        rep = vc.score_tikz(src)
    else:
        rep = vc.score_latex_table(src)
    print(json.dumps({"score": rep.score, "issues": [i.__dict__ for i in rep.issues]}, indent=1))
    return 0 if rep.score >= args.min_score else 1


def _cmd_diagram(args) -> int:
    import matplotlib.pyplot as plt

    from .journal_styles import journal_context

    if args.pattern == "feedback_loop":
        tikz = de.tikz_feedback_loop()
        draw = de.render_feedback_loop
        kwargs: dict = {}
    else:
        if args.stages:
            stages = [de.Stage(*s.split(":")) for s in args.stages.split(",")]
        else:
            stages = de.PRESETS[args.preset]
        tikz = de.tikz_pipeline(stages)
        draw = de.render_pipeline
        kwargs = {"stages": stages}
    _emit(de.standalone_document(tikz) if args.standalone else tikz, args.out)
    if args.preview:
        with journal_context(args.journal) as style:
            fig, ax = plt.subplots(figsize=(style.double_col_in, 1.0))
            draw(ax=ax, **kwargs)
            fig.savefig(args.preview, dpi=style.clamp_dpi(600))
            plt.close(fig)
        print(f"wrote {args.preview}")
    return 0


def _cmd_live(args) -> int:
    rec = ct.run_live(args.source, state_dir=args.state_dir, path=args.path,
                      max_batches=args.max_batches, per_batch=args.per_batch,
                      seed_path=args.seed, render=not args.no_render)
    print(json.dumps(rec, indent=1))
    return 0


def _cmd_showcase(args) -> int:
    print(f"wrote {ct.render_showcase(args.state_dir)}")
    return 0


def _cmd_gallery(args) -> int:
    print(f"wrote {ct.write_gallery(args.state_dir)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="scholar-viz", description=__doc__)
    p.add_argument("--version", action="version", version=f"scholar-viz {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("styles", help="list journal profiles").set_defaults(fn=_cmd_styles)

    s = sub.add_parser("plot", help="render a recipe from a JSON file of arguments")
    s.add_argument("recipe", choices=sorted(pr.RECIPES))
    s.add_argument("--data", required=True, help="JSON object of recipe keyword arguments")
    s.add_argument("--out", required=True)
    s.add_argument("--journal", default="nature", choices=sorted(STYLES))
    s.add_argument("--columns", type=int, default=1, choices=(1, 2))
    s.add_argument("--aspect", type=float, default=0.7)
    s.add_argument("--dpi", type=int)
    s.set_defaults(fn=_cmd_plot)

    s = sub.add_parser("table", help="CSV/JSON results -> booktabs LaTeX")
    s.add_argument("results")
    s.add_argument("--method-key", default="method")
    s.add_argument("--higher", help="comma list of metrics where higher is better")
    s.add_argument("--lower", help="comma list of metrics where lower is better")
    s.add_argument("--units", help="metric=unit pairs, comma separated")
    s.add_argument("--sparkbar", help="metric to draw inline mini-bars for")
    s.add_argument("--caption")
    s.add_argument("--label")
    s.add_argument("--out")
    s.set_defaults(fn=_cmd_table)

    s = sub.add_parser("lint-table", help="lint an existing LaTeX table")
    s.add_argument("tex")
    s.set_defaults(fn=_cmd_lint_table)

    s = sub.add_parser("critique", help="aesthetic score for a .py figure script or .tex file")
    s.add_argument("path")
    s.add_argument("--min-score", type=float, default=vc.AESTHETIC_MIN)
    s.set_defaults(fn=_cmd_critique)

    s = sub.add_parser("diagram", help="TikZ + Matplotlib preview of a pipeline/control loop")
    s.add_argument("pattern", choices=("pipeline", "feedback_loop"))
    s.add_argument("--preset", default="ml_pipeline", choices=sorted(de.PRESETS))
    s.add_argument("--stages", help="'Name:detail:dims:role,...' overrides --preset")
    s.add_argument("--standalone", action="store_true")
    s.add_argument("--out")
    s.add_argument("--preview")
    s.add_argument("--journal", default="nature", choices=sorted(STYLES))
    s.set_defaults(fn=_cmd_diagram)

    s = sub.add_parser("live", help="one continual self-training step")
    s.add_argument("--source", default="auto",
                   choices=("auto", "openalex", "crossref", "semanticscholar", "arxiv", "file"))
    s.add_argument("--path", help="JSONL stream for --source file")
    s.add_argument("--max-batches", type=int, default=3)
    s.add_argument("--per-batch", type=int, default=40)
    s.add_argument("--state-dir", default="state")
    s.add_argument("--seed", help="seed cookbook JSONL (default: <state-dir>/seed_cookbook.jsonl)")
    s.add_argument("--no-render", action="store_true")
    s.set_defaults(fn=_cmd_live)

    for name, fn in (("showcase", _cmd_showcase), ("gallery", _cmd_gallery)):
        s = sub.add_parser(name, help=f"regenerate the {name} from state")
        s.add_argument("--state-dir", default="state")
        s.set_defaults(fn=fn)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
