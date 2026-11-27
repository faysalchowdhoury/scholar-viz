import matplotlib.pyplot as plt

from scholar_viz import diagram_engine as de
from scholar_viz import viz_critic as vc
from scholar_viz.continual_trainer import _DUAL, _TIMELINE_PROBE


def _balanced(s: str) -> bool:
    s = s.replace("\\\\", " ")  # TikZ line breaks
    return s.count("{") - s.count(r"\{") == s.count("}") - s.count(r"\}")


def test_latex_escape():
    assert de.latex_escape("a_b & 50%") == r"a\_b \& 50\%"
    assert de.latex_escape("B×d") == r"B$\times$d"


def test_pipeline_tikz_structure():
    tikz = de.tikz_pipeline(de.PRESETS["ml_pipeline"])
    assert tikz.startswith(r"\begin{tikzpicture}") and tikz.endswith(r"\end{tikzpicture}")
    assert tikz.count(r"\node[stage") == 5
    assert tikz.count(r"\draw[flow]") == 4
    assert r"B$\times$d" in tikz and _balanced(tikz)
    assert vc.score_tikz(tikz).score == 100


def test_dual_stream_feedback_timeline_and_pgfplots():
    for tikz in (de.tikz_dual_stream(**_DUAL), de.tikz_feedback_loop(),
                 de.tikz_latency_timeline(_TIMELINE_PROBE, deadline=12),
                 de.pgfplots_lines({"run": ([0, 1], [2, 3])}, "Step (-)", "Loss (nats)")):
        assert r"\begin{tikzpicture}" in tikz and _balanced(tikz)
    assert "(h1)" in de.tikz_dual_stream(**_DUAL)
    assert "deadline" in de.tikz_latency_timeline(_TIMELINE_PROBE, deadline=12)


def test_standalone_document():
    doc = de.standalone_document(de.tikz_feedback_loop())
    assert doc.startswith(r"\documentclass[tikz") and r"\usetikzlibrary" in doc
    assert doc.rstrip().endswith(r"\end{document}")


def test_previews_have_no_overlaps():
    for draw, size in (
        (lambda ax: de.render_pipeline(de.PRESETS["cyber_pipeline"], ax=ax), (7.2, 1.0)),
        (lambda ax: de.render_dual_stream(**_DUAL, ax=ax), (7.2, 1.7)),
        (lambda ax: de.render_feedback_loop(ax=ax), (3.5, 1.2)),
        (lambda ax: de.render_timeline(_TIMELINE_PROBE, ax=ax, deadline=12), (3.5, 1.6)),
    ):
        fig, ax = plt.subplots(figsize=size, layout="constrained")
        draw(ax)
        rep = vc.layout_check(fig)
        assert rep.ok, (rep.overlaps, rep.clipped)
