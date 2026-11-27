import matplotlib.pyplot as plt

from scholar_viz import viz_critic as vc

GOOD = """
import matplotlib.pyplot as plt
fig, ax = plt.subplots()
ax.plot([0, 1], [0, 1], color="#0072B2")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Error (%)")
fig.savefig("f.pdf", dpi=600)
"""
BAD = """
import matplotlib.pyplot as plt
plt.style.use("ggplot")
fig, ax = plt.subplots()
ax.plot([0, 1], [0, 1], color="#1f77b4")
ax.imshow([[0, 1]], cmap="jet")
ax.set_xlabel("Time")
fig.savefig("f.png", dpi=100)
"""


def test_source_scores():
    assert vc.score_matplotlib_source(GOOD).score == 100
    bad = vc.score_matplotlib_source(BAD)
    codes = {i.code for i in bad.issues}
    assert {"DEFAULT_COLOR", "RAINBOW_CMAP", "GRAY_BACKGROUND", "LOW_DPI",
            "MISSING_UNITS"} <= codes
    assert bad.score < vc.AESTHETIC_MIN


def test_table_score_penalises_vertical_rules():
    tex = "\\begin{tabular}{|l|r|}\n\\hline\\hline\nA & 1 \\\\\n\\end{tabular}"
    assert vc.score_latex_table(tex).score < vc.AESTHETIC_MIN


def test_tikz_score():
    assert vc.score_tikz(r"\begin{tikzpicture}[font=\sffamily]\end{tikzpicture}").score == 100
    assert vc.score_tikz(r"\begin{tikzpicture}\draw[red] (0,0);\draw[green] (1,1);"
                         r"\end{tikzpicture}").score < 100


def test_layout_check_detects_overlap_and_clipping():
    fig = plt.figure(figsize=(3, 2))
    fig.text(0.5, 0.5, "first label")
    fig.text(0.52, 0.5, "second label")
    fig.text(0.95, 0.1, "runs past the right edge")
    rep = vc.layout_check(fig)
    assert ("first label", "second label") in rep.overlaps
    assert "runs past the right edge" in rep.clipped
    assert not rep.ok


def test_layout_check_clean_figure():
    fig, ax = plt.subplots(figsize=(3, 2), layout="constrained")
    ax.plot([0, 1], [0, 1])
    ax.set_xlabel("x (m)")
    assert vc.layout_check(fig).ok


def test_score_figure_flags_gray_and_jet():
    fig, ax = plt.subplots(facecolor="#eaeaf2")
    ax.imshow([[0, 1]], cmap="jet")
    ax.plot([0, 1], color="#1f77b4")
    codes = {i.code for i in vc.score_figure(fig).issues}
    assert {"GRAY_BACKGROUND", "RAINBOW_CMAP", "DEFAULT_COLOR"} <= codes


def test_novelty():
    a = {"id": "a", "kind": "plot", "family": "flow", "chart_type": "Sankey diagram",
         "encodings": ["color"], "topology": "single-panel"}
    same = dict(a, id="b")
    other = {"id": "c", "kind": "table", "family": "benchmark", "chart_type": "benchmark table",
             "encodings": [], "topology": "single-panel"}
    assert vc.novelty_score(same, [a])[0] < 1e-9
    nov, nearest = vc.novelty_score(other, [a])
    assert nov > 0.5 and nearest == "a"
    v = vc.critique(same, [a])
    assert not v.passed and v.reason == "duplicate"
    assert vc.critique(other, [a]).passed
