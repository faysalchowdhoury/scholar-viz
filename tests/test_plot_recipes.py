import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.patches import PathPatch

from scholar_viz import plot_recipes as pr
from scholar_viz import viz_critic as vc
from scholar_viz.journal_styles import add_panel_labels, journal_context


def test_pareto_mask_and_knee():
    pts = np.array([[1, 5], [2, 3], [3, 2.5], [4, 1], [3, 4], [5, 5]])
    mask = pr.pareto_mask(pts)
    assert mask.tolist() == [True, True, True, True, False, False]
    assert pr.knee_index(pts[mask]) in (1, 2)
    assert pr.pareto_mask(pts, maximize=(True, True)).tolist()[-1]


def test_spread_labels_enforces_gap_and_order():
    out = pr.spread_labels([1.0, 1.01, 1.02, 5.0], 0.5)
    assert out[1] - out[0] >= 0.5 - 1e-9 and out[2] - out[1] >= 0.5 - 1e-9
    assert out == sorted(out)


def test_cluster_order_groups_similar_rows():
    m = np.array([[0, 0], [10, 10], [0.1, 0], [10, 10.1]])
    pos = {v: i for i, v in enumerate(pr.cluster_order(m).tolist())}
    assert abs(pos[0] - pos[2]) == 1 and abs(pos[1] - pos[3]) == 1


def test_significance_markers():
    assert pr.significance_marker(0.0005) == "***"
    assert pr.significance_marker(0.02) == "*"
    assert pr.significance_marker(0.2) == ""


@pytest.mark.parametrize("name", sorted(pr.RECIPES))
def test_every_recipe_renders_cleanly(name):
    with journal_context("nature") as st:
        fig, ax = plt.subplots(figsize=st.figsize(1, 0.7))
        pr.layout_probe(name, ax)
        if ax.axison:
            add_panel_labels([ax], st)
        layout = vc.layout_check(fig)
        report = vc.score_figure(fig)
    assert layout.ok, (layout.overlaps, layout.clipped)
    assert report.score >= vc.AESTHETIC_MIN, report.issues


def test_heatmap_marks_significance():
    fig, ax = plt.subplots()
    m = np.array([[1.0, 0.2], [0.2, 1.0]])
    p = np.array([[0.0001, 0.3], [0.3, 0.0001]])
    pr.annotated_heatmap(m, ["x", "y"], ax=ax, pvalues=p, cluster=False)
    texts = [t.get_text() for t in ax.texts]
    assert "1.00***" in texts and "0.20" in texts


def test_small_multiples_grid():
    x = np.arange(5)
    facets = {f"f{i}": {"a": (x, x * i), "b": (x, x + i)} for i in range(4)}
    fig = pr.small_multiples(facets, ncols=2)
    assert len([a for a in fig.axes if a.get_visible()]) == 4


def test_sankey_draws_one_ribbon_per_flow():
    fig, ax = plt.subplots()
    pr.sankey([("A", "X", 1), ("A", "Y", 2), ("B", "X", 3)], ax)
    assert sum(isinstance(p, PathPatch) for p in ax.patches) == 3


def test_waterfall_uses_level_markers_not_truncated_bars():
    fig, ax = plt.subplots()
    pr.ablation_waterfall(70.0, {"+A": 3.0, "+B": -1.0}, ax)
    assert len(ax.patches) == 2  # only the two delta bars are bars
    assert {"70.0", "72.0"} <= {t.get_text() for t in ax.texts}


def test_render_from_json(tmp_path):
    data = tmp_path / "in.json"
    data.write_text('{"values": {"a": 1.0, "b": 2.0}, "xlabel": "Score (%)"}')
    out = pr.render_from_json("lollipop", data, tmp_path / "f.png", dpi=72)
    assert out.exists() and out.stat().st_size > 0
