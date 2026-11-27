import matplotlib as mpl
import matplotlib.pyplot as plt
import pytest

from scholar_viz import journal_styles as js


def test_column_widths_match_publisher_specs():
    assert js.STYLES["nature"].single_col_in * 25.4 == pytest.approx(89)
    assert js.STYLES["nature"].double_col_in * 25.4 == pytest.approx(183)
    assert js.STYLES["springer"].double_col_in * 25.4 == pytest.approx(183)
    assert js.STYLES["ieee"].single_col_in == 3.5
    assert js.STYLES["ieee"].double_col_in == 7.16
    assert js.STYLES["elsevier"].single_col_in * 25.4 == pytest.approx(90)
    assert js.STYLES["elsevier"].double_col_in * 25.4 == pytest.approx(190)
    assert js.STYLES["acm"].single_col_in == 3.33
    assert js.STYLES["acm"].double_col_in == 7.0
    assert "arxiv" in js.STYLES


def test_dpi_bounds_and_typography():
    for s in js.STYLES.values():
        assert s.min_dpi == 300
        assert s.max_dpi >= 600
        assert s.clamp_dpi(72) == 300
        assert s.clamp_dpi(10_000) == s.max_dpi
        assert (s.font_size_min_pt, s.font_size_max_pt) == (5.0, 7.0)
        assert 0.25 <= s.line_width_min_pt < s.line_width_max_pt <= 1.0
        assert s.background == "#FFFFFF"


def test_panel_labels_lowercase_bold_upright():
    assert js.STYLES["nature"].panel_label(0) == "a"
    assert js.STYLES["nature"].panel_label(27) == "bb"
    assert js.STYLES["ieee"].panel_label(1) == "(b)"
    with js.journal_context("nature"):
        fig, axes = plt.subplots(1, 2)
        labels = js.add_panel_labels(axes)
    assert [t.get_text() for t in labels] == ["a", "b"]
    assert all(t.get_fontweight() == "bold" and t.get_fontstyle() == "normal" for t in labels)


def test_context_applies_white_background_and_okabe_ito():
    with js.journal_context("ieee") as st:
        assert mpl.rcParams["figure.facecolor"] == "#FFFFFF"
        assert mpl.rcParams["axes.prop_cycle"].by_key()["color"][0] == js.OKABE_ITO[0]
        assert mpl.rcParams["image.cmap"] == "viridis"
        assert st.figsize(2)[0] == 7.16


def test_unknown_journal():
    with pytest.raises(KeyError):
        js.get_style("nope")


def test_colormap_checks():
    assert js.check_colormap("viridis") == []
    assert js.check_colormap("cividis") == []
    assert js.check_colormap("jet")
    assert js.check_colormap("rainbow_r")


def test_palette_checks():
    assert js.check_palette(js.OKABE_ITO[:7]) == []
    issues = js.check_palette(["#ff0000", "#00c000"])
    assert any("red/green" in i for i in issues)
    assert any("low contrast" in i for i in js.check_palette(["#FAFAFA"]))
    assert any("default blue" in i for i in js.check_palette(["#1f77b4"]))
    assert any("hard to tell apart" in i for i in js.check_palette(["#0072B2", "#0073B3"]))
    assert js.contrast_ratio("#000000", "#FFFFFF") == pytest.approx(21, rel=1e-3)
