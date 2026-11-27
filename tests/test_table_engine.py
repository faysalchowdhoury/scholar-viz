from pathlib import Path

from scholar_viz import table_engine as te

EX = Path(__file__).resolve().parents[1] / "examples" / "sample_results.csv"


def _specs():
    return [te.MetricSpec("accuracy", "Acc.", "up", "%"), te.MetricSpec("f1", "F1", "up"),
            te.MetricSpec("latency_ms", "Latency", "down", "ms")]


def test_load_and_detect():
    rows = te.load_results(EX)
    assert len(rows) == 4
    assert te.detect_metrics(rows) == ["accuracy", "f1", "latency_ms", "params_m"]


def test_rank_positions():
    assert te.rank_positions([1, 3, 2, 3], "up") == [None, 0, 1, 0]
    assert te.rank_positions([1, 3, 2], "down") == [0, None, 1]
    assert te.rank_positions([1, 2], None) == [None, None]


def test_booktabs_best_bold_second_underlined_arrows_sparkbars():
    tex = te.to_booktabs(te.load_results(EX), _specs(), sparkbar_metric="accuracy")
    for token in (r"\toprule", r"\midrule", r"\bottomrule", r"$\uparrow$", r"$\downarrow$",
                  r"\rule{", "S[table-format="):
        assert token in tex
    assert r"{\bfseries 84.1}" in tex        # best accuracy, source precision kept
    assert r"{\underline{83.5}}" in tex      # second best
    assert r"{\bfseries 9.8}" in tex         # lowest latency is best
    spec_line = next(ln for ln in tex.splitlines() if ln.startswith(r"\begin{tabular}"))
    assert "|" not in spec_line
    assert te.lint_table(tex) == []


def test_ci_format():
    rows = [{"method": "A", "auc": 0.91, "auc_ci_lo": 0.89, "auc_ci_hi": 0.93}]
    tex = te.to_booktabs(rows, [te.MetricSpec("auc", direction="up")])
    assert "[0.890, 0.930]" in tex


def test_sparkbar_direction():
    assert te.sparkbar(1.0, 1.0, 10.0, "down").startswith(r"\rule{2.00em}")
    assert te.sparkbar(1.0, 1.0, 10.0, "up").startswith(r"\rule{0.15em}")


def test_lint_flags_bad_table():
    bad = "\n".join([
        r"\begin{tabular}{|l|c|c|}",
        r"\hline\hline",
        r"Method & Acc & Time \\",
        r"\hline",
        r"A & 0.91 & 12.5 \\",
        r"B & 0.8 & 9 \\",
        r"\hline",
        r"\end{tabular}",
    ])
    codes = {i.code for i in te.lint_table(bad)}
    assert {"VERTICAL_RULE", "DOUBLE_HLINE", "HLINE", "NO_BOOKTABS", "UNALIGNED_DECIMALS",
            "MISSING_UNIT"} <= codes


def test_skeleton_has_no_numbers():
    sk = te.skeleton(["Acc (%)", "Latency (ms)"], layout="ablation")
    body = sk.split(r"\midrule")[1]
    for i in range(1, 4):
        body = body.replace(f"<row {i}>", "")
    assert not any(ch.isdigit() for ch in body)
