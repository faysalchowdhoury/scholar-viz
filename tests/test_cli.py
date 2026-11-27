from pathlib import Path

from scholar_viz import cli

ROOT = Path(__file__).resolve().parents[1]


def test_styles(capsys):
    assert cli.main(["styles"]) == 0
    assert "nature" in capsys.readouterr().out


def test_table_and_lint(tmp_path):
    out = tmp_path / "t.tex"
    assert cli.main(["table", str(ROOT / "examples" / "sample_results.csv"), "--higher",
                     "accuracy,f1", "--lower", "latency_ms,params_m", "--units",
                     "accuracy=%,latency_ms=ms", "--sparkbar", "accuracy", "--out",
                     str(out)]) == 0
    assert r"\toprule" in out.read_text(encoding="utf-8")
    assert cli.main(["lint-table", str(out)]) == 0
    assert cli.main(["critique", str(out)]) == 0


def test_diagram(tmp_path):
    tex, png = tmp_path / "d.tex", tmp_path / "d.png"
    assert cli.main(["diagram", "pipeline", "--preset", "cyber_pipeline", "--standalone",
                     "--out", str(tex), "--preview", str(png)]) == 0
    assert tex.exists() and png.exists()
