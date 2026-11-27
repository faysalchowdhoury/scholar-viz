import json
import shutil
from pathlib import Path

from scholar_viz import continual_trainer as ct
from scholar_viz import stream_miner as sm

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples" / "sample_viz_stream.jsonl"
SEED = ROOT / "state" / "seed_cookbook.jsonl"


def _setup(tmp_path):
    shutil.copy(SEED, tmp_path / "seed_cookbook.jsonl")
    return tmp_path


def test_offline_step_bootstraps_and_persists(tmp_path):
    sdir = _setup(tmp_path)
    rec = ct.run_live("file", state_dir=sdir, path=str(EX), max_batches=3)
    assert rec["step"] == 1 and rec["papers_seen"] == 6
    assert rec["bootstrap_promoted"] >= 15
    for name in ("viz_cookbook.json", "diagram_patterns.json", "table_templates.json",
                 "live_metrics.jsonl", "GALLERY.md", "showcase_grid.png"):
        assert (sdir / name).exists(), name
    cook = json.loads((sdir / "viz_cookbook.json").read_text(encoding="utf-8"))
    for key in ("step", "total_recipes", "journals_sampled", "mean_aesthetic_score"):
        assert key in cook
    assert cook["journals_sampled"] == 6
    assert cook["mean_aesthetic_score"] >= 85
    for r in cook["recipes"]:
        assert r["aesthetic"] >= 85 and r["novelty"] >= 0.12


def test_second_step_dedupes(tmp_path):
    sdir = _setup(tmp_path)
    ct.run_live("file", state_dir=sdir, path=str(EX), render=False)
    before = json.loads((sdir / "viz_cookbook.json").read_text(encoding="utf-8"))["total_recipes"]
    rec = ct.run_live("file", state_dir=sdir, path=str(EX), render=False)
    assert rec["step"] == 2
    assert rec["promoted"] == 0 and rec["rejected_duplicate"] == rec["candidates"]
    assert rec["total_recipes"] == before
    assert rec["journals_sampled"] == 6
    lines = (sdir / "live_metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2


def test_mocked_network_step(tmp_path):
    sdir = _setup(tmp_path)

    def fake(name):
        def f(q, n):
            return [sm.Paper(f"{name}: ridgeline plot with heat map", "uncertainty bands",
                             venue=f"{name} Journal", doi=f"10.9/{name}", source=name)]
        return f

    fetchers = {n: fake(n) for n in sm.SOURCES}
    rec = ct.run_live("auto", state_dir=sdir, max_batches=2, fetchers=fetchers, render=False)
    assert rec["papers_seen"] == 2 and len(rec["sources_ok"]) == 2


def test_plot_templates_load_data_from_file_and_compile():
    state = {"plot": [], "diagram": [], "table": [], "meta": {}}
    idiom = {"kind": "plot", "family": "flow", "chart_type": "Sankey diagram",
             "renderer": "sankey", "encodings": ["log-scale"], "topology": "single-panel"}
    ct.train_on_idioms(state, [idiom], step=1)
    tpl = state["plot"][0]["template"]
    assert "json.load(fh)" in tpl and 'ax.set_yscale("log")' in tpl
    compile(tpl, "<tpl>", "exec")


def test_cap():
    items = [{"id": str(i), "aesthetic": 90, "novelty": 0.2, "support": i % 7} for i in range(600)]
    assert len(ct._cap(items)) == ct.CAP
