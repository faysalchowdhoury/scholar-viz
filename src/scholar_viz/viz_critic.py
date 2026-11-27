"""Aesthetic scoring, bounding-box overlap/clipping checks and novelty filtering."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import matplotlib.colors as mcolors
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text

from .journal_styles import BANNED_CMAPS, MATPLOTLIB_DEFAULT_BLUE, get_style
from .table_engine import lint_table

AESTHETIC_MIN = 85.0
NOVELTY_MIN = 0.12


@dataclass
class Issue:
    code: str
    message: str
    penalty: float


@dataclass
class AestheticReport:
    score: float
    issues: list[Issue] = field(default_factory=list)

    @classmethod
    def from_issues(cls, issues: list[Issue]) -> AestheticReport:
        return cls(max(0.0, 100.0 - sum(i.penalty for i in issues)), issues)


# --------------------------------------------------------------------------- source audits
_BANNED_RE = "|".join(sorted(BANNED_CMAPS))
_CMAP_RE = re.compile(rf"""(cmap\s*=\s*['"](?:{_BANNED_RE})(?:_r)?['"]|cm\.(?:{_BANNED_RE})\b|"""
                      rf"""plt\.(?:jet|hsv)\(\)|get_cmap\(\s*['"](?:{_BANNED_RE})['"])""")
_GRAY_BG_RE = re.compile(
    r"""(style\.use\(\s*['"](?:ggplot|bmh|seaborn[-\w]*darkgrid|dark_background|fivethirtyeight)"""
    r"""['"]|set_facecolor\(\s*['"](?:#ea?eaf2|#e5e5e5|lightgr[ae]y|gr[ae]y|0\.\d+)['"]|"""
    r"""facecolor\s*=\s*['"](?:#ea?eaf2|#e5e5e5|lightgr[ae]y|gr[ae]y|0\.[0-8]\d*)['"])""",
    re.IGNORECASE,
)
_DPI_RE = re.compile(r"dpi\s*=\s*(\d+)")
_LABEL_RE = re.compile(r"""(?:set_[xy]label|plt\.[xy]label)\(\s*(?:r?f?)(['"])(.*?)\1""")
_UNIT_HINT = re.compile(r"(\(.*\)|\[.*\]|%|/|\$\\mathrm|\bunits?\b|–\)|\(–\))")
_PLOT_CALL = re.compile(r"\.(plot|scatter|bar|barh|hist|imshow|errorbar|fill_between)\(")


def score_matplotlib_source(src: str) -> AestheticReport:
    """Static audit of a Matplotlib script against Q1 figure conventions."""
    issues: list[Issue] = []
    if MATPLOTLIB_DEFAULT_BLUE in src.lower() or re.search(r"['\"]tab:blue['\"]", src):
        issues.append(Issue("DEFAULT_COLOR", "Matplotlib default blue #1f77b4 used", 15))
    if _CMAP_RE.search(src):
        issues.append(Issue("RAINBOW_CMAP", "jet/rainbow-family colormap used", 25))
    if _GRAY_BG_RE.search(src):
        issues.append(Issue("GRAY_BACKGROUND", "grey/dark figure background", 15))
    dpis = [int(d) for d in _DPI_RE.findall(src)]
    if any(d < 300 for d in dpis):
        issues.append(Issue("LOW_DPI", f"export DPI {min(dpis)} < 300", 20))
    elif "savefig" in src and not dpis and "journal_context" not in src:
        issues.append(Issue("UNSET_DPI", "savefig without explicit dpi or journal style", 10))
    labels = [m.group(2) for m in _LABEL_RE.finditer(src)]
    missing = [lab for lab in labels if lab.strip() and not _UNIT_HINT.search(lab)]
    if missing:
        issues.append(Issue("MISSING_UNITS", f"axis labels without units: {missing[:3]}",
                            min(10, 5 * len(missing))))
    uses_recipes = "plot_recipes" in src or "scholar_viz" in src
    if _PLOT_CALL.search(src) and not labels and not uses_recipes:
        issues.append(Issue("NO_AXIS_LABELS", "plots without axis labels", 10))
    if re.search(r"\.pie\(", src):
        issues.append(Issue("PIE_CHART", "pie chart; prefer bar/lollipop or waffle", 10))
    if re.search(r"projection\s*=\s*['\"]3d['\"]", src) and ".bar3d(" in src:
        issues.append(Issue("BAR3D", "3-D bar chart distorts magnitudes", 15))
    return AestheticReport.from_issues(issues)


_LINT_PENALTY = {"VERTICAL_RULE": 25, "DOUBLE_HLINE": 15, "HLINE": 5, "CLINE": 3,
                 "NO_BOOKTABS": 10, "UNALIGNED_DECIMALS": 10, "MISSING_UNIT": 3}


def score_latex_table(tex: str) -> AestheticReport:
    issues: list[Issue] = []
    caps: Counter = Counter()
    for li in lint_table(tex):
        pen = _LINT_PENALTY.get(li.code, 2)
        if caps[li.code] >= 3:
            pen = 0
        caps[li.code] += 1
        issues.append(Issue(li.code, f"line {li.line}: {li.message}", pen))
    return AestheticReport.from_issues(issues)


def score_tikz(tex: str) -> AestheticReport:
    issues: list[Issue] = []
    if r"\begin{tikzpicture}" not in tex:
        issues.append(Issue("NOT_TIKZ", "no tikzpicture environment", 60))
    if re.search(r"\bred\b", tex) and re.search(r"\bgreen\b", tex):
        issues.append(Issue("RED_GREEN", "red/green pairing", 15))
    widths = [float(w) for w in re.findall(r"line width\s*=\s*([\d.]+)pt", tex)]
    if any(w > 1.0 for w in widths):
        issues.append(Issue("HEAVY_STROKE", "stroke weight above 1 pt", 5))
    if r"\sffamily" not in tex:
        issues.append(Issue("SERIF_LABELS", "diagram labels not sans-serif", 5))
    if re.search(r"\\(Huge|huge|LARGE|Large)\b", tex):
        issues.append(Issue("OVERSIZED_TEXT", "oversized text in a diagram", 10))
    return AestheticReport.from_issues(issues)


# --------------------------------------------------------------------------- rendered audits
@dataclass
class LayoutReport:
    overlaps: list[tuple[str, str]] = field(default_factory=list)
    clipped: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.overlaps and not self.clipped


def _drawn_texts(fig) -> list[tuple[Text, object]]:
    """Render ``fig`` with Agg and return every text artist that was actually drawn."""
    if not isinstance(fig.canvas, FigureCanvasAgg):
        FigureCanvasAgg(fig)
    recorded: list[tuple[Text, object]] = []
    original = Text.draw

    def recording_draw(self, renderer):
        original(self, renderer)
        if self.get_visible() and self.get_text().strip():
            recorded.append((self, self.get_window_extent(renderer)))

    Text.draw = recording_draw
    try:
        fig.canvas.draw()
    finally:
        Text.draw = original
    return recorded


def layout_check(fig, tolerance_px: float = 0.75) -> LayoutReport:
    """Reject overlapping text labels and text clipped past the figure boundary."""
    report = LayoutReport()
    texts = _drawn_texts(fig)
    W, H = fig.bbox.width, fig.bbox.height
    boxes = []
    for artist, bb in texts:
        name = artist.get_text().strip().replace("\n", " ")[:40]
        if bb.x0 < -tolerance_px or bb.y0 < -tolerance_px or bb.x1 > W + tolerance_px or \
                bb.y1 > H + tolerance_px:
            report.clipped.append(name)
        boxes.append((name, bb.x0 + tolerance_px, bb.y0 + tolerance_px,
                      bb.x1 - tolerance_px, bb.y1 - tolerance_px))
    for i in range(len(boxes)):
        ni, ax0, ay0, ax1, ay1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            nj, bx0, by0, bx1, by1 = boxes[j]
            if ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1:
                report.overlaps.append((ni, nj))
    return report


def score_figure(fig, journal: str = "nature") -> AestheticReport:
    """Audit a rendered figure: background, default colours, colormaps, font sizes."""
    style = get_style(journal)
    issues: list[Issue] = []
    if mcolors.to_hex(fig.get_facecolor()).lower() != "#ffffff":
        issues.append(Issue("GRAY_BACKGROUND", "figure background is not pure white", 15))
    for ax in fig.axes:
        if ax.get_visible() and ax.axison and \
                mcolors.to_hex(ax.get_facecolor()).lower() != "#ffffff":
            issues.append(Issue("GRAY_BACKGROUND", "axes background is not pure white", 15))
            break
    default_hits = 0
    for art in fig.findobj(lambda a: isinstance(a, (Line2D, Patch))):
        cols = []
        if isinstance(art, Line2D):
            cols.append(art.get_color())
        else:
            cols.append(art.get_facecolor())
        for c in cols:
            try:
                if mcolors.to_hex(c).lower() == MATPLOTLIB_DEFAULT_BLUE:
                    default_hits += 1
            except (ValueError, TypeError):
                pass
    if default_hits:
        issues.append(Issue("DEFAULT_COLOR", "Matplotlib default blue in artists", 15))
    for im in fig.findobj(AxesImage):
        name = im.get_cmap().name
        if (name[:-2] if name.endswith("_r") else name) in BANNED_CMAPS:
            issues.append(Issue("RAINBOW_CMAP", f"image uses '{name}'", 25))
            break
    sizes = [t.get_fontsize() for t, _ in _drawn_texts(fig)]
    lo, hi = style.font_size_min_pt - 1.0, style.panel_label_size_pt + 0.01
    bad = [s for s in sizes if s < lo or s > hi]
    if bad:
        issues.append(Issue("FONT_SIZE", f"{len(bad)} text items outside {lo}-{hi} pt",
                            min(15, 3 * len(bad))))
    return AestheticReport.from_issues(issues)


# --------------------------------------------------------------------------- novelty
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_FIELD_WEIGHTS = {"kind": 1.0, "family": 2.0, "chart_type": 3.0, "encodings": 1.0,
                  "topology": 1.0}


def descriptor(recipe: Mapping) -> Counter:
    """Weighted bag-of-tokens descriptor of a visual representation."""
    vec: Counter = Counter()
    for fld, w in _FIELD_WEIGHTS.items():
        val = recipe.get(fld)
        if not val:
            continue
        items = val if isinstance(val, (list, tuple)) else [val]
        for item in items:
            for tok in _TOKEN_RE.findall(str(item).lower()):
                vec[f"{fld}:{tok}"] += w
    return vec


def cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k, 0.0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def novelty_score(candidate: Mapping, corpus: Iterable[Mapping]) -> tuple[float, str | None]:
    """``1 - max cosine similarity`` to the corpus, plus the id of the nearest recipe."""
    vec = descriptor(candidate)
    best, nearest = 0.0, None
    for item in corpus:
        s = cosine(vec, descriptor(item))
        if s > best:
            best, nearest = s, item.get("id")
    return 1.0 - best, nearest


# --------------------------------------------------------------------------- verdict
@dataclass
class Verdict:
    aesthetic: float
    novelty: float
    layout: LayoutReport
    issues: list[Issue]
    nearest: str | None = None
    aesthetic_min: float = AESTHETIC_MIN
    novelty_min: float = NOVELTY_MIN

    @property
    def passed(self) -> bool:
        return (self.aesthetic >= self.aesthetic_min and self.layout.ok
                and self.novelty >= self.novelty_min)

    @property
    def reason(self) -> str:
        if self.novelty < self.novelty_min:
            return "duplicate"
        if not self.layout.ok:
            return "layout"
        if self.aesthetic < self.aesthetic_min:
            return "aesthetic"
        return "promoted"


def critique(
    candidate: Mapping,
    corpus: Sequence[Mapping],
    *,
    source_reports: Sequence[AestheticReport] = (),
    layout: LayoutReport | None = None,
    aesthetic_min: float = AESTHETIC_MIN,
    novelty_min: float = NOVELTY_MIN,
) -> Verdict:
    """Combine aesthetic reports (mean score), layout check and novelty into one verdict."""
    scores = [r.score for r in source_reports] or [100.0]
    issues = [i for r in source_reports for i in r.issues]
    nov, nearest = novelty_score(candidate, corpus)
    return Verdict(sum(scores) / len(scores), nov, layout or LayoutReport(), issues, nearest,
                   aesthetic_min, novelty_min)
