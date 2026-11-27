"""Publisher style sheets, colour-blind-safe palettes and colour-safety checks.

Every journal profile encodes the physical column widths that the publisher's
artwork guidelines specify, the interior font-size window, stroke weights,
panel-label convention and the DPI bounds accepted for raster export.
"""

from __future__ import annotations

import contextlib
import string
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import matplotlib as mpl
from matplotlib import colors as mcolors

MM_PER_IN = 25.4


def mm(value: float) -> float:
    """Convert millimetres to inches."""
    return value / MM_PER_IN


# --------------------------------------------------------------------------- palettes
#: Okabe & Ito (2008) colour-universal-design palette, ordered so that the
#: first colours have the highest contrast on a white background.
OKABE_ITO: tuple[str, ...] = (
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # bluish green
    "#D55E00",  # vermillion
    "#56B4E9",  # sky blue
    "#CC79A7",  # reddish purple
    "#000000",  # black
    "#F0E442",  # yellow (low contrast on white: use for fills only)
)
OKABE_ITO_NAMES = dict(
    zip(
        ("blue", "orange", "green", "vermillion", "sky", "purple", "black", "yellow"),
        OKABE_ITO,
        strict=True,
    )
)
NEUTRAL_GREY = "#9E9E9E"

#: Perceptually uniform and colour-vision-deficiency-safe colormaps.
SAFE_SEQUENTIAL_CMAPS = frozenset({"viridis", "cividis", "magma", "inferno", "plasma", "Greys"})
SAFE_DIVERGING_CMAPS = frozenset({"RdBu", "RdBu_r", "PuOr", "PuOr_r", "BrBG", "BrBG_r"})
#: Rainbow-family maps: perceptually non-uniform and unreadable for CVD readers.
BANNED_CMAPS = frozenset(
    {"jet", "rainbow", "hsv", "gist_rainbow", "nipy_spectral", "gist_ncar", "turbo", "Spectral"}
)
MATPLOTLIB_DEFAULT_BLUE = "#1f77b4"


# --------------------------------------------------------------------------- styles
@dataclass(frozen=True)
class JournalStyle:
    """Physical and typographic constraints for one publisher family."""

    key: str
    name: str
    single_col_in: float
    double_col_in: float
    max_height_in: float
    min_dpi: int = 300
    max_dpi: int = 1200
    font_size_min_pt: float = 5.0
    font_size_max_pt: float = 7.0
    panel_label_size_pt: float = 8.0
    panel_label_template: str = "{}"
    line_width_min_pt: float = 0.25
    line_width_max_pt: float = 1.0
    background: str = "#FFFFFF"
    font_family: tuple[str, ...] = ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans")

    def width(self, columns: int = 1) -> float:
        if columns not in (1, 2):
            raise ValueError("columns must be 1 (single) or 2 (double)")
        return self.single_col_in if columns == 1 else self.double_col_in

    def figsize(
        self, columns: int = 1, aspect: float = 0.62, height_in: float | None = None
    ) -> tuple[float, float]:
        """Figure size in inches; height defaults to ``width * aspect``."""
        w = self.width(columns)
        h = height_in if height_in is not None else w * aspect
        return (w, min(h, self.max_height_in))

    def panel_label(self, index: int) -> str:
        """Lower-case panel label (``a``, ``b`` ... ``aa``) in the publisher template."""
        letters = string.ascii_lowercase
        label = letters[index % 26] * (index // 26 + 1)
        return self.panel_label_template.format(label)

    def clamp_dpi(self, dpi: float | None) -> int:
        if dpi is None:
            return max(self.min_dpi, min(600, self.max_dpi))
        return int(max(self.min_dpi, min(dpi, self.max_dpi)))

    def rcparams(self) -> dict:
        body = (self.font_size_min_pt + self.font_size_max_pt) / 2
        thin, thick = self.line_width_min_pt, self.line_width_max_pt
        mid = round((thin + thick) / 2, 3)
        return {
            "font.family": "sans-serif",
            "font.sans-serif": list(self.font_family),
            "font.size": body,
            "axes.titlesize": self.font_size_max_pt,
            "axes.labelsize": body,
            "xtick.labelsize": self.font_size_min_pt + 0.5,
            "ytick.labelsize": self.font_size_min_pt + 0.5,
            "legend.fontsize": self.font_size_min_pt + 0.5,
            "figure.titlesize": self.font_size_max_pt,
            "mathtext.default": "regular",
            "axes.linewidth": mid,
            "grid.linewidth": thin,
            "lines.linewidth": thick,
            "lines.markersize": 3.0,
            "patch.linewidth": thin,
            "xtick.major.width": mid,
            "ytick.major.width": mid,
            "xtick.minor.width": thin,
            "ytick.minor.width": thin,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.facecolor": self.background,
            "figure.facecolor": self.background,
            "savefig.facecolor": self.background,
            "axes.edgecolor": "#000000",
            "axes.prop_cycle": mpl.cycler(color=list(OKABE_ITO[:7])),
            "image.cmap": "viridis",
            "legend.frameon": False,
            "figure.dpi": 150,
            "savefig.dpi": self.clamp_dpi(None),
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.constrained_layout.use": True,
            "figure.constrained_layout.h_pad": 0.02,
            "figure.constrained_layout.w_pad": 0.02,
        }


_NATURE = dict(single_col_in=mm(89), double_col_in=mm(183), max_height_in=mm(247))
STYLES: dict[str, JournalStyle] = {
    "nature": JournalStyle("nature", "Nature Portfolio", **_NATURE),
    "springer": JournalStyle("springer", "Springer Nature journals", **_NATURE),
    "ieee": JournalStyle(
        "ieee", "IEEE Transactions", 3.5, 7.16, 9.0, panel_label_template="({})"
    ),
    "elsevier": JournalStyle(
        "elsevier", "Elsevier journals", mm(90), mm(190), mm(240), max_dpi=1000
    ),
    "acm": JournalStyle("acm", "ACM journals (acmart)", 3.33, 7.0, 9.0),
    "arxiv": JournalStyle("arxiv", "arXiv preprint (two-column article)", 3.4, 7.0, 9.0),
}


def get_style(journal: str | JournalStyle) -> JournalStyle:
    if isinstance(journal, JournalStyle):
        return journal
    try:
        return STYLES[journal.lower()]
    except KeyError as exc:
        raise KeyError(f"unknown journal '{journal}'; choose from {sorted(STYLES)}") from exc


@contextlib.contextmanager
def journal_context(journal: str | JournalStyle = "nature") -> Iterator[JournalStyle]:
    """Temporarily apply a publisher's rcParams; yields the :class:`JournalStyle`."""
    style = get_style(journal)
    with mpl.rc_context(style.rcparams()):
        yield style


def add_panel_labels(axes: Sequence, journal: str | JournalStyle = "nature", start: int = 0):
    """Add bold, upright, lower-case panel labels just above each axes' top-left corner."""
    style = get_style(journal)
    out = []
    for i, ax in enumerate(axes):
        out.append(
            ax.annotate(
                style.panel_label(start + i),
                xy=(0, 1),
                xycoords="axes fraction",
                xytext=(-6, 6),
                textcoords="offset points",
                ha="right",
                va="bottom",
                fontsize=style.panel_label_size_pt,
                fontweight="bold",
                fontstyle="normal",
            )
        )
    return out


def palette(n: int) -> list[str]:
    """``n`` Okabe-Ito colours (cycled, yellow excluded) for categorical data."""
    base = OKABE_ITO[:7]
    return [base[i % len(base)] for i in range(n)]


# --------------------------------------------------------------------------- colour checks
def relative_luminance(color) -> float:
    r, g, b = mcolors.to_rgb(color)

    def lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def contrast_ratio(c1, c2) -> float:
    """WCAG 2 contrast ratio between two colours (1 to 21)."""
    l1, l2 = sorted((relative_luminance(c1), relative_luminance(c2)), reverse=True)
    return (l1 + 0.05) / (l2 + 0.05)


def _to_lab(color) -> tuple[float, float, float]:
    r, g, b = mcolors.to_rgb(color)

    def lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = lin(r), lin(g), lin(b)
    x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883

    def f(t: float) -> float:
        return t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116

    fx, fy, fz = f(x), f(y), f(z)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def delta_e(c1, c2) -> float:
    """CIE76 colour difference."""
    a, b = _to_lab(c1), _to_lab(c2)
    return sum((p - q) ** 2 for p, q in zip(a, b, strict=True)) ** 0.5


def check_colormap(name: str) -> list[str]:
    """Return warnings for a colormap name (empty list means safe)."""
    base = name[:-2] if name.endswith("_r") else name
    if base in BANNED_CMAPS:
        return [f"colormap '{name}' is a rainbow map; use 'viridis' or 'cividis'"]
    if name in SAFE_SEQUENTIAL_CMAPS or name in SAFE_DIVERGING_CMAPS or base in SAFE_SEQUENTIAL_CMAPS:
        return []
    return [f"colormap '{name}' is not in the vetted CVD-safe set"]


def _is_red(c) -> bool:
    r, g, b = mcolors.to_rgb(c)
    return r > 0.6 and g < 0.35 and b < 0.35


def _is_green(c) -> bool:
    r, g, b = mcolors.to_rgb(c)
    return g > 0.5 and r < 0.4 and b < 0.4


def check_palette(
    colors: Sequence,
    background: str = "#FFFFFF",
    min_contrast: float = 1.35,
    min_delta_e: float = 12.0,
) -> list[str]:
    """Flag low-contrast colours, near-identical pairs and red/green pairings."""
    issues: list[str] = []
    cols = [mcolors.to_hex(c) for c in colors]
    for c in cols:
        if contrast_ratio(c, background) < min_contrast:
            issues.append(f"{c} has low contrast against background {background}")
        if c.lower() == MATPLOTLIB_DEFAULT_BLUE:
            issues.append(f"{c} is the Matplotlib default blue; use the Okabe-Ito palette")
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            if delta_e(cols[i], cols[j]) < min_delta_e:
                issues.append(f"{cols[i]} and {cols[j]} are hard to tell apart")
    if any(_is_red(c) for c in cols) and any(_is_green(c) for c in cols):
        issues.append("red/green pairing is unreadable for deuteranopes")
    return issues
