"""Publication-ready Matplotlib recipes for high-impact data representations.

Every recipe draws onto a caller-supplied ``ax`` (or creates one) and returns
the axes, so recipes compose into multi-panel figures.  Recipes never invent
data: they only draw what they are given.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import PathPatch, Rectangle, Wedge
from matplotlib.path import Path as MplPath
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist
from scipy.stats import gaussian_kde

from .journal_styles import NEUTRAL_GREY, OKABE_ITO, get_style, palette

Array = Sequence[float] | np.ndarray


def _ax(ax=None):
    if ax is None:
        _, ax = plt.subplots()
    return ax


def _kde(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    if values.size < 2 or np.allclose(values, values[0]):
        return np.zeros_like(grid)
    return gaussian_kde(values)(grid)


def spread_labels(positions: Sequence[float], min_gap: float) -> list[float]:
    """Nudge 1-D label positions apart so neighbours are at least ``min_gap`` apart.

    Order is preserved and the mean position is kept, so labels stay close to
    the data they annotate.
    """
    if not len(positions):
        return []
    order = np.argsort(positions)
    pos = np.asarray(positions, dtype=float)[order]
    out = pos.copy()
    for _ in range(200):
        moved = False
        for i in range(1, len(out)):
            if out[i] - out[i - 1] < min_gap - 1e-12:
                mid = (out[i] + out[i - 1]) / 2
                out[i - 1], out[i] = mid - min_gap / 2, mid + min_gap / 2
                moved = True
        if not moved:
            break
    result = np.empty_like(out)
    result[order] = out
    return result.tolist()


def _points_to_data_y(ax, points: float) -> float:
    """Height of ``points`` typographic points in data units of the y axis."""
    height_pt = ax.get_window_extent().height * 72 / ax.get_figure(root=True).dpi
    y0, y1 = ax.get_ylim()
    return abs(y1 - y0) * points / max(height_pt, 1e-6)


# --------------------------------------------------------------------------- 1 raincloud
def raincloud(
    groups: Mapping[str, Array],
    ax=None,
    *,
    ylabel: str = "",
    colors: Sequence[str] | None = None,
    jitter_seed: int = 0,
    max_points: int = 400,
):
    """Half-violin (density) + slim box (summary) + jittered raw points per group."""
    ax = _ax(ax)
    colors = list(colors or palette(len(groups)))
    rng = np.random.default_rng(jitter_seed)
    names = list(groups)
    all_vals = np.concatenate([np.asarray(groups[n], float) for n in names]) if names else []
    lo, hi = (float(np.min(all_vals)), float(np.max(all_vals))) if len(all_vals) else (0, 1)
    pad = (hi - lo) * 0.08 or 0.5
    grid = np.linspace(lo - pad, hi + pad, 200)
    for i, name in enumerate(names):
        vals = np.asarray(groups[name], float)
        color = colors[i % len(colors)]
        dens = _kde(vals, grid)
        if dens.max() > 0:
            dens = dens / dens.max() * 0.34
            ax.fill_betweenx(grid, i + 0.06, i + 0.06 + dens, color=color, alpha=0.55, lw=0)
            ax.plot(i + 0.06 + dens, grid, color=color, lw=0.6)
        if vals.size:
            bp = ax.boxplot(
                vals,
                positions=[i],
                widths=0.07,
                showfliers=False,
                patch_artist=True,
                medianprops={"color": "#000000", "lw": 0.8},
                boxprops={"facecolor": "#FFFFFF", "edgecolor": "#000000", "lw": 0.5},
                whiskerprops={"lw": 0.5},
                capprops={"lw": 0},
            )
            del bp
            shown = vals if vals.size <= max_points else rng.choice(vals, max_points, replace=False)
            xs = i - 0.2 + rng.uniform(-0.06, 0.06, shown.size)
            ax.scatter(xs, shown, s=2.5, color=color, alpha=0.7, lw=0)
    ax.set_xticks(range(len(names)), names)
    ax.set_xlim(-0.5, len(names) - 0.4)
    ax.set_ylim(grid[0], grid[-1])
    ax.set_ylabel(ylabel)
    return ax


# --------------------------------------------------------------------------- 2 pareto
def pareto_mask(points: np.ndarray, maximize: tuple[bool, bool] = (False, False)) -> np.ndarray:
    """Boolean mask of non-dominated points for two objectives."""
    p = np.asarray(points, float).copy()
    for k, mx in enumerate(maximize):
        if mx:
            p[:, k] = -p[:, k]
    n = len(p)
    mask = np.ones(n, bool)
    for i in range(n):
        dominated = np.all(p <= p[i], axis=1) & np.any(p < p[i], axis=1)
        if dominated.any():
            mask[i] = False
    return mask


def knee_index(front: np.ndarray) -> int:
    """Index of the knee (max distance to the chord joining the extremes)."""
    f = np.asarray(front, float)
    if len(f) < 3:
        return 0
    span = f.max(0) - f.min(0)
    span[span == 0] = 1
    z = (f - f.min(0)) / span
    a, b = z[0], z[-1]
    u = b - a
    w = a - z
    d = np.abs(u[0] * w[:, 1] - u[1] * w[:, 0]) / (np.linalg.norm(u) or 1)
    return int(np.argmax(d))


def pareto_frontier(
    points: Array,
    ax=None,
    *,
    maximize: tuple[bool, bool] = (False, False),
    band: Array | None = None,
    xlabel: str = "",
    ylabel: str = "",
    labels: Sequence[str] | None = None,
    show_knee: bool = True,
):
    """Dominated points in grey, frontier as a step line with optional confidence band."""
    ax = _ax(ax)
    pts = np.asarray(points, float)
    mask = pareto_mask(pts, maximize)
    ax.scatter(*pts[~mask].T, s=5, color=NEUTRAL_GREY, lw=0, alpha=0.8, label="dominated")
    order = np.argsort(pts[mask][:, 0])
    front = pts[mask][order]
    blue = OKABE_ITO[0]
    ax.plot(front[:, 0], front[:, 1], color=blue, lw=1.0, drawstyle="steps-post")
    ax.scatter(*front.T, s=10, color=blue, lw=0, zorder=3, label="Pareto-optimal")
    if band is not None:
        hw = np.asarray(band, float)[mask][order]
        ax.fill_between(front[:, 0], front[:, 1] - hw, front[:, 1] + hw, color=blue, alpha=0.18,
                        lw=0, step="post")
    if show_knee and len(front) >= 3:
        k = knee_index(front)
        ax.scatter(*front[k], s=28, facecolor="none", edgecolor=OKABE_ITO[3], lw=0.8, zorder=4)
        ax.annotate("knee", front[k], xytext=(8, -10), textcoords="offset points",
                    color=OKABE_ITO[3], fontsize=5.5,
                    arrowprops={"arrowstyle": "-", "lw": 0.5, "color": OKABE_ITO[3]})
    if labels is not None:
        idx = np.flatnonzero(mask)[order]
        for j, i in enumerate(idx[:6]):
            ax.annotate(labels[i], pts[i], xytext=(3, 3 + 4 * (j % 2)), textcoords="offset points",
                        fontsize=5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return ax


# --------------------------------------------------------------------------- 3 ablation
def ablation_waterfall(
    baseline: float,
    deltas: Mapping[str, float],
    ax=None,
    *,
    ylabel: str = "",
    baseline_label: str = "Baseline",
    final_label: str = "Full",
    decimals: int = 1,
):
    """Floating bars showing how each component moves the metric from baseline to full model."""
    ax = _ax(ax)
    names = [baseline_label, *deltas, final_label]
    level = baseline
    # Baseline/final are drawn as level markers, not bars: the y axis is zoomed on the
    # deltas, and a bar on a truncated axis would misstate magnitude.
    ax.plot([-0.3, 0.3], [baseline, baseline], color=NEUTRAL_GREY, lw=2.0,
            solid_capstyle="butt")
    ax.annotate(f"{baseline:.{decimals}f}", (0, baseline), xytext=(0, 1.5),
                textcoords="offset points", ha="center", va="bottom", fontsize=5)
    for i, (_, d) in enumerate(deltas.items(), start=1):
        color = OKABE_ITO[0] if d >= 0 else OKABE_ITO[3]
        ax.bar(i, d, bottom=level, width=0.6, color=color, lw=0)
        ax.plot([i - 0.7, i - 0.3], [level, level], color="#000000", lw=0.4, ls=":")
        top = level + max(d, 0)
        ax.annotate(f"{d:+.{decimals}f}", (i, top), xytext=(0, 1.5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=5)
        level += d
    n = len(names) - 1
    ax.plot([n - 0.3, n + 0.3], [level, level], color="#000000", lw=2.0, solid_capstyle="butt")
    ax.annotate(f"{level:.{decimals}f}", (n, level), xytext=(0, 1.5),
                textcoords="offset points", ha="center", va="bottom", fontsize=5)
    ax.plot([n - 0.7, n - 0.3], [level, level], color="#000000", lw=0.4, ls=":")
    ax.set_xticks(range(len(names)), names, rotation=35, ha="right", rotation_mode="anchor")
    vals = [baseline, level] + [baseline + d for d in deltas.values()]
    lo = min(0.0, min(vals))
    hi = max(vals)
    if lo == 0 and min(vals) > 0:
        lo = min(vals) - (hi - min(vals)) * 0.6 - 1e-9
        lo = max(0.0, lo)
    ax.set_ylim(lo, hi + (hi - lo) * 0.12)
    ax.set_ylabel(ylabel)
    return ax


def lollipop(
    values: Mapping[str, float],
    ax=None,
    *,
    reference: float = 0.0,
    errors: Mapping[str, float] | None = None,
    xlabel: str = "",
    sort: bool = True,
    highlight: str | None = None,
    max_items: int = 15,
):
    """Horizontal lollipop chart: a cleaner alternative to grouped bar charts."""
    ax = _ax(ax)
    items = list(values.items())
    if sort:
        items.sort(key=lambda kv: kv[1])
    items = items[-max_items:]
    ys = np.arange(len(items))
    for y, (name, v) in zip(ys, items, strict=True):
        color = OKABE_ITO[3] if name == highlight else OKABE_ITO[0]
        ax.plot([reference, v], [y, y], color=NEUTRAL_GREY, lw=0.6)
        if errors and name in errors:
            ax.errorbar(v, y, xerr=errors[name], color=color, lw=0.6, capsize=0)
        ax.scatter([v], [y], s=12, color=color, zorder=3, lw=0)
    ax.axvline(reference, color="#000000", lw=0.4)
    ax.set_yticks(ys, [k for k, _ in items])
    ax.set_xlabel(xlabel)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    return ax


# --------------------------------------------------------------------------- 4 heatmap
def cluster_order(matrix: np.ndarray) -> np.ndarray:
    """Leaf order of average-linkage hierarchical clustering on matrix rows."""
    m = np.asarray(matrix, float)
    if m.shape[0] < 3:
        return np.arange(m.shape[0])
    return leaves_list(linkage(pdist(m), method="average"))


def significance_marker(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def annotated_heatmap(
    matrix: Array,
    row_labels: Sequence[str],
    col_labels: Sequence[str] | None = None,
    ax=None,
    *,
    pvalues: Array | None = None,
    cluster: bool = True,
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
    fmt: str = "{:.2f}",
    cbar_label: str = "",
    annotate: bool | None = None,
):
    """Heatmap with cluster ordering, in-cell values and significance stars."""
    ax = _ax(ax)
    m = np.asarray(matrix, float)
    col_labels = list(col_labels if col_labels is not None else row_labels)
    rows = list(row_labels)
    p = None if pvalues is None else np.asarray(pvalues, float)
    if cluster:
        ro = cluster_order(m)
        co = ro if m.shape[0] == m.shape[1] else cluster_order(m.T)
        m = m[np.ix_(ro, co)]
        rows = [rows[i] for i in ro]
        col_labels = [col_labels[i] for i in co]
        if p is not None:
            p = p[np.ix_(ro, co)]
    im = ax.imshow(m, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest")
    if annotate is None:
        annotate = m.size <= 100
    if annotate:
        norm = im.norm
        cm = im.get_cmap()
        for (i, j), v in np.ndenumerate(m):
            if not np.isfinite(v):
                continue
            star = significance_marker(p[i, j]) if p is not None else ""
            rgba = cm(norm(v))
            lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            ax.text(j, i, fmt.format(v) + star, ha="center", va="center", fontsize=4.5,
                    color="#000000" if lum > 0.5 else "#FFFFFF")
    ax.set_xticks(range(len(col_labels)), col_labels, rotation=45, ha="right",
                  rotation_mode="anchor")
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(width=0.4, length=2)
    cb.set_label(cbar_label)
    return ax


# --------------------------------------------------------------------------- 5 small multiples
def trajectory_panel(
    series: Mapping[str, tuple[Array, Array]],
    ax=None,
    *,
    xlabel: str = "",
    ylabel: str = "",
    colors: Sequence[str] | None = None,
    direct_labels: bool = True,
    markers: bool = False,
):
    """Line chart with end-of-line labels instead of a boxed legend."""
    ax = _ax(ax)
    colors = list(colors or palette(len(series)))
    ends = []
    for i, (name, (x, y)) in enumerate(series.items()):
        x, y = np.asarray(x, float), np.asarray(y, float)
        c = colors[i % len(colors)]
        ax.plot(x, y, color=c, lw=1.0, marker="o" if markers or len(x) < 3 else None, ms=2.5)
        if len(x):
            ends.append((name, x[-1], y[-1], c))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if direct_labels and ends:
        ax.figure.canvas.draw_idle()
        ys = spread_labels([e[2] for e in ends], _points_to_data_y(ax, 7.0))
        for (name, x, _, c), yl in zip(ends, ys, strict=True):
            ax.annotate(name, (x, yl), xytext=(3, 0), textcoords="offset points", va="center",
                        ha="left", color=c, fontsize=5.5, annotation_clip=False)
    return ax


def small_multiples(
    facets: Mapping[str, Mapping[str, tuple[Array, Array]]],
    *,
    ncols: int = 3,
    journal: str = "nature",
    columns: int = 2,
    xlabel: str = "",
    ylabel: str = "",
    sharey: bool = True,
):
    """Grid of trajectory panels sharing axes, one facet per panel, direct-labelled."""
    style = get_style(journal)
    n = len(facets)
    ncols = max(1, min(ncols, n))
    nrows = math.ceil(n / ncols)
    w = style.width(columns)
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, min(w * 0.36 * nrows, style.max_height_in)),
                             sharex=True, sharey=sharey, squeeze=False)
    flat = axes.ravel()
    for ax, (title, series) in zip(flat, facets.items(), strict=False):
        trajectory_panel(series, ax, direct_labels=True)
        ax.set_title(title, loc="left")
    for ax in flat[n:]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel(xlabel)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    return fig


def phase_portrait(
    trajectories: Mapping[str, tuple[Array, Array]],
    ax=None,
    *,
    field: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    xlabel: str = "",
    ylabel: str = "",
    density: float = 0.6,
):
    """State-space trajectories with start/end markers over an optional vector field."""
    ax = _ax(ax)
    xs = np.concatenate([np.asarray(t[0], float) for t in trajectories.values()])
    ys = np.concatenate([np.asarray(t[1], float) for t in trajectories.values()])
    if field is not None:
        pad_x = (xs.max() - xs.min()) * 0.1 or 1
        pad_y = (ys.max() - ys.min()) * 0.1 or 1
        gx, gy = np.meshgrid(np.linspace(xs.min() - pad_x, xs.max() + pad_x, 25),
                             np.linspace(ys.min() - pad_y, ys.max() + pad_y, 25))
        u, v = field(gx, gy)
        ax.streamplot(gx, gy, u, v, color="#C8C8C8", linewidth=0.35, arrowsize=0.5,
                      density=density)
    trajectory_panel(trajectories, ax, xlabel=xlabel, ylabel=ylabel, direct_labels=True)
    for i, (x, y) in enumerate(trajectories.values()):
        ax.scatter([x[0]], [y[0]], s=8, facecolor="#FFFFFF", edgecolor=palette(i + 1)[i], lw=0.6,
                   zorder=4)
    return ax


# --------------------------------------------------------------------------- 6 flows
def _ribbon(x0, y0a, y0b, x1, y1a, y1b) -> MplPath:
    xm = (x0 + x1) / 2
    verts = [(x0, y0a), (xm, y0a), (xm, y1a), (x1, y1a), (x1, y1b), (xm, y1b), (xm, y0b),
             (x0, y0b), (x0, y0a)]
    codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.LINETO,
             MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY]
    return MplPath(verts, codes)


def sankey(
    flows: Sequence[tuple[str, str, float]],
    ax=None,
    *,
    gap: float = 0.03,
    node_width: float = 0.035,
    colors: Mapping[str, str] | None = None,
    value_fmt: str | None = None,
):
    """Two-stage alluvial/Sankey diagram with cubic-Bezier ribbons."""
    ax = _ax(ax)
    flows = [(s, t, float(v)) for s, t, v in flows if v > 0]
    left = list(dict.fromkeys(s for s, _, _ in flows))
    right = list(dict.fromkeys(t for _, t, _ in flows))
    total = sum(v for *_, v in flows) or 1.0
    colors = dict(colors or {})
    for i, name in enumerate(left):
        colors.setdefault(name, palette(len(left))[i])

    def layout(nodes, key):
        sizes = {n: sum(v for *st, v in flows if st[key] == n) / total for n in nodes}
        scale = (1 - gap * (len(nodes) - 1))
        pos, y = {}, 1.0
        for n in nodes:
            h = sizes[n] * scale
            pos[n] = [y - h, y]
            y -= h + gap
        return pos, sizes

    lpos, lsize = layout(left, 0)
    rpos, rsize = layout(right, 1)
    x0, x1 = 0.24, 0.72
    lcur = {n: lpos[n][1] for n in left}
    rcur = {n: rpos[n][1] for n in right}
    for s, t, v in sorted(flows, key=lambda f: (left.index(f[0]), right.index(f[1]))):
        h = v / total * (1 - gap * (len(left) - 1))
        hr = v / total * (1 - gap * (len(right) - 1))
        path = _ribbon(x0 + node_width, lcur[s], lcur[s] - h, x1, rcur[t], rcur[t] - hr)
        ax.add_patch(PathPatch(path, facecolor=colors[s], alpha=0.45, lw=0))
        lcur[s] -= h
        rcur[t] -= hr
    for pos, x, ha, dx in ((lpos, x0, "right", -0.015), (rpos, x1, "left", node_width + 0.015)):
        names = list(pos)
        for n in names:
            y0, y1 = pos[n]
            fc = colors.get(n, "#555555") if pos is lpos else "#555555"
            ax.add_patch(Rectangle((x, y0), node_width, y1 - y0, facecolor=fc, lw=0))
        centres = [(pos[n][0] + pos[n][1]) / 2 for n in names]
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.02, 1.02)
        ys = spread_labels(centres, _points_to_data_y(ax, 6.5))
        for n, y in zip(names, ys, strict=True):
            size = (lsize if pos is lpos else rsize)[n] * total
            text = n if value_fmt is None else f"{n} ({value_fmt.format(size)})"
            ax.text(x + dx, y, text, ha=ha, va="center", fontsize=5.5)
    ax.set_axis_off()
    return ax


def chord(
    matrix: Array,
    labels: Sequence[str],
    ax=None,
    *,
    colors: Sequence[str] | None = None,
    gap_deg: float = 4.0,
):
    """Circular chord diagram; ribbon widths encode ``matrix[i, j]`` flows."""
    ax = _ax(ax)
    m = np.asarray(matrix, float).copy()
    np.fill_diagonal(m, 0)
    n = len(labels)
    colors = list(colors or palette(n))
    totals = m.sum(1) + m.sum(0)
    grand = totals.sum() or 1.0
    avail = 360 - gap_deg * n
    starts, spans = [], []
    a = 90.0
    for t in totals:
        span = avail * t / grand
        starts.append(a)
        spans.append(span)
        a -= span + gap_deg
    cursor = list(starts)
    seg: dict[tuple[int, int, str], tuple[float, float]] = {}
    for i in range(n):
        for j in range(n):
            for kind, val in (("out", m[i, j]), ("in", m[j, i])):
                if val <= 0:
                    continue
                w = avail * val / grand
                seg[(i, j, kind)] = (cursor[i], cursor[i] - w)
                cursor[i] -= w

    def pt(deg, r=1.0):
        rad = np.deg2rad(deg)
        return (r * np.cos(rad), r * np.sin(rad))

    def arc(d0, d1, r=1.0, k=12):
        return [pt(d, r) for d in np.linspace(d0, d1, k)]

    for i in range(n):
        if spans[i] <= 0:
            continue
        ax.add_patch(Wedge((0, 0), 1.08, starts[i] - spans[i], starts[i], width=0.07,
                           facecolor=colors[i], lw=0))
        mid = starts[i] - spans[i] / 2
        x, y = pt(mid, 1.16)
        ax.text(x, y, labels[i], ha="left" if x >= 0 else "right", va="center", fontsize=5.5)
    for (i, j, kind), (a0, a1) in seg.items():
        if kind != "out":
            continue
        b0, b1 = seg[(j, i, "in")]
        verts = arc(a0, a1) + [(0, 0), pt(b0)] + arc(b0, b1)[1:] + [(0, 0), pt(a0)]
        codes = ([MplPath.MOVETO] + [MplPath.LINETO] * 11 + [MplPath.CURVE3, MplPath.CURVE3]
                 + [MplPath.LINETO] * 11 + [MplPath.CURVE3, MplPath.CURVE3])
        ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=colors[i], alpha=0.4, lw=0))
    ax.set_xlim(-1.9, 1.9)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return ax


# --------------------------------------------------------------------------- extras
def ridgeline(groups: Mapping[str, Array], ax=None, *, xlabel: str = "", overlap: float = 0.6):
    """Stacked density ridges (joyplot) for many distributions."""
    ax = _ax(ax)
    vals = [np.asarray(v, float) for v in groups.values()]
    allv = np.concatenate(vals)
    pad = (allv.max() - allv.min()) * 0.1 or 1
    grid = np.linspace(allv.min() - pad, allv.max() + pad, 200)
    cols = palette(len(vals))
    for k, v in enumerate(vals):
        d = _kde(v, grid)
        d = d / d.max() * (1 + overlap) if d.max() > 0 else d
        base = -k
        ax.fill_between(grid, base, base + d, color=cols[k], alpha=0.6, lw=0, zorder=len(vals) - k)
        ax.plot(grid, base + d, color="#000000", lw=0.4, zorder=len(vals) - k)
    ax.set_yticks([-k for k in range(len(vals))], list(groups))
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlabel)
    return ax


def forest_plot(
    estimates: Mapping[str, tuple[float, float, float]],
    ax=None,
    *,
    reference: float = 0.0,
    xlabel: str = "",
):
    """Point estimates with confidence intervals against a reference line."""
    ax = _ax(ax)
    names = list(estimates)
    for y, name in enumerate(reversed(names)):
        est, lo, hi = estimates[name]
        color = OKABE_ITO[0] if lo > reference or hi < reference else NEUTRAL_GREY
        ax.plot([lo, hi], [y, y], color=color, lw=0.8)
        ax.scatter([est], [y], marker="s", s=10, color=color, zorder=3, lw=0)
    ax.axvline(reference, color="#000000", lw=0.4, ls="--")
    ax.set_yticks(range(len(names)), list(reversed(names)))
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlabel)
    return ax


# --------------------------------------------------------------------------- registry
RECIPES: dict[str, Callable] = {
    "raincloud": raincloud,
    "pareto_frontier": pareto_frontier,
    "ablation_waterfall": ablation_waterfall,
    "lollipop": lollipop,
    "annotated_heatmap": annotated_heatmap,
    "trajectory_panel": trajectory_panel,
    "phase_portrait": phase_portrait,
    "sankey": sankey,
    "chord": chord,
    "ridgeline": ridgeline,
    "forest_plot": forest_plot,
}


def layout_probe(name: str, ax) -> None:
    """Draw a recipe with deterministic *layout-probe* inputs.

    Used only by the critic to verify that a recipe renders without overlapping
    or clipped text at journal sizes.  Probe output is never a deliverable and
    never presented as data.
    """
    rng = np.random.default_rng(7)
    if name == "raincloud":
        raincloud({"A": rng.normal(0, 1, 60), "B": rng.normal(1, 1.3, 60),
                   "C": rng.normal(0.5, 0.6, 60)}, ax, ylabel="Value (a.u.)")
    elif name == "pareto_frontier":
        pareto_frontier(rng.uniform(0, 1, (40, 2)), ax, xlabel="Cost (a.u.)",
                        ylabel="Error (a.u.)")
    elif name == "ablation_waterfall":
        ablation_waterfall(70.0, {"+A": 3.0, "+B": -1.0, "+C": 2.0}, ax, ylabel="Score (%)")
    elif name == "lollipop":
        lollipop({f"item {i}": float(v) for i, v in enumerate(rng.uniform(0, 1, 6))}, ax,
                 xlabel="Value (a.u.)")
    elif name == "annotated_heatmap":
        m = rng.uniform(-1, 1, (5, 5))
        annotated_heatmap((m + m.T) / 2, list("ABCDE"), ax=ax, cmap="RdBu_r", vmin=-1, vmax=1,
                          cbar_label="r")
    elif name == "trajectory_panel":
        x = np.arange(10)
        trajectory_panel({"s1": (x, np.cumsum(rng.normal(1, 0.2, 10))),
                          "s2": (x, np.cumsum(rng.normal(0.6, 0.2, 10)))}, ax,
                         xlabel="Step (–)", ylabel="Value (a.u.)")
    elif name == "phase_portrait":
        t = np.linspace(0, 6, 60)
        phase_portrait({"x0": (np.exp(-0.3 * t) * np.cos(t), np.exp(-0.3 * t) * np.sin(t))}, ax,
                       field=lambda x, y: (y, -x - 0.6 * y), xlabel="x (a.u.)",
                       ylabel="ẋ (a.u./s)")
    elif name == "sankey":
        sankey([("A", "X", 3), ("A", "Y", 1), ("B", "X", 2), ("B", "Z", 2)], ax)
    elif name == "chord":
        chord(rng.integers(0, 5, (4, 4)), list("ABCD"), ax)
    elif name == "ridgeline":
        ridgeline({f"g{i}": rng.normal(i * 0.5, 1, 50) for i in range(4)}, ax,
                  xlabel="Value (a.u.)")
    elif name == "forest_plot":
        forest_plot({"A": (0.4, 0.1, 0.7), "B": (-0.1, -0.4, 0.2), "C": (0.2, -0.05, 0.45)}, ax,
                    xlabel="Effect size (Δ)")
    else:
        raise KeyError(name)


def render_from_json(name: str, data_path: str | Path, out: str | Path, *,
                     journal: str = "nature", columns: int = 1, aspect: float = 0.7,
                     dpi: int | None = None) -> Path:
    """Render recipe ``name`` with keyword arguments loaded from a JSON file."""
    from .journal_styles import journal_context

    kwargs = json.loads(Path(data_path).read_text(encoding="utf-8"))
    out = Path(out)
    with journal_context(journal) as style:
        fig, ax = plt.subplots(figsize=style.figsize(columns, aspect))
        RECIPES[name](ax=ax, **kwargs)
        fig.savefig(out, dpi=style.clamp_dpi(dpi))
        plt.close(fig)
    return out
