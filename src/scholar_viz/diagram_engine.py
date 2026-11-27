"""Architecture / pipeline / control-loop diagrams as TikZ plus Matplotlib vector previews."""

from __future__ import annotations

import textwrap
from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from .journal_styles import get_style

#: Okabe-Ito tints used as box fills per stage role.
ROLE_FILLS = {
    "data": "#D6EAF8",      # sky tint
    "process": "#F2F2F2",   # neutral
    "model": "#CCE3F0",     # blue tint
    "safety": "#F7D9C4",    # vermillion tint
    "deploy": "#CCEBE0",    # green tint
    "fusion": "#FBE7C2",    # orange tint
}
ROLE_TIKZ = {
    "data": "svData", "process": "svProc", "model": "svModel", "safety": "svSafe",
    "deploy": "svDeploy", "fusion": "svFuse",
}


@dataclass
class Stage:
    name: str
    detail: str = ""
    dims: str = ""
    role: str = "process"


PRESETS: dict[str, list[Stage]] = {
    "ml_pipeline": [
        Stage("Data ingestion", "raw sensor / image streams", "B×C×H×W", "data"),
        Stage("Pre-processing", "normalise, augment", "B×C×H×W", "process"),
        Stage("Backbone", "feature extractor", "B×d", "model"),
        Stage("Safety / verification head", "OOD + calibration", "B×k", "safety"),
        Stage("Deployment", "quantised edge runtime", "", "deploy"),
    ],
    "control_pipeline": [
        Stage("Sensors", "IMU, encoders", "state x", "data"),
        Stage("State estimator", "Kalman filter", "estimate", "process"),
        Stage("Controller", "MPC", "input u", "model"),
        Stage("Safety filter", "control barrier fn.", "u_safe", "safety"),
        Stage("Actuators", "real-time loop", "", "deploy"),
    ],
    "cyber_pipeline": [
        Stage("Traffic capture", "packets / flows", "T×F", "data"),
        Stage("Feature extraction", "windowed statistics", "T×d", "process"),
        Stage("Detector backbone", "sequence encoder", "d", "model"),
        Stage("Verification head", "adversarial check", "p(attack)", "safety"),
        Stage("SOC deployment", "alerting", "", "deploy"),
    ],
}

_LATEX_ESCAPES = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
    "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
}
_UNICODE_MATH = {
    "×": r"$\times$", "∈": r"$\in$", "ℝ": r"$\mathbb{R}$", "ⁿ": r"$^{n}$", "ᵐ": r"$^{m}$",
    "x̂": r"$\hat{x}$", "→": r"$\rightarrow$", "Δ": r"$\Delta$",
}


def latex_escape(text: str) -> str:
    out = "".join(_LATEX_ESCAPES.get(ch, ch) for ch in text)
    for k, v in _UNICODE_MATH.items():
        out = out.replace(k, v)
    return out.replace("$$", "")


TIKZ_PREAMBLE = r"""% scholar-viz TikZ preamble: \usepackage{tikz,amssymb}
\usetikzlibrary{positioning,arrows.meta,calc,fit,shapes.geometric}
\definecolor{svData}{HTML}{D6EAF8}\definecolor{svProc}{HTML}{F2F2F2}
\definecolor{svModel}{HTML}{CCE3F0}\definecolor{svSafe}{HTML}{F7D9C4}
\definecolor{svDeploy}{HTML}{CCEBE0}\definecolor{svFuse}{HTML}{FBE7C2}
\definecolor{svBlue}{HTML}{0072B2}\definecolor{svVerm}{HTML}{D55E00}
"""

_TIKZ_STYLES = (
    r"font=\sffamily\scriptsize, >={Stealth[length=1.6mm]}, line width=0.5pt,"
    "\n  stage/.style={draw, rounded corners=1.5pt, align=center, minimum height=9mm,"
    " text width=17mm, inner sep=1.5pt},"
    "\n  dim/.style={font=\\sffamily\\tiny, text=black!65},"
    "\n  flow/.style={->, line width=0.5pt}"
)


def _node_text(s: Stage) -> str:
    text = latex_escape(s.name)
    if s.detail:
        text += r"\\{\tiny " + latex_escape(s.detail) + "}"
    return text


def tikz_pipeline(stages: Sequence[Stage], node_distance_mm: float = 5.0) -> str:
    """Left-to-right pipeline with tensor-dimension callouts under each arrow."""
    lines = [r"\begin{tikzpicture}[" + _TIKZ_STYLES + "]"]
    for i, s in enumerate(stages):
        pos = "" if i == 0 else f", right={node_distance_mm}mm of s{i - 1}"
        lines.append(rf"\node[stage, fill={ROLE_TIKZ.get(s.role, 'svProc')}{pos}] (s{i}) "
                     f"{{{_node_text(s)}}};")
    for i, s in enumerate(stages):
        if s.dims:
            lines.append(rf"\node[dim, below=1pt of s{i}] {{{latex_escape(s.dims)}}};")
        if i < len(stages) - 1:
            lines.append(rf"\draw[flow] (s{i}.east) -- (s{i + 1}.west);")
    lines.append(r"\end{tikzpicture}")
    return "\n".join(lines)


def tikz_dual_stream(
    stream_a: Sequence[Stage], stream_b: Sequence[Stage], fusion: Stage, heads: Sequence[Stage]
) -> str:
    """Two parallel encoders fused into a shared representation feeding multiple heads."""
    lines = [r"\begin{tikzpicture}[" + _TIKZ_STYLES + "]"]
    for tag, stream, anchor in (("a", stream_a, "north"), ("b", stream_b, "south")):
        for i, s in enumerate(stream):
            if i == 0:
                place = "at (0,7.5mm)" if anchor == "north" else "at (0,-7.5mm)"
            else:
                place = f"[right=5mm of {tag}{i - 1}]"
            fill = ROLE_TIKZ.get(s.role, "svProc")
            if i == 0:
                lines.append(rf"\node[stage, fill={fill}] ({tag}{i}) {place} {{{_node_text(s)}}};")
            else:
                lines.append(rf"\node[stage, fill={fill}, {place[1:-1]}] ({tag}{i}) "
                             f"{{{_node_text(s)}}};")
            if s.dims:
                side = "above" if tag == "a" else "below"
                lines.append(rf"\node[dim, {side}=1pt of {tag}{i}] {{{latex_escape(s.dims)}}};")
            if i:
                lines.append(rf"\draw[flow] ({tag}{i - 1}) -- ({tag}{i});")
    la, lb = len(stream_a) - 1, len(stream_b) - 1
    lines.append(r"\node[stage, fill=svFuse, minimum height=24mm] (fuse) "
                 rf"at ($(a{la}.east)!0.5!(b{lb}.east)+(14mm,0)$) {{{_node_text(fusion)}}};")
    lines.append(rf"\draw[flow] (a{la}.east) -- (fuse.west |- a{la}.east);")
    lines.append(rf"\draw[flow] (b{lb}.east) -- (fuse.west |- b{lb}.east);")
    n = len(heads)
    for k, h in enumerate(heads):
        offset = (k - (n - 1) / 2) * 11
        lines.append(rf"\node[stage, fill={ROLE_TIKZ.get(h.role, 'svSafe')}] (h{k}) "
                     rf"at ($(fuse.east)+(14mm,{-offset:.1f}mm)$) {{{_node_text(h)}}};")
        lines.append(rf"\draw[flow] (fuse.east) -- (h{k}.west);")
    if fusion.dims:
        lines.append(rf"\node[dim, below=1pt of fuse] {{{latex_escape(fusion.dims)}}};")
    lines.append(r"\end{tikzpicture}")
    return "\n".join(lines)


def tikz_feedback_loop(
    controller: str = "Controller C(s)",
    plant: str = "Plant G(s)",
    sensor: str = "Sensor H(s)",
    reference: str = "r(t)",
    output: str = "y(t)",
) -> str:
    """Classic negative-feedback block diagram with summing junction."""
    e = latex_escape
    return "\n".join([
        r"\begin{tikzpicture}[" + _TIKZ_STYLES + ","
        "\n  sum/.style={draw, circle, inner sep=0pt, minimum size=4mm}]",
        r"\coordinate (in) at (0,0);",
        r"\node[sum, right=8mm of in] (sum) {$\Sigma$};",
        rf"\node[stage, fill=svModel, right=7mm of sum] (ctrl) {{{e(controller)}}};",
        rf"\node[stage, fill=svProc, right=7mm of ctrl] (plant) {{{e(plant)}}};",
        r"\coordinate[right=9mm of plant] (out);",
        rf"\node[stage, fill=svSafe, below=6mm of $(ctrl)!0.5!(plant)$] (sens) {{{e(sensor)}}};",
        rf"\draw[flow] (in) -- node[dim, above, pos=0.4] {{{e(reference)}}} (sum);",
        r"\node[dim, above left=0pt of sum.north west] {$+$};",
        r"\draw[flow] (sum) -- node[dim, above] {$e$} (ctrl);",
        r"\draw[flow] (ctrl) -- node[dim, above] {$u$} (plant);",
        rf"\draw[flow] (plant) -- node[dim, above] {{{e(output)}}} (out);",
        r"\draw[flow] ($(plant.east)!0.5!(out)$) |- (sens.east);",
        r"\draw[flow] (sens.west) -| node[dim, below left, pos=0.95] {$-$} (sum.south);",
        r"\end{tikzpicture}",
    ])


def tikz_latency_timeline(
    events: Sequence[tuple[str, float, float]], unit: str = "ms",
    deadline: float | None = None, width_mm: float = 80.0,
) -> str:
    """Gantt-style real-time latency budget; ``events`` are (name, start, duration)."""
    end = max(s + d for _, s, d in events)
    if deadline is not None:
        end = max(end, deadline)
    scale = width_mm / end
    lines = [r"\begin{tikzpicture}[font=\sffamily\scriptsize, line width=0.5pt]"]
    for k, (name, start, dur) in enumerate(events):
        y = -k * 5.0
        x0, x1 = start * scale, (start + dur) * scale
        lines.append(rf"\fill[svBlue!70] ({x0:.2f}mm,{y - 1.6:.2f}mm) rectangle "
                     f"({x1:.2f}mm,{y + 1.6:.2f}mm);")
        lines.append(rf"\node[anchor=east] at (-1mm,{y:.2f}mm) {{{latex_escape(name)}}};")
        lines.append(rf"\node[anchor=west, font=\sffamily\tiny] at ({x1 + 0.8:.2f}mm,{y:.2f}mm) "
                     f"{{{dur:g}\\,{unit}}};")
    ybot = -(len(events) - 1) * 5.0 - 4.0
    lines.append(rf"\draw[->] (0,{ybot:.2f}mm) -- ({width_mm + 4:.2f}mm,{ybot:.2f}mm) "
                 rf"node[right] {{$t$ ({unit})}};")
    if deadline is not None:
        xd = deadline * scale
        lines.append(rf"\draw[svVerm, dashed] ({xd:.2f}mm,{ybot:.2f}mm) -- ({xd:.2f}mm,3mm) "
                     f"node[above, font=\\sffamily\\tiny] {{deadline {deadline:g}\\,{unit}}};")
    lines.append(r"\end{tikzpicture}")
    return "\n".join(lines)


def pgfplots_lines(series: dict[str, tuple[Sequence[float], Sequence[float]]],
                   xlabel: str, ylabel: str) -> str:
    """PGFPlots axis with one ``\\addplot`` per series (data supplied by the caller)."""
    colors = ["svBlue", "svVerm", "black"]
    lines = [r"\begin{tikzpicture}", r"\begin{axis}[width=\columnwidth, height=0.62\columnwidth,",
             rf"  xlabel={{{latex_escape(xlabel)}}}, ylabel={{{latex_escape(ylabel)}}},",
             r"  axis lines=left, tick style={line width=0.4pt}, font=\sffamily\scriptsize,",
             r"  legend style={draw=none, font=\sffamily\tiny}, legend pos=outer north east]"]
    for k, (name, (xs, ys)) in enumerate(series.items()):
        coords = " ".join(f"({x:g},{y:g})" for x, y in zip(xs, ys, strict=True))
        lines.append(rf"\addplot[{colors[k % 3]}, line width=0.8pt, mark=none] coordinates "
                     f"{{{coords}}};")
        lines.append(rf"\addlegendentry{{{latex_escape(name)}}}")
    lines += [r"\end{axis}", r"\end{tikzpicture}"]
    return "\n".join(lines)


def standalone_document(body: str) -> str:
    """Wrap a TikZ picture in a compilable ``standalone`` document."""
    return "\n".join([
        r"\documentclass[tikz,border=2pt]{standalone}",
        r"\usepackage{amssymb}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{helvet}",
        r"\renewcommand{\familydefault}{\sfdefault}",
        TIKZ_PREAMBLE,
        r"\begin{document}",
        body,
        r"\end{document}",
    ])


# --------------------------------------------------------------------------- previews
def _ax_size_pt(ax) -> tuple[float, float]:
    """Axes width/height in typographic points (works for figures and subfigures)."""
    bb = ax.get_window_extent()
    dpi = ax.get_figure(root=True).dpi
    return bb.width * 72 / dpi, bb.height * 72 / dpi


def _canvas(ax, width_pt: float, height_pt: float):
    ax.set_xlim(0, width_pt)
    ax.set_ylim(0, height_pt)
    ax.set_aspect("equal")
    ax.set_axis_off()


def _wrap(text: str, width_pt: float, fontsize: float) -> str:
    chars = max(6, int(width_pt / (0.56 * fontsize)))
    return "\n".join(textwrap.wrap(text, chars)) or text


def _box(ax, x, y, w, h, stage: Stage, fs: float = 5.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=2",
                                facecolor=ROLE_FILLS.get(stage.role, "#F2F2F2"),
                                edgecolor="#000000", lw=0.5))
    label = _wrap(stage.name, w - 4, fs)
    if stage.detail:
        label += "\n" + _wrap(stage.detail, w - 4, fs - 1)
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs - 0.5,
            linespacing=1.1)


def _arrow(ax, p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=5, lw=0.5,
                                 color="#000000", shrinkA=0, shrinkB=0))


def render_pipeline(stages: Sequence[Stage], ax=None, *, journal: str = "nature"):
    """Vector preview of :func:`tikz_pipeline` sized for a double-column figure."""
    style = get_style(journal)
    if ax is None:
        _, ax = plt.subplots(figsize=(style.double_col_in, 0.9))
    W, H = _ax_size_pt(ax)
    _canvas(ax, W, H)
    n = len(stages)
    gap = max(14.0, W * 0.04)
    w = (W - 4 - gap * (n - 1)) / n
    h = min(H * 0.62, 44)
    y = (H - h) / 2 + 4
    for i, s in enumerate(stages):
        x = 2 + i * (w + gap)
        _box(ax, x, y, w, h, s)
        if s.dims:
            ax.text(x + w / 2, y - 2, s.dims, ha="center", va="top", fontsize=4.5,
                    color="#555555")
        if i < n - 1:
            _arrow(ax, (x + w, y + h / 2), (x + w + gap, y + h / 2))
    return ax


def render_dual_stream(stream_a: Sequence[Stage], stream_b: Sequence[Stage], fusion: Stage,
                       heads: Sequence[Stage], ax=None, *, journal: str = "nature"):
    """Vector preview of :func:`tikz_dual_stream`."""
    style = get_style(journal)
    if ax is None:
        _, ax = plt.subplots(figsize=(style.double_col_in, 1.6))
    W, H = _ax_size_pt(ax)
    _canvas(ax, W, H)
    ncols = max(len(stream_a), len(stream_b)) + 2
    gap = 14.0
    w = (W - 4 - gap * (ncols - 1)) / ncols
    h = min(H * 0.3, 36)
    rows = {"a": H * 0.72, "b": H * 0.28}
    for tag, stream in (("a", stream_a), ("b", stream_b)):
        yc = rows[tag]
        for i, s in enumerate(stream):
            x = 2 + i * (w + gap)
            _box(ax, x, yc - h / 2, w, h, s)
            if i < len(stream) - 1:
                _arrow(ax, (x + w, yc), (x + w + gap, yc))
            if s.dims:
                ax.text(x + w / 2, yc - h / 2 - 2, s.dims, ha="center", va="top", fontsize=4.5,
                        color="#555555")
    fx = 2 + (ncols - 2) * (w + gap)
    fh = rows["a"] - rows["b"] + h
    _box(ax, fx, rows["b"] - h / 2, w, fh, fusion)
    for tag, stream in (("a", stream_a), ("b", stream_b)):
        x_end = 2 + (len(stream) - 1) * (w + gap) + w
        _arrow(ax, (x_end, rows[tag]), (fx, rows[tag]))
    hx = fx + w + gap
    hh = min(h, (fh - 4 * (len(heads) - 1)) / max(len(heads), 1))
    for k, hd in enumerate(heads):
        yc = H / 2 + (len(heads) - 1) / 2 * (hh + 4) - k * (hh + 4)
        _box(ax, hx, yc - hh / 2, w, hh, hd)
        _arrow(ax, (fx + w, H / 2), (hx, yc))
    return ax


def render_feedback_loop(ax=None, *, controller="Controller C(s)", plant="Plant G(s)",
                         sensor="Sensor H(s)", reference="r(t)", output="y(t)",
                         journal: str = "nature"):
    """Vector preview of :func:`tikz_feedback_loop`."""
    style = get_style(journal)
    if ax is None:
        _, ax = plt.subplots(figsize=(style.single_col_in, 1.2))
    W, H = _ax_size_pt(ax)
    _canvas(ax, W, H)
    yc = H * 0.68
    w, h = W * 0.24, min(H * 0.3, 26)
    sx = W * 0.14
    ax.add_patch(Circle((sx, yc), 5, facecolor="#FFFFFF", edgecolor="#000000", lw=0.5))
    ax.text(sx, yc, "Σ", ha="center", va="center", fontsize=5.5)
    cx, px = W * 0.26, W * 0.58
    _box(ax, cx, yc - h / 2, w, h, Stage(controller, role="model"))
    _box(ax, px, yc - h / 2, w, h, Stage(plant, role="process"))
    _arrow(ax, (2, yc), (sx - 5, yc))
    ax.text(4, yc + 2, reference, fontsize=5, va="bottom")
    _arrow(ax, (sx + 5, yc), (cx, yc))
    _arrow(ax, (cx + w, yc), (px, yc))
    ox = W - 2
    _arrow(ax, (px + w, yc), (ox, yc))
    ax.text(ox - 2, yc + 2, output, fontsize=5, va="bottom", ha="right")
    sy = H * 0.2
    sxm = (cx + px + w) / 2
    _box(ax, sxm - w / 2, sy - h / 2, w, h, Stage(sensor, role="safety"))
    tap = (px + w + ox) / 2
    ax.plot([tap, tap], [yc, sy], color="#000000", lw=0.5)
    _arrow(ax, (tap, sy), (sxm + w / 2, sy))
    ax.plot([sxm - w / 2, sx], [sy, sy], color="#000000", lw=0.5)
    _arrow(ax, (sx, sy), (sx, yc - 5))
    ax.text(sx + 2, yc - 8, "−", fontsize=5.5, va="top")
    return ax


def render_timeline(events: Sequence[tuple[str, float, float]], ax=None, *, unit: str = "ms",
                    deadline: float | None = None, journal: str = "nature"):
    """Latency-budget timeline as a real Matplotlib axis (data-driven)."""
    style = get_style(journal)
    if ax is None:
        _, ax = plt.subplots(figsize=style.figsize(1, 0.45))
    for k, (_name, start, dur) in enumerate(events):
        ax.barh(k, dur, left=start, height=0.6, color="#0072B2", lw=0)
        ax.annotate(f"{dur:g} {unit}", (start + dur, k), xytext=(2, 0), textcoords="offset points",
                    va="center", fontsize=5)
    if deadline is not None:
        ax.axvline(deadline, color="#D55E00", lw=0.6, ls="--")
        ax.annotate(f"deadline {deadline:g} {unit}", (deadline, 0.0),
                    xycoords=("data", "axes fraction"), xytext=(-2, 2),
                    textcoords="offset points", ha="right", va="bottom", fontsize=5,
                    color="#D55E00")
    ax.set_yticks(range(len(events)), [e[0] for e in events])
    ax.invert_yaxis()
    ax.set_xlabel(f"Time ({unit})")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    end = max(s + d for _, s, d in events)
    ax.set_xlim(0, max(end, deadline or 0) * 1.18)
    return ax


PATTERNS = {
    "pipeline": (tikz_pipeline, render_pipeline),
    "dual_stream": (tikz_dual_stream, render_dual_stream),
    "feedback_loop": (tikz_feedback_loop, render_feedback_loop),
    "latency_timeline": (tikz_latency_timeline, render_timeline),
}
