"""Results CSV/JSON -> booktabs + siunitx LaTeX tables, and a linter for existing tables.

Column conventions in the input file
------------------------------------
``method``            row label (configurable)
``<metric>``          mean / point estimate
``<metric>_std``      optional standard deviation  -> rendered ``mean ± std``
``<metric>_ci_lo/hi`` optional 95 % CI bounds       -> rendered ``mean [lo, hi]``
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

SUFFIXES = ("_std", "_ci_lo", "_ci_hi")
REQUIRED_PACKAGES = r"% requires: \usepackage{booktabs,siunitx}"


@dataclass
class MetricSpec:
    name: str
    label: str | None = None
    direction: str | None = None  # "up" (higher is better) | "down" | None
    unit: str = ""
    decimals: int | None = None

    def header(self) -> str:
        text = self.label or self.name.replace("_", " ")
        text = _escape(text)
        if self.unit:
            text += f" ({_escape(self.unit)})"
        if self.direction == "up":
            text += r" $\uparrow$"
        elif self.direction == "down":
            text += r" $\downarrow$"
        return text


def _escape(s: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"),
                 ("#", r"\#"), ("$", r"\$")):
        s = s.replace(a, b)
    return s


def _num(v) -> float | None:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if not s or s.lower() in {"na", "nan", "-", "--", "n/a"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def load_results(path: str | Path) -> list[dict]:
    """Load rows from a CSV (header row) or JSON (list of objects or ``{"rows": [...]}``)."""
    p = Path(path)
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        return list(data["rows"] if isinstance(data, dict) else data)
    with p.open(newline="", encoding="utf-8") as fh:
        return [dict(r) for r in csv.DictReader(fh)]


def detect_metrics(rows: Sequence[Mapping], method_key: str = "method") -> list[str]:
    if not rows:
        return []
    keys = [k for k in rows[0] if k != method_key and not k.endswith(SUFFIXES)]
    return [k for k in keys if any(_num(r.get(k)) is not None for r in rows)]


def _source_decimals(rows: Sequence[Mapping], key: str) -> int | None:
    """Decimal places as written in the input file (strings only), capped at 4."""
    places = []
    for r in rows:
        v = r.get(key)
        if isinstance(v, str) and _num(v) is not None:
            s = v.strip().lower()
            if "e" in s:
                return None
            places.append(len(s.split(".", 1)[1]) if "." in s else 0)
    return min(max(places), 4) if places else None


def _decimals_for(values: Sequence[float]) -> int:
    finite = [abs(v) for v in values if v is not None and math.isfinite(v)]
    if not finite:
        return 2
    mag = max(finite)
    return 1 if mag >= 100 else 2 if mag >= 1 else 3


def rank_positions(values: Sequence[float | None], direction: str | None) -> list[int | None]:
    """Rank (0 = best, 1 = second best, else None) per value; ties share the rank."""
    if direction not in ("up", "down"):
        return [None] * len(values)
    distinct = sorted({v for v in values if v is not None}, reverse=direction == "up")
    ranks = {v: i for i, v in enumerate(distinct[:2])}
    return [ranks.get(v) if v is not None else None for v in values]


def sparkbar(value: float, lo: float, hi: float, direction: str | None,
             max_em: float = 2.0, min_em: float = 0.15) -> str:
    """Inline mini-bar; longer always means *better* when a direction is given."""
    if hi == lo:
        frac = 1.0
    else:
        frac = (value - lo) / (hi - lo)
        if direction == "down":
            frac = 1 - frac
    width = min_em + frac * (max_em - min_em)
    return rf"\rule{{{width:.2f}em}}{{0.7ex}}"


def _fmt(v: float, d: int) -> str:
    return f"{v:.{d}f}"


def _table_format(values: Sequence[float], d: int) -> str:
    finite = [v for v in values if v is not None]
    int_digits = max((len(str(int(abs(v)))) for v in finite), default=1)
    sign = "-" if any(v < 0 for v in finite) else ""
    return f"{sign}{int_digits}.{d}"


def _wrap(text: str, rank: int | None) -> str:
    if rank == 0:
        return r"{\bfseries " + text + "}"
    if rank == 1:
        return r"{\underline{" + text + "}}"
    return text


def to_booktabs(
    rows: Sequence[Mapping],
    metrics: Sequence[MetricSpec] | None = None,
    *,
    method_key: str = "method",
    method_header: str = "Method",
    caption: str | None = None,
    label: str | None = None,
    sparkbar_metric: str | None = None,
    use_siunitx: bool = True,
) -> str:
    """Render rows as a booktabs table with best (bold) / second-best (underlined) per column."""
    if metrics is None:
        metrics = [MetricSpec(m) for m in detect_metrics(rows, method_key)]
    col_specs = ["l"]
    header = [method_header]
    body_cols: list[list[str]] = []
    for spec in metrics:
        means = [_num(r.get(spec.name)) for r in rows]
        stds = [_num(r.get(spec.name + "_std")) for r in rows]
        los = [_num(r.get(spec.name + "_ci_lo")) for r in rows]
        his = [_num(r.get(spec.name + "_ci_hi")) for r in rows]
        d = spec.decimals
        if d is None:
            d = _source_decimals(rows, spec.name)
        if d is None:
            d = _decimals_for(means)
        ranks = rank_positions(means, spec.direction)
        has_std = any(s is not None for s in stds)
        has_ci = any(lo is not None for lo in los) and any(h is not None for h in his)
        if has_ci:
            col_specs.append("c")
            header.append(spec.header())
            cells = []
            for m, lo, hi, rk in zip(means, los, his, ranks, strict=True):
                if m is None:
                    cells.append("--")
                    continue
                txt = f"${_fmt(m, d)}$"
                if lo is not None and hi is not None:
                    txt += rf" {{\scriptsize[{_fmt(lo, d)}, {_fmt(hi, d)}]}}"
                cells.append(_wrap(txt, rk))
            body_cols.append(cells)
        elif has_std and use_siunitx:
            sd = _source_decimals(rows, spec.name + "_std")
            ds = sd if sd is not None else max(d, 1)
            fmt_m = _table_format(means, d)
            fmt_s = _table_format(stds, ds)
            col_specs.append(rf"S[table-format={fmt_m}]@{{\,\(\pm\)\,}}S[table-format={fmt_s}]")
            header.append(r"\multicolumn{2}{c}{" + spec.header() + "}")
            cells = []
            for m, s, rk in zip(means, stds, ranks, strict=True):
                if m is None:
                    cells.append("{--} & {--}")
                    continue
                ms = _fmt(m, d)
                ss = _fmt(s, ds) if s is not None else "{--}"
                if rk is None:
                    cells.append(f"{ms} & {ss}")
                else:
                    cells.append(f"{_wrap(ms, rk)} & {_wrap(ss, rk)}")
            body_cols.append(cells)
        else:
            if use_siunitx:
                col_specs.append(f"S[table-format={_table_format(means, d)}]")
                header.append("{" + spec.header() + "}")
            else:
                col_specs.append("r")
                header.append(spec.header())
            cells = []
            for m, s, rk in zip(means, stds, ranks, strict=True):
                if m is None:
                    cells.append("{--}")
                    continue
                txt = _fmt(m, d)
                if s is not None:
                    txt = f"${txt} \\pm {_fmt(s, d)}$"
                cells.append(_wrap(txt, rk))
            body_cols.append(cells)
    spark_spec = None
    if sparkbar_metric:
        spark_spec = next((m for m in metrics if m.name == sparkbar_metric), None)
        if spark_spec is None:
            raise KeyError(f"sparkbar metric '{sparkbar_metric}' not among metrics")
        vals = [_num(r.get(sparkbar_metric)) for r in rows]
        finite = [v for v in vals if v is not None]
        lo, hi = (min(finite), max(finite)) if finite else (0.0, 1.0)
        col_specs.append("l")
        header.append("")
        body_cols.append([sparkbar(v, lo, hi, spark_spec.direction) if v is not None else ""
                          for v in vals])
    lines = [REQUIRED_PACKAGES, r"\begin{table}[t]", r"\centering", r"\small"]
    if caption:
        lines.append(rf"\caption{{{caption}}}")
    if label:
        lines.append(rf"\label{{{label}}}")
    lines.append(r"\begin{tabular}{" + " ".join(col_specs) + "}")
    lines.append(r"\toprule")
    lines.append(" & ".join(header) + r" \\")
    lines.append(r"\midrule")
    for i, r in enumerate(rows):
        cells = [_escape(str(r.get(method_key, f"row {i + 1}")))]
        cells += [col[i] for col in body_cols]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def skeleton(columns: Sequence[str], n_rows: int = 3, *, layout: str = "benchmark",
             directions: Mapping[str, str] | None = None) -> str:
    """Placeholder-only booktabs skeleton (cells hold ``--``; fill from real results)."""
    directions = dict(directions or {})
    specs = [MetricSpec(c, direction=directions.get(c)) for c in columns]
    col_spec = "l " + " ".join("c" for _ in specs)
    head = ["Method" if layout != "ablation" else "Variant"] + [s.header() for s in specs]
    if layout == "ablation":
        col_spec = "l c " + " ".join("c" for _ in specs)
        head.insert(1, "Component")
    lines = [REQUIRED_PACKAGES, r"\begin{tabular}{" + col_spec + "}", r"\toprule",
             " & ".join(head) + r" \\", r"\midrule"]
    for i in range(n_rows):
        row = [f"<row {i + 1}>"] + (["$\\checkmark$"] if layout == "ablation" else [])
        row += ["--" for _ in specs]
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


# --------------------------------------------------------------------------- lint
@dataclass
class LintIssue:
    code: str
    severity: str
    message: str
    line: int = 0


@dataclass
class _Tabular:
    spec: str
    start_line: int
    body: list[tuple[int, str]] = field(default_factory=list)


_TAB_RE = re.compile(r"\\begin\{(tabular\*?|tabularx|longtable)\}(\{[^}]*\})?\s*\{")
_NUM_RE = re.compile(r"^[\s{$\\a-z]*?(-?\d+(?:\.(\d+))?)")
_UNIT_RE = re.compile(
    r"(\(|\[|\\si\{|\\unit\{|\\%|%|\\uparrow|\\downarrow|\bms\b|\bs\b|\bHz\b|\bdB\b|\bMB\b|"
    r"\bGB\b|\bFLOPs?\b|\bparams?\b|\bmm\b|\bkg\b)",
    re.IGNORECASE,
)


def _read_braced(text: str, start: int) -> tuple[str, int]:
    depth, i = 1, start
    while i < len(text) and depth:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    return text[start:i - 1], i


def _column_types(spec: str) -> list[str]:
    """Column letters of a tabular spec, skipping @{}, >{}, <{} and option brackets."""
    cols, i = [], 0
    while i < len(spec):
        ch = spec[i]
        if ch in "@!><":
            if i + 1 < len(spec) and spec[i + 1] == "{":
                _, i = _read_braced(spec, i + 2)
                continue
        elif ch in "lcrSXpmb":
            cols.append(ch)
            i += 1
            if i < len(spec) and spec[i] in "[{":
                close = "]" if spec[i] == "[" else "}"
                if close == "}":
                    _, i = _read_braced(spec, i + 1)
                else:
                    i = spec.index("]", i) + 1
            continue
        i += 1
    return cols


def _split_cells(row: str) -> list[str]:
    cells, depth, cur = [], 0, []
    i = 0
    while i < len(row):
        ch = row[i]
        if ch == "\\" and i + 1 < len(row) and row[i + 1] == "&":
            cur.append("\\&")
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        if ch == "&" and depth == 0:
            cells.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
        i += 1
    cells.append("".join(cur).strip())
    return cells


def lint_table(tex: str) -> list[LintIssue]:
    """Flag vertical rules, double/plain hlines, unaligned decimals and missing units."""
    issues: list[LintIssue] = []
    lines = tex.splitlines()
    joined = tex
    for m in _TAB_RE.finditer(joined):
        spec, _ = _read_braced(joined, m.end())
        line_no = joined.count("\n", 0, m.start()) + 1
        if "|" in spec:
            issues.append(LintIssue("VERTICAL_RULE", "error",
                                    f"vertical rule in column spec '{{{spec}}}'", line_no))
    for i, ln in enumerate(lines, 1):
        if re.search(r"\\hline\s*\\hline", ln) or (
            "\\hline" in ln and i < len(lines) and lines[i].strip().startswith("\\hline")
            and ln.strip().endswith("\\hline")
        ):
            issues.append(LintIssue("DOUBLE_HLINE", "error",
                                    r"double \hline; use \toprule/\midrule/\bottomrule", i))
        elif "\\hline" in ln:
            issues.append(LintIssue("HLINE", "warning",
                                    r"\hline used; prefer booktabs rules", i))
        if "\\cline" in ln:
            issues.append(LintIssue("CLINE", "warning", r"\cline used; prefer \cmidrule", i))
    if "\\begin{tabular" in tex and "\\toprule" not in tex:
        issues.append(LintIssue("NO_BOOKTABS", "warning", r"no \toprule found (booktabs)", 1))
    issues += _lint_columns(tex)
    return issues


def _lint_columns(tex: str) -> list[LintIssue]:
    issues: list[LintIssue] = []
    for m in _TAB_RE.finditer(tex):
        spec, end = _read_braced(tex, m.end())
        close = tex.find(r"\end{" + m.group(1) + "}", end)
        block = tex[end:close if close >= 0 else len(tex)]
        cols = _column_types(spec)
        raw_rows = [r for r in re.split(r"\\\\", block) if "&" in r]
        rows = []
        for r in raw_rows:
            r = re.sub(r"\\(toprule|midrule|bottomrule|hline|cmidrule(\([^)]*\))?\{[^}]*\})", "", r)
            r = re.sub(r"%.*", "", r)
            rows.append(_split_cells(r.strip()))
        if len(rows) < 2:
            continue
        header, body = rows[0], rows[1:]
        base_line = tex.count("\n", 0, m.start()) + 1
        for c in range(min(len(cols), max(len(r) for r in body))):
            nums = []
            for r in body:
                if c < len(r):
                    mm = _NUM_RE.match(r[c])
                    if mm and re.fullmatch(r"[\s{}$\\a-zA-Z0-9.,\-+±()\[\]^_]*", r[c]):
                        nums.append(len(mm.group(2) or ""))
            numeric = len(nums) >= max(2, len(body) // 2 + 1)
            if not numeric:
                continue
            if cols[c] != "S" and len(set(nums)) > 1:
                issues.append(LintIssue("UNALIGNED_DECIMALS", "warning",
                                        f"column {c + 1} mixes {sorted(set(nums))} decimal places "
                                        "without siunitx S alignment", base_line))
            if c < len(header) and c > 0 and not _UNIT_RE.search(header[c] or ""):
                issues.append(LintIssue("MISSING_UNIT", "info",
                                        f"numeric column {c + 1} header '{header[c]}' has no unit "
                                        "or direction arrow", base_line))
    return issues
