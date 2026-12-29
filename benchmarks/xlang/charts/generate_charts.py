#!/usr/bin/env python3
"""Generate the README benchmark charts (static SVG, no JS) from the matrix
table in README.md, so the charts and the table always carry the same
numbers.

Outputs (in this directory):
  dot.svg, matmul.svg, softmax.svg  -- one leaderboard scatter per kernel:
      x = time per call (log scale), one lane per language, one dot per
      size (n) per lane, labels "Rust 0.08 us" beside each dot, Helix
      highlighted (best variant) plus the default Helix array.
  speedup_vs_cpython.svg -- speedup (CPython time / language time) per
      kernel/size, one line per language, Helix highlighted.

Run from the repo root:  python3 benchmarks/xlang/charts/generate_charts.py
"""
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
README = os.path.join(REPO, "README.md")

# Columns of the README matrix table, in order.
COLS = [
    "helix_native", "helix_vm", "helix_array", "helix_array_vec",
    "helix_array_mt", "helix_array_fma", "cpython", "numba", "codon",
    "julia", "julia_bc", "rust", "numpy",
]

# Display names for the non-Helix languages.
LANG_NAMES = {
    "cpython": "CPython",
    "numba": "Numba",
    "codon": "Codon",
    "julia": "Julia (loops)",
    "julia_bc": "Julia (broadcast)",
    "rust": "Rust",
    "numpy": "NumPy",
}

# The best Helix variant per kernel (the highlighted leader) and its label.
HELIX_BEST = {
    "dot": ("helix_array_vec", "Helix (array+vec)"),
    "matmul": ("helix_array_fma", "Helix (array fma)"),
    "softmax": ("helix_array_vec", "Helix (array+vec)"),
}

KERNELS = ["dot", "matmul", "softmax"]
SIZES = {"dot": [256, 512, 1024], "matmul": [16, 32, 64, 128, 256], "softmax": [256, 512, 1024]}

ACCENT = "#d9480f"      # Helix highlight
ACCENT_SOFT = "#f08c00"  # Helix default array
INK = "#212529"
MUTED = "#868e96"
GRID = "#e9ecef"
AXIS = "#adb5bd"
BG = "#ffffff"


def parse_matrix():
    """Parse the README matrix table into data[kernel][n][col] = float|None."""
    text = open(README, encoding="utf-8").read()
    start = text.index("| kernel | n | Helix native |")
    end = text.index("\n\n", start)
    lines = text[start:end].split("\n")
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    assert header[0] == "kernel" and header[1] == "n", header
    assert header[2:] == [
        "Helix native", "Helix VM", "Helix array", "Helix array+vec",
        "Helix array mt", "Helix array fma", "CPython", "Numba", "Codon",
        "Julia (loops)", "Julia (broadcast)", "Rust", "NumPy",
    ], header
    data = {}
    for line in lines[2:]:
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) != len(COLS) + 2:
            continue
        kernel = cells[0]
        n = int(cells[1])
        row = {}
        for col, cell in zip(COLS, cells[2:]):
            if cell in ("—", "-", ""):
                row[col] = None
            else:
                row[col] = float(cell.replace(" µs", "").replace("µs", "").strip())
        data.setdefault(kernel, {})[n] = row
    return data


def esc(s):
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;"))


def fmt_us(v):
    if v >= 1000:
        return f"{v:,.0f} µs"
    if v >= 100:
        return f"{v:.0f} µs"
    if v >= 10:
        return f"{v:.1f} µs"
    if v >= 1:
        return f"{v:.2f} µs"
    return f"{v:.3f} µs"


def log_ticks(lo, hi):
    """Major (powers of 10) and minor (2, 5 x 10^k) ticks within [lo, hi]."""
    major, minor = [], []
    k = math.floor(math.log10(lo))
    while k <= math.ceil(math.log10(hi)):
        for m, is_major in ((1, True), (2, False), (5, False)):
            v = m * (10 ** k)
            if lo <= v <= hi:
                (major if is_major else minor).append(v)
        k += 1
    return major, minor


def tick_label(v):
    if v >= 1000:
        return f"{v:,.0f}"
    if v >= 1:
        return f"{v:g}"
    return f"{v:g}"


def kernel_svg(kernel, data):
    sizes = SIZES[kernel]
    best_col, best_name = HELIX_BEST[kernel]
    # Lanes: Helix best, Helix array (default), then the non-Helix languages.
    lanes = [("helix_best", best_name), ("helix_array", "Helix (array)")]
    for col in ["rust", "numba", "codon", "julia", "julia_bc", "numpy", "cpython"]:
        lanes.append((col, LANG_NAMES[col]))

    def value(n, lane):
        row = data[kernel][n]
        if lane == "helix_best":
            return row[best_col]
        return row[lane]

    # Sort lanes by the middle size's time (fastest at the top), keeping the
    # two Helix lanes first so the highlight reads as the leader.
    mid = sizes[1]
    helix_lanes = [l for l in lanes if l[0].startswith("helix")]
    other_lanes = sorted(
        [l for l in lanes if not l[0].startswith("helix")],
        key=lambda l: value(mid, l[0]) if value(mid, l[0]) is not None else 1e30,
    )
    lanes = helix_lanes + other_lanes

    # Shared log x range across the three panels of this kernel.
    vals = [value(n, l[0]) for n in sizes for l in lanes if value(n, l[0]) is not None]
    lo, hi = min(vals), max(vals)
    x_lo = 10 ** (math.floor(math.log10(lo)) - 0.15)
    x_hi = 10 ** (math.ceil(math.log10(hi)) + 0.35)

    panel_w, panel_h = 430, 300
    left, top = 118, 92
    gap = 26
    width = left + len(sizes) * panel_w + (len(sizes) - 1) * gap + 24
    height = top + panel_h + 66
    lane_h = (panel_h - 46) / len(lanes)
    plot_top = top + 30
    plot_bottom = top + panel_h - 16

    def x_of(v, px):
        t = (math.log10(v) - math.log10(x_lo)) / (math.log10(x_hi) - math.log10(x_lo))
        return px + 14 + t * (panel_w - 28)

    out = []
    out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
               f'viewBox="0 0 {width} {height}" font-family="Helvetica, Arial, sans-serif" '
               f'role="img" aria-label="{esc(kernel)} benchmark scatter: time per call, log scale">')
    out.append(f'<rect width="{width}" height="{height}" fill="{BG}"/>')
    out.append(f'<text x="24" y="34" font-size="22" font-weight="700" fill="{INK}">{esc(kernel)} — time per call (lower is better)</text>')
    out.append(f'<text x="24" y="56" font-size="13" fill="{MUTED}">X axis: time per call in microseconds, log scale. '
               f'Each panel is one size n; each lane is one language; labels show the value. '
               f'Source: the matrix table in README.md (same numbers).</text>')
    # Legend
    lx = 24
    ly = 76
    out.append(f'<circle cx="{lx + 6}" cy="{ly - 4}" r="7" fill="{ACCENT}"/>')
    out.append(f'<text x="{lx + 20}" y="{ly}" font-size="12" fill="{INK}">{esc(best_name)} (highlighted leader)</text>')
    lx += 250
    out.append(f'<circle cx="{lx + 6}" cy="{ly - 4}" r="5" fill="{BG}" stroke="{ACCENT_SOFT}" stroke-width="2.5"/>')
    out.append(f'<text x="{lx + 20}" y="{ly}" font-size="12" fill="{INK}">Helix (array, default exact path)</text>')
    lx += 270
    out.append(f'<circle cx="{lx + 6}" cy="{ly - 4}" r="4.5" fill="{MUTED}"/>')
    out.append(f'<text x="{lx + 20}" y="{ly}" font-size="12" fill="{INK}">other languages</text>')

    for pi, n in enumerate(sizes):
        px = left + pi * (panel_w + gap)
        out.append(f'<text x="{px + panel_w / 2}" y="{top + 18}" text-anchor="middle" font-size="15" '
                   f'font-weight="700" fill="{INK}">n = {n}</text>')
        # Lane labels (only in the first panel; the lanes are shared).
        if pi == 0:
            for li, (lane, name) in enumerate(lanes):
                cy = plot_top + li * lane_h + lane_h / 2
                is_helix = lane.startswith("helix")
                weight = "700" if lane == "helix_best" else "400"
                fill = ACCENT if lane == "helix_best" else (INK if is_helix else MUTED)
                out.append(f'<text x="{px - 10}" y="{cy + 4}" text-anchor="end" font-size="12" '
                           f'font-weight="{weight}" fill="{fill}">{esc(name)}</text>')
        # Gridlines: major and minor log ticks.
        major, minor = log_ticks(x_lo, x_hi)
        for v in minor:
            x = x_of(v, px)
            out.append(f'<line x1="{x:.1f}" y1="{plot_top}" x2="{x:.1f}" y2="{plot_bottom}" stroke="{GRID}" stroke-width="1"/>')
        for v in major:
            x = x_of(v, px)
            out.append(f'<line x1="{x:.1f}" y1="{plot_top}" x2="{x:.1f}" y2="{plot_bottom}" stroke="{AXIS}" stroke-width="1" stroke-dasharray="2 3"/>')
            out.append(f'<text x="{x:.1f}" y="{plot_bottom + 16}" text-anchor="middle" font-size="11" fill="{MUTED}">{tick_label(v)}</text>')
        out.append(f'<line x1="{px + 14}" y1="{plot_bottom}" x2="{px + panel_w - 14}" y2="{plot_bottom}" stroke="{AXIS}" stroke-width="1"/>')
        out.append(f'<text x="{px + panel_w / 2}" y="{plot_bottom + 34}" text-anchor="middle" font-size="11" fill="{MUTED}">µs per call (log scale)</text>')
        # Dots and labels.
        for li, (lane, name) in enumerate(lanes):
            v = value(n, lane)
            if v is None:
                continue
            cy = plot_top + li * lane_h + lane_h / 2
            cx = x_of(v, px)
            if lane == "helix_best":
                out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="7.5" fill="{ACCENT}" stroke="{BG}" stroke-width="1.5"/>')
                label = f"{name} {fmt_us(v)}"
                lfill, lweight, lsize = ACCENT, "700", 12
            elif lane == "helix_array":
                out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="{BG}" stroke="{ACCENT_SOFT}" stroke-width="2.5"/>')
                label = f"{name} {fmt_us(v)}"
                lfill, lweight, lsize = ACCENT_SOFT, "600", 11
            else:
                out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="{MUTED}"/>')
                label = f"{name} {fmt_us(v)}"
                lfill, lweight, lsize = MUTED, "400", 11
            # Place the label to the right of the dot unless it would run off
            # the panel; then to the left.
            est = len(label) * lsize * 0.56 + 10
            if cx + est > px + panel_w - 6:
                out.append(f'<text x="{cx - 11:.1f}" y="{cy + 4:.1f}" text-anchor="end" font-size="{lsize}" '
                           f'font-weight="{lweight}" fill="{lfill}">{esc(label)}</text>')
            else:
                out.append(f'<text x="{cx + 11:.1f}" y="{cy + 4:.1f}" font-size="{lsize}" '
                           f'font-weight="{lweight}" fill="{lfill}">{esc(label)}</text>')
    out.append('</svg>')
    return "\n".join(out) + "\n"


def speedup_svg(data):
    cats = [(k, n) for k in KERNELS for n in SIZES[k]]
    best_cols = {k: HELIX_BEST[k][0] for k in KERNELS}
    series = [
        ("helix_best", "Helix (best variant)", ACCENT, 3.0, 6.5, True),
        ("helix_array", "Helix (array, default)", ACCENT_SOFT, 2.0, 4.5, False),
        ("rust", "Rust", "#495057", 1.6, 3.5, False),
        ("numba", "Numba", "#748ffc", 1.6, 3.5, False),
        ("codon", "Codon", "#20c997", 1.6, 3.5, False),
        ("julia", "Julia (loops)", "#ae3ec9", 1.6, 3.5, False),
        ("julia_bc", "Julia (broadcast)", "#f06595", 1.6, 3.5, False),
        ("numpy", "NumPy", "#fd7e14", 1.6, 3.5, False),
    ]

    def speedup(k, n, col):
        row = data[k][n]
        base = row["cpython"]
        v = row[best_cols[k]] if col == "helix_best" else row[col]
        if base is None or v is None or v <= 0:
            return None
        return base / v

    vals = [speedup(k, n, s[0]) for (k, n) in cats for s in series]
    vals = [v for v in vals if v is not None]
    y_lo = 10 ** (math.floor(math.log10(min(vals))) - 0.1)
    y_hi = 10 ** (math.ceil(math.log10(max(vals))) + 0.1)

    width, height = 1180, 560
    left, right, top, bottom = 78, 210, 96, 78
    plot_w = width - left - right
    plot_h = height - top - bottom

    def x_of(i):
        return left + (i + 0.5) * plot_w / len(cats)

    def y_of(v):
        t = (math.log10(v) - math.log10(y_lo)) / (math.log10(y_hi) - math.log10(y_lo))
        return top + plot_h - t * plot_h

    out = []
    out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
               f'viewBox="0 0 {width} {height}" font-family="Helvetica, Arial, sans-serif" '
               f'role="img" aria-label="speedup vs CPython per kernel and size, log scale">')
    out.append(f'<rect width="{width}" height="{height}" fill="{BG}"/>')
    out.append(f'<text x="24" y="34" font-size="22" font-weight="700" fill="{INK}">Speedup vs CPython (higher is better)</text>')
    out.append(f'<text x="24" y="56" font-size="13" fill="{MUTED}">Y axis: CPython time ÷ language time per call, log scale. '
               f'1× = parity with CPython. Source: the matrix table in README.md (same numbers).</text>')
    # Legend (two rows).
    lx, ly = 24, 78
    for i, (col, name, color, sw, r, hi) in enumerate(series):
        if i == 4:
            lx, ly = 24, 96
        out.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 18}" y2="{ly - 4}" stroke="{color}" stroke-width="{sw}"/>')
        out.append(f'<circle cx="{lx + 9}" cy="{ly - 4}" r="{r}" fill="{color}"/>')
        out.append(f'<text x="{lx + 24}" y="{ly}" font-size="12" font-weight="{"700" if hi else "400"}" fill="{INK}">{esc(name)}</text>')
        lx += 200 if i != 3 else 200
    # Gridlines and y ticks.
    major, minor = log_ticks(y_lo, y_hi)
    for v in minor:
        y = y_of(v)
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
    for v in major:
        y = y_of(v)
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="{AXIS}" stroke-width="1" stroke-dasharray="2 3"/>')
        out.append(f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="{MUTED}">{tick_label(v)}×</text>')
    # Parity line at 1x.
    if y_lo <= 1 <= y_hi:
        y = y_of(1)
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="{INK}" stroke-width="1.2" stroke-dasharray="5 4"/>')
        out.append(f'<text x="{left + 6}" y="{y - 5:.1f}" font-size="11" fill="{INK}">1× (parity)</text>')
    out.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="{AXIS}" stroke-width="1"/>')
    out.append(f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="{AXIS}" stroke-width="1"/>')
    # X labels.
    for i, (k, n) in enumerate(cats):
        x = x_of(i)
        out.append(f'<text x="{x:.1f}" y="{top + plot_h + 18}" text-anchor="middle" font-size="11" fill="{INK}">{k}</text>')
        out.append(f'<text x="{x:.1f}" y="{top + plot_h + 32}" text-anchor="middle" font-size="10" fill="{MUTED}">n={n}</text>')
    out.append(f'<text x="{left + plot_w / 2}" y="{height - 16}" text-anchor="middle" font-size="11" fill="{MUTED}">kernel and size (same order as the matrix table)</text>')
    # Series lines and dots (non-Helix first, Helix on top).
    for col, name, color, sw, r, hi in reversed(series):
        pts = []
        for i, (k, n) in enumerate(cats):
            v = speedup(k, n, col)
            if v is None:
                continue
            pts.append((x_of(i), y_of(v), v))
        if not pts:
            continue
        d = " ".join(f"{'M' if j == 0 else 'L'}{x:.1f},{y:.1f}" for j, (x, y, _) in enumerate(pts))
        out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round" opacity="{1.0 if hi else 0.85}"/>')
        for x, y, v in pts:
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" stroke="{BG}" stroke-width="1"/>')
    # End labels for the Helix series (right margin), with the last value.
    for col, name, color, sw, r, hi in series[:2]:
        last = None
        for i, (k, n) in enumerate(cats):
            v = speedup(k, n, col)
            if v is not None:
                last = (y_of(v), v)
        if last is not None:
            y, v = last
            out.append(f'<text x="{left + plot_w + 10}" y="{y + 4:.1f}" font-size="12" font-weight="700" fill="{color}">{esc(name)} {v:.0f}×</text>')
    out.append('</svg>')
    return "\n".join(out) + "\n"


def main():
    data = parse_matrix()
    os.makedirs(HERE, exist_ok=True)
    for kernel in KERNELS:
        path = os.path.join(HERE, f"{kernel}.svg")
        with open(path, "w", encoding="utf-8") as f:
            f.write(kernel_svg(kernel, data))
        print("wrote", os.path.relpath(path, REPO))
    path = os.path.join(HERE, "speedup_vs_cpython.svg")
    with open(path, "w", encoding="utf-8") as f:
        f.write(speedup_svg(data))
    print("wrote", os.path.relpath(path, REPO))


if __name__ == "__main__":
    main()
