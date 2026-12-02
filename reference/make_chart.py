"""Draws docs/thread-scaling.svg from docs/bench-x86.txt and docs/bench-arm64*.txt (stdlib only).

Left: max sustained frames/s (--fps 0 --block). Right: p99 latency at camera rate (30 fps,
drop-oldest). X axis: emotion threads. ARM64 is the mean of all its sweeps, x86-64 is one sweep.
"""
import glob
import re
import statistics

THREADS = [1, 2, 4]


def parse(path):
    """Returns {(mode, threads): (fps, p99_ms)} where mode is 'rate' or 'max'."""
    out, key = {}, None
    for line in open(path, encoding="utf-8"):
        if line.startswith("##"):
            mode = "max" if "max speed" in line else "rate"
            key = (mode, int(line.rsplit(" ", 1)[1]))
        elif "throughput" in line:
            fps = float(re.search(r"([\d.]+) processed", line).group(1))
        elif line.strip().startswith("latency"):
            out[key] = (fps, float(line.split("p99")[1].split()[0]))
    return out


def mean_runs(paths):
    runs = [parse(p) for p in paths]
    return {k: tuple(statistics.mean(r[k][i] for r in runs) for i in (0, 1)) for k in runs[0]}


x86 = parse("docs/bench-x86.txt")
arm = mean_runs(sorted(glob.glob("docs/bench-arm64*.txt")))
W, H, PAD = 340, 260, 50
COLORS = {"x86-64": "#2a6f97", "ARM64": "#d1495b"}


def panel(x0, title, ylabel, ymax, series):
    s = f'<text x="{x0 + W / 2}" y="22" text-anchor="middle" font-weight="bold">{title}</text>'
    s += f'<text x="{x0 - 38}" y="{PAD + H / 2}" transform="rotate(-90 {x0 - 38} {PAD + H / 2})" text-anchor="middle">{ylabel}</text>'
    for i in range(5):  # y grid
        y = PAD + H - H * i / 4
        s += f'<line x1="{x0}" x2="{x0 + W}" y1="{y}" y2="{y}" stroke="#ddd"/>'
        s += f'<text x="{x0 - 6}" y="{y + 4}" text-anchor="end">{ymax * i / 4:g}</text>'
    for i, t in enumerate(THREADS):  # x ticks
        x = x0 + 30 + i * (W - 60) / 2
        s += f'<text x="{x}" y="{PAD + H + 18}" text-anchor="middle">{t}</text>'
    s += f'<text x="{x0 + W / 2}" y="{PAD + H + 38}" text-anchor="middle">emotion threads (2 cores)</text>'
    for name, vals in series.items():
        pts = [(x0 + 30 + i * (W - 60) / 2, PAD + H - H * v / ymax) for i, v in enumerate(vals)]
        s += f'<polyline fill="none" stroke="{COLORS[name]}" stroke-width="2.5" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}"/>'
        for (x, y), v in zip(pts, vals):
            s += f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{COLORS[name]}"/>'
            s += f'<text x="{x:.1f}" y="{y - 9:.1f}" text-anchor="middle" font-size="11" fill="{COLORS[name]}">{v:.1f}</text>'
    return s


def pick(data, mode, i):
    return [data[(mode, t)][i] for t in THREADS]


body = panel(60, "Max sustained throughput", "frames / s (no drops)", 20,
             {"x86-64": pick(x86, "max", 0), "ARM64": pick(arm, "max", 0)})
body += panel(60 + W + 80, "p99 latency at 30 fps camera", "ms (drop-oldest)", 500,
              {"x86-64": pick(x86, "rate", 1), "ARM64": pick(arm, "rate", 1)})
legend = "".join(f'<rect x="{60 + i * 110}" y="{PAD + H + 52}" width="14" height="14" fill="{c}"/>'
                 f'<text x="{80 + i * 110}" y="{PAD + H + 64}">{n}</text>' for i, (n, c) in enumerate(COLORS.items()))
total_w = 2 * W + 160
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total_w} {PAD + H + 80}" '
       f'font-family="sans-serif" font-size="12"><rect width="100%" height="100%" fill="white"/>{body}{legend}</svg>')
open("docs/thread-scaling.svg", "w", encoding="utf-8").write(svg)
print("wrote docs/thread-scaling.svg")
