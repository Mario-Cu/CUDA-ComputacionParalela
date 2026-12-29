#!/usr/bin/env python3
"""Draws the README figures as SVG, light and dark. Needs only Python.

docs/split-*.svg    how each version divides the work, on a real small example
docs/speedup-*.svg  speed-up measured by bench/run.sh (bench/results.csv)
"""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent.parent
THEMES = {
    "light": dict(bg="#ffffff", ink="#191919", soft="#666666", line="#d9d9d9", cell="#f1f1f1",
                  hues=["#257de0", "#f47230", "#00b894", "#f2a600"]),
    "dark": dict(bg="#0d1117", ink="#efefef", soft="#9c9c9c", line="#343b45", cell="#21262d",
                 hues=["#338ced", "#e76624", "#00a888", "#d28e05"]),
}
FONT = "font-family=\"-apple-system,'Segoe UI',Helvetica,Arial,sans-serif\""


class Svg:
    def __init__(self, width, height, theme, title):
        self.t = theme
        self.out = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" role="img" {FONT}>',
            f"<title>{title}</title>",
            f'<rect width="{width}" height="{height}" rx="8" fill="{theme["bg"]}"/>',
        ]

    def text(self, x, y, s, size=14, fill=None, anchor="start", weight=400):
        self.out.append(f'<text x="{x:g}" y="{y:g}" font-size="{size}" font-weight="{weight}" '
                        f'text-anchor="{anchor}" fill="{fill or self.t["ink"]}">{s}</text>')

    def rect(self, x, y, w, h, fill, opacity=1.0, stroke=None, rx=3):
        extra = f' stroke="{stroke}" stroke-width="1.5"' if stroke else ""
        self.out.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{rx}" '
                        f'fill="{fill}" fill-opacity="{opacity}"{extra}/>')

    def path(self, d, stroke, width=2, dash=None):
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.out.append(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{width}" '
                        f'stroke-linecap="round" stroke-linejoin="round"{extra}/>')

    def dot(self, x, y, r, fill):
        self.out.append(f'<circle cx="{x:g}" cy="{y:g}" r="{r}" fill="{fill}" '
                        f'stroke="{self.t["bg"]}" stroke-width="2"/>')

    def save(self, path):
        path.write_text("\n".join(self.out + ["</svg>", ""]))


SEQUENCE = "GATTACAGGCTTACGATCCAGATTGCAT"
CELL, LEFT = 21, 262


def cell(svg, column, y, letter, hue=None, solid=False):
    x = LEFT + column * CELL
    if hue is None:
        svg.rect(x + 1, y, CELL - 2, CELL - 2, svg.t["cell"])
    else:
        svg.rect(x + 1, y, CELL - 2, CELL - 2, hue, 0.55 if solid else 0.25)
    svg.text(x + CELL / 2, y + 14.5, letter, 13, anchor="middle", weight=600 if solid else 400)


def heading(svg, y, name, lines):
    svg.text(24, y + 15, name, 17, weight=700)
    for i, line in enumerate(lines):
        svg.text(24, y + 37 + 18 * i, line, 13, svg.t["soft"])


def split(theme, path):
    svg = Svg(880, 452, theme, "How OpenMP, MPI and CUDA divide the same search")
    hues = theme["hues"]

    # OpenMP: the patterns are shared out, everybody reads the whole sequence
    y = 28
    heading(svg, y, "OpenMP", ["Each thread takes some patterns", "and scans the whole sequence."])
    for i, letter in enumerate(SEQUENCE):
        cell(svg, i, y, letter)
    for thread, patterns in enumerate((["TACA", "CTTA"], ["CCAG", "TTGC"])):
        for pattern in patterns:
            at = SEQUENCE.index(pattern)
            for k, letter in enumerate(pattern):
                cell(svg, at + k, y + 27, letter, hues[thread], True)
            svg.text(LEFT + (at + len(pattern) / 2) * CELL, y + 65, f"thread {thread}", 12.5,
                     theme["soft"], "middle")
    svg.path(f"M24 {y + 88}H856", theme["line"], 1)

    # MPI: the sequence is shared out, a pattern can cross from one piece to the next
    y = 144
    heading(svg, y, "MPI", ["Each process holds one piece", "of the sequence. A match cut by", "the border goes to the neighbour."])
    piece = len(SEQUENCE) // 4
    for i, letter in enumerate(SEQUENCE):
        cell(svg, i, y, letter, hues[i // piece])
    for p in range(4):
        svg.text(LEFT + (p + 0.5) * piece * CELL, y - 7, f"process {p}", 12.5, theme["soft"], "middle")
    pattern = "ACGATC"
    at = SEQUENCE.index(pattern)
    for k, letter in enumerate(pattern):
        cell(svg, at + k, y + 27, letter, hues[(at + k) // piece], True)
    border = LEFT + 2 * piece * CELL
    svg.path(f"M{border - 21} {y + 53}v10h42v-8", theme["ink"], 1.5)
    svg.path(f"M{border + 17} {y + 59}l4 -5l4 5", theme["ink"], 1.5)
    svg.text(border, y + 80, "“AC matched, you check GATC”", 12.5, theme["soft"], "middle")
    svg.path(f"M24 {y + 98}H856", theme["line"], 1)

    # CUDA: one thread per starting position
    y = 266
    pattern = "GATT"
    heading(svg, y, "CUDA", ["One GPU thread per starting", "position. Each one compares", f"downwards ({pattern}) until a letter", "differs. The lowest full match", "is kept."])
    hits = []
    for i, letter in enumerate(SEQUENCE):
        cell(svg, i, y, letter)
        matched = 0
        while matched < len(pattern) and SEQUENCE[i + matched:i + matched + 1] == pattern[matched]:
            matched += 1
        full = matched == len(pattern)
        if full:
            hits.append(i)
        for k in range(min(matched + 1, len(pattern))):
            x, top = LEFT + i * CELL + 4, y + 28 + k * 17
            if k < matched:
                svg.rect(x, top, 13, 13, hues[0], 1 if full else 0.45)
            else:
                svg.rect(x + 0.75, top + 0.75, 11.5, 11.5, theme["bg"], 1, theme["line"])
    svg.text(LEFT + hits[0] * CELL + 2, y + 112, f"kept: position {hits[0]}", 12.5, weight=600)
    svg.text(LEFT + (hits[1] + 0.5) * CELL, y + 112, f"also matches at {hits[1]}", 12.5, theme["soft"], "middle")
    ly = y + 145
    for x, fill, opacity, stroke, label in ((LEFT + 2, hues[0], 1, None, "full match"),
                                            (LEFT + 112, hues[0], 0.45, None, "letter matches"),
                                            (LEFT + 248, theme["bg"], 1, theme["line"], "letter differs, the thread stops")):
        svg.rect(x, ly, 13, 13, fill, opacity, stroke)
        svg.text(x + 20, ly + 11, label, 12.5, theme["soft"])
    svg.save(path)


def load():
    runs = defaultdict(list)
    with open(ROOT / "bench/results.csv") as f:
        for row in csv.DictReader(f):
            runs[row["scenario"], row["version"], int(row["workers"])].append(float(row["seconds"]))
    return {key: median(values) for key, values in runs.items()}, runs


def speedup(theme, path, times, runs):
    svg = Svg(880, 380, theme, "Speed-up of OpenMP and MPI from one to several cores")
    top = max(n for _, _, n in times)
    w, h, y0 = 310, 235, 315
    svg.text(24, 32, "Speed-up over one worker of the same version", 16, weight=700)
    svg.text(856, 32, "dots: median of the runs, bars: slowest to fastest", 12.5, theme["soft"], "end")
    for panel, (scenario, name) in enumerate((("absent", "Patterns that are not there"),
                                              ("present", "Patterns that are there"))):
        x0 = 60 + panel * 420
        px = lambda n: x0 + (n - 1) / (top - 1) * w
        py = lambda s: y0 - s / top * h
        svg.text(x0 - 6, 62, name, 14, theme["soft"])
        for tick in range(top + 1):
            svg.path(f"M{x0} {py(tick):g}h{w}", theme["line"], 1)
            svg.text(x0 - 10, py(tick) + 4, f"{tick}×", 12.5, theme["soft"], "end")
        for n in range(1, top + 1):
            svg.text(px(n), y0 + 20, n, 12.5, theme["soft"], "middle")
        svg.text(x0 + w / 2, y0 + 42, "threads or processes", 12.5, theme["soft"], "middle")
        svg.path(f"M{px(1):g} {py(1):g}L{px(top):g} {py(top):g}", theme["soft"], 1.5, "4 5")
        svg.text(px(2.5) - 10, py(2.5) - 6, "ideal", 12.5, theme["soft"], "end")
        ends = []
        for version, label, hue in (("openmp", "OpenMP", theme["hues"][0]), ("mpi", "MPI", theme["hues"][1])):
            points = [(px(n), py(times[scenario, version, 1] / times[scenario, version, n])) for n in range(1, top + 1)]
            for n in range(2, top + 1):  # slowest and fastest run
                low, high = (py(times[scenario, version, 1] / pick(runs[scenario, version, n])) for pick in (max, min))
                svg.path(f"M{px(n):.1f} {low:.1f}V{high:.1f}", hue, 1.5)
            svg.path("M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in points), hue)
            for x, y in points:
                svg.dot(x, y, 5, hue)
            ends.append([points[-1][1], label, times[scenario, version, 1] / times[scenario, version, top]])
        ends.sort()
        if ends[1][0] - ends[0][0] < 34:  # keep the two labels apart
            ends[1][0] = ends[0][0] + 34
        for y, label, value in ends:
            svg.text(px(top) + 11, y + 2, f"{value:.1f}×", 14, weight=700)
            svg.text(px(top) + 11, y + 17, label, 12.5, theme["soft"])
    svg.save(path)


def main():
    times, runs = load()
    for name, theme in THEMES.items():
        split(theme, ROOT / f"docs/split-{name}.svg")
        speedup(theme, ROOT / f"docs/speedup-{name}.svg", times, runs)
    versions = ("sequential", 1), *[(v, n) for v in ("openmp", "mpi") for n in sorted({k[2] for k in times})]
    for version, n in versions:
        print(f"{version:10} {n}  " + "  ".join(f"{times[s, version, n]:.2f} s" for s in ("absent", "present")))


if __name__ == "__main__":
    main()
