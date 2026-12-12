"""Write docs/assets/results.svg, the README answer-accuracy chart.

The numbers are copied from docs/benchmarks.md (gpt-4o-mini J, 1,000-token
context). Edit ROWS when those numbers change, then run:

    python benchmarks/make_results_chart.py
"""
from pathlib import Path

# (label, mode, family, LoCoMo, LongMemEval); None means not run.
ROWS = [
    ("NoMem search", "packed, no LLM", "nomem", 75.4, 76.0),
    ("NoMem build_context()", "no LLM", "nomem", 74.9, 74.2),
    ("Mem0 OSS", "infer=True, LLM extraction", "mem0", 69.4, None),
    ("Mem0 OSS", "infer=False, no LLM", "mem0", 60.9, 70.4),
    ("No memory", "", "none", 3.1, 9.2),
]
PANELS = ["LoCoMo (1,540 q)", "LongMemEval (500 q)"]

W, LABEL_W, PANEL_W, GAP = 820, 250, 250, 40
TOP, ROW_H, BAR_H = 78, 40, 18
H = TOP + ROW_H * len(ROWS) + 46

STYLE = """
  .bg{fill:#ffffff} .t1{fill:#191919} .t2{fill:#666666} .grid{stroke:#e6e6e6}
  .axis{stroke:#bdbdbd} .nomem{fill:#257de0} .mem0{fill:#f47230} .none{fill:#9c9c9c}
  @media (prefers-color-scheme: dark){
    .bg{fill:#0d1117} .t1{fill:#efefef} .t2{fill:#9c9c9c} .grid{stroke:#30363d}
    .axis{stroke:#57606a} .nomem{fill:#338ced} .mem0{fill:#e76624} .none{fill:#6e7681}
  }
  text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
"""


def bar(x, y, w, h, cls):
    """Bar anchored square at the baseline, 4px rounded at the data end."""
    r = min(4, w)
    return (f'<path class="{cls}" d="M{x},{y} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} '
            f'v{h - 2 * r} a{r},{r} 0 0 1 -{r},{r} h-{w - r:.1f} z"/>')


def main():
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc">',
           '<title id="title">Answer accuracy, LoCoMo and LongMemEval</title>',
           '<desc id="desc">' + "; ".join(
               f"{l} ({m or 'baseline'}): LoCoMo {a}, LongMemEval {b if b is not None else 'not run'}"
               for l, m, _, a, b in ROWS) + '</desc>',
           f'<style>{STYLE}</style>', f'<rect class="bg" width="{W}" height="{H}" rx="8"/>',
           '<text class="t1" x="20" y="30" font-size="16" font-weight="600">'
           'Answer accuracy (LLM judge, %), gpt-4o-mini, 1,000-token context</text>']
    scale = (PANEL_W - 40) / 100
    for p, name in enumerate(PANELS):
        x0 = LABEL_W + p * (PANEL_W + GAP)
        out.append(f'<text class="t1" x="{x0}" y="{TOP - 16}" font-size="13" font-weight="600">{name}</text>')
        for tick in (0, 25, 50, 75, 100):
            gx = x0 + tick * scale
            y1, y2 = TOP - 6, TOP + ROW_H * len(ROWS) - 6
            out.append(f'<line class="{"axis" if tick == 0 else "grid"}" x1="{gx}" x2="{gx}" y1="{y1}" y2="{y2}"/>')
            out.append(f'<text class="t2" x="{gx}" y="{y2 + 16}" font-size="11" text-anchor="middle">{tick}</text>')
        for i, (_, _, fam, *vals) in enumerate(ROWS):
            v = vals[p]
            y = TOP + i * ROW_H + (ROW_H - BAR_H) / 2 - 6
            if v is None:
                out.append(f'<text class="t2" x="{x0 + 6}" y="{y + 13}" font-size="12" font-style="italic">not run (~$210 of LLM calls)</text>')
                continue
            w = v * scale
            out.append(bar(x0, y, w, BAR_H, fam))
            out.append(f'<text class="t1" x="{x0 + w + 6}" y="{y + 13}" font-size="12" '
                       f'font-weight="{600 if i == 0 else 400}">{v:.1f}</text>')
    for i, (label, mode, *_ ) in enumerate(ROWS):
        y = TOP + i * ROW_H + ROW_H / 2 - 6
        dy = 0 if mode else 4
        out.append(f'<text class="t1" x="20" y="{y - 1 + dy}" font-size="13">{label}</text>')
        if mode:
            out.append(f'<text class="t2" x="20" y="{y + 13}" font-size="11">{mode}</text>')
    out.append('</svg>')
    path = Path(__file__).resolve().parents[1] / "docs" / "assets" / "results.svg"
    path.write_text("\n".join(out) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
