"""Write the results table of README.md and docs/results.svg from results.json. With --check, only verify that they match."""

import json
import sys

from blackout.data import ROOT

NAMES = dict(
    optimiser="Planner (optimiser)", optimiser_zone="Planner with the AI's forecast", agent="AI alone", checked="**AI with safety check**",
    rule="Hand-written rule", all_up="All levers to the maximum", nothing="Do nothing",
)  # fmt: skip
X = 230  # where the bars begin
START, END = "<!-- results:start -->", "<!-- results:end -->"
report = json.loads((ROOT / "results.json").read_text())


def table():
    rows = [
        "| Method | Total bill per day | 95% interval | Not delivered per day | Days without a blackout | Worst 5% of days | CO₂ per day |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, name in NAMES.items():
        x = report["methods"][key]
        rows.append(
            f"| {name} | €{x['bill'] / 1e6:.0f} M | {x['bill_low'] / 1e6:.0f} to {x['bill_high'] / 1e6:.0f} | {x['dark']:.2f} GWh "
            f"| {x['clean_days']:.0%} | {x['worst_5_percent']:.1f} GWh | {x['co2'] / 1000:.0f} kt |"
        )
    return "\n".join(rows)


def chart():
    """Average bill per day, without "do nothing", which is far off the scale."""
    keys = [k for k in NAMES if k != "nothing"]
    top = max(report["methods"][k]["bill_high"] for k in keys) * 1.1
    parts = []
    for i, k in enumerate(keys):
        x, y = report["methods"][k], 62 + i * 44
        w = lambda v: (620 - X) * v / top  # noqa: E731
        colour = "#8b7ff5" if k in ("agent", "checked") else "#6a6a88"
        parts.append(
            f'<text x="20" y="{y + 17}" fill="#e9e9f2">{NAMES[k].strip("*")}</text><rect x="{X}" y="{y}" width="{w(x["bill"]):.1f}" height="24" rx="3" fill="{colour}"/>'
            f'<path d="M{X + w(x["bill_low"]):.1f} {y + 12}H{X + w(x["bill_high"]):.1f}" stroke="#e9e9f2" stroke-width="2"/>'
            f'<text x="700" y="{y + 17}" text-anchor="end" fill="#e9e9f2">€{x["bill"] / 1e6:.0f} M</text>'
        )
    height = 62 + 44 * len(keys) + 26
    title = f"Average total bill per day on {report['test']['days']} unseen hard days (lower is better)"
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 {height}" font-family="system-ui,sans-serif" font-size="14" role="img" aria-label="{title}">'
        f'<rect width="720" height="{height}" rx="12" fill="#10101d"/><text x="20" y="34" fill="#e9e9f2" font-size="16" font-weight="600">{title}</text>{"".join(parts)}'
        f'<text x="20" y="{height - 14}" fill="#8e8ea8" font-size="12">White line: 95% interval. "Do nothing" is off the scale: €{report["methods"]["nothing"]["bill"] / 1e6:.0f} M.</text></svg>\n'
    )


readme, picture = ROOT / "README.md", ROOT / "docs" / "results.svg"
text = readme.read_text()
a, b = text.index(START) + len(START), text.index(END)
new = text[:a] + "\n" + table() + "\n" + text[b:]
if "--check" in sys.argv:
    sys.exit(
        0
        if new == text and picture.exists() and picture.read_text() == chart()
        else "README.md or docs/results.svg does not match results.json: run python scripts/readme.py"
    )
readme.write_text(new)
picture.write_text(chart())
