"""Rewrite the results table in experiments/README.md from results.jsonl.

	python experiments/table.py
"""
from pathlib import Path
from statistics import mean

from summary import load, moves_text

START, END = "<!-- results start -->", "<!-- results end -->"
page = Path(__file__).with_name("README.md")
rows = ["| Group | Setting | Values | Mean accuracy | Perfect runs | Moves to 95% | Seconds |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
order = ["baseline", "target refresh", "training", "tuned", "width", "depth", "architecture", "game size", "tuned game size"]
runs = load()
for group in order:
    for (g, label), rs in runs.items():
        if g == group:
            f = [r["final"] for r in rs]
            rows.append(f"| {g} | {label} | {rs[0]['weights']:,} | {mean(f):.1%} | {sum(x == 1 for x in f)} of {len(f)} | "
                        f"{moves_text(rs)} | {mean(r['seconds'] for r in rs):.1f} |")
text = page.read_text()
head, tail = text.split(START)[0], text.split(END)[1]
page.write_text(head + START + "\n" + "\n".join(rows) + "\n" + END + tail)
