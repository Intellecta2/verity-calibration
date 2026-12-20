"""Print the report and render a dependency-free SVG from saved measurements."""
import json
from pathlib import Path
from statistics import mean, stdev

data = json.loads(Path("results.json").read_text())

def summary(group, key, metric):
    values = [run[group][key][metric] for run in data]
    return f"{mean(values):.3f}±{stdev(values):.3f}"


rows = []
for method in data[0]:
    for domain in ("white", "red"):
        rows.append([method, domain] + [summary(method, domain, m) for m in
                    ("brier","ece","auc","logloss","error","coverage","risk")])
header = ["Method","Test","Brier","ECE","AUC","Log loss","Error","Coverage","Risk"]
chart = [(r[0]+" / "+r[1], float(r[-1].split("±")[0])) for r in rows]
title = "Error among accepted predictions (lower is better)"

for row in [header, ["---"]*len(header), *rows]:
    print("| " + " | ".join(row) + " |")

height = 90+len(chart)*38
parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 {height}" font-family="sans-serif">',
         '<rect width="100%" height="100%" rx="12" fill="#102437"/>',
         f'<text x="24" y="36" fill="white" font-size="21">{title}</text>']
for i, (label, value) in enumerate(chart):
    y = 60+i*38
    color = "#64e2c8" if i % 2 == 0 else "#92bcff"
    parts.extend([f'<text x="24" y="{y+16}" fill="white">{label}</text>',
                  f'<rect x="220" y="{y}" width="480" height="20" rx="4" fill="#294258"/>',
                  f'<rect x="220" y="{y}" width="{480*value}" height="20" rx="4" fill="{color}"/>',
                  f'<text x="720" y="{y+16}" fill="white">{value:.3f}</text>'])
Path("comparison.svg").write_text("\n".join(parts+["</svg>"])+"\n")
