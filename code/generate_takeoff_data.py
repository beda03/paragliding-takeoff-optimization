"""AI-generated take-off dataset for the Badem Agaci paragliding project.

This script was written with an AI assistant. Every value it writes is drawn from normal distributions whose centres
follow the pilot's description of the site (CSE 413 project, Fall 2026):
  - light wind 0-5 m/s:   run of about 6-7 m
  - medium wind 5-10 m/s: run of about 4-5 m or less
  - strong wind >10 m/s:  run of 0-3 m
  - launch faces east, wind mostly head-on, sometimes NE (more) or SE (less)
  - wing often comes up sideways ("slaytli")
Usage: python3 generate_takeoff_data.py [n_rows] [seed]
"""
import json
import sys

import numpy as np

N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 2026
rng = np.random.default_rng(SEED)

# wing key -> (projected area m2, min kg, max kg); from the manufacturer sheets
WINGS = {
    "BGD Epic 2": {"S": (19.4, 65, 85), "M": (21.1, 75, 95), "L": (24.5, 100, 125)},
    "BGD Epic Freestyle 2": {"S": (19.6, 60, 80), "M": (21.2, 75, 95), "L": (24.5, 105, 125)},
    "Sky Gaia 3": {"S": (20.68, 58, 82), "M": (22.37, 73, 97), "L": (24.08, 88, 112)},
    "Niviuk Hook 5": {"S (22)": (18.76, 60, 80), "M (24)": (20.47, 70, 92), "L (26)": (22.17, 82, 105)},
}
MODELS = list(WINGS)

# eight generated pilot profiles
PILOTS = "ABCDEFGH"
heights = np.clip(rng.normal(173, 8, 8), 158, 190).round()
weights = np.clip(70 + 0.8 * (heights - 173) + rng.normal(0, 7, 8), 52, 95).round()
gear = (rng.normal(13.5, 1.0, 8) * 2).round() / 2
primary = rng.choice(len(MODELS), 8, p=[0.30, 0.25, 0.20, 0.25])
pilot_p = np.array([0.20, 0.17, 0.15, 0.13, 0.12, 0.10, 0.07, 0.06])


def pick_size(model, total):
    sizes = WINGS[model]
    return min(sizes, key=lambda s: abs(total - (sizes[s][1] + sizes[s][2]) / 2))


def trunc_normal(mu, sd, lo, hi):
    while True:
        x = rng.normal(mu, sd)
        if lo <= x <= hi:
            return x


CATS = ["Hafif", "Orta", "Güçlü"]
rows = []
for i in range(N):
    p = rng.choice(8, p=pilot_p)
    model = MODELS[primary[p]] if rng.random() < 0.8 else MODELS[rng.integers(len(MODELS))]
    total = weights[p] + gear[p]
    size = pick_size(model, total)
    area = WINGS[model][size][0]
    loading = total / area

    cat = rng.choice(3, p=[0.45, 0.40, 0.15])
    w = [trunc_normal(3.0, 1.2, 0.5, 5), trunc_normal(7.0, 1.2, 5, 10), trunc_normal(11.0, 0.8, 10, 12.5)][cat]
    w = round(w * 2) / 2

    u = rng.random()
    theta = rng.normal(0, 9) if u < 0.72 else rng.normal(-40, 9) if u < 0.92 else rng.normal(40, 9)
    theta = float(np.clip(round(theta / 5) * 5, -75, 75))
    w_eff = w * np.cos(np.radians(theta))

    slayt = rng.random() < 0.55 + 0.20 * (abs(theta) > 30)
    base = np.interp(w_eff, [0, 2.5, 7.5, 10, 12], [7.5, 6.5, 4.5, 3.0, 1.0])
    d = max(0.0, base + 0.8 * (loading - 3.9) + 0.6 * slayt + rng.normal(0, 0.6))
    d = round(d, 1)
    a = float(np.clip(rng.normal(1.6, 0.3), 1.0, 2.3))
    t = max(0.4, np.sqrt(2 * d / a) + rng.normal(0, 0.15))
    t = round(t, 1)

    p_corr = 0.08 + 0.15 * slayt + 0.05 * (cat == 2)
    p_abort = 0.03 + 0.03 * (cat == 2)
    r = rng.random()
    result = "İptal" if r < p_abort else "Düzeltme gerekti" if r < p_abort + p_corr else "Başarılı"

    rows.append(dict(
        key=f"{model} {size}", pilot=PILOTS[p], boy=int(heights[p]), kilo=int(weights[p]), gear=float(gear[p]),
        cat=CATS[cat], w=w, theta=theta, d=d, t=t, slayt="Slaytlı" if slayt else "Düz", result=result,
        note="AI ile üretildi (pilot tarifine göre normal dağılımdan)",
    ))

if __name__ == "__main__":
    out = {
        "BH": [[None, None, r["key"], r["pilot"], r["boy"], r["kilo"], r["gear"]] for r in rows],
        "LP": [[r["cat"], r["w"], r["theta"], r["d"], r["t"]] for r in rows],
        "RT": [[r["slayt"], r["result"], r["note"]] for r in rows],
    }
    print(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    import collections
    for c in CATS:
        ds = [r["d"] for r in rows if r["cat"] == c]
        print(c, len(ds), "mean run %.1f" % np.mean(ds), "min %.1f max %.1f" % (min(ds), max(ds)), file=sys.stderr)
    print("slayt share %.2f" % np.mean([r["slayt"] == "Slaytlı" for r in rows]), file=sys.stderr)
    print("results", collections.Counter(r["result"] for r in rows), file=sys.stderr)
    print("wings", collections.Counter(r["key"] for r in rows), file=sys.stderr)
