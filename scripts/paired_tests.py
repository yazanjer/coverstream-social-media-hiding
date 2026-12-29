"""Paired per-image comparisons of PREREGISTRATION section 7: dedicated adapter vs backbone vs shared adapter.

  python scripts/paired_tests.py > docs/PAIRED_TESTS.md     (run from the repository root)

Per COCO test image (1,000, 256 px, RS parity 64): bit accuracy averaged over seeds 0-2 for each model; for each
platform, Wilcoxon signed-rank test on the per-image differences, bootstrap 95 % CI of the mean difference
(10,000 resamples, seed 0), Holm correction over all 12 comparisons.
"""
import json
import numpy as np
from scipy.stats import wilcoxon

PLATS = ["instagram", "twitter", "whatsapp", "telegram"]


def rows(run):
    return json.load(open(f"results/{run}/eval/rows_channels.json"))


def ba(run, plat):
    acc = []
    for s in range(3):
        r = [x for x in rows(f"{run}-s{s}-eval-channels") if x["set"] == "coco" and x["channel"] == plat and x.get("nsym", 64) == 64]
        r.sort(key=lambda x: x["idx"]); acc.append([x["bitacc"] for x in r])
    return np.mean(np.array(acc), axis=0) * 100


res = []
rng = np.random.default_rng(0)
for p in PLATS:
    m = {"backbone": ba("cs_bb", p), "dedicated": ba(f"cs_ad_{p}", p), "shared": ba("cs_ad_shared", p)}
    for a, b in [("dedicated", "backbone"), ("shared", "backbone"), ("shared", "dedicated")]:
        d = m[a] - m[b]
        bs = [rng.choice(d, len(d)).mean() for _ in range(10000)]
        res.append([p, f"{a} - {b}", len(d), d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), wilcoxon(d).pvalue])
order = np.argsort([r[-1] for r in res]); k = len(res); holm = [0.0] * k; run = 0.0
for i, j in enumerate(order):
    run = max(run, min(1.0, (k - i) * res[j][-1])); holm[j] = run
print("# Paired per-image tests (COCO test, 1,000 images, BA averaged over seeds 0-2, RS64)\n")
print("| Platform | Comparison | n | Mean ΔBA (pts) | 95 % CI | Wilcoxon p | Holm p |\n|---|---|---|---|---|---|---|")
for r, h in zip(res, holm):
    print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:+.2f} | [{r[4]:+.2f}, {r[5]:+.2f}] | {r[6]:.2g} | {h:.2g} |")
