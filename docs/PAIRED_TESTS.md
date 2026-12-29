# Paired per-image tests (COCO test, 1,000 images, BA averaged over seeds 0-2, RS64)

| Platform | Comparison | n | Mean ΔBA (pts) | 95 % CI | Wilcoxon p | Holm p |
|---|---|---|---|---|---|---|
| instagram | dedicated - backbone | 1000 | +0.44 | [+0.40, +0.47] | 1e-112 | 8e-112 |
| instagram | shared - backbone | 1000 | +0.45 | [+0.41, +0.49] | 1.9e-84 | 7.5e-84 |
| instagram | shared - dedicated | 1000 | +0.01 | [-0.01, +0.04] | 0.52 | 0.52 |
| twitter | dedicated - backbone | 1000 | +0.13 | [+0.09, +0.17] | 9.9e-07 | 3e-06 |
| twitter | shared - backbone | 1000 | +0.66 | [+0.61, +0.70] | 3e-138 | 3e-137 |
| twitter | shared - dedicated | 1000 | +0.53 | [+0.50, +0.55] | 2.5e-157 | 3e-156 |
| whatsapp | dedicated - backbone | 1000 | +0.02 | [-0.01, +0.04] | 0.11 | 0.23 |
| whatsapp | shared - backbone | 1000 | +0.38 | [+0.34, +0.41] | 3.2e-97 | 1.9e-96 |
| whatsapp | shared - dedicated | 1000 | +0.36 | [+0.34, +0.38] | 2.6e-128 | 2.4e-127 |
| telegram | dedicated - backbone | 1000 | +0.74 | [+0.70, +0.79] | 2.1e-147 | 2.3e-146 |
| telegram | shared - backbone | 1000 | +0.50 | [+0.46, +0.54] | 1.2e-109 | 8.7e-109 |
| telegram | shared - dedicated | 1000 | -0.24 | [-0.27, -0.22] | 1.4e-86 | 7e-86 |
