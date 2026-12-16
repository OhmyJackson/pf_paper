# PF-RI Rank-Based Case Evaluation

This note re-evaluates PF-RI example cases using within-metric ranks and percentile ranks. Raw PF and RI log scores are not min-max scaled and should not be directly compared to decide whether a case is "high" or "low."

## Classification Rule

- High PF: `pf_pct_rank >= 0.90`
- High RI: `ri_pct_rank >= 0.90`
- Non-high PF: `pf_pct_rank < 0.90`
- Non-high RI: `ri_pct_rank < 0.90`

Use the labels:

- High PF / high RI
- High PF / non-high RI
- Non-high PF / high RI
- Non-high PF / non-high RI

Avoid the labels `high PF / low RI` and `low PF / high RI` unless "low" is explicitly defined as "not top-decile within that metric."

## Main Takeaway

The clearest contrast is not a raw-score contrast. It is a rank-position contrast:

> PF can rank an edge highly because it lies on shortest paths with poor global alternatives, while RI can rank the same edge as non-high because removing that focal edge is not among the most severe edge-removal events in the RI distribution.

## Re-Evaluated Cases

| Use | Edge | OD | PF pct | RI pct | PF rank | RI rank | Judgment |
|---|---|---|---:|---:|---:|---:|---|
| Main high PF / non-high RI | `(4682797810, 3966737350)` | `(4682797812, 9259996674)` | 0.948 | 0.299 | 152 | 2030 | Best main figure. Clear P1 vs P2 separation and large rank gap. |
| Robust high PF / non-high RI | `(11368342960, 4712721521)` | `(11368370607, 4651169938)` | 0.938 | 0.494 | 181 | 1465 | Good secondary figure. More OD paths support the edge-level median. |
| Extreme high PF / non-high RI | `(9352983237, 9352983254)` | `(9352983221, 437306416)` | 0.978 | 0.358 | 63.5 | 1860 | Strong OD-level PF, but edge median is based on only 3 OD paths. |
| Existing high PF / non-high RI | `(11368370610, 11368370607)` | `(11368370610, 4691920294)` | 0.918 | 0.215 | 239 | 2273 | Strong rank gap, but visually weak because P1/P2/replacement nearly coincide. |
| Main non-high PF / high RI | `(8900434807, 9966099863)` | `(10738344102, 8086956184)` | 0.091 | 0.998 | 2634 | 6.5 | Best RI-specific failure case. PF misses edge-specific removal impact. |
| Secondary non-high PF / high RI | `(5344150548, 2022937139)` | `(11377008427, 3960713570)` | 0.085 | 0.987 | 2651 | 39 | Strong edge-level rank contrast and more stable than single-path examples. |
| Main high PF / high RI | `(10913605003, 10913604986)` | `(5172386601, 10913604986)` | 0.999 | 0.980 | 5 | 57.5 | Best agreement case. Both route-level alternatives and focal-edge replacement are poor. |

## Recommended Figure Set

1. **High PF / non-high RI**  
   Use `rank_based_figures/rank_based_high_pf_nonhigh_ri_4682797810_3966737350.png`.

2. **Non-high PF / high RI**  
   Use `rank_based_figures/rank_based_nonhigh_pf_high_ri_8900434807_9966099863.png`.

3. **High PF / high RI**  
   Use `rank_based_figures/rank_based_high_pf_high_ri_10913605003_10913604986.png`.

## Caption Logic

For high PF / non-high RI:

> The edge is high in the PF distribution but not high in the RI distribution. This indicates that the edge is exposed to shortest paths with poor global alternatives, while its focal-edge removal impact is not among the most extreme replacement-path penalties.

For non-high PF / high RI:

> The OD has a near-equivalent second path, so PF is not high. However, that second path still shares much of the original shortest path. Removing the focal edge forces a much longer replacement path, so RI is high.

For high PF / high RI:

> The two metrics agree when both the route-level alternative condition and the focal-edge replacement condition are poor.
