# PF vs Replacement-Based Edge Criticality Findings

## Setup

This comparison uses the same OD sample from [od_table.csv](../outputs/od_table.csv).

Two comparisons were produced:

1. Existing PF table vs newly computed replacement-based RI.
2. Current-graph PF recomputed on the same OSMnx graph vs replacement-based RI.

The second comparison is the preferred one because the existing PF outputs were generated earlier, while the replacement-based RI was computed on a newly loaded OSMnx graph. In the current graph, 45 previously `ok` OD pairs were not reachable when recomputed, so the strict comparison should use PF and RI computed on the same graph.

## Definitions

Replacement-based score:

\[
RI_{st}(e)=\ln\left(\frac{d_{G-e}(s,t)}{d_G(s,t)}\right)
\]

Edge-level RI:

\[
RI(e)=\operatorname{median}_{(s,t):e\in P_1(s,t)}RI_{st}(e)
\]

Current-graph PF:

\[
PF_{st}=\ln\left(\frac{L_2(s,t)}{L_1(s,t)}\right)
\]

Edge-level PF:

\[
PF(e)=\operatorname{median}_{(s,t):e\in P_1(s,t)}PF_{st}
\]

Both scores use the same OD sample, graph, weight (`length`), shortest-path definition, median aggregation, and `n_path1 >= 3` comparison filter.

## Main Results: Current-Graph PF vs RI

- Compared edges: 2,895
- Spearman correlation: 0.327
- Pearson correlation on log scores: 0.246
- Median PF: 0.000820
- Median RI: 0.014188

Top-k overlap:

| Definition | k | Intersection | Overlap/k | Jaccard |
|---|---:|---:|---:|---:|
| Top 5% | 145 | 17 | 0.117 | 0.062 |
| Top 10% | 290 | 47 | 0.162 | 0.088 |
| Top 15% | 435 | 114 | 0.262 | 0.151 |
| Top 20% | 579 | 182 | 0.314 | 0.186 |
| Top 20 | 20 | 3 | 0.150 | 0.081 |
| Top 50 | 50 | 5 | 0.100 | 0.053 |
| Top 100 | 100 | 9 | 0.090 | 0.047 |
| Top 200 | 200 | 25 | 0.125 | 0.067 |

Quadrant counts using top-decile thresholds:

| Quadrant | Count |
|---|---:|
| High PF / high RI | 47 |
| High PF / non-high RI | 244 |
| Non-high PF / high RI | 244 |
| Other | 2,360 |

Here, "high" means top decile within each metric's own distribution. "Non-high" means not top decile. These quadrant labels do not compare raw PF and RI magnitudes directly.

## Interpretation

PF and replacement-based RI are related but not redundant.

The positive Spearman correlation indicates that the two scores are not independent. However, the low top-k overlap and the large high-PF/non-high-RI and non-high-PF/high-RI groups indicate that they identify many different edges.

This supports the conceptual distinction:

- RI measures edge-specific failure impact.
- PF measures route-level alternative condition aggregated to shortest-path edges.

Updated rank-based interpretation:

PF and RI should be compared primarily as within-network edge rankings, not as raw magnitudes. The empirical contribution is that OD-first aggregation and edge-first aggregation produce different edge-priority rankings even when they are related to the same underlying replacement-path information.

In this framing:

- PF ranking identifies edges exposed to OD paths with poor global alternatives.
- RI ranking identifies edges whose own removal creates large replacement penalties.
- Rank divergence, top-k overlap, percentile-rank quadrants, and spatial disagreement are the central results.

## Important Caveat: P1-P2 Overlap

The shortest and second-shortest paths often share many edges.

OD-level path overlap:

- Median shared edge ratio: 0.923
- 75th percentile: 0.960
- 90th percentile: 0.977
- 95th percentile: 0.981

This strongly supports the need to avoid interpreting PF as edge-specific removal sensitivity. PF should be described as edge-level exposure to alternative-poor shortest paths.

## Key Output Files

- `replacement_od_edge_rows_full.csv`: OD-edge replacement calculations
- `replacement_edge_scores_full.csv`: edge-level RI scores
- `pf_current_od_edge_rows_full.csv`: OD-edge PF values recomputed on the same graph
- `pf_current_edge_scores_full.csv`: edge-level current-graph PF scores
- `pf_current_vs_replacement_edge_comparison_full.csv`: joined PF vs RI comparison table
- `pf_current_vs_replacement_summary_full.csv`: scalar summary
- `pf_current_vs_replacement_overlap_quadrants_full.csv`: overlap and quadrant counts
- `pf_current_vs_replacement_rank_rank.png`: rank-rank comparison plot
- `pf_current_vs_replacement_topk_overlap.png`: top-k overlap plot
- `pf_current_path_overlap_distribution.png`: P1-P2 overlap distribution

## Provisional Conclusion

The initial full comparison supports keeping Path Forcedness as a distinct measure, but with narrowed interpretation.

Safe claim:

> Path Forcedness is not a replacement-path or edge-removal impact metric. It captures the typical alternative-route penalty of shortest paths using an edge.

Unsafe claim:

> Path Forcedness measures how difficult the edge itself is to bypass.

Next steps:

1. Inspect high-PF/non-high-RI and non-high-PF/high-RI example edges spatially.
2. Trace a few representative OD paths for each quadrant.
3. Repeat the comparison under different `n_path1` thresholds.
4. Consider whether the high P1-P2 overlap requires an adjusted PF variant or a limitation paragraph.

## Case Inspection Update

Representative edges and OD paths were extracted under:

`analysis/outputs/replacement_comparison/case_examples/`

The most informative case so far is a non-high-PF / high-RI example:

- Edge: `(8900434807, 9966099863)`
- OD: `(10738344102, 8086956184)`
- OD-level PF: `0.000212`
- Edge-specific RI for the focal edge: `1.379771`
- Shared P1-P2 ratio: `0.933333`
- Shared P1-replacement ratio: `0.133333`

Interpretation:

This case shows why PF and RI can diverge sharply. The OD has a second-shortest path that is almost identical in cost to the shortest path, so PF is near zero. However, that second-shortest path still shares most of the shortest path. When the focal edge is specifically removed, the replacement path must take a much longer detour. Thus the OD-level best-alternative condition is good, but the focal edge-specific replacement condition is poor.

This is strong evidence that:

- PF does not measure edge-specific avoidability.
- RI does measure edge-specific removal impact.
- The two scores can separate when the second-shortest path still uses, or nearly uses, the same local structure as the shortest path.

Representative figure:

- `case_examples/rank_based_figures/rank_based_nonhigh_pf_high_ri_8900434807_9966099863.png`

High-PF / high-RI example:

- Edge: `(10913605003, 10913604986)`
- OD: `(5172386601, 10913604986)`
- OD-level PF: `0.190416`
- Edge-specific RI for the focal edge: `0.360091`
- Shared P1-P2 ratio: `0.375000`
- Shared P1-replacement ratio: `0.625000`

Interpretation:

This case shows a condition where the route-level alternative is poor and the focal edge also has high removal impact. It is useful as a "both metrics agree" example.

Representative figure:

- `case_examples/rank_based_figures/rank_based_high_pf_high_ri_10913605003_10913604986.png`

Important scaling and wording caveat:

PF and RI raw log scores are not min-max scaled and should not be compared as if they were on the same empirical scale. Case labels should be based on within-metric ranks or percentile ranks. The older quadrant label `high_pf_low_ri` means high PF percentile and not top-decile RI percentile. It does not mean that the numerical RI value is smaller than the PF value.

For paper writing and figures, use clearer labels such as:

- high PF / high RI
- high PF / non-high RI
- non-high PF / high RI

and explicitly define the quadrant thresholds as top-decile indicators.

## High-PF / Non-High-RI Case Search

Additional cases were searched to clarify the quadrant previously labeled `high_pf_low_ri`.

Important mathematical caveat:

For a given OD pair and a given edge on its shortest path, the replacement-path score is generally not smaller than PF:

`RI_st(e) = ln(d_G-e(s,t) / d_G(s,t)) >= ln(L2 / L1) = PF_st`

This is because the second-shortest path is the best global alternative to the shortest path, while removing a specific edge imposes an additional constraint. Therefore, a literal "high PF but lower RI" case is not the right target. The interpretable target is:

> edges that are high in PF ranking but not high in RI ranking.

The clearest candidates are under:

`analysis/outputs/replacement_comparison/case_examples/high_pf_nonhigh_ri_search/`

Recommended main example:

- Edge: `(4682797810, 3966737350)`
- OD: `(4682797812, 9259996674)`
- OD-level PF: `0.076682`
- Edge-specific RI: `0.076682`
- Edge PF percentile rank: `0.947841`
- Edge RI percentile rank: `0.299136`
- Edge PF rank: `152`
- Edge RI rank: `2030`
- Shared P1-P2 ratio: `0.100000`
- Figure: `rank_based_figures/rank_based_high_pf_nonhigh_ri_4682797810_3966737350.png`

Interpretation:

This is the cleanest high-PF / non-high-RI case. The OD has a clearly different second path, so the path-level alternative penalty is meaningful. The focal edge inherits that high PF exposure because it lies on the shortest path. However, removing this specific edge simply induces the same best alternative path, and the resulting RI value is not exceptional relative to the much heavier RI distribution. In other words, the edge is located on a route with poor global alternatives, but it is not among the most extreme edge-removal bottlenecks.

Robust secondary example:

- Edge: `(11368342960, 4712721521)`
- OD: `(11368370607, 4651169938)`
- OD-level PF: `0.013456`
- Edge-specific RI: `0.013456`
- Edge PF percentile rank: `0.937824`
- Edge RI percentile rank: `0.494301`
- Edge PF rank: `181`
- Edge RI rank: `1465`
- Number of OD paths using edge: `23`
- Shared P1-P2 ratio: `0.181818`
- Figure: `high_pf_nonhigh_ri_case_4_11368342960_4712721521_11368370607_4651169938.png`

Interpretation:

This case has a smaller absolute PF value, but it is more stable as an edge-level example because the focal edge is used by more OD paths. It supports the same distinction: PF ranks the edge highly because multiple shortest paths using it have limited global alternatives, while RI does not rank it as a severe edge-removal failure point.

Less preferred but useful extreme example:

- Edge: `(9352983237, 9352983254)`
- OD: `(9352983221, 437306416)`
- OD-level PF: `0.499595`
- Edge PF percentile rank: `0.978411`
- Edge RI percentile rank: `0.357858`
- Shared P1-P2 ratio: `0.750000`
- Figure: `high_pf_nonhigh_ri_case_1_9352983237_9352983254_9352983221_437306416.png`

This case has the strongest OD-level PF, but the edge-level median is based on only three OD paths and the representative OD is much more extreme than the edge median. It is useful as a visual extreme, but less ideal as the primary explanatory case.

## Rank-Based Case Re-Evaluation

The case evaluation was revised to use within-metric percentile ranks instead of raw PF-vs-RI score comparisons.

Recommended interpretation rule:

- Use raw PF and RI values only as score magnitudes within each metric.
- Use `pf_pct_rank` and `ri_pct_rank` to decide whether a case is "high" or "non-high."
- Avoid phrases such as "RI is lower than PF." Use "RI is not high in its own distribution."

### Existing selected cases

| Case type | Edge | PF pct | RI pct | Rank evidence | Re-evaluation |
|---|---|---:|---:|---|---|
| High PF / non-high RI | `(3955453985, 5344150552)` | 0.919 | 0.216 | PF rank 236.5 vs RI rank 2272 | Strong rank contrast, but weaker visual explanation |
| High PF / non-high RI | `(3966737273, 11377005954)` | 0.932 | 0.229 | PF rank 198.5 vs RI rank 2233 | Strong rank contrast, but P1-P2 overlap is high |
| High PF / non-high RI | `(11368370610, 11368370607)` | 0.918 | 0.215 | PF rank 239 vs RI rank 2273 | Strong rank contrast, but visually weak because P1, P2, and replacement nearly coincide |
| Non-high PF / high RI | `(8900434807, 9966099863)` | 0.091 | 0.998 | PF rank 2634 vs RI rank 6.5 | Best contrast case for showing what RI captures that PF does not |
| Non-high PF / high RI | `(3191227039, 4642098024)` | 0.080 | 0.988 | PF rank 2663 vs RI rank 36 | Strong rank contrast, but representative OD has high OD-level PF, so less clean |
| Non-high PF / high RI | `(5344150548, 2022937139)` | 0.085 | 0.987 | PF rank 2651 vs RI rank 39 | Strong and more stable edge-level contrast |
| High PF / high RI | `(10913605003, 10913604986)` | 0.999 | 0.980 | PF rank 5 vs RI rank 57.5 | Best "both metrics agree" example |

### Newly searched high-PF / non-high-RI cases

| Priority | Edge | OD | PF pct | RI pct | Rank evidence | Visual/use judgment |
|---:|---|---|---:|---:|---|---|
| 1 | `(4682797810, 3966737350)` | `(4682797812, 9259996674)` | 0.948 | 0.299 | PF rank 152 vs RI rank 2030 | Best main figure: clear path separation and strong percentile contrast |
| 2 | `(11368342960, 4712721521)` | `(11368370607, 4651169938)` | 0.938 | 0.494 | PF rank 181 vs RI rank 1465 | Best robust secondary case: more OD paths use the edge |
| 3 | `(9352983237, 9352983254)` | `(9352983221, 437306416)` | 0.978 | 0.358 | PF rank 63.5 vs RI rank 1860 | Visually extreme OD-level PF, but only 3 OD paths support the edge median |
| 4 | `(4637538954, 4637538957)` | `(4637461270, 4637538957)` | 0.926 | 0.488 | PF rank 215.5 vs RI rank 1482 | Valid but less visually compelling |

### Revised recommendation

Use three case figures in the paper:

1. **High PF / non-high RI**: `(4682797810, 3966737350)`  
   Main claim: PF identifies an edge on a shortest path with poor route-level alternatives, even though the edge is not a top RI bottleneck.

2. **Non-high PF / high RI**: `(8900434807, 9966099863)`  
   Main claim: RI identifies edge-specific removal damage that PF does not capture, especially when the second-shortest path is nearly equal in cost but still shares most of P1.

3. **High PF / high RI**: `(10913605003, 10913604986)`  
   Main claim: the two metrics can agree when both route-level alternatives and focal-edge replacement are poor.

The strongest narrative is not that PF replaces RI. The stronger claim is that PF and RI separate two different meanings of "importance":

- PF: exposure to poor global alternatives among shortest paths using the edge.
- RI: damage from removing the focal edge itself.

## Threshold Robustness: `n_path1`

PF-RI rank divergence was re-evaluated under stricter minimum exposure thresholds: `n_path1 >= 3`, `n_path1 >= 5`, and `n_path1 >= 10`.

Ranks were recomputed within each filtered edge set. The analysis does not reuse ranks from the full `n_path1 >= 3` table.

Output folder:

`analysis/outputs/replacement_comparison/threshold_rank_divergence/`

### Summary

| min `n_path1` | edges | Spearman | Pearson | median abs pct-rank diff | pct abs diff >= 0.25 | pct abs diff >= 0.50 |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 2,895 | 0.327 | 0.246 | 0.224 | 0.459 | 0.159 |
| 5 | 2,255 | 0.278 | 0.079 | 0.236 | 0.475 | 0.172 |
| 10 | 1,454 | 0.271 | 0.075 | 0.240 | 0.474 | 0.162 |

Interpretation:

The PF-RI relationship remains weak after requiring more OD paths per edge. Spearman correlation decreases slightly as the threshold becomes stricter, and the median absolute percentile-rank difference remains around `0.22-0.24`. Nearly half of edges differ by at least 0.25 percentile-rank units across all thresholds.

### Top-k Overlap

| min `n_path1` | top 5% Jaccard | top 10% Jaccard | top 15% Jaccard | top 20% Jaccard |
|---:|---:|---:|---:|---:|
| 3 | 0.062 | 0.088 | 0.151 | 0.186 |
| 5 | 0.018 | 0.071 | 0.128 | 0.184 |
| 10 | 0.014 | 0.047 | 0.098 | 0.193 |

Interpretation:

The top-k overlap remains low under all thresholds. The top 10% Jaccard declines from `0.088` to `0.047` when the threshold increases from 3 to 10, so the rank divergence is not driven only by edges with very small OD support.

### Percentile-Rank Quadrants

| min `n_path1` | high PF / high RI | high PF / non-high RI | non-high PF / high RI | other |
|---:|---:|---:|---:|---:|
| 3 | 47 | 244 | 244 | 2,360 |
| 5 | 30 | 197 | 196 | 1,832 |
| 10 | 13 | 133 | 133 | 1,175 |

As shares of each filtered edge set:

- High PF / non-high RI: `8.4%`, `8.7%`, `9.2%`
- Non-high PF / high RI: `8.4%`, `8.7%`, `9.2%`
- High PF / high RI: `1.6%`, `1.3%`, `0.9%`

Interpretation:

The divergent quadrants persist as the exposure threshold increases. The share of rank-divergent edges is stable, while the overlap quadrant becomes smaller. This supports the claim that PF and RI produce distinct edge-priority rankings even among edges with stronger OD support.

Figures:

- `threshold_rank_divergence/threshold_correlation.png`
- `threshold_rank_divergence/threshold_top_pct_jaccard.png`
- `threshold_rank_divergence/threshold_quadrant_counts.png`

## Representative Edge OD-Level Contributions

OD-level contribution distributions were extracted for representative edges to check whether the edge-level medians are supported by multiple OD observations or dominated by a single case.

Output folder:

`analysis/outputs/replacement_comparison/od_contribution_examples/`

### Summary

| Case | Edge | n_OD | PF median | RI median | PF pct | RI pct | Interpretation |
|---|---|---:|---:|---:|---:|---:|---|
| High PF / non-high RI | `(4682797810, 3966737350)` | 9 | 0.005467 | 0.006521 | 0.948 | 0.299 | Valid rank-divergence case, but raw PF/RI distributions are close and include one high OD. Use mainly as a rank-position example. |
| High PF / non-high RI, robust | `(11368342960, 4712721521)` | 23 | 0.004895 | 0.013978 | 0.938 | 0.494 | More stable OD support, but illustrates why raw PF-vs-RI magnitude is not the interpretation target. |
| Non-high PF / high RI | `(8900434807, 9966099863)` | 6 | 0.000080 | 0.390809 | 0.091 | 0.998 | Very clean case. PF is near zero for all OD observations, while RI is consistently high. |
| High PF / high RI | `(10913605003, 10913604986)` | 3 | 0.028641 | 0.137862 | 0.999 | 0.980 | Conceptually clear agreement case, but OD support is small. Use with caveat. |

### Interpretation

The OD contribution check sharpens the case interpretation.

The **non-high PF / high RI** example is the strongest explanatory case. For edge `(8900434807, 9966099863)`, all OD observations have very low PF but high RI. This supports the claim that RI captures edge-specific removal impact that PF intentionally does not capture.

The **high PF / non-high RI** examples require more careful wording. Their raw RI medians are not lower than their raw PF medians. They are high-PF/non-high-RI because the edge is high in the PF distribution but not high in the RI distribution. These cases should therefore be used to explain rank divergence, not raw-score divergence.

The **high PF / high RI** example is useful as a "both metrics agree" case, but because it is based on only three OD observations, it should not be used as the primary robustness example.

Recommended use:

1. Use `(8900434807, 9966099863)` as the clearest conceptual figure for PF-RI separation.
2. Use `(4682797810, 3966737350)` or `(11368342960, 4712721521)` as rank-divergence examples, with explicit percentile-rank language.
3. Use `(10913605003, 10913604986)` only as an agreement example with an `n_OD=3` caveat.

Figures:

- `od_contribution_examples/high_pf_nonhigh_ri_main_od_contribution.png`
- `od_contribution_examples/high_pf_nonhigh_ri_robust_od_contribution.png`
- `od_contribution_examples/nonhigh_pf_high_ri_main_od_contribution.png`
- `od_contribution_examples/high_pf_high_ri_main_od_contribution.png`

## Quadrant Structural Comparison

To check whether PF-RI divergence is structurally interpretable, edge attributes were summarized by percentile-rank quadrant.

Output folder:

`analysis/outputs/replacement_comparison/quadrant_structure/`

### Narrative Summary

| Quadrant | Count | Share | Median `n_path1` | Median P1-P2 shared ratio | Median P1-P2 Jaccard | Median PF | Median RI | Median abs pct-rank diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| High PF / high RI | 47 | 0.016 | 4 | 0.892 | 0.764 | 0.006563 | 0.086494 | 0.021 |
| High PF / non-high RI | 244 | 0.084 | 5 | 0.913 | 0.818 | 0.005467 | 0.023785 | 0.302 |
| Non-high PF / high RI | 244 | 0.084 | 22 | 0.935 | 0.869 | 0.000964 | 0.088283 | 0.415 |
| Other | 2,360 | 0.815 | 10 | 0.930 | 0.861 | 0.000693 | 0.011037 | 0.211 |

### Distribution Thresholds

| Metric | Median | Top-decile threshold | 95th percentile | Max |
|---|---:|---:|---:|---:|
| PF | 0.000820 | 0.003936 | 0.005482 | 0.086234 |
| RI | 0.014188 | 0.062180 | 0.088234 | 0.834901 |

### Interpretation

The quadrant comparison provides a more defensible explanation than "PF and RI are different."

The **non-high PF / high RI** group is structurally distinctive:

- It has the largest median `n_path1` among the divergent groups (`22`).
- It has the highest median P1-P2 shared ratio (`0.935`) and Jaccard overlap (`0.869`).
- It has low median PF (`0.000964`) but high median RI (`0.088283`).

This supports the mechanism proposed in the case analysis: many ODs have a near-equivalent second path, so PF is not high, but the second path often shares much of the shortest path. When the focal edge is removed, the replacement penalty can still be large, so RI is high.

The **high PF / non-high RI** group should be interpreted strictly as a rank-position group:

- Median PF is high relative to the PF distribution (`0.005467`, above the PF top-decile threshold of `0.003936`).
- Median RI is not high relative to the RI distribution (`0.023785`, below the RI top-decile threshold of `0.062180`).
- The raw RI median is still larger than the raw PF median because RI has a much heavier empirical distribution.

Thus, the high PF / non-high RI label is not a raw-score claim. It means the edge is in the PF top decile but not in the RI top decile.

Figures:

- `quadrant_structure/quadrant_overlap_exposure_boxplots.png`
- `quadrant_structure/quadrant_score_rankdiff_boxplots.png`
- `quadrant_structure/quadrant_rankdiff_direction_boxplots.png`
- `quadrant_structure/pf_ri_score_ecdf.png`

## PF Top Edges and OD-Level Alternative Scarcity

A more direct validity check asks whether PF-prioritized edges are actually exposed to ODs with higher alternative-route penalties.

Output folder:

`analysis/outputs/replacement_comparison/pf_top_edge_od_exposure/`

Groups are defined from the edge-level top-decile PF and RI rankings:

- PF-only top 10%: high PF / non-high RI
- RI-only top 10%: non-high PF / high RI
- Both top 10%: high PF / high RI
- Neither top 10%: all other compared edges

Important interpretation note:

The same OD can appear in multiple edge groups if its shortest path uses edges belonging to different groups. Therefore, this is an edge-group exposure analysis, not an exclusive OD classification.

### Unique-OD Exposure Summary

| Edge group | edges | unique ODs | median OD PF | median OD PF percentile | share of ODs above global OD PF p90 | median `L2/L1` |
|---|---:|---:|---:|---:|---:|---:|
| PF-only top 10% | 244 | 594 | 0.004215 | 0.727 | 0.158 | 1.004224 |
| RI-only top 10% | 244 | 1,405 | 0.000929 | 0.449 | 0.064 | 1.000929 |
| Both top 10% | 47 | 206 | 0.005008 | 0.759 | 0.194 | 1.005021 |
| Neither top 10% | 2,360 | 1,925 | 0.001230 | 0.498 | 0.097 | 1.001231 |
| All compared edges | 2,895 | 1,933 | 0.001235 | 0.500 | 0.100 | 1.001236 |

### OD-Edge Exposure Summary

| Edge group | OD-edge rows | median OD-edge PF | q75 OD-edge PF | q90 OD-edge PF |
|---|---:|---:|---:|---:|
| PF-only top 10% | 1,988 | 0.004733 | 0.009206 | 0.017887 |
| RI-only top 10% | 8,321 | 0.000780 | 0.002725 | 0.007095 |
| Both top 10% | 306 | 0.005297 | 0.014606 | 0.029916 |
| Neither top 10% | 47,579 | 0.000651 | 0.002003 | 0.005916 |
| All compared edges | 58,194 | 0.000700 | 0.002250 | 0.007006 |

### Interpretation

This analysis supports the internal validity of PF more directly than PF-RI rank divergence alone.

PF-only top edges are exposed to ODs with substantially higher OD-level alternative scarcity:

- The median unique-OD PF percentile for PF-only edges is `0.727`, compared with `0.449` for RI-only edges and `0.500` for all compared edges.
- `15.8%` of unique ODs using PF-only edges are above the global OD-level PF 90th percentile, compared with `6.4%` for RI-only edges and `10.0%` overall.
- OD-edge rows on PF-only edges also have much higher median PF (`0.004733`) than RI-only edges (`0.000780`) and all compared edges (`0.000700`).

This is a stronger defense of PF's purpose:

> PF-prioritized edges are not merely different from RI-prioritized edges; they are systematically exposed to OD pairs with higher alternative-route penalties.

The result also clarifies why RI-only edges should not be interpreted as a failure of PF. RI-only edges are exposed to lower OD-level PF but high edge-specific replacement penalties. This is exactly the conceptual separation between route-level alternative scarcity and focal-edge removal impact.

Figures:

- `pf_top_edge_od_exposure/unique_od_pf_by_edge_group_boxplot.png`
- `pf_top_edge_od_exposure/unique_od_pf_by_edge_group_ecdf.png`
- `pf_top_edge_od_exposure/unique_od_pf_summary_bars.png`
