from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/pathforcedness-mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE = Path("analysis/outputs/replacement_comparison")
OUT_DIR = BASE / "pf_top_edge_od_exposure"


GROUP_ORDER = [
    "pf_top_only",
    "ri_top_only",
    "both_top",
    "neither_top",
    "pf_top_all",
    "ri_top_all",
    "all_compared_edges",
]

GROUP_LABELS = {
    "pf_top_only": "PF-only top 10%",
    "ri_top_only": "RI-only top 10%",
    "both_top": "Both top 10%",
    "neither_top": "Neither top 10%",
    "pf_top_all": "PF top 10%",
    "ri_top_all": "RI top 10%",
    "all_compared_edges": "All compared",
}


def markdown_table(df: pd.DataFrame) -> str:
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].map(lambda x: "" if pd.isna(x) else f"{x:.4f}")
        else:
            out[col] = out[col].map(lambda x: "" if pd.isna(x) else str(x))
    header = "| " + " | ".join(out.columns) + " |"
    sep = "| " + " | ".join("---" for _ in out.columns) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in out.astype(str).to_numpy()]
    return "\n".join([header, sep, *rows])


def summarize_rows(df: pd.DataFrame, group_name: str, group_edges: pd.DataFrame, baseline_od_p90: float) -> dict:
    unique_od = df.drop_duplicates(["s", "t"]).copy()
    return {
        "group": group_name,
        "label": GROUP_LABELS[group_name],
        "n_edges": len(group_edges),
        "n_od_edge_rows": len(df),
        "n_unique_od": len(unique_od),
        "od_edge_pf_median": df["pf_ln"].median(),
        "od_edge_pf_mean": df["pf_ln"].mean(),
        "od_edge_pf_q75": df["pf_ln"].quantile(0.75),
        "od_edge_pf_q90": df["pf_ln"].quantile(0.90),
        "unique_od_pf_median": unique_od["pf_ln"].median(),
        "unique_od_pf_mean": unique_od["pf_ln"].mean(),
        "unique_od_pf_q75": unique_od["pf_ln"].quantile(0.75),
        "unique_od_pf_q90": unique_od["pf_ln"].quantile(0.90),
        "unique_od_pf_pct_median": unique_od["od_pf_pct_rank"].median(),
        "unique_od_pf_pct_q75": unique_od["od_pf_pct_rank"].quantile(0.75),
        "share_unique_od_above_global_od_p90": (unique_od["pf_ln"] >= baseline_od_p90).mean(),
        "path_shared_ratio_median": df["path_shared_ratio"].median(),
        "path_overlap_jaccard_median": df["path_overlap_jaccard"].median(),
        "median_L2_over_L1": np.exp(unique_od["pf_ln"]).median(),
    }


def build_groups(cmp_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    pf_top = cmp_df[cmp_df["pf_pct_rank"] >= 0.90].copy()
    ri_top = cmp_df[cmp_df["ri_pct_rank"] >= 0.90].copy()
    both = cmp_df[(cmp_df["pf_pct_rank"] >= 0.90) & (cmp_df["ri_pct_rank"] >= 0.90)].copy()
    pf_only = cmp_df[(cmp_df["pf_pct_rank"] >= 0.90) & (cmp_df["ri_pct_rank"] < 0.90)].copy()
    ri_only = cmp_df[(cmp_df["pf_pct_rank"] < 0.90) & (cmp_df["ri_pct_rank"] >= 0.90)].copy()
    neither = cmp_df[(cmp_df["pf_pct_rank"] < 0.90) & (cmp_df["ri_pct_rank"] < 0.90)].copy()
    return {
        "pf_top_only": pf_only,
        "ri_top_only": ri_only,
        "both_top": both,
        "neither_top": neither,
        "pf_top_all": pf_top,
        "ri_top_all": ri_top,
        "all_compared_edges": cmp_df.copy(),
    }


def subset_rows(pf_rows: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    return pf_rows.merge(edges[["u", "v"]], on=["u", "v"], how="inner")


def plot_unique_od_pf(unique_groups: pd.DataFrame) -> None:
    plot_groups = ["pf_top_only", "ri_top_only", "both_top", "neither_top"]
    labels = [GROUP_LABELS[g] for g in plot_groups]
    data = [unique_groups[unique_groups["group"] == g]["pf_ln"].dropna().to_numpy() for g in plot_groups]

    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=180)
    ax.boxplot(data, labels=labels, showfliers=False)
    ax.set_yscale("symlog", linthresh=1e-4)
    ax.set_ylabel("Unique OD PF_st (symlog)")
    ax.set_title("OD alternative-scarcity exposure by edge-priority group")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "unique_od_pf_by_edge_group_boxplot.png", bbox_inches="tight")
    plt.close(fig)


def plot_unique_od_pf_ecdf(unique_groups: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=180)
    for group, color in [
        ("pf_top_only", "#1f77b4"),
        ("ri_top_only", "#d62728"),
        ("both_top", "#2ca02c"),
        ("neither_top", "#7f7f7f"),
    ]:
        x = np.sort(unique_groups[unique_groups["group"] == group]["pf_ln"].dropna().to_numpy())
        y = np.arange(1, len(x) + 1) / len(x)
        ax.plot(x, y, label=GROUP_LABELS[group], color=color)
    ax.set_xscale("symlog", linthresh=1e-4)
    ax.set_xlabel("Unique OD PF_st (symlog)")
    ax.set_ylabel("ECDF")
    ax.set_title("Unique OD PF exposure distribution")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "unique_od_pf_by_edge_group_ecdf.png")
    plt.close(fig)


def plot_summary(summary: pd.DataFrame) -> None:
    plot = summary[summary["group"].isin(["pf_top_only", "ri_top_only", "both_top", "neither_top"])].copy()
    x = np.arange(len(plot))
    labels = plot["label"].tolist()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), dpi=180)

    axes[0].bar(x, plot["unique_od_pf_pct_median"], color=["#1f77b4", "#d62728", "#2ca02c", "#7f7f7f"])
    axes[0].set_xticks(x, labels, rotation=20, ha="right")
    axes[0].set_ylabel("Median unique-OD PF percentile")
    axes[0].set_ylim(0, 1)
    axes[0].grid(True, axis="y", alpha=0.25)

    axes[1].bar(x, plot["share_unique_od_above_global_od_p90"], color=["#1f77b4", "#d62728", "#2ca02c", "#7f7f7f"])
    axes[1].set_xticks(x, labels, rotation=20, ha="right")
    axes[1].set_ylabel("Share unique ODs above global OD PF p90")
    axes[1].set_ylim(0, 1)
    axes[1].grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "unique_od_pf_summary_bars.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pf_rows = pd.read_csv(BASE / "pf_current_od_edge_rows_full.csv")
    cmp_df = pd.read_csv(BASE / "pf_current_vs_replacement_edge_comparison_full.csv")
    cmp_edges = cmp_df[["u", "v"]].drop_duplicates()
    pf_rows = pf_rows.merge(cmp_edges, on=["u", "v"], how="inner")

    od_unique = pf_rows.drop_duplicates(["s", "t"])[["s", "t", "pf_ln"]].copy()
    od_unique["od_pf_pct_rank"] = od_unique["pf_ln"].rank(ascending=True, pct=True)
    baseline_od_p90 = od_unique["pf_ln"].quantile(0.90)
    pf_rows = pf_rows.merge(od_unique[["s", "t", "od_pf_pct_rank"]], on=["s", "t"], how="left")

    groups = build_groups(cmp_df)
    summaries = []
    all_unique_group_rows = []
    all_od_edge_group_rows = []

    for group_name in GROUP_ORDER:
        edges = groups[group_name]
        rows = subset_rows(pf_rows, edges)
        rows.insert(0, "group", group_name)
        rows.insert(1, "group_label", GROUP_LABELS[group_name])
        all_od_edge_group_rows.append(rows)

        unique_rows = rows.drop_duplicates(["s", "t"]).copy()
        all_unique_group_rows.append(unique_rows)

        summaries.append(summarize_rows(rows, group_name, edges, baseline_od_p90))

    summary = pd.DataFrame(summaries)
    od_edge_groups = pd.concat(all_od_edge_group_rows, ignore_index=True)
    unique_groups = pd.concat(all_unique_group_rows, ignore_index=True)

    summary.to_csv(OUT_DIR / "pf_top_edge_od_exposure_summary.csv", index=False)
    od_edge_groups.to_csv(OUT_DIR / "pf_top_edge_od_edge_rows_by_group.csv", index=False)
    unique_groups.to_csv(OUT_DIR / "pf_top_edge_unique_od_rows_by_group.csv", index=False)

    plot_unique_od_pf(unique_groups)
    plot_unique_od_pf_ecdf(unique_groups)
    plot_summary(summary)

    narrative = summary[
        [
            "group",
            "label",
            "n_edges",
            "n_od_edge_rows",
            "n_unique_od",
            "unique_od_pf_median",
            "unique_od_pf_q75",
            "unique_od_pf_pct_median",
            "share_unique_od_above_global_od_p90",
            "path_shared_ratio_median",
            "median_L2_over_L1",
        ]
    ].copy()
    narrative.to_csv(OUT_DIR / "pf_top_edge_od_exposure_narrative_summary.csv", index=False)

    lines = [
        "# PF Top Edge OD Exposure",
        "",
        "This analysis asks whether PF-prioritized edges are actually exposed to ODs with higher alternative-route penalties.",
        "",
        "Groups are defined by top-decile PF and RI percentile ranks from the edge-level comparison table.",
        "",
        "## Narrative Summary",
        "",
        markdown_table(narrative),
        "",
        "## Key Definitions",
        "",
        "- `unique_od_pf_median`: median OD-level PF among unique ODs that use at least one edge in the group.",
        "- `unique_od_pf_pct_median`: same OD set, expressed as median percentile within the global OD PF distribution.",
        "- `share_unique_od_above_global_od_p90`: share of unique ODs in the group whose PF is above the global OD-level 90th percentile.",
        "- `median_L2_over_L1`: median `exp(PF_st)` for unique ODs in the group.",
        "",
        "## Figures",
        "",
        "- `unique_od_pf_by_edge_group_boxplot.png`",
        "- `unique_od_pf_by_edge_group_ecdf.png`",
        "- `unique_od_pf_summary_bars.png`",
    ]
    (OUT_DIR / "pf_top_edge_od_exposure_summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
