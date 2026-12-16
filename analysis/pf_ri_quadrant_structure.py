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
INPUT = BASE / "pf_current_vs_replacement_edge_comparison_full.csv"
OUT_DIR = BASE / "quadrant_structure"

ORDER = ["high_pf_high_ri", "high_pf_nonhigh_ri", "nonhigh_pf_high_ri", "other"]
LABELS = {
    "high_pf_high_ri": "High PF / high RI",
    "high_pf_nonhigh_ri": "High PF / non-high RI",
    "nonhigh_pf_high_ri": "Non-high PF / high RI",
    "other": "Other",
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


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    variables = [
        "n_path1",
        "n_pf_current",
        "n_ri",
        "pf_current_median",
        "ri_ln_median",
        "path_shared_ratio_median",
        "path_overlap_jaccard_median",
        "pf_pct_rank",
        "ri_pct_rank",
        "rank_diff_pf_minus_ri",
        "pct_rank_diff_pf_minus_ri",
        "abs_pct_rank_diff",
        "no_replacement_path",
    ]
    rows = []
    for q in ORDER:
        g = df[df["quadrant"] == q]
        row = {"quadrant": q, "label": LABELS[q], "count": len(g), "share": len(g) / len(df)}
        for var in variables:
            if var not in g:
                continue
            row[f"{var}_median"] = g[var].median()
            row[f"{var}_mean"] = g[var].mean()
            row[f"{var}_q25"] = g[var].quantile(0.25)
            row[f"{var}_q75"] = g[var].quantile(0.75)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_box(df: pd.DataFrame, cols: list[str], filename: str, ylabels: list[str] | None = None) -> None:
    fig, axes = plt.subplots(1, len(cols), figsize=(4.4 * len(cols), 4.5), dpi=180)
    if len(cols) == 1:
        axes = [axes]
    labels = [LABELS[q] for q in ORDER]
    for ax, col, ylabel in zip(axes, cols, ylabels or cols):
        data = [df[df["quadrant"] == q][col].dropna().to_numpy() for q in ORDER]
        ax.boxplot(data, labels=labels, showfliers=False)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=25)
        ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / filename, bbox_inches="tight")
    plt.close(fig)


def plot_ecdf(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=180)
    for col, label, color in [
        ("pf_current_median", "PF", "#1f77b4"),
        ("ri_ln_median", "RI", "#d62728"),
    ]:
        x = np.sort(df[col].dropna().to_numpy())
        y = np.arange(1, len(x) + 1) / len(x)
        ax.plot(x, y, label=label, color=color)
    ax.set_xscale("symlog", linthresh=1e-4)
    ax.set_xlabel("log score (symlog)")
    ax.set_ylabel("ECDF")
    ax.set_title("PF and RI empirical distributions")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "pf_ri_score_ecdf.png")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT)
    df = df[np.isfinite(df["pf_current_median"]) & np.isfinite(df["ri_ln_median"])].copy()
    df["pct_rank_diff_pf_minus_ri"] = df["pf_pct_rank"] - df["ri_pct_rank"]
    df["abs_pct_rank_diff"] = df["pct_rank_diff_pf_minus_ri"].abs()
    df["ri_minus_pf_raw"] = df["ri_ln_median"] - df["pf_current_median"]
    df["ri_over_pf_raw"] = np.where(df["pf_current_median"] > 0, df["ri_ln_median"] / df["pf_current_median"], np.nan)

    summary = summarize(df)
    summary.to_csv(OUT_DIR / "quadrant_structure_summary.csv", index=False)
    df.to_csv(OUT_DIR / "quadrant_structure_edges.csv", index=False)

    thresholds = pd.DataFrame(
        [
            {
                "metric": "PF",
                "top_decile_threshold": df["pf_current_median"].quantile(0.90),
                "median": df["pf_current_median"].median(),
                "q75": df["pf_current_median"].quantile(0.75),
                "q95": df["pf_current_median"].quantile(0.95),
                "max": df["pf_current_median"].max(),
            },
            {
                "metric": "RI",
                "top_decile_threshold": df["ri_ln_median"].quantile(0.90),
                "median": df["ri_ln_median"].median(),
                "q75": df["ri_ln_median"].quantile(0.75),
                "q95": df["ri_ln_median"].quantile(0.95),
                "max": df["ri_ln_median"].max(),
            },
        ]
    )
    thresholds.to_csv(OUT_DIR / "pf_ri_distribution_thresholds.csv", index=False)

    plot_box(
        df,
        ["path_shared_ratio_median", "path_overlap_jaccard_median", "n_path1"],
        "quadrant_overlap_exposure_boxplots.png",
        ["P1-P2 shared ratio", "P1-P2 Jaccard", "n_path1"],
    )
    plot_box(
        df,
        ["pf_current_median", "ri_ln_median", "abs_pct_rank_diff"],
        "quadrant_score_rankdiff_boxplots.png",
        ["PF median", "RI median", "abs percentile-rank diff"],
    )
    plot_box(
        df,
        ["pct_rank_diff_pf_minus_ri", "rank_diff_pf_minus_ri"],
        "quadrant_rankdiff_direction_boxplots.png",
        ["PF pct rank - RI pct rank", "PF rank - RI rank"],
    )
    plot_ecdf(df)

    # Compact readable subset for the narrative.
    narrative_cols = [
        "quadrant",
        "label",
        "count",
        "share",
        "n_path1_median",
        "path_shared_ratio_median_median",
        "path_overlap_jaccard_median_median",
        "pf_current_median_median",
        "ri_ln_median_median",
        "pf_pct_rank_median",
        "ri_pct_rank_median",
        "abs_pct_rank_diff_median",
    ]
    narrative = summary[narrative_cols].copy()
    narrative.to_csv(OUT_DIR / "quadrant_structure_narrative_summary.csv", index=False)

    lines = [
        "# PF-RI Quadrant Structural Comparison",
        "",
        "This analysis compares structural attributes across percentile-rank quadrants.",
        "",
        "## Narrative Summary",
        "",
        markdown_table(narrative),
        "",
        "## PF and RI Distribution Thresholds",
        "",
        markdown_table(thresholds),
        "",
        "## Interpretation Notes",
        "",
        "- High/non-high labels are based on within-metric top-decile percentile ranks.",
        "- `path_shared_ratio_median` and `path_overlap_jaccard_median` describe how much shortest and second-shortest paths overlap for ODs using an edge.",
        "- `abs_pct_rank_diff` measures the absolute distance between PF and RI percentile positions.",
        "",
        "## Figures",
        "",
        "- `quadrant_overlap_exposure_boxplots.png`",
        "- `quadrant_score_rankdiff_boxplots.png`",
        "- `quadrant_rankdiff_direction_boxplots.png`",
        "- `pf_ri_score_ecdf.png`",
    ]
    (OUT_DIR / "quadrant_structure_summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
