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
OUT_DIR = BASE / "threshold_rank_divergence"


def jaccard(a: set[tuple[int, int]], b: set[tuple[int, int]]) -> float:
    return len(a & b) / len(a | b) if a or b else np.nan


def summarize_threshold(df: pd.DataFrame, min_path1: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    work = df[
        (df["n_path1"] >= min_path1)
        & np.isfinite(df["pf_current_median"])
        & np.isfinite(df["ri_ln_median"])
    ].copy()

    work["pf_rank"] = work["pf_current_median"].rank(ascending=False, method="average")
    work["ri_rank"] = work["ri_ln_median"].rank(ascending=False, method="average")
    work["rank_diff_pf_minus_ri"] = work["pf_rank"] - work["ri_rank"]
    work["rank_abs_diff"] = work["rank_diff_pf_minus_ri"].abs()
    work["pf_pct_rank"] = work["pf_current_median"].rank(ascending=True, pct=True)
    work["ri_pct_rank"] = work["ri_ln_median"].rank(ascending=True, pct=True)
    work["pct_rank_diff_pf_minus_ri"] = work["pf_pct_rank"] - work["ri_pct_rank"]
    work["pct_rank_abs_diff"] = work["pct_rank_diff_pf_minus_ri"].abs()

    high_pf = work["pf_pct_rank"] >= 0.90
    high_ri = work["ri_pct_rank"] >= 0.90
    work["quadrant"] = np.select(
        [high_pf & high_ri, high_pf & ~high_ri, ~high_pf & high_ri],
        ["high_pf_high_ri", "high_pf_nonhigh_ri", "nonhigh_pf_high_ri"],
        default="other",
    )

    summary = {
        "min_path1": min_path1,
        "n_edges": len(work),
        "spearman_pf_ri": work[["pf_current_median", "ri_ln_median"]].corr(method="spearman").iloc[0, 1],
        "pearson_pf_ri": work[["pf_current_median", "ri_ln_median"]].corr(method="pearson").iloc[0, 1],
        "median_abs_rank_diff": work["rank_abs_diff"].median(),
        "mean_abs_rank_diff": work["rank_abs_diff"].mean(),
        "median_abs_pct_rank_diff": work["pct_rank_abs_diff"].median(),
        "mean_abs_pct_rank_diff": work["pct_rank_abs_diff"].mean(),
        "pct_abs_diff_ge_0_25": (work["pct_rank_abs_diff"] >= 0.25).mean(),
        "pct_abs_diff_ge_0_50": (work["pct_rank_abs_diff"] >= 0.50).mean(),
    }

    quad = work["quadrant"].value_counts().rename_axis("quadrant").reset_index(name="count")
    quad["min_path1"] = min_path1
    quad["share"] = quad["count"] / len(work)

    top_rows = []
    for pct in [0.05, 0.10, 0.15, 0.20]:
        k = max(1, int(np.ceil(len(work) * pct)))
        pf_top = set(work.sort_values("pf_current_median", ascending=False).head(k)[["u", "v"]].apply(tuple, axis=1))
        ri_top = set(work.sort_values("ri_ln_median", ascending=False).head(k)[["u", "v"]].apply(tuple, axis=1))
        top_rows.append(
            {
                "min_path1": min_path1,
                "top_definition": f"top_{int(pct * 100)}pct",
                "k": k,
                "intersection": len(pf_top & ri_top),
                "overlap_ratio": len(pf_top & ri_top) / k,
                "jaccard": jaccard(pf_top, ri_top),
            }
        )

    for k in [20, 50, 100, 200]:
        if k > len(work):
            continue
        pf_top = set(work.sort_values("pf_current_median", ascending=False).head(k)[["u", "v"]].apply(tuple, axis=1))
        ri_top = set(work.sort_values("ri_ln_median", ascending=False).head(k)[["u", "v"]].apply(tuple, axis=1))
        top_rows.append(
            {
                "min_path1": min_path1,
                "top_definition": f"top_{k}",
                "k": k,
                "intersection": len(pf_top & ri_top),
                "overlap_ratio": len(pf_top & ri_top) / k,
                "jaccard": jaccard(pf_top, ri_top),
            }
        )

    return work, pd.DataFrame([summary]), pd.DataFrame(top_rows).merge(
        quad.pivot_table(index="min_path1", columns="quadrant", values="count", fill_value=0).reset_index(),
        on="min_path1",
        how="left",
    )


def plot_outputs(summary_df: pd.DataFrame, top_df: pd.DataFrame, quad_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=180)
    ax.plot(summary_df["min_path1"], summary_df["spearman_pf_ri"], marker="o", label="Spearman")
    ax.plot(summary_df["min_path1"], summary_df["pearson_pf_ri"], marker="s", label="Pearson")
    ax.set_xlabel("Minimum n_path1 threshold")
    ax.set_ylabel("Correlation")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "threshold_correlation.png")
    plt.close(fig)

    top_pct = top_df[top_df["top_definition"].isin(["top_5pct", "top_10pct", "top_15pct", "top_20pct"])]
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=180)
    for label, group in top_pct.groupby("top_definition"):
        ax.plot(group["min_path1"], group["jaccard"], marker="o", label=label)
    ax.set_xlabel("Minimum n_path1 threshold")
    ax.set_ylabel("PF-RI top-k Jaccard")
    ax.set_ylim(0, max(0.35, top_pct["jaccard"].max() * 1.15))
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "threshold_top_pct_jaccard.png")
    plt.close(fig)

    quad_plot = quad_df.copy()
    for col in ["high_pf_high_ri", "high_pf_nonhigh_ri", "nonhigh_pf_high_ri"]:
        if col not in quad_plot:
            quad_plot[col] = 0
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=180)
    ax.plot(quad_plot["min_path1"], quad_plot["high_pf_high_ri"], marker="o", label="High PF / high RI")
    ax.plot(quad_plot["min_path1"], quad_plot["high_pf_nonhigh_ri"], marker="s", label="High PF / non-high RI")
    ax.plot(quad_plot["min_path1"], quad_plot["nonhigh_pf_high_ri"], marker="^", label="Non-high PF / high RI")
    ax.set_xlabel("Minimum n_path1 threshold")
    ax.set_ylabel("Edge count")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "threshold_quadrant_counts.png")
    plt.close(fig)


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


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT)

    all_summary = []
    all_top = []
    all_quad = []

    for min_path1 in [3, 5, 10]:
        work, summary, top = summarize_threshold(df, min_path1)
        work.to_csv(OUT_DIR / f"pf_ri_edges_min_path1_{min_path1}.csv", index=False)
        all_summary.append(summary)
        all_top.append(top)
        quad = work["quadrant"].value_counts().rename_axis("quadrant").reset_index(name="count")
        quad["min_path1"] = min_path1
        quad["share"] = quad["count"] / len(work)
        all_quad.append(quad)

    summary_df = pd.concat(all_summary, ignore_index=True)
    top_df = pd.concat(all_top, ignore_index=True)
    quad_df = pd.concat(all_quad, ignore_index=True)
    quad_wide = quad_df.pivot_table(index="min_path1", columns="quadrant", values="count", fill_value=0).reset_index()

    summary_df.to_csv(OUT_DIR / "threshold_summary.csv", index=False)
    top_df.to_csv(OUT_DIR / "threshold_topk_overlap.csv", index=False)
    quad_df.to_csv(OUT_DIR / "threshold_quadrants_long.csv", index=False)
    quad_wide.to_csv(OUT_DIR / "threshold_quadrants_wide.csv", index=False)

    plot_outputs(summary_df, top_df, quad_wide)

    md = OUT_DIR / "threshold_rank_divergence_summary.md"
    lines = [
        "# PF-RI Threshold Rank Divergence",
        "",
        "This analysis recomputes PF and RI ranks after filtering edges by `n_path1` thresholds. Ranks are not reused from the full table.",
        "",
        "## Summary",
        "",
        markdown_table(summary_df),
        "",
        "## Top-k Overlap",
        "",
        markdown_table(top_df),
        "",
        "## Quadrants",
        "",
        markdown_table(quad_df),
        "",
        "## Figures",
        "",
        "- `threshold_correlation.png`",
        "- `threshold_top_pct_jaccard.png`",
        "- `threshold_quadrant_counts.png`",
    ]
    md.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
