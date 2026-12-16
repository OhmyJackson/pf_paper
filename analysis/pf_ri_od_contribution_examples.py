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
OUT_DIR = BASE / "od_contribution_examples"

REPRESENTATIVE_EDGES = [
    {
        "case_id": "high_pf_nonhigh_ri_main",
        "label": "High PF / non-high RI",
        "u": 4682797810,
        "v": 3966737350,
        "representative_s": 4682797812,
        "representative_t": 9259996674,
    },
    {
        "case_id": "high_pf_nonhigh_ri_robust",
        "label": "High PF / non-high RI (robust)",
        "u": 11368342960,
        "v": 4712721521,
        "representative_s": 11368370607,
        "representative_t": 4651169938,
    },
    {
        "case_id": "nonhigh_pf_high_ri_main",
        "label": "Non-high PF / high RI",
        "u": 8900434807,
        "v": 9966099863,
        "representative_s": 10738344102,
        "representative_t": 8086956184,
    },
    {
        "case_id": "high_pf_high_ri_main",
        "label": "High PF / high RI",
        "u": 10913605003,
        "v": 10913604986,
        "representative_s": 5172386601,
        "representative_t": 10913604986,
    },
]


def markdown_table(df: pd.DataFrame) -> str:
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].map(lambda x: "" if pd.isna(x) else f"{x:.6f}")
        else:
            out[col] = out[col].map(lambda x: "" if pd.isna(x) else str(x))
    header = "| " + " | ".join(out.columns) + " |"
    sep = "| " + " | ".join("---" for _ in out.columns) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in out.astype(str).to_numpy()]
    return "\n".join([header, sep, *rows])


def edge_rows(joined: pd.DataFrame, u: int, v: int) -> pd.DataFrame:
    return joined[(joined["u"] == u) & (joined["v"] == v)].copy()


def summarize_case(rows: pd.DataFrame, meta: dict) -> dict:
    rows = rows.copy()
    rows["ri_minus_pf"] = rows["ri_ln"] - rows["pf_ln"]
    rows["ri_over_pf"] = np.where(rows["pf_ln"] > 0, rows["ri_ln"] / rows["pf_ln"], np.nan)
    rep = rows[(rows["s"] == meta["representative_s"]) & (rows["t"] == meta["representative_t"])]

    return {
        "case_id": meta["case_id"],
        "label": meta["label"],
        "edge": f"({meta['u']}, {meta['v']})",
        "n_od": len(rows),
        "pf_median": rows["pf_ln"].median(),
        "pf_mean": rows["pf_ln"].mean(),
        "pf_q25": rows["pf_ln"].quantile(0.25),
        "pf_q75": rows["pf_ln"].quantile(0.75),
        "ri_median": rows["ri_ln"].median(),
        "ri_mean": rows["ri_ln"].mean(),
        "ri_q25": rows["ri_ln"].quantile(0.25),
        "ri_q75": rows["ri_ln"].quantile(0.75),
        "median_ri_minus_pf": rows["ri_minus_pf"].median(),
        "share_ri_gt_pf": (rows["ri_ln"] > rows["pf_ln"]).mean(),
        "share_ri_eq_pf_tol": np.isclose(rows["ri_ln"], rows["pf_ln"], atol=1e-9).mean(),
        "p1_p2_shared_median": rows["path_shared_ratio"].median(),
        "rep_od_pf": rep["pf_ln"].iloc[0] if len(rep) else np.nan,
        "rep_od_ri": rep["ri_ln"].iloc[0] if len(rep) else np.nan,
    }


def plot_case(rows: pd.DataFrame, meta: dict, summary: dict) -> None:
    rows = rows.sort_values("pf_ln").reset_index(drop=True)
    x = np.arange(1, len(rows) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), dpi=180)

    ax = axes[0]
    ax.scatter(x, rows["pf_ln"], s=32, label="OD PF", color="#1f77b4", alpha=0.8)
    ax.scatter(x, rows["ri_ln"], s=32, label="OD-edge RI", color="#d62728", alpha=0.75)
    ax.axhline(summary["pf_median"], color="#1f77b4", linestyle="--", linewidth=1)
    ax.axhline(summary["ri_median"], color="#d62728", linestyle="--", linewidth=1)
    ax.set_xlabel("ODs using the edge (sorted by PF)")
    ax.set_ylabel("log score")
    ax.set_title("OD-level contributions")
    ax.grid(True, alpha=0.25)
    ax.legend()

    ax = axes[1]
    data = [rows["pf_ln"].to_numpy(), rows["ri_ln"].to_numpy()]
    parts = ax.violinplot(data, showmeans=False, showmedians=True, widths=0.7)
    for body, color in zip(parts["bodies"], ["#1f77b4", "#d62728"]):
        body.set_facecolor(color)
        body.set_alpha(0.35)
    ax.scatter(np.random.default_rng(7).normal(1, 0.035, len(rows)), rows["pf_ln"], s=24, color="#1f77b4", alpha=0.7)
    ax.scatter(np.random.default_rng(11).normal(2, 0.035, len(rows)), rows["ri_ln"], s=24, color="#d62728", alpha=0.7)
    ax.set_xticks([1, 2], ["PF", "RI"])
    ax.set_ylabel("log score")
    ax.set_title("Distribution")
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        f"{meta['label']} | edge=({meta['u']}, {meta['v']}) | n_OD={len(rows)}",
        y=1.02,
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{meta['case_id']}_od_contribution.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pf = pd.read_csv(BASE / "pf_current_od_edge_rows_full.csv")
    ri = pd.read_csv(BASE / "replacement_od_edge_rows_full.csv")
    cmp_df = pd.read_csv(BASE / "pf_current_vs_replacement_edge_comparison_full.csv")

    joined = pf.merge(
        ri[["s", "t", "u", "v", "replacement_distance", "ri_ln", "status"]],
        on=["s", "t", "u", "v"],
        how="inner",
    )
    joined = joined[np.isfinite(joined["pf_ln"]) & np.isfinite(joined["ri_ln"])].copy()

    all_rows = []
    summaries = []
    for meta in REPRESENTATIVE_EDGES:
        rows = edge_rows(joined, meta["u"], meta["v"])
        edge_rank = cmp_df[(cmp_df["u"] == meta["u"]) & (cmp_df["v"] == meta["v"])]
        if len(edge_rank):
            for col in ["pf_rank", "ri_rank", "pf_pct_rank", "ri_pct_rank", "quadrant"]:
                meta[col] = edge_rank[col].iloc[0]
        rows.insert(0, "case_id", meta["case_id"])
        rows.insert(1, "case_label", meta["label"])
        rows["is_representative_od"] = (rows["s"] == meta["representative_s"]) & (rows["t"] == meta["representative_t"])
        rows["ri_minus_pf"] = rows["ri_ln"] - rows["pf_ln"]
        all_rows.append(rows)

        summary = summarize_case(rows, meta)
        for col in ["pf_rank", "ri_rank", "pf_pct_rank", "ri_pct_rank", "quadrant"]:
            summary[col] = meta.get(col, np.nan)
        summaries.append(summary)
        plot_case(rows, meta, summary)

    all_rows_df = pd.concat(all_rows, ignore_index=True)
    summary_df = pd.DataFrame(summaries)

    all_rows_df.to_csv(OUT_DIR / "representative_edge_od_contributions.csv", index=False)
    summary_df.to_csv(OUT_DIR / "representative_edge_od_contribution_summary.csv", index=False)

    lines = [
        "# Representative Edge OD-Level Contributions",
        "",
        "This analysis inspects the OD-level PF and OD-edge RI values that compose each representative edge-level median.",
        "",
        "## Summary",
        "",
        markdown_table(summary_df),
        "",
        "## Interpretation Guide",
        "",
        "- `n_od`: number of OD-edge observations available for the focal edge.",
        "- `pf_median` and `ri_median`: medians of the OD-level contributions for that edge.",
        "- `share_ri_gt_pf`: share of OD-edge observations where RI is larger than PF.",
        "- `share_ri_eq_pf_tol`: share of observations where RI and PF are equal within numerical tolerance.",
        "- `p1_p2_shared_median`: median P1-P2 shared edge ratio for ODs using the edge.",
        "",
        "## Figures",
        "",
    ]
    for meta in REPRESENTATIVE_EDGES:
        lines.append(f"- `{meta['case_id']}_od_contribution.png`")
    (OUT_DIR / "representative_edge_od_contributions.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
