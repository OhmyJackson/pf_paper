#!/usr/bin/env python3
"""
Compare existing Path Forcedness (PF) edge scores with replacement-based
edge criticality (RI) on the same OD sample.

This script does not modify existing PF code or outputs. It writes separate
CSV summaries under analysis/outputs/replacement_comparison by default.
"""

from __future__ import annotations

import argparse
import math
import time
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd


PLACE_NAME = "Ilsandong-gu, Goyang-si, South Korea"


def build_drive_digraph(place_name: str) -> nx.DiGraph:
    """Build OSMnx drive graph and reduce parallel directed edges by min length."""
    G = ox.graph_from_place(place_name, network_type="drive")
    G = ox.distance.add_edge_lengths(G)

    Gu = nx.DiGraph()
    Gu.graph.update(G.graph)
    Gu.graph["crs"] = G.graph.get("crs")

    for u, v, _k, data in G.edges(keys=True, data=True):
        w = data.get("length", np.nan)
        if not np.isfinite(w):
            continue

        if Gu.has_edge(u, v):
            if w < Gu[u][v]["length"]:
                Gu[u][v].update(data)
                Gu[u][v]["length"] = w
        else:
            Gu.add_edge(u, v, **data)
            Gu[u][v]["length"] = w

    return Gu


def compute_replacement_rows(
    G: nx.DiGraph,
    df_od: pd.DataFrame,
    max_od: int | None = None,
    progress_every: int = 50,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    For each ok OD, recompute the shortest path. For each edge on that path,
    remove the edge, recompute s-t shortest distance, and calculate:

        RI_st(e) = ln(d_{G-e}(s,t) / d_G(s,t))

    Returns OD diagnostics, OD-edge replacement rows, and OD-edge PF rows
    recomputed on the same graph.
    """
    ok = df_od[df_od["status"] == "ok"].copy()
    if max_od is not None:
        ok = ok.head(max_od)

    od_diag = []
    rows = []
    pf_rows = []
    start = time.time()

    for i, row in enumerate(ok.itertuples(index=False), 1):
        s = int(row.s)
        t = int(row.t)

        try:
            gen = nx.shortest_simple_paths(G, s, t, weight="length")
            path = next(gen)
            L1 = float(nx.path_weight(G, path, "length"))
        except (nx.NetworkXNoPath, nx.NodeNotFound, StopIteration):
            od_diag.append({
                "s": s,
                "t": t,
                "status": "no_path_recomputed",
                "L1": np.nan,
                "path_len_edges": 0,
                "n_replacement_ok": 0,
                "n_replacement_no_path": 0,
            })
            continue

        if not np.isfinite(L1) or L1 <= 0 or len(path) < 2:
            od_diag.append({
                "s": s,
                "t": t,
                "status": "invalid_recomputed",
                "L1": L1,
                "path_len_edges": max(len(path) - 1, 0),
                "n_replacement_ok": 0,
                "n_replacement_no_path": 0,
            })
            continue

        n_ok = 0
        n_no_path = 0
        path_edges = list(zip(path[:-1], path[1:]))
        path2 = []
        path2_edges = []
        L2 = np.nan
        pf_od = np.nan
        path_overlap_jaccard = np.nan
        path_shared_ratio = np.nan

        try:
            path2 = next(gen)
            L2 = float(nx.path_weight(G, path2, "length"))
            if np.isfinite(L2) and L2 >= L1:
                pf_od = float(np.log(L2 / L1))
                path2_edges = list(zip(path2[:-1], path2[1:]))
                set1 = set(path_edges)
                set2 = set(path2_edges)
                path_overlap_jaccard = len(set1 & set2) / len(set1 | set2) if (set1 or set2) else np.nan
                path_shared_ratio = len(set1 & set2) / len(set1) if set1 else np.nan
                for u, v in path_edges:
                    pf_rows.append({
                        "s": s,
                        "t": t,
                        "u": int(u),
                        "v": int(v),
                        "L1": L1,
                        "L2": L2,
                        "pf_ln": pf_od,
                        "path_overlap_jaccard": path_overlap_jaccard,
                        "path_shared_ratio": path_shared_ratio,
                    })
        except StopIteration:
            pass

        for u, v in path_edges:
            if not G.has_edge(u, v):
                continue

            edge_data = G[u][v].copy()
            G.remove_edge(u, v)
            try:
                repl = float(nx.shortest_path_length(G, s, t, weight="length"))
                if np.isfinite(repl) and repl >= L1:
                    ri = float(np.log(repl / L1))
                    rows.append({
                        "s": s,
                        "t": t,
                        "u": int(u),
                        "v": int(v),
                        "L1": L1,
                        "replacement_distance": repl,
                        "ri_ln": ri,
                        "status": "ok",
                    })
                    n_ok += 1
                else:
                    rows.append({
                        "s": s,
                        "t": t,
                        "u": int(u),
                        "v": int(v),
                        "L1": L1,
                        "replacement_distance": repl,
                        "ri_ln": np.nan,
                        "status": "invalid",
                    })
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                rows.append({
                    "s": s,
                    "t": t,
                    "u": int(u),
                    "v": int(v),
                    "L1": L1,
                    "replacement_distance": np.nan,
                    "ri_ln": np.nan,
                    "status": "no_replacement_path",
                })
                n_no_path += 1
            finally:
                G.add_edge(u, v, **edge_data)

        od_diag.append({
            "s": s,
            "t": t,
            "status": "ok",
            "L1": L1,
            "L2": L2,
            "pf_ln": pf_od,
            "path_len_edges": len(path_edges),
            "path2_len_edges": max(len(path2) - 1, 0),
            "path_overlap_jaccard": path_overlap_jaccard,
            "path_shared_ratio": path_shared_ratio,
            "n_replacement_ok": n_ok,
            "n_replacement_no_path": n_no_path,
        })

        if progress_every and i % progress_every == 0:
            elapsed = time.time() - start
            print(f"processed {i}/{len(ok)} OD; rows={len(rows)}; elapsed={elapsed:.1f}s", flush=True)

    return pd.DataFrame(od_diag), pd.DataFrame(rows), pd.DataFrame(pf_rows)


def aggregate_ri(df_ri_rows: pd.DataFrame) -> pd.DataFrame:
    ok = df_ri_rows[df_ri_rows["status"] == "ok"].copy()
    grouped = ok.groupby(["u", "v"])["ri_ln"]
    out = grouped.agg(
        ri_ln_median="median",
        ri_ln_mean="mean",
        ri_ln_q75=lambda x: x.quantile(0.75),
        n_ri="count",
    ).reset_index()

    status_counts = (
        df_ri_rows
        .groupby(["u", "v", "status"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    out = out.merge(status_counts, on=["u", "v"], how="left")
    return out


def aggregate_pf_current(df_pf_rows: pd.DataFrame) -> pd.DataFrame:
    grouped = df_pf_rows.groupby(["u", "v"])
    out = grouped.agg(
        pf_current_median=("pf_ln", "median"),
        pf_current_mean=("pf_ln", "mean"),
        pf_current_q75=("pf_ln", lambda x: x.quantile(0.75)),
        path_overlap_jaccard_median=("path_overlap_jaccard", "median"),
        path_shared_ratio_median=("path_shared_ratio", "median"),
        n_pf_current=("pf_ln", "count"),
    ).reset_index()
    return out


def jaccard(a: set[tuple[int, int]], b: set[tuple[int, int]]) -> float:
    return len(a & b) / len(a | b) if (a or b) else np.nan


def compare_pf_ri(
    df_edge: pd.DataFrame,
    df_ri_edge: pd.DataFrame,
    df_pf_current_edge: pd.DataFrame | None = None,
    min_path1: int = 3,
    pf_col: str = "forcedness_ln_median",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if df_pf_current_edge is None:
        cmp_df = df_edge.copy()
        cmp_df = cmp_df[
            (cmp_df["n_path1"] >= min_path1)
            & np.isfinite(cmp_df[pf_col])
        ].copy()
    else:
        cmp_df = df_edge[["u", "v", "n_path1"]].copy()
        cmp_df = cmp_df.merge(df_pf_current_edge, on=["u", "v"], how="inner")
        cmp_df = cmp_df[
            (cmp_df["n_path1"] >= min_path1)
            & np.isfinite(cmp_df[pf_col])
        ].copy()

    cmp_df = cmp_df.merge(df_ri_edge, on=["u", "v"], how="inner")
    cmp_df = cmp_df[np.isfinite(cmp_df["ri_ln_median"])].copy()

    cmp_df["pf_rank"] = cmp_df[pf_col].rank(ascending=False, method="average")
    cmp_df["ri_rank"] = cmp_df["ri_ln_median"].rank(ascending=False, method="average")
    cmp_df["rank_diff_pf_minus_ri"] = cmp_df["pf_rank"] - cmp_df["ri_rank"]
    cmp_df["pf_pct_rank"] = cmp_df[pf_col].rank(ascending=True, pct=True)
    cmp_df["ri_pct_rank"] = cmp_df["ri_ln_median"].rank(ascending=True, pct=True)

    summary_rows = []
    summary_rows.append({"metric": "n_compared_edges", "value": float(len(cmp_df))})
    summary_rows.append({"metric": "spearman_pf_ri", "value": float(cmp_df[[pf_col, "ri_ln_median"]].corr(method="spearman").iloc[0, 1])})
    summary_rows.append({"metric": "pearson_logscore_pf_ri", "value": float(cmp_df[[pf_col, "ri_ln_median"]].corr(method="pearson").iloc[0, 1])})
    summary_rows.append({"metric": "pf_median", "value": float(cmp_df[pf_col].median())})
    summary_rows.append({"metric": "ri_median", "value": float(cmp_df["ri_ln_median"].median())})

    top_rows = []
    n = len(cmp_df)
    for pct in [0.05, 0.10, 0.15, 0.20]:
        k = max(1, int(math.ceil(n * pct)))
        pf_top = set(cmp_df.sort_values(pf_col, ascending=False).head(k)[["u", "v"]].apply(tuple, axis=1))
        ri_top = set(cmp_df.sort_values("ri_ln_median", ascending=False).head(k)[["u", "v"]].apply(tuple, axis=1))
        top_rows.append({
            "top_definition": f"top_{int(pct * 100)}pct",
            "k": k,
            "intersection": len(pf_top & ri_top),
            "overlap_ratio": len(pf_top & ri_top) / k,
            "jaccard": jaccard(pf_top, ri_top),
        })

    for k in [20, 50, 100, 200]:
        if k > n:
            continue
        pf_top = set(cmp_df.sort_values(pf_col, ascending=False).head(k)[["u", "v"]].apply(tuple, axis=1))
        ri_top = set(cmp_df.sort_values("ri_ln_median", ascending=False).head(k)[["u", "v"]].apply(tuple, axis=1))
        top_rows.append({
            "top_definition": f"top_{k}",
            "k": k,
            "intersection": len(pf_top & ri_top),
            "overlap_ratio": len(pf_top & ri_top) / k,
            "jaccard": jaccard(pf_top, ri_top),
        })

    high_pf = cmp_df["pf_pct_rank"] >= 0.90
    high_ri = cmp_df["ri_pct_rank"] >= 0.90
    cmp_df["quadrant"] = np.select(
        [high_pf & high_ri, high_pf & ~high_ri, ~high_pf & high_ri],
        ["high_pf_high_ri", "high_pf_nonhigh_ri", "nonhigh_pf_high_ri"],
        default="other",
    )
    quad = cmp_df["quadrant"].value_counts().rename_axis("quadrant").reset_index(name="count")

    return cmp_df, pd.DataFrame(summary_rows), pd.concat([pd.DataFrame(top_rows), quad], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", default=".")
    parser.add_argument("--place", default=PLACE_NAME)
    parser.add_argument("--max-od", type=int, default=None, help="Optional pilot limit over ok OD rows.")
    parser.add_argument("--min-path1", type=int, default=3)
    parser.add_argument("--progress-every", type=int, default=50)
    args = parser.parse_args()

    base = Path(args.base_dir).resolve()
    out_dir = base / "analysis" / "outputs" / "replacement_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_od = pd.read_csv(base / "outputs" / "od_table.csv")
    df_edge = pd.read_csv(base / "outputs" / "edge_table.csv")

    print("Building graph...", flush=True)
    G = build_drive_digraph(args.place)
    print(f"Graph: {len(G.nodes)} nodes, {len(G.edges)} edges", flush=True)

    print("Computing replacement rows...", flush=True)
    od_diag, ri_rows, pf_current_rows = compute_replacement_rows(
        G,
        df_od,
        max_od=args.max_od,
        progress_every=args.progress_every,
    )

    suffix = f"pilot_{args.max_od}" if args.max_od else "full"
    od_diag_path = out_dir / f"replacement_od_diagnostics_{suffix}.csv"
    ri_rows_path = out_dir / f"replacement_od_edge_rows_{suffix}.csv"
    pf_current_rows_path = out_dir / f"pf_current_od_edge_rows_{suffix}.csv"
    pf_current_edge_path = out_dir / f"pf_current_edge_scores_{suffix}.csv"
    ri_edge_path = out_dir / f"replacement_edge_scores_{suffix}.csv"
    cmp_path = out_dir / f"pf_existing_vs_replacement_edge_comparison_{suffix}.csv"
    summary_path = out_dir / f"pf_existing_vs_replacement_summary_{suffix}.csv"
    overlap_path = out_dir / f"pf_existing_vs_replacement_overlap_quadrants_{suffix}.csv"
    cmp_current_path = out_dir / f"pf_current_vs_replacement_edge_comparison_{suffix}.csv"
    summary_current_path = out_dir / f"pf_current_vs_replacement_summary_{suffix}.csv"
    overlap_current_path = out_dir / f"pf_current_vs_replacement_overlap_quadrants_{suffix}.csv"

    od_diag.to_csv(od_diag_path, index=False, encoding="utf-8-sig")
    ri_rows.to_csv(ri_rows_path, index=False, encoding="utf-8-sig")
    pf_current_rows.to_csv(pf_current_rows_path, index=False, encoding="utf-8-sig")

    ri_edge = aggregate_ri(ri_rows)
    ri_edge.to_csv(ri_edge_path, index=False, encoding="utf-8-sig")

    pf_current_edge = aggregate_pf_current(pf_current_rows)
    pf_current_edge.to_csv(pf_current_edge_path, index=False, encoding="utf-8-sig")

    cmp_df, summary, overlap_quad = compare_pf_ri(df_edge, ri_edge, min_path1=args.min_path1)
    cmp_df.to_csv(cmp_path, index=False, encoding="utf-8-sig")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    overlap_quad.to_csv(overlap_path, index=False, encoding="utf-8-sig")

    cmp_current, summary_current, overlap_current = compare_pf_ri(
        df_edge,
        ri_edge,
        df_pf_current_edge=pf_current_edge,
        min_path1=args.min_path1,
        pf_col="pf_current_median",
    )
    cmp_current.to_csv(cmp_current_path, index=False, encoding="utf-8-sig")
    summary_current.to_csv(summary_current_path, index=False, encoding="utf-8-sig")
    overlap_current.to_csv(overlap_current_path, index=False, encoding="utf-8-sig")

    print("\nSaved outputs:")
    for p in [
        od_diag_path,
        ri_rows_path,
        pf_current_rows_path,
        ri_edge_path,
        pf_current_edge_path,
        cmp_path,
        summary_path,
        overlap_path,
        cmp_current_path,
        summary_current_path,
        overlap_current_path,
    ]:
        print(f"- {p}")

    print("\nExisting PF vs RI summary:")
    print(summary.to_string(index=False))
    print("\nExisting PF vs RI overlap/quadrants:")
    print(overlap_quad.to_string(index=False))
    print("\nCurrent-graph PF vs RI summary:")
    print(summary_current.to_string(index=False))
    print("\nCurrent-graph PF vs RI overlap/quadrants:")
    print(overlap_current.to_string(index=False))


if __name__ == "__main__":
    main()
