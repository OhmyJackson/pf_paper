# Path Forcedness Conceptual Comparison Figures

This file contains original conceptual figures for explaining how Path Forcedness differs from related measures. These are not copied from prior publications.

## Figure 1. Conceptual Gap

```mermaid
flowchart LR
    A["Road network link analysis"] --> B["Frequency question"]
    A --> C["Removal-impact question"]
    A --> D["Rerouting-alternative question"]
    A --> E["Normal-state alternative-poverty question"]

    B --> B1["Edge betweenness"]
    B1 --> B2["Which links appear on many shortest paths?"]

    C --> C1["Delta centrality<br/>Information centrality<br/>Most vital edge<br/>Replacement path"]
    C1 --> C2["Which links cause large loss when removed?"]

    D --> D1["Jenelius redundancy importance<br/>Diversion-route studies"]
    D1 --> D2["Which links serve as useful backups after disruption?"]

    E --> E1["Path Forcedness"]
    E1 --> E2["Which links lie on shortest paths whose next-best alternatives are much costlier?"]

    classDef pf fill:#fff3c4,stroke:#b98200,stroke-width:2px,color:#111;
    classDef existing fill:#eef3f8,stroke:#6f8091,stroke-width:1px,color:#111;
    class E,E1,E2 pf;
    class B,B1,B2,C,C1,C2,D,D1,D2 existing;
```

Suggested caption:

> Conceptual position of Path Forcedness relative to related link analysis measures. Existing approaches identify frequently used links, disruption-sensitive links, or links that serve as rerouting alternatives. Path Forcedness instead identifies links exposed to shortest paths whose next-best alternatives are substantially more costly under normal network conditions.

## Figure 2. What Each Measure Attributes to an Edge

```mermaid
flowchart TB
    subgraph S1["Edge Betweenness"]
        B0["Network"]
        B1["All or sampled OD shortest paths"]
        B2["Count how often edge e appears"]
        B3["High score = frequently used shortest-path edge"]
        B0 --> B1 --> B2 --> B3
    end

    subgraph S2["Removal-Based Link Importance"]
        C0["Network G"]
        C1["Remove edge e"]
        C2["Compare performance G vs G-e"]
        C3["High score = large disruption impact"]
        C0 --> C1 --> C2 --> C3
    end

    subgraph S3["Redundancy / Rerouting Alternative"]
        D0["Disruption occurs elsewhere"]
        D1["Traffic reroutes"]
        D2["Measure use or value of edge e as backup"]
        D3["High score = useful alternative link"]
        D0 --> D1 --> D2 --> D3
    end

    subgraph S4["Path Forcedness"]
        E0["Sample OD pair s,t"]
        E1["Compute L1 shortest path and L2 second-shortest path"]
        E2["PF_st = ln(L2/L1)"]
        E3["Attribute PF_st to edges on L1"]
        E4["Aggregate by edge median"]
        E5["High score = exposure to alternative-poor shortest paths"]
        E0 --> E1 --> E2 --> E3 --> E4 --> E5
    end

    classDef pf fill:#fff3c4,stroke:#b98200,stroke-width:2px,color:#111;
    classDef existing fill:#eef3f8,stroke:#6f8091,stroke-width:1px,color:#111;
    class E0,E1,E2,E3,E4,E5 pf;
    class B0,B1,B2,B3,C0,C1,C2,C3,D0,D1,D2,D3 existing;
```

Suggested caption:

> Schematic comparison of edge attribution logic. Betweenness attributes shortest-path frequency, removal-based measures attribute performance loss after deleting an edge, and redundancy measures attribute backup value under disruption. Path Forcedness attributes an OD-level alternative-cost gap to the edges of the corresponding shortest path and aggregates those values as an edge-level exposure measure.

## Figure 3. Simple Network Illustration

```mermaid
flowchart LR
    S((s)) ---|shortest path L1| A((a))
    A ---|edge e| B((b))
    B ---|shortest path L1| T((t))
    S -. second-shortest path L2 .-> C((c))
    C -. second-shortest path L2 .-> D((d))
    D -. second-shortest path L2 .-> T

    E["PF_st = ln(L2 / L1)<br/>attributed to edges on the shortest path"]
    A --> E

    classDef shortest stroke:#1f77b4,stroke-width:3px,color:#111;
    classDef alt stroke:#ff7f0e,stroke-width:2px,stroke-dasharray: 5 5,color:#111;
    classDef note fill:#fff3c4,stroke:#b98200,stroke-width:1px,color:#111;
    class E note;
```

Suggested caption:

> Simplified illustration of Path Forcedness. For each OD pair, the cost gap between the shortest path and the second-shortest path is computed. The resulting OD-level value is then attributed to the edges on the shortest path, indicating exposure to a route-choice situation with weak alternatives.

## Recommended Use

- Use Figure 1 near the end of the Related Work section.
- Use Figure 2 in the Methods or Conceptual Framework section.
- Use Figure 3 only if reviewers may need an intuitive explanation of the attribution mechanism.

## Notes

- Avoid describing Path Forcedness as edge-specific removal sensitivity.
- Avoid claiming that high Path Forcedness means edge e itself is impossible to bypass.
- Preferred wording: "edge-level exposure to alternative-poor shortest paths."
