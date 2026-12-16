# Schematic Network Comparison for Path Forcedness

Figure file:

- `pf_schematic_network_comparison.svg`

## Purpose

This figure is a conceptual illustration, not an empirical map. It uses the same simplified network to show how related link measures ask different questions.

## Caption Draft

Schematic comparison of link-level concepts on the same simplified network. Edge betweenness highlights links that frequently appear on shortest paths. Removal-impact measures highlight links whose deletion produces large performance or distance losses. Rerouting and redundancy measures highlight links that become useful alternatives after disruptions elsewhere. Path Forcedness instead attributes the OD-level cost gap between the shortest and second-shortest paths to the edges on the shortest path, identifying links exposed to shortest paths with weak cost-competitive alternatives.

## Korean Explanation

이 그림은 실제 분석 결과가 아니라 개념 설명용 가상 네트워크이다. 같은 네트워크를 두고 기존 지표와 Path Forcedness가 서로 다른 질문을 한다는 점을 보여준다.

- Betweenness: 이 링크가 얼마나 많은 shortest path에 포함되는가?
- Removal-impact metrics: 이 링크를 제거하면 네트워크 또는 OD 비용이 얼마나 나빠지는가?
- Rerouting / redundancy: 다른 곳에서 disruption이 발생했을 때 이 링크가 얼마나 유용한 우회로가 되는가?
- Path Forcedness: 이 링크가 second-shortest path가 훨씬 비싼 shortest path들에 얼마나 노출되어 있는가?

## Important Wording

Use:

> edge-level exposure to alternative-poor shortest paths

Avoid:

> edge-specific removal sensitivity

> unavoidable edge

> irreplaceable link

## Where to Use

This figure is best placed in the conceptual framework or at the end of the related work section, before the formal definition of Path Forcedness.
