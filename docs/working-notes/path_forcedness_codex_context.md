# Path Forcedness 논문 작업 컨텍스트

## 1. 현재 작업 목적

이 파일은 Path Forcedness 논문 작업을 Codex에서 이어가기 위한 컨텍스트 요약이다.

현재 단계는 참고문헌과 개념적 위치를 정리하는 과정이며, 특히 다음 비교를 명확히 하는 데 초점을 두고 있다.

- Path Forcedness vs. Betweenness
- Path Forcedness vs. Delta Centrality / Information Centrality
- Path Forcedness vs. Jenelius (2010)의 Redundancy Importance
- Node-level centrality 전통과 Edge-level Path Forcedness의 차이

## 2. Path Forcedness의 현재 정의

OD-level Path Forcedness:

\[
PF_{st} = \ln\left(\frac{L_2(s,t)}{L_1(s,t)}\right)
\]

- \(L_1(s,t)\): OD 쌍 \((s,t)\)의 shortest path cost
- \(L_2(s,t)\): OD 쌍 \((s,t)\)의 second-shortest path cost

해석:

- 값이 작으면 대체경로 비용이 최단경로와 유사함
- 값이 크면 최단경로 대체 비용이 큼
- disruption 이후 손실이 아니라 정상 상태에서의 구조적 대체 가능성 붕괴를 측정

second-shortest path가 없는 경우:

- forcedness 극단값으로 처리하지 않음
- 별도 `no_alt` 상태로 기록
- 필요하면 `n_no_alt`, `no_alt_ratio` 등 보고 변수로만 사용

분석 도메인:

- shortest path 존재
- second-shortest path 존재

## 3. Edge-level 집계

Path Forcedness의 최종 분석 단위는 edge이다.

\[
PF(e)=\operatorname{median}\{PF_{st}: e \in P_1(s,t)\}
\]

- \(P_1(s,t)\): OD 쌍 \((s,t)\)의 shortest path
- \(PF(e)\): edge \(e\)의 Path Forcedness

해석:

- 해당 edge가 포함된 shortest paths가 전반적으로 얼마나 대체되기 어려운지를 나타냄
- 구조적 강제성은 node보다 edge에 더 직접적으로 귀속됨

## 4. Betweenness와의 비교

Freeman의 betweenness는 원래 social network에서 point/node centrality로 정식화되었다.

Path Forcedness와 비교할 때는 node betweenness가 아니라 edge betweenness를 사용한다.

\[
C_B(e)=\sum_{s\neq t}\frac{\sigma_{st}(e)}{\sigma_{st}}
\]

- \(\sigma_{st}\): \(s,t\) 사이 shortest paths 수
- \(\sigma_{st}(e)\): 그중 edge \(e\)를 포함하는 shortest paths 수

핵심 구분:

- Edge Betweenness: 이 edge가 얼마나 많은 shortest path에 포함되는가?
- Edge-level Path Forcedness: 이 edge가 포함된 shortest path들이 얼마나 대체되기 어려운가?

중요한 주의:

두 지표는 모두 edge-level로 정렬할 수 있지만 측정 단위와 의미가 다르므로 raw value의 직접적인 수치 비교는 불가능하다.

- Edge betweenness: counting/frequency-based metric
- Path Forcedness: continuous cost-ratio-based metric

따라서 비교는 동일 네트워크와 동일 OD sampling frame 안에서 수행한다.

- edge ranking
- top-k overlap
- Jaccard index
- spatial distribution
- high betweenness edge와 high forcedness edge의 일치 여부

현재는 Spearman correlation보다 Top-k Jaccard overlap을 주요 비교 방식으로 사용한다.

논문용 문장:

> Because edge betweenness and edge-level Path Forcedness are defined on different measurement scales, their raw values are not directly comparable. The comparison is therefore restricted to the same network and OD sampling frame, focusing on relative rankings, spatial distributions, and top-k overlap rather than numerical magnitude.

## 5. Freeman 논문 해석

### 5.1 Geodesic

Freeman (1977)에서 geodesic은 graph-theoretic shortest path를 의미한다.

- path length는 포함된 edge 수
- geodesic은 edge 수가 가장 작은 path
- 동일 길이 shortest path가 여러 개 존재할 수 있음

도로망에서는 distance, travel time, generalized cost 기반 weighted shortest path로 확장해 해석한다.

### 5.2 Potential betweenness

\[
\frac{g_{ij}(p_k)}{g_{ij}}
\]

- \(g_{ij}\): \(i,j\) 사이 geodesic 수
- \(g_{ij}(p_k)\): 그중 \(p_k\)를 포함하는 geodesic 수

social network에서는 multiple geodesics가 존재할 수 있어 확률적 해석이 자연스럽다.

weighted road network에서는 unique shortest path가 많은 경우가 있어 \(g_{ij}=1\)인 OD가 많을 수 있다.

따라서 도로망에서 betweenness는 확률적 분배보다 shortest path 포함 빈도에 가까워질 수 있다.

### 5.3 Overall centrality

Freeman의 overall centrality of a point는 오늘날의 raw betweenness score에 가깝다.

\[
C_B(p_k)=\sum_{i<j}\frac{g_{ij}(p_k)}{g_{ij}}
\]

네트워크 크기에 따라 최대값이 달라지므로 서로 다른 네트워크 간 raw score의 직접 비교는 부적절하다.

### 5.4 Relative centrality

\[
\max C_B(v)=\frac{(n-1)(n-2)}{2}
\]

\[
C'_B(v)=\frac{2C_B(v)}{(n-1)(n-2)}
\]

### 5.5 Graph centrality / graph centralization

Freeman (1977)의 graph centrality는 node-level relative centrality와 다른 개념이다.

현대 용어로는 graph centralization에 가깝다.

Freeman (1979) 이후 다음이 더 명확히 구분되었다.

- point centrality
- graph centralization

## 6. Node 중심 연구가 많은 이유

1. centrality 개념이 social network의 actor 중심 문제에서 출발
2. node는 사람, 조직, 기관 등 직접적 행위자를 나타냄
3. edge는 관계로 간주되어 독립 분석단위로 덜 주목받음
4. 도시공학에서도 중심지, 허브, 교차로, 역 등 장소 중심 해석이 강했음
5. degree, closeness, betweenness, eigenvector centrality 등이 node-level로 먼저 정식화됨

하지만 도로 인프라의 병목, 취약성, 우회 불가능성, 링크 제거 영향은 edge-level 분석이 더 직접적일 수 있다.

Path Forcedness의 질문은 특정 교차로의 중심성이 아니라 특정 링크를 포함한 경로의 대체 가능성 붕괴이므로 edge-level이 적절하다.

## 7. Jenelius (2010) 관련 구분

### 7.1 Delta centrality / Information centrality

기본적으로 제거 기반 중요도이다.

\[
\Delta C(e)=C(G)-C(G-e)
\]

또는 손실 관점:

\[
I(e)=F(G-e)-F(G)
\]

핵심 질문:

> 이 링크가 제거되면 네트워크 성능이 얼마나 나빠지는가?

특징:

- 특정 링크 제거
- 제거 전후 network performance 비교
- travel cost, accessibility, efficiency, total delay 등의 변화 평가
- impact-based 또는 outcome-based link importance

Path Forcedness와의 차이:

- Delta/information centrality는 링크 제거 후 결과를 본다.
- Path Forcedness는 링크를 제거하지 않고 정상 상태의 대안경로 비용 격차를 본다.

### 7.2 Jenelius의 Redundancy Importance

핵심 질문:

> 다른 링크가 끊겼을 때 이 링크가 얼마나 중요한 rerouting alternative가 되는가?

구분:

- Flow-based redundancy importance: disruption 이후 해당 링크로 새롭게 reroute되는 flow
- Impact-based redundancy importance: 해당 링크가 존재함으로써 피할 수 있는 추가 피해

Path Forcedness와의 차이:

- Jenelius는 disruption 이후의 rerouting alternative를 본다.
- Path Forcedness는 disruption scenario 없이 정상 상태에서 대안경로의 구조적 약함을 본다.
- Jenelius에서 중요한 edge는 backup으로 사용되는 링크이다.
- Path Forcedness에서 높은 값을 갖는 edge는 backup이 약한 shortest path에 포함된 링크이다.

핵심 비교:

- Delta / information centrality: 이 링크가 없어지면 얼마나 피해가 큰가?
- Jenelius redundancy importance: 다른 링크가 없어졌을 때 이 링크가 얼마나 유용한 우회 대안인가?
- Path Forcedness: 현재 네트워크 구조에서 이 edge가 포함된 shortest path는 얼마나 대체되기 어려운가?

논문용 문장:

> Delta centrality and information centrality evaluate link importance by measuring the change in network performance after a link is removed. Jenelius (2010), by contrast, shifts the focus from the disrupted link itself to links that serve as rerouting alternatives under disruption scenarios. Path Forcedness differs from both approaches: it does not simulate link removal or post-disruption rerouting, but measures the structural cost gap between the shortest and second-shortest paths under normal network conditions.

추가 문장:

> While Jenelius (2010) conceptualizes links as backup alternatives during disruptions, Path Forcedness measures whether such alternatives are structurally weak before any disruption is imposed. Thus, a redundancy-important link in Jenelius’ sense is a link that may absorb rerouted flow, whereas a high-forcedness edge is one that lies on shortest paths for which the next-best alternative is substantially more costly.

짧은 요약:

- Jenelius: 우회로로서 중요한 링크
- Path Forcedness: 우회가 어려운 경로에 속한 링크

## 8. Disconnected graph 처리

수학적으로 disconnected graph도 하나의 graph일 수 있다.

하지만 path-based metric은 mutually reachable nodes 사이에서만 의미가 있다.

Path Forcedness는 shortest path와 second-shortest path가 모두 존재해야 정의할 수 있다.

따라서 disconnected component 사이 OD는 분석 대상이 아니다.

논문용 문장:

> Although disconnected components can be represented within a single graph in formal graph theory, path-based structural measures are only meaningful among mutually reachable nodes. Therefore, this study restricts the analytical domain to OD pairs for which both the shortest and second-shortest paths are defined.

## 9. 현재 참고문헌 축

### Betweenness / Centrality

- Freeman (1977), A Set of Measures of Centrality Based on Betweenness
- Freeman (1979), Centrality in Social Networks: Conceptual Clarification
- Brandes (2001), A Faster Algorithm for Betweenness Centrality
- Brandes (2008), On Variants of Shortest-Path Betweenness Centrality and their Generic Computation
- Crucitti, Latora, Porta (2006), Centrality in Networks of Urban Streets

### Alternative Route / Redundancy

- Jenelius (2010), Links as Rerouting Alternatives during Road Network Disruptions
- Xu et al. (2018), Transportation Network Redundancy: Complementary Measures and Computational Methods
- Wang et al. (2025), Assessing Transportation Network Redundancy by Integrating Route Diversity and Spare Capacity

### Vulnerability / Robustness

- Scott et al. (2006), Network Robustness Index
- Sullivan et al. (2010), Identifying Critical Road Segments and Measuring System-Wide Robustness
- Jenelius & Mattsson (2012), Road Network Vulnerability Analysis of Area-Covering Disruptions
- Mattsson & Jenelius (2015), Vulnerability and Resilience of Transport Systems

### K-shortest path

- Yen (1971), Finding the K Shortest Loopless Paths in a Network
- Chen (2020), Efficient Algorithm for Finding K Shortest Paths Based on Re-optimization

## 10. 다음 작업

1. Freeman (1977), Freeman (1979), Brandes (2001)의 용어 대응표 작성
2. Jenelius (2010) 원문에서 delta centrality, information centrality, flow-based redundancy, impact-based redundancy의 정확한 수식 확인
3. Path Forcedness와 각 지표의 비교표 작성
4. Related Work 문단 초안 작성
5. Methods에서 edge-level aggregation과 분석 domain 문장 확정
6. 동일 OD sampling frame 기반 edge betweenness 계산 방식 점검
7. Top-k Jaccard overlap 계산 및 시각화 코드 정리
8. no_alt 변수의 Method / Discussion 배치 여부 결정

## 11. Codex 작업 시 주의사항

- 기존 코드를 자동 수정하지 말 것
- 수정 전 사용자의 코드 구조를 먼저 확인할 것
- Path Forcedness의 최종 분석 단위는 edge임
- 비교 대상은 node betweenness가 아니라 edge betweenness임
- 두 지표의 raw value 직접 비교는 하지 않음
- 동일 네트워크, 동일 OD sampling frame 안에서 ranking, top-k overlap, spatial distribution을 비교할 것
- Spearman correlation은 현재 주요 비교지표에서 제외
- no_alt는 forcedness 극단값으로 대체하지 않음
- Results와 Discussion의 역할을 분리할 것
- 과도한 방어적 문장이나 novelty 과장은 피할 것
