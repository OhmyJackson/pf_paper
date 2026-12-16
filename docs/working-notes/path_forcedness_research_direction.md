# Path Forcedness 연구 방향성 정리

## 1. 현재 판단

현재 Path Forcedness 연구는 폐기하거나 전면적으로 주제를 바꿀 필요는 없다. 다만 개념의 중심을 다음처럼 수정해야 한다.

기존에 위험했던 방향:

- edge forcedness
- edge 자체의 회피 불가능성
- 대체경로가 없는 critical edge
- 링크 제거 시 피해가 큰 edge

수정해야 할 방향:

- edge-level exposure to alternative-poor shortest paths
- normal-state structural route-choice constraint
- shortest-path edge exposure to weak route alternatives
- 대안경로가 빈약한 최단경로에 대한 edge 노출도

즉 Path Forcedness의 핵심은 "이 edge를 제거하면 얼마나 피해가 큰가"가 아니라, "이 edge가 포함된 최단경로들이 비용경쟁력 있는 대안을 얼마나 갖지 못하는가"이다.

## 2. 안전한 핵심 정의

OD-level Path Forcedness는 다음처럼 정의한다.

\[
PF_{st}=\ln\left(\frac{L_2(s,t)}{L_1(s,t)}\right)
\]

- \(L_1(s,t)\): OD 쌍 \((s,t)\)의 shortest path cost
- \(L_2(s,t)\): OD 쌍 \((s,t)\)의 second-shortest path cost

Edge-level 값은 OD-level forcedness를 shortest path를 구성하는 edge에 귀속한 뒤 median으로 집계한다.

\[
PF(e)=\operatorname{median}\{PF_{st}:e\in P_1(s,t)\}
\]

- \(P_1(s,t)\): OD 쌍 \((s,t)\)의 shortest path
- \(PF(e)\): 해당 edge가 포함된 shortest paths의 alternative-cost gap을 집계한 값

논문에서 가장 안전한 한 문장 정의:

> Path Forcedness is an edge-level exposure measure indicating the extent to which an edge lies on shortest paths that lack cost-competitive alternatives.

한국어 해석:

> Path Forcedness는 특정 edge가 비용경쟁력 있는 대안경로가 부족한 최단경로들에 얼마나 노출되어 있는지를 나타내는 edge-level exposure measure이다.

## 3. novelty의 위치

Path Forcedness의 차별성은 \(L_2/L_1\)이라는 비율 하나에 두면 위험하다. 대안경로 길이비, detour ratio, replacement path, redundancy, vulnerability 계열 연구들이 이미 많기 때문이다.

차별성은 다음 파이프라인의 결합에 두는 것이 안전하다.

\[
\text{OD-level alternative-cost gap}
\rightarrow
\text{shortest-path edge attribution}
\rightarrow
\text{robust edge aggregation}
\rightarrow
\text{network-wide edge diagnosis}
\]

업데이트된 핵심 관점:

> PF의 독립성은 raw score의 절대값 차이가 아니라, 동일한 네트워크와 동일한 OD 조건에서 RI와 다른 edge ranking을 생성한다는 데 있다.

즉 논문에서 검증해야 할 것은 다음이다.

\[
\operatorname{Rank}_{PF}(e)
\neq
\operatorname{Rank}_{RI}(e)
\]

PF와 replacement-based RI는 모두 절대값 자체보다 네트워크 내부의 상대적 순위, top-k edge 식별, 공간적 우선순위 도출에 더 자주 사용된다. 따라서 두 지표의 차별성은 "PF raw score가 RI raw score보다 큰가"가 아니라, "동일 edge가 PF와 RI에서 서로 다른 우선순위를 갖는가"로 제시해야 한다.

특히 PF와 RI는 같은 replacement-path 정보를 공유하는 방식으로도 설명할 수 있다.

\[
PF_{st}
=
\min_{e'\in P_1(s,t)}
RI_{st}(e')
\]

\[
PF(e)
=
\operatorname{median}_{(s,t):e\in P_1(s,t)}PF_{st}
\]

반면 replacement-based RI는 다음처럼 focal edge의 값을 직접 집계한다.

\[
RI(e)
=
\operatorname{median}_{(s,t):e\in P_1(s,t)}RI_{st}(e)
\]

따라서 더 정확한 차별성은 다음과 같다.

- PF: OD-first aggregation 후 shortest-path edge attribution
- RI: edge-first replacement penalty aggregation

이 aggregation order의 차이가 서로 다른 edge ranking과 top-k 우선순위를 만드는지가 논문의 실증적 중심이 되어야 한다.

현재까지 검토한 범위에서는 아래 세 조건을 모두 동시에 만족하는 기존 연구는 확인되지 않았다.

1. 일반 OD별로 \(L_2/L_1\) 또는 이에 준하는 상대 비용 격차를 계산
2. 그 OD-level 값을 shortest path를 구성하는 edge들에 귀속
3. 여러 OD 값을 edge별로 집계하여 network-wide edge ranking 생성

다만 이는 "기존 연구가 없다"는 확정이 아니라, "현재까지 확인한 관련 문헌에서는 동일한 3단계 파이프라인이 확인되지 않았다"는 신중한 표현으로 써야 한다.

## 4. 기존 연구와의 관계

### 4.1 Betweenness

Betweenness는 edge가 얼마나 많은 shortest path에 포함되는지를 측정한다.

Path Forcedness는 edge가 포함된 shortest path들이 얼마나 대체되기 어려운지를 측정한다.

따라서 두 지표는 모두 edge-level ranking을 만들 수 있지만 의미가 다르다.

- Edge betweenness: shortest path 포함 빈도
- Path Forcedness: alternative-poor shortest path에 대한 노출도

비교 방식:

- raw value 직접 비교 금지
- 동일 네트워크와 동일 OD sampling frame에서 비교
- ranking, top-k overlap, Jaccard index, spatial distribution 중심 비교

현재 코드 결과에서 forcedness top-200과 sampled betweenness top-200의 overlap이 0으로 나타난 점은 논문 메시지로 유망하다. 다만 seed, \(k\), \(n_{path1}\) 필터에 대한 민감도 분석이 필요하다.

### 4.2 Delta centrality / Information centrality

Delta centrality와 information centrality는 기본적으로 제거 기반 중요도이다.

\[
\Delta C(e)=C(G)-C(G-e)
\]

또는

\[
I(e)=F(G-e)-F(G)
\]

핵심 질문:

> 이 링크가 제거되면 네트워크 성능이 얼마나 나빠지는가?

Path Forcedness와의 차이:

- Delta / information centrality는 link removal 이후 결과를 본다.
- Path Forcedness는 link removal 없이 정상 상태에서 shortest path와 second-shortest path 사이의 구조적 비용 격차를 본다.

논문에서는 Path Forcedness를 removal-based outcome metric으로 설명하면 안 된다.

### 4.3 Jenelius (2010)의 redundancy importance

Jenelius의 redundancy importance는 disruption 이후 다른 링크가 끊겼을 때 특정 링크가 rerouting alternative로 얼마나 중요한지를 본다.

핵심 질문:

> 다른 링크가 끊겼을 때 이 링크가 얼마나 유용한 우회 대안인가?

Path Forcedness와의 차이:

- Jenelius: 우회로로서 중요한 링크
- Path Forcedness: 우회가 어려운 최단경로에 포함된 링크

논문용 구분:

> While Jenelius (2010) conceptualizes links as backup alternatives during disruptions, Path Forcedness measures whether such alternatives are structurally weak before any disruption is imposed.

### 4.4 Redzuan et al. (2022)

Redzuan et al.은 disrupted road segment의 양 끝점을 연결하는 diversion routes를 평가한다.

차이:

- 일반 OD가 아니라 disrupted edge의 양 끝점이 OD이다.
- disruption scenario가 전제된다.
- 계산값은 해당 disrupted edge에 귀속된다.
- 일반 OD-level 값을 shortest-path edge 전체에 귀속하지 않는다.

중복 위험은 중간이다. Related Work에는 포함하되, Path Forcedness와는 분석 출발점과 귀속 방식이 다르다고 정리한다.

### 4.5 Navigational Mobility Index

NMI는 shortest, second-shortest, 후속 대안경로와 경로 중복 정도를 이용해 OD, node, area 수준의 mobility를 평가한다.

차이:

- 대안경로의 비용경쟁력은 일부 반영한다.
- 그러나 OD 값을 shortest-path edge에 귀속하지 않는다.
- edge-level median aggregation 또는 network-wide edge ranking이 아니다.

중복 위험은 중간 이하이다.

### 4.6 Path Ensembles

Path ensembles 계열은 여러 \(k\)-shortest paths 또는 efficient paths에서 node와 edge가 얼마나 자주 등장하는지 반영한다.

차이:

- \(L_2/L_1\) 비용 격차를 forcedness로 정의하지 않는다.
- OD-level alternative-cost gap을 shortest-path edge에 귀속하지 않는다.
- alternative paths까지 확장한 frequency-based centrality에 가깝다.

Related Work에 포함해야 한다. Betweenness의 확장 계열로 묶어 설명하면 좋다.

### 4.7 Local Detour Centrality

Local Detour Centrality는 특정 node를 지나는 best path와 그 node를 우회하는 alternative path를 비교한다.

차이:

- node centrality이다.
- 일반 OD의 \(L_2/L_1\)을 shortest-path edge 전체에 귀속하지 않는다.
- edge exposure ranking이 아니다.

중복 위험은 중간이다. 반드시 비교하되, node-level detour importance와 edge-level exposure measure의 차이를 강조한다.

### 4.8 Replacement Path

Replacement path 계열은 특정 \(s,t\) shortest path 위의 각 edge \(e\)에 대해 edge를 제거하거나 회피했을 때의 최단거리를 계산한다.

\[
RP_{st}(e)=\ln\left(\frac{d_{G-e}(s,t)}{d_G(s,t)}\right)
\]

Path Forcedness와 가장 가까운 위험군이다.

차이:

- Replacement path는 edge \(e\)를 명시적으로 제거 또는 회피한다.
- 같은 OD에서도 edge마다 다른 값이 나온다.
- 해당 edge 자체의 우회 곤란성을 직접 측정한다.
- Path Forcedness는 OD당 하나의 \(PF_{st}\)를 계산하고, shortest-path edge 전체에 동일하게 귀속한다.

이 계열은 반드시 정면 비교가 필요하다. 특히 all-pairs replacement path를 edge ranking으로 집계한 연구가 있는지 추가 검색해야 한다.

### 4.9 Most Vital Edge / Detour-Critical Edge

Most vital edge 계열은 특정 edge 제거 시 shortest-path distance 또는 네트워크 성능이 가장 크게 악화되는 edge를 찾는다.

\[
e^*=\arg\max_e \left[d_{G-e}(s,t)-d_G(s,t)\right]
\]

차이:

- removal-based 최적화 문제이다.
- 특정 OD 또는 전체 네트워크 성능 변화에 초점을 둔다.
- Path Forcedness는 removal 없이 정상 상태의 second-shortest gap을 다수 OD에서 edge별로 집계한다.

개념 질문은 가깝지만 분석 파이프라인은 다르다.

## 5. 핵심 개념적 위험

현재 \(L_2\)가 단순 second-shortest simple path라면 \(P_2\)가 \(P_1\)과 많은 edge를 공유할 수 있다.

예:

\[
P_1=(a,b,c,d,e)
\]

\[
P_2=(a,b,c,x,d,e)
\]

이 경우 \(PF_{st}\)를 \(P_1\)의 모든 edge에 동일하게 귀속하면 다음 두 종류의 edge가 같은 값을 받는다.

- 실제로 \(P_2\)에서도 그대로 사용되는 edge
- 실제로 우회되는 edge

따라서 현재 정의가 직접 보장하는 것은 다음이다.

> 이 OD의 최적경로는 비용경쟁력 있는 대안이 부족하다.

하지만 다음을 직접 보장하지는 않는다.

> \(P_1\) 위의 각 edge는 개별적으로 피하기 어렵다.

이 구분은 논문 전체에서 매우 중요하다. Path Forcedness를 "edge 자체의 회피 불가능성"으로 쓰면 replacement path 문헌과 충돌하고, 지표 해석도 과해진다.

## 6. 연구 방향 수정안

### 6.1 제목 방향

너무 강한 제목:

- Path Forcedness: Measuring Unavoidable Road Links
- A New Link Criticality Measure Based on Alternative Routes
- Measuring Irreplaceable Edges in Road Networks

더 안전한 제목:

- Path Forcedness: An Edge-Level Exposure Measure for Alternative-Poor Shortest Paths
- Measuring Edge Exposure to Weak Route Alternatives in Road Networks
- Alternative-Poor Shortest Paths and Their Edge-Level Spatial Exposure

### 6.2 연구 질문

수정된 핵심 연구 질문:

> Which road segments are most exposed to shortest paths whose next-best alternatives are substantially more costly?

PF-RI 비교를 포함한 핵심 실증 질문:

> Do OD-first and edge-first aggregations of replacement-path information produce different edge-priority rankings?

보조 질문:

1. How does this exposure differ from shortest-path frequency measured by edge betweenness?
2. Are high-forcedness edges spatially distinct from high-betweenness edges?
3. How different are PF rankings from replacement-based RI rankings?
4. How sensitive are high-forcedness rankings to OD sampling and minimum exposure thresholds?

### 6.3 Results의 역할

Results에서는 다음을 보여준다.

- OD-level \(PF_{st}\) 분포
- edge-level \(PF(e)\) 분포
- \(n_{path1}\) 필터 적용 전후 변화
- high-forcedness edge의 공간 분포
- sampled edge betweenness와의 top-k overlap
- forcedness top-k와 betweenness top-k의 공간적 차이
- replacement-based RI와의 Spearman rank correlation
- PF-RI top-k overlap 및 Jaccard index
- PF percentile rank와 RI percentile rank의 사분면 분석
- high PF / non-high RI, non-high PF / high RI 대표 사례
- edge별 rank difference의 공간 분포

Results에서 피해야 할 표현:

- 이 edge가 제거되면 피해가 크다
- 이 edge는 반드시 우회 불가능하다
- 이 edge가 가장 critical하다
- PF 값이 RI 값보다 높으므로 더 중요하다

### 6.4 Discussion의 역할

Discussion에서는 다음을 다룬다.

- Path Forcedness는 vulnerability impact가 아니라 exposure diagnosis이다.
- second-shortest path가 first path와 겹칠 수 있기 때문에 edge-specific avoidability와는 다르다.
- replacement path와 most vital edge는 더 직접적인 edge-removal sensitivity를 제공하지만, Path Forcedness는 removal simulation 없이 OD-level route-choice constraint를 edge 공간에 투영한다.
- betweenness와의 낮은 overlap은 "많이 쓰이는 링크"와 "대안이 빈약한 최단경로에 노출된 링크"가 다를 수 있음을 보여준다.
- replacement-based RI와의 낮은 top-k overlap은 OD-first aggregation과 edge-first aggregation이 서로 다른 우선순위를 만든다는 것을 보여준다.

## 7. 현재 코드/결과와의 연결

현재 계산 구조는 수정된 연구 방향과 대체로 맞는다.

- [pf.py](../../pf.py)의 OD-level forcedness 계산은 \(\ln(L_2/L_1)\) 정의와 일치한다.
- edge-level aggregation은 shortest path edge에 OD-level forcedness를 귀속하고 median으로 집계한다.
- `no_alt`는 극단값으로 대체하지 않고 별도 상태로 분리한다.
- sampled betweenness는 동일 OD sampling frame에서 shortest path 포함 빈도로 계산된다.

다만 논문에는 다음 제한을 명확히 써야 한다.

1. 현재 betweenness는 full all-pairs Brandes betweenness가 아니라 OD-sampled shortest-path frequency이다.
2. edge ranking은 최소 노출 기준 \(n_{path1}\ge 3\) 이상에서 제시해야 한다.
3. \(n_{path1}\) threshold에 대한 민감도 분석이 필요하다.
4. top-k overlap 결과는 \(k\), seed, threshold에 대한 robustness 확인 후 강하게 주장해야 한다.
5. \(P_1\)과 \(P_2\)의 edge overlap 정도를 추가로 계산하면 지표 해석이 훨씬 안정된다.

## 8. Methods에 넣을 핵심 문장 초안

### Definition

> For each sampled origin-destination pair, Path Forcedness is defined as the logarithmic ratio between the second-shortest and shortest path costs. This captures the relative cost gap between the best available route and the next-best alternative under normal network conditions.

### Edge attribution

> The OD-level value is attributed to every edge on the corresponding shortest path, and edge-level Path Forcedness is obtained as the median of attributed OD-level values. The resulting score should be interpreted as an exposure measure: it identifies edges that frequently lie on shortest paths with weak cost-competitive alternatives.

### Domain

> OD pairs for which either the shortest or second-shortest path is undefined are excluded from the Path Forcedness calculation. Cases with no second-shortest path are not assigned artificial extreme values; they are recorded separately as no-alternative cases.

### Comparison with betweenness

> Because Path Forcedness and edge betweenness are defined on different measurement scales, their raw values are not directly comparable. The comparison is restricted to relative rankings, top-k overlap, and spatial distributions within the same network and OD sampling frame.

### Comparison with replacement-based RI

> PF and replacement-based RI are not compared by raw score magnitude. Both measures are interpreted as within-network edge prioritization scores, and their distinction is evaluated through percentile ranks, rank differences, top-k overlap, and representative cases of rank divergence.

> Although PF and RI can be derived from the same underlying replacement-path information, they apply different aggregation orders. PF first summarizes the OD-level minimum alternative penalty and then attributes it to shortest-path edges, whereas RI directly aggregates the focal-edge replacement penalty. The empirical question is whether these OD-first and edge-first aggregations produce different edge rankings.

### Limitation

> Since the second-shortest path may partially overlap with the shortest path, Path Forcedness should not be interpreted as an edge-specific removal impact. Rather, it measures the exposure of edges to shortest paths whose overall alternative route options are structurally weak.

## 9. Related Work 구성안

권장 구성:

1. Classical centrality and edge betweenness
   - Freeman
   - Brandes
   - urban street centrality studies

2. Road network vulnerability and removal-based link importance
   - delta centrality
   - information centrality
   - Network Robustness Index
   - most vital edge / critical link studies

3. Redundancy and rerouting alternatives
   - Jenelius
   - diversion route studies
   - route redundancy literature

4. Alternative path and detour-based measures
   - replacement paths
   - local detour centrality
   - navigational mobility index
   - path ensembles / k-shortest path centrality

5. Positioning of Path Forcedness
   - not removal impact
   - not backup-link importance
   - not path frequency
   - an edge-level aggregation of OD-level alternative-cost gaps

## 10. 추가 분석 우선순위

가장 먼저 할 작업:

1. PF-RI percentile rank 및 rank difference를 핵심 비교 지표로 정리
2. PF-RI top-k overlap curve 생성: top 5/10/15/20%, top 20/50/100/200
3. high PF / non-high RI, non-high PF / high RI 대표 edge의 OD-level contribution 분포 확인
4. \(n_{path1}\ge 3,5,10\) threshold별 PF-RI rank divergence 유지 여부 확인
5. \(P_1\)과 \(P_2\)의 edge overlap ratio 계산 및 PF 해석 제한과 연결
6. OD seed 반복 또는 bootstrap에 따른 top-k inclusion frequency 확인
7. sampled betweenness와의 top-k overlap curve 생성

그 다음 할 작업:

1. Local Detour Centrality 원문 수식 확인
2. Path Ensembles의 edge centrality 정의 확인
3. all-pairs replacement path를 edge ranking으로 집계한 연구 탐색
4. Most Vital Edge 계열에서 all-OD aggregation 여부 확인
5. Related Work 비교표 작성
6. graph version consistency와 rank ties 영향 확인

## 11. 현재 논문의 안전한 주장

강하게 주장해도 되는 것:

- Path Forcedness는 정상 상태에서 shortest path와 second-shortest path의 상대 비용 격차를 측정한다.
- edge-level Path Forcedness는 alternative-poor shortest paths에 대한 edge exposure를 나타낸다.
- Path Forcedness와 sampled edge betweenness는 서로 다른 질문을 다룬다.
- 현재 사례에서 high-forcedness edges와 high-betweenness edges는 상당히 다른 공간 분포를 보인다.
- PF와 replacement-based RI는 raw score가 아니라 within-network ranking 기준으로 비교해야 한다.
- 현재 결과에서 PF와 RI는 낮은 top-k overlap과 다수의 rank-divergent edge를 보여준다.
- PF와 RI의 차이는 OD-first aggregation과 edge-first aggregation의 차이로 설명할 수 있다.

신중하게 주장해야 하는 것:

- 기존 연구에 동일한 지표가 없다.
- high-forcedness edge가 취약하거나 critical하다.
- high-forcedness edge를 제거하면 큰 피해가 난다.
- Path Forcedness가 redundancy 또는 vulnerability를 직접 측정한다.
- PF raw score가 RI raw score보다 크거나 작다는 사실이 곧바로 더 높은 중요도를 뜻한다.

피해야 하는 것:

- 최초의 대안경로 부족 지표라고 주장
- 최초의 edge-level route vulnerability metric이라고 주장
- replacement path / most vital edge와 차이를 설명하지 않고 novelty 주장
- edge 자체의 제거 민감도로 해석

## 12. 결론

Path Forcedness는 기존 vulnerability, redundancy, replacement path, betweenness 연구와 겹치는 주변부가 많다. 특히 replacement path와 most vital edge 계열은 가장 가까운 비교 대상이다.

그러나 현재 정의를 edge-removal sensitivity가 아니라 "alternative-poor shortest-path exposure"로 재정렬하면 연구는 여전히 유효하다. 이 경우 novelty는 대안경로 비용 격차 자체가 아니라, OD-level \(L_2/L_1\) gap을 shortest-path edge에 귀속하고 robust aggregation을 통해 network-wide edge diagnosis를 수행하는 파이프라인에 놓인다.

업데이트된 논문 전략은 여기서 한 단계 더 좁혀진다. PF의 독립적 의미는 RI보다 더 큰 절대 위험값을 산출하는 것이 아니라, 동일한 replacement-path 정보에서도 OD-level minimum alternative penalty를 먼저 요약하고 edge에 재귀속함으로써 edge-specific replacement impact와 다른 edge ranking을 생성하는 데 있다.

따라서 앞으로의 논문 중심 주장은 다음처럼 가져가는 것이 가장 안전하다.

> Path Forcedness identifies edges exposed to alternative-poor shortest paths, and its OD-first aggregation structure produces edge-priority rankings that are distinct from edge-first replacement-impact rankings.

즉, "이 edge가 critical하다"가 아니라 "이 edge는 비용경쟁력 있는 대안이 부족한 최단경로들에 노출되어 있으며, 이 노출도 ranking은 replacement-based edge criticality ranking과 다르다"를 중심 주장으로 삼는다.
