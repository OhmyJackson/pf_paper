# Path Forcedness 문헌 중복 검토 컨텍스트

## 1. 현재 가장 중요한 연구 질문

Path Forcedness와 개념적으로 동일하거나 사실상 동형인 기존 지표가 이미 존재하는지 계속 확인해야 한다.

특히 아래 세 조건을 모두 동시에 만족하는 기존 연구가 있는지가 핵심 검토 대상이다.

1. 일반 OD별로 \(L_2/L_1\) 또는 이에 준하는 상대 비용 격차를 계산
2. 그 OD-level 값을 shortest path를 구성하는 edge들에 귀속
3. 여러 OD 값을 edge별로 집계하여 네트워크 전체 edge ranking 생성

현재까지 확인한 범위에서는 이 세 조건을 모두 동시에 만족하는 논문은 찾지 못했다.

다만 이는 “없음이 증명되었다”는 의미가 아니라, 현재까지 검색된 관련 문헌에서는 동일한 3단계 파이프라인이 확인되지 않았다는 뜻이다.

---

## 2. 현재 Path Forcedness 정의

OD-level Path Forcedness:

\[
PF_{st}=\ln\left(rac{L_2(s,t)}{L_1(s,t)}ight)
\]

- \(L_1(s,t)\): OD 쌍 \((s,t)\)의 shortest path cost
- \(L_2(s,t)\): OD 쌍 \((s,t)\)의 second-shortest path cost

Edge-level aggregation:

\[
PF(e)=\operatorname{median}\{PF_{st}: e\in P_1(s,t)\}
\]

- \(P_1(s,t)\): OD 쌍 \((s,t)\)의 shortest path
- \(PF(e)\): 해당 edge가 포함된 shortest paths의 forcedness를 median으로 집계한 값

현재 해석은 다음과 같이 제한하는 것이 안전하다.

> Path Forcedness is an edge-level exposure measure indicating the extent to which an edge lies on shortest paths that lack cost-competitive alternatives.

즉, Path Forcedness는 개별 edge 자체의 제거 민감도라기보다, 대안이 빈약한 shortest path에 대한 edge exposure를 나타낸다.

---

## 3. 동일성 판단 기준

기존 문헌과의 중복 여부는 아래 축으로 비교한다.

| 비교축 | 확인 내용 |
|---|---|
| 기본 질문 | 제거 영향, 우회로 역할, 정상 상태 대체 곤란성 중 무엇인가 |
| 분석 조건 | 정상 상태인지 disruption 이후인지 |
| 경로 정의 | 일반 second-shortest인지, replacement path인지, disjoint route인지 |
| 기본 수식 | 차이, 비율, 로그비, 확률 중 무엇인지 |
| 분석 단위 | OD, node, edge, disrupted segment 중 무엇인지 |
| edge 귀속 | OD 값을 shortest-path edge에 귀속하는지 |
| 수요 사용 | OD 수요, 교통량, 용량이 필요한지 |
| 최종 산출물 | edge ranking을 만드는지 |
| 직접 수치 비교 | 가능한지, 순위 비교만 가능한지 |

특히 다음 조합이 모두 동일하면 중복 위험이 매우 높다.

\[
	ext{OD-level alternative-cost gap}
ightarrow
	ext{shortest-path edge attribution}
ightarrow
	ext{edge-level aggregation}
ightarrow
	ext{network-wide ranking}
\]

---

## 4. 문헌별 구체적 검토 결과

### 4.1 Redzuan et al. (2022)

논문:

**Road Network Vulnerability Based on Diversion Routes to Reconnect Disrupted Road Segments**

핵심 구조:

- 개별 road segment \(e(u,v)\)가 끊어졌다고 가정
- 해당 segment의 양 끝점 \(u,v\)를 잇는 두 개의 disjoint diversion routes \(P_1,P_2\) 계산
- 원래 segment와 우회경로의 거리비 사용

예시 수식:

\[
R_1=rac{d(u,v)}{d(P_1)}
\]

\[
R_2=rac{d(u,v)}{d(P_2)}
\]

\[
IR=rac{d(P_1)}{d(P_2)}
\]

Path Forcedness와의 차이:

- 일반 OD가 아니라 disrupted edge의 양 끝점이 OD
- disruption scenario가 전제됨
- 계산값은 해당 disrupted edge의 취약성에 귀속
- 일반 OD의 값을 shortest-path edge 전체에 분배하지 않음
- network-wide edge exposure ranking 구조가 아님

판정:

- 조건 1: 부분 충족
- 조건 2: 불충족
- 조건 3: 일부 edge 평가가 있으나 PF식 집계는 아님

중복 위험도: 중간

---

### 4.2 Navigational Mobility Index

핵심 구조:

- Yen 알고리즘 등을 이용해 shortest, second-shortest 및 후속 대안경로 계산
- 경로 길이와 기존 경로와의 중복 정도를 반영
- OD별 이용 가능한 경로의 누적 가중 개수 또는 mobility를 계산

최종 산출물:

- OD-level NMI
- node-level NMI
- area-level NMI

Path Forcedness와의 차이:

- shortest/second-shortest의 비용경쟁력은 일부 반영
- 그러나 OD 값을 shortest-path edge에 귀속하지 않음
- edge별 median aggregation 또는 network-wide edge ranking이 아님

판정:

- 조건 1: 부분 충족
- 조건 2: 불충족
- 조건 3: 불충족

중복 위험도: 중간 이하

---

### 4.3 Path Ensembles

핵심 구조:

- 모든 node pair의 \(k\)-shortest paths를 사용
- 여러 efficient/alternative paths에서 node와 edge가 얼마나 자주 등장하는지 반영
- 기존 betweenness를 alternative paths까지 확장

Path Forcedness와의 차이:

- \(L_2/L_1\) 비용 격차를 forcedness로 정의하지 않음
- OD-level 대안비용을 shortest-path edge에 귀속하지 않음
- 여러 paths에서의 등장 빈도 또는 path ensemble centrality에 가까움

판정:

- 조건 1: 불충족
- 조건 2: 불충족
- 조건 3: 충족

중복 위험도: 중간

Related Work에 포함 필요성이 높다.

---

### 4.4 Local Detour Centrality

핵심 구조:

- 특정 node를 지나는 best path와 해당 node를 우회하는 alternative path를 비교
- node가 경로를 얼마나 단축시키는지 또는 우회 시 detour가 얼마나 발생하는지 평가
- shortest와 second-best 또는 detour path의 차이를 이용

Path Forcedness와의 차이:

- node centrality임
- 일반 OD의 \(L_2/L_1\)을 shortest-path edge 전체에 귀속하지 않음
- edge exposure ranking이 아님

판정:

- 조건 1: 부분 충족
- 조건 2: 불충족
- 조건 3: 불충족

중복 위험도: 중간

Related Work에 반드시 포함할 가능성이 높다.

---

### 4.5 Replacement Path

핵심 구조:

특정 \(s,t\) shortest path \(P_1\) 위의 각 edge \(e\)에 대해,

\[
d_{G-e}(s,t)
\]

를 계산한다.

상대비로 지표화하면 다음과 같이 표현 가능하다.

\[
RP_{st}(e)
=
\ln\left(
rac{d_{G-e}(s,t)}{d_G(s,t)}
ight)
\]

Path Forcedness와의 차이:

- replacement path는 특정 edge \(e\)를 명시적으로 제거 또는 회피
- 같은 OD에서도 edge마다 다른 값
- 해당 edge 자체의 우회 곤란성을 직접 측정
- Path Forcedness는 OD당 하나의 \(PF_{st}\)를 계산하고 shortest-path edge 전체에 동일하게 귀속

판정:

- 조건 1: 상대비용 평가 측면에서 매우 가까움
- 조건 2: 제거 대상 edge 자체에 귀속하므로 구조가 다름
- 조건 3: edge ranking으로 확장 가능

중복 위험도: 높음

이 계열은 반드시 정면으로 비교해야 한다.

---

### 4.6 Most Vital Edge / Detour-Critical Edge

핵심 구조:

특정 OD에 대해 edge 제거 시 shortest-path distance 증가가 가장 큰 edge를 찾는다.

\[
e^*
=
rg\max_e
\left[
d_{G-e}(s,t)-d_G(s,t)
ight]
\]

Path Forcedness와의 차이:

- 특정 OD 또는 특정 제거 시나리오에서 most vital edge를 찾는 최적화 문제
- removal-based
- Path Forcedness는 normal-state second-shortest gap을 다수 OD에서 edge별로 집계하는 진단 지표

판정:

- 개념 질문은 매우 가까움
- 분석 파이프라인은 다름

중복 위험도: 높음

---

### 4.7 Jenelius (2010)

#### Delta centrality / Information centrality

기본 구조:

\[
\Delta C(e)=C(G)-C(G-e)
\]

또는

\[
I(e)=F(G-e)-F(G)
\]

질문:

> 이 링크가 제거되면 네트워크 성능이 얼마나 나빠지는가?

Path Forcedness와의 차이:

- removal-based outcome metric
- Path Forcedness는 normal-state structural alternative gap

#### Redundancy Importance

질문:

> 다른 링크가 끊겼을 때 이 링크가 얼마나 유용한 rerouting alternative가 되는가?

구분:

- Flow-based redundancy importance: disruption 후 해당 링크로 reroute되는 flow
- Impact-based redundancy importance: 해당 링크가 존재함으로써 줄일 수 있는 추가 손실

Path Forcedness와의 차이:

- Jenelius: backup으로 중요한 edge
- Path Forcedness: backup이 빈약한 shortest path에 포함된 edge

중복 위험도: 중간

---

## 5. 핵심 개념적 위험

현재 Path Forcedness의 \(L_2\)가 단순 second-shortest simple path라면, \(P_2\)가 \(P_1\)과 많은 edge를 공유할 수 있다.

예:

\[
P_1=(a,b,c,d,e)
\]

\[
P_2=(a,b,c,x,d,e)
\]

이 경우 \(PF_{st}\)를 \(P_1\)의 모든 edge에 동일하게 귀속하면:

- 실제로 \(P_2\)에서도 그대로 사용되는 edge
- 실제로 우회된 edge

가 동일한 forcedness를 받는다.

따라서 현재 지표는 다음을 말한다.

> 이 OD의 최적경로는 비용경쟁력 있는 대안이 부족하다.

하지만 다음을 직접 보장하지는 않는다.

> \(P_1\) 위의 각 edge는 개별적으로 피하기 어렵다.

이 때문에 novelty와 해석을 다음처럼 제한하는 것이 안전하다.

- 잘못된 또는 과한 해석: edge 자체의 회피 불가능성
- 더 정확한 해석: alternative-poor shortest-path exposure

---

## 6. 현재 novelty 판단

현재까지 동일한 3단계 구조는 확인되지 않았다.

즉 다음 결합은 아직 차별성 후보로 남아 있다.

\[
	ext{OD-level } L_2/L_1
ightarrow
	ext{shortest-path edge attribution}
ightarrow
	ext{median edge aggregation}
ightarrow
	ext{network-wide ranking}
\]

하지만 아래와 같은 넓은 novelty 주장은 위험하다.

> 최초로 대안경로 부족을 측정한 지표

> 최초로 우회비용을 edge 중요도로 만든 지표

replacement path, most vital edge, local detour centrality, diversion-route literature 때문에 이런 주장은 성립하기 어렵다.

상대적으로 안전한 novelty 표현:

> This study introduces an edge-level exposure measure obtained by aggregating OD-level relative cost gaps between the shortest and second-shortest paths over the edges constituting the shortest paths.

---

## 7. 현재 논문 방향 판단

논문 주제를 즉시 바꿀 필요는 없다.

다만 개념을 다음처럼 재정렬하는 것이 필요하다.

기존 표현:

- edge forcedness
- edge 자체의 회피 불가능성
- 대체경로가 없는 critical edge

수정 표현:

- edge-level exposure to alternative-poor shortest paths
- normal-state structural route-choice constraint
- shortest-path edge exposure to weak route alternatives

즉 novelty의 위치는 \(L_2/L_1\) 자체가 아니라 다음 파이프라인에 둔다.

\[
	ext{OD-level alternative-cost gap}
ightarrow
	ext{edge attribution}
ightarrow
	ext{robust aggregation}
ightarrow
	ext{network-wide diagnosis}
\]

---

## 8. 다음 문헌 검색 우선순위

Codex 또는 추가 검색에서 다음 키워드를 조합해 확인한다.

### Priority 1: 직접 중복 가능성

- "second shortest path ratio" edge centrality
- "shortest second shortest path" edge ranking
- "alternative path cost ratio" link importance
- "OD-level detour ratio" edge aggregation
- "shortest path edge exposure" alternative route
- "path cost gap" edge centrality
- "route choice constraint" edge metric
- "alternative route deficiency" link ranking

### Priority 2: Replacement path 집계 연구

- replacement path edge centrality
- replacement distance network-wide ranking
- all-pairs replacement paths edge importance
- detour ratio edge vulnerability
- edge replacement cost aggregation
- replacement path centrality

### Priority 3: 유사 centrality 계열

- local detour centrality
- detour centrality edge
- alternative path betweenness
- path ensemble edge centrality
- k-shortest path edge centrality
- route redundancy edge metric

---

## 9. 다음 작업

1. Local Detour Centrality 원문 수식과 aggregation 단위 확인
2. Path Ensembles의 edge centrality 정의와 Path Forcedness 차이 표 작성
3. Replacement path 기반 network-wide edge score 연구 집중 탐색
4. Most vital edge 연구에서 all-OD aggregation 여부 확인
5. \(P_2\)와 \(P_1\)의 edge overlap이 Path Forcedness 해석에 미치는 영향 검토
6. 현재 edge attribution 방식의 타당성 검토
7. 필요하면 아래 대안 정의 비교

### 현재 정의

\[
PF_{st}=\ln(L_2/L_1)
\]

\[
PF(e)=\operatorname{median}\{PF_{st}:e\in P_1\}
\]

### Edge-specific 대안

\[
PF_{st}(e)
=
\ln\left(
rac{d_{G-e}(s,t)}{d_G(s,t)}
ight)
\]

단, edge-specific 정의는 replacement-path / most-vital-edge 문헌과 더 직접적으로 겹칠 수 있다.

---

## 10. Codex 작업 시 주의사항

- 기존 코드를 자동 수정하지 말 것
- 문헌 검토 결과와 코드 수정은 분리할 것
- Path Forcedness를 edge 자체의 제거 민감도로 과해석하지 말 것
- 현재 핵심 해석은 alternative-poor shortest-path exposure임
- 동일 네트워크, 동일 OD sampling frame에서만 betweenness와 비교
- raw betweenness와 raw Path Forcedness의 직접 수치 비교 금지
- ranking, top-k overlap, spatial distribution 중심 비교
- Spearman correlation은 현재 주요 비교지표에서 제외
- novelty는 수식 하나가 아니라 전체 aggregation pipeline에서 찾을 것
- 완전 중복이 확인되면 즉시 사용자에게 보고하고 방어적으로 숨기지 말 것
