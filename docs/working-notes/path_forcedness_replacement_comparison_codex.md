# Path Forcedness vs. Replacement Paths — Codex 작업 컨텍스트

## 1. 현재 가장 중요한 연구 쟁점

Path Forcedness가 기존 replacement paths, most vital edge, edge-removal criticality 계열과 실제로 무엇이 다른지 명확히 검증해야 한다.

현재 가장 중요한 질문은 다음과 같다.

1. Path Forcedness와 replacement-based score가 실제로 다른 edge를 식별하는가?
2. 두 지표의 차이가 단순한 집계 방식 차이인지, 서로 다른 구조적 현상을 측정하는 차이인지?
3. Path Forcedness의 독립적 기여가 충분한가?
4. 기존 betweenness 비교보다 PF vs. replacement-based score 비교가 더 우선되어야 하는가?

---

## 2. 현재 Path Forcedness 정의

### 2.1 OD-level Path Forcedness

\[
PF_{st}
=
\ln\left(
\frac{L_2(s,t)}{L_1(s,t)}
\right)
\]

- \(L_1(s,t)\): OD 쌍 \((s,t)\)의 shortest path cost
- \(L_2(s,t)\): OD 쌍 \((s,t)\)의 second simple shortest path cost

해석:

- \(PF_{st}\)가 작으면 최단경로와 비용경쟁력 있는 대안경로가 존재
- \(PF_{st}\)가 크면 최선 대안경로의 비용 불이익이 큼
- 정상 상태에서 OD별 경로 대안성 또는 선택 제약을 측정

### 2.2 Edge-level aggregation

\[
PF(e)
=
\operatorname{median}_{(s,t):e\in P_1(s,t)}
\left[
PF_{st}
\right]
\]

- \(P_1(s,t)\): OD 쌍 \((s,t)\)의 shortest path
- \(PF(e)\): edge \(e\)가 포함된 shortest paths의 OD-level forcedness median

현재 edge-level Path Forcedness는 다음을 나타낸다고 보는 것이 가장 정확하다.

> 해당 edge를 이용하는 shortest paths의 전형적인 대안경로 비용 불이익

주의:

- 이 값은 edge 자체를 제거했을 때의 우회비용이 아님
- 같은 OD의 shortest path에 포함된 모든 edge가 동일한 \(PF_{st}\)를 받음
- second path가 일부 edge를 공유하는 경우에도 shortest path의 모든 edge에 값이 귀속됨

---

## 3. Replacement Paths 논문의 핵심 정의

업로드한 논문:

**Chang et al. (2025), Optimal Distributed Replacement Paths**

이 논문은 하나의 \(s\)-\(t\) shortest path \(P\)가 주어졌을 때, \(P\) 위 각 edge \(e\)를 피하는 shortest-path distance를 계산한다.

\[
RP_{st}(e)
=
d_{G-e}(s,t)
\]

질문:

> 특정 edge \(e\)가 실패하거나 제거되었을 때, \(s\)-\(t\) 최단 우회거리는 얼마인가?

이 논문의 주된 연구 목적:

- replacement paths 계산 알고리즘
- CONGEST distributed computing model
- round complexity upper/lower bound
- weighted/unweighted, directed graph에서 계산 복잡도 개선

따라서 이 논문 자체는:

- 도시 네트워크 진단지표를 제안하지 않음
- 다수 OD에 걸쳐 edge score를 집계하지 않음
- network-wide edge ranking을 만들지 않음
- betweenness와 비교하지 않음

---

## 4. Second Simple Shortest Path와 Replacement Paths의 관계

업로드 논문은 second simple shortest path를 다음처럼 정의한다.

\[
L_2(s,t)
=
\min_{e\in P_1(s,t)}
d_{G-e}(s,t)
\]

즉 \(L_2\)는 shortest path 위 각 edge의 replacement distance 중 최솟값이다.

따라서 Path Forcedness는 다음처럼도 표현 가능하다.

\[
PF_{st}
=
\ln
\left(
\frac{
\min_{e\in P_1(s,t)}d_{G-e}(s,t)
}{
d_G(s,t)
}
\right)
\]

중요한 의미:

- Path Forcedness의 \(L_2\)는 replacement paths와 완전히 독립적인 수학적 객체가 아님
- replacement distance 집합에서 최솟값만 사용한 OD-level 요약값임
- replacement paths는 edge별 모든 값을 보존
- Path Forcedness는 edge-specific 정보를 압축해 OD당 하나의 값으로 만듦

---

## 5. Replacement-based edge score와 Path Forcedness의 차이

### 5.1 Replacement-based score

같은 집계함수로 비교하기 위한 edge-specific replacement score 예시:

\[
RI_{st}(e)
=
\ln
\left(
\frac{
d_{G-e}(s,t)
}{
d_G(s,t)
}
\right)
\]

edge-level aggregation:

\[
RI(e)
=
\operatorname{median}_{(s,t):e\in P_1(s,t)}
\left[
RI_{st}(e)
\right]
\]

질문:

> edge \(e\)를 제거했을 때, 이 edge를 사용하던 OD들의 비용이 전형적으로 얼마나 증가하는가?

성격:

- edge-specific failure impact
- removal-based
- 같은 OD에서도 edge마다 값이 다름
- 실제 edge 회피 곤란성을 직접 측정

### 5.2 Path Forcedness

\[
PF_{st}
=
\ln
\left(
\frac{
L_2(s,t)
}{
L_1(s,t)
}
\right)
\]

\[
PF(e)
=
\operatorname{median}_{(s,t):e\in P_1(s,t)}
\left[
PF_{st}
\right]
\]

질문:

> edge \(e\)가 포함된 shortest paths는 전반적으로 얼마나 비용경쟁력 있는 대안경로가 부족한가?

성격:

- OD route-level alternative penalty
- normal-state
- 같은 OD의 shortest path edge 전체가 동일한 값
- 개별 edge failure impact가 아니라 route context의 속성

---

## 6. 가장 본질적인 차이

### Removal-based 방식

\[
Score_{\mathrm{rem}}(e)
=
\operatorname{Agg}_{s,t}
\left[
f(d_{G-e}(s,t),d_G(s,t))
\right]
\]

분석 출발점:

- edge \(e\)를 먼저 고정
- edge 제거 후 OD별 손실 계산
- 손실을 해당 제거 edge에 귀속

측정 대상:

> edge-specific failure impact

### Path Forcedness 방식

\[
PF_{st}
=
f(L_2(s,t),L_1(s,t))
\]

\[
PF(e)
=
\operatorname{Agg}_{(s,t):e\in P_1(s,t)}
PF_{st}
\]

분석 출발점:

- OD 쌍을 먼저 고정
- OD의 shortest vs. best alternative 상대비 계산
- route-level 값을 shortest-path edge에 귀속

측정 대상:

> route-level alternative condition aggregated to edges

---

## 7. 기존 연구와 novelty 관련 현재 판단

확인된 기존 흐름:

1. Replacement distance → edge value
2. Replacement distance → most vital edge
3. Edge removal → information centrality
4. Edge removal + multi-OD rerouting → NRI
5. Diversion routes → vulnerability index
6. Multi-OD edge removal impact aggregation → edge criticality / accessibility loss
7. k-shortest paths → edge gravity / path ensembles

따라서 다음 주장은 위험하다.

> replacement paths를 최초로 진단지표로 확장했다

> multi-OD replacement distance aggregation이 처음이다

> 대안경로 부족을 최초로 측정했다

현재 남아 있는 차별성 후보:

\[
\text{OD-level second-path penalty}
\rightarrow
\text{shortest-path edge attribution}
\rightarrow
\text{median aggregation}
\rightarrow
\text{network-wide ranking}
\]

즉 novelty는 대안경로 계산 자체가 아니라 aggregation direction과 attribution rule에 있음.

---

## 8. 현재 해석의 문제점

기존 표현:

> 해당 edge가 비용경쟁력 있는 대안이 부족한 OD 최단경로들에 얼마나 노출되어 있는가

문제:

- 장황함
- 직관성이 낮음
- edge 자체의 속성인지 route context인지 불분명
- replacement paths와의 차이가 즉시 드러나지 않음

더 간결한 표현 후보:

### OD-level

> 최선 대안경로의 상대적 비용 불이익

영어:

> relative cost penalty of the best alternative path

### Edge-level

> 해당 edge를 이용하는 shortest paths의 전형적인 대안비용 불이익

영어:

> the typical alternative-route penalty of shortest paths using the edge

주의:

- “edge avoidance difficulty”라고 부르면 replacement-based score와 충돌
- “edge failure sensitivity”라고 부르면 현재 수식과 맞지 않음

---

## 9. 왜 실증 비교가 필요한가

집계 방식이 다르다는 사실만으로 별도 지표의 필요성이 자동으로 생기지 않는다.

실제로 다음을 확인해야 한다.

1. PF와 replacement-based score가 다른 edge 순위를 만드는가?
2. high PF / non-high RI edge가 존재하는가?
3. non-high PF / high RI edge가 존재하는가?
4. 두 지표의 공간분포가 다르게 나타나는가?
5. top-k overlap이 충분히 낮은가?
6. 차이가 어떤 네트워크 구조에서 발생하는가?

만약 두 지표가 거의 동일한 순위와 공간분포를 보인다면:

- Path Forcedness의 독립적 기여는 약함
- 지표를 유지할지 재검토 필요
- replacement-based 정의로 전환할 가능성 검토

반대로 두 지표가 체계적으로 다른 edge를 식별한다면:

- 서로 다른 구조적 현상을 측정한다는 근거
- Path Forcedness의 개념적 독립성 강화
- 논문 핵심 기여 가능

---

## 10. 필수 실증 비교 설계

### 10.1 동일 조건 유지

PF와 RI 비교 시 반드시 동일하게 맞출 것:

- 동일 네트워크
- 동일 edge weight
- 동일 OD sampling frame
- 동일 reachable OD domain
- 동일 shortest path definition
- 동일 집계함수
- 동일 edge inclusion rule

권장:

- median vs. median
- 동일 최소 노출 수 조건
- 동일 no-path 처리

### 10.2 비교 지표

#### 전체 순위 비교

- rank-rank scatter
- optional Spearman correlation
- 단, 기존 betweenness 비교에서는 Spearman 제외 방향이었으므로 여기서는 진단용으로만 고려

#### Top-k overlap

- Top 5%
- Top 10%
- Top 15%
- Top 20%

\[
J(A_k,B_k)
=
\frac{|A_k\cap B_k|}{|A_k\cup B_k|}
\]

#### 공간분포 비교

- 동일 clipping
- 동일 normalization
- 동일 지도 범위
- 동일 color scale 조건

#### 사분면 분석

- high PF / high RI
- high PF / non-high RI
- non-high PF / high RI
- non-high PF / non-high RI

주의:

- 여기서 high/non-high는 raw PF와 raw RI 값을 직접 비교하는 것이 아님
- 각 지표 내부의 percentile rank 또는 top-k membership 기준으로 정의해야 함
- 예: high PF = `pf_pct_rank >= 0.90`, high RI = `ri_pct_rank >= 0.90`
- 따라서 "high PF / non-high RI"는 PF 원수치가 RI 원수치보다 크다는 뜻이 아니라, PF 분포에서는 상위권이지만 RI 분포에서는 상위권이 아니라는 뜻

---

## 11. 반드시 확인할 edge 유형

### 11.1 High PF / Non-High RI

가능한 해석:

- 해당 edge가 속한 OD들은 대안경로 전반이 좋지 않음
- 그러나 edge-specific replacement impact는 RI 분포에서 상위권이 아님
- route-level constraint는 높지만 edge-specific failure impact는 극단적이지 않음

이 유형이 존재하면 PF가 replacement-based score와 다른 현상을 측정한다는 근거가 됨.

단, 같은 OD-edge 수준에서는 보통 \(RI_{st}(e) \ge PF_{st}\)이므로, "RI 값이 PF 값보다 낮다"는 식의 설명은 피해야 함.

### 11.2 Non-High PF / High RI

가능한 해석:

- OD 전체에는 좋은 second path가 존재
- 그러나 특정 edge \(e\)를 제거하면 큰 우회비용이 발생
- second path가 \(e\)를 여전히 공유할 가능성
- route-level alternative condition은 양호하지만 edge-specific failure impact는 큼

이 유형이 존재하면 \(L_2\) 기반 OD 요약값과 edge-specific replacement penalty가 분리된다는 근거가 됨.

---

## 12. 추가 진단 변수

두 지표 차이를 설명하기 위해 다음 변수를 계산할 수 있다.

### 12.1 Shortest/second path edge overlap

\[
Overlap_{st}
=
\frac{
|E(P_1)\cap E(P_2)|
}{
|E(P_1)\cup E(P_2)|
}
\]

또는 shortest path 대비 공유비율:

\[
SharedRatio_{st}
=
\frac{
|E(P_1)\cap E(P_2)|
}{
|E(P_1)|
}
\]

의미:

- second path가 shortest path edge를 많이 공유할수록 PF를 모든 shortest-path edge에 동일 귀속하는 해석 문제가 커짐

### 12.2 Edge-specific replacement variation

한 OD의 shortest path 위 edge별 replacement penalty 분산:

\[
Var_{st}
=
\operatorname{Var}_{e\in P_1}
\left[
RI_{st}(e)
\right]
\]

의미:

- 값이 크면 같은 shortest path 내에서도 edge별 회피 곤란성이 매우 다름
- PF의 단일 OD-level 값이 정보 손실을 크게 유발할 가능성

### 12.3 n_path1

\[
n_{\text{path1}}(e)
=
\#\{(s,t):e\in P_1(s,t)\}
\]

PF와 RI 모두 median을 쓰면 exposure count가 점수에 직접 반영되지 않으므로 별도 보고 필요.

---

## 13. 권장 코드 산출물

### OD-level table

필수 컬럼:

- origin
- destination
- L1
- L2
- PF_od
- path1_edges
- path2_edges
- path_overlap
- n_path1_edges
- no_alt

### OD-edge replacement table

필수 컬럼:

- origin
- destination
- edge_id
- L1
- replacement_distance
- RI_od_edge
- edge_in_path1

### Edge-level comparison table

필수 컬럼:

- edge_id
- pf_median
- ri_median
- n_path1
- pf_rank
- ri_rank
- rank_diff
- pf_top_5
- ri_top_5
- pf_top_10
- ri_top_10
- geometry

---

## 14. 권장 분석 순서

1. 기존 PF 계산 결과 재사용
2. 동일 OD sample에 대해 edge-specific replacement distances 계산
3. \(RI_{st}(e)\) 계산
4. edge별 median RI 집계
5. PF와 RI rank 비교
6. Top-k Jaccard 계산
7. 지도 비교
8. high PF/low RI, low PF/high RI edge 추출
9. 사례 OD를 역추적
10. path overlap과 edge-specific replacement variation 분석
11. 지표 차이의 구조적 원인 해석
12. 논문 유지/수정 여부 판단

---

## 15. 계산량 주의

Replacement-based score는 계산량이 매우 클 수 있다.

기본적인 brute-force 방식:

- 각 OD shortest path 계산
- shortest path 위 각 edge를 하나씩 제거
- 제거 후 shortest path 재계산

대략적 비용:

\[
O\left(
\sum_{(s,t)}
|P_1(s,t)|
\times
T_{\mathrm{shortest}}
\right)
\]

가능한 대안:

- replacement paths algorithm 활용
- OD sample 일부로 먼저 pilot test
- shortest path 길이 제한
- 병렬 처리
- cache
- edge subset test
- topological simplification

권장:

- 먼저 100~300 OD pilot
- 차이가 확인되면 2,000 OD 전체 확장

---

## 16. 현재 가장 중요한 판단 기준

### Path Forcedness 유지 가능

다음이 확인되면 유지 가능성이 높음.

- PF와 RI top-k overlap이 낮거나 중간 수준
- high PF/low RI, low PF/high RI 유형이 명확함
- 차이가 path overlap, replacement variation 등으로 설명 가능
- PF가 정상 상태의 route-level constraint를 안정적으로 식별
- RI와 다른 공간적 패턴을 제공

### Path Forcedness 독립성 약함

다음이 나타나면 재검토 필요.

- PF와 RI 순위가 거의 동일
- Top-k Jaccard가 매우 높음
- 지도 패턴이 사실상 동일
- PF가 RI의 단순 근사치에 가까움
- PF의 해석이 edge-specific replacement impact와 구분되지 않음

---

## 17. 현재 논문 우선순위 변경

기존 우선순위:

1. PF vs. betweenness
2. spatial distribution
3. Top-k overlap

수정된 우선순위:

1. PF vs. replacement-based score
2. PF와 RI 차이의 구조적 원인 분석
3. PF 유지 여부 판단
4. 이후 PF vs. betweenness 비교
5. Results/Discussion 재구성

즉 현재는 betweenness 비교보다 replacement-based 비교가 먼저다.

---

## 18. Codex 작업 지침

- 기존 PF 코드를 자동 수정하지 말 것
- 먼저 현재 데이터 구조와 함수 구성을 읽을 것
- replacement score는 별도 모듈/함수로 구현할 것
- 기존 PF 결과를 덮어쓰지 말 것
- 동일 OD sample을 사용하도록 보장할 것
- median aggregation을 우선 사용해 PF와 RI의 집계조건을 맞출 것
- no replacement path는 별도 상태로 기록할 것
- infinite distance를 임의의 큰 숫자로 대체하지 말 것
- 중간 결과를 DataFrame/Parquet/CSV로 저장할 것
- 계산 재현성을 위해 OD sample과 파라미터를 저장할 것
- pilot test 후 전체 계산으로 확장할 것
- 결과가 PF에 불리하더라도 그대로 보고할 것
- novelty를 방어하기 위해 결과를 왜곡하지 말 것

---

## 19. Codex에 바로 줄 작업 요청 예시

> 현재 Path Forcedness 계산 코드를 먼저 읽고, 기존 코드는 수정하지 마라. 동일한 OD sample에 대해 각 shortest-path edge를 제거한 replacement distance를 계산하고,
> \[
> RI_{st}(e)=\ln(d_{G-e}(s,t)/d_G(s,t))
> \]
> 를 구하는 별도 함수를 작성하라. 이후 edge별 median RI를 집계하고 기존 PF 결과와 edge_id 기준으로 결합하라. Top 5/10/15/20% Jaccard, rank difference, high-PF/low-RI 및 low-PF/high-RI edge 목록을 출력하라. 먼저 소규모 OD pilot으로 검증하고, 기존 파일이나 함수를 덮어쓰지 마라.
