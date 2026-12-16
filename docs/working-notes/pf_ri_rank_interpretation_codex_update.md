# Codex Update — PF vs RI 해석 기준: 절대값보다 순위

## 1. 핵심 결론

Replacement-based RI도 일반적으로 절대 수치 자체보다 다음 용도로 사용된다.

- 동일 네트워크 내부에서 edge 간 상대 비교
- critical edge ranking
- top-k edge 식별
- 공간적 우선순위 도출

따라서 PF와 RI를 비교할 때도 raw score의 절대 크기보다 다음이 더 중요하다.

\[
\operatorname{Rank}_{PF}(e)
\quad \text{vs.} \quad
\operatorname{Rank}_{RI}(e)
\]

즉 두 지표의 실질적 차별성은 값의 대소가 아니라, 어떤 edge를 상위 중요 링크로 식별하는가에 있다.

---

## 2. Raw score 직접 비교가 핵심이 아닌 이유

PF와 RI는 둘 다 네트워크 설정에 강하게 의존한다.

영향 요인:

- 분석 네트워크의 공간 경계
- OD sample
- edge weight 정의
- shortest path definition
- 집계함수
- 연결 단절 처리
- \(n_{\text{path1}}\) filter
- graph version
- 도로망 상세도

따라서 PF=0.1, RI=0.1 같은 수치를 서로 직접 비교하거나, 다른 도시·다른 네트워크의 값과 비교하는 것은 해석력이 제한적이다.

중요한 것은 동일한 분석 조건에서 각 지표가 해당 edge를 몇 위로 평가하는가이다.

---

## 3. 같은 raw score라도 순위는 크게 달라질 수 있음

예:

\[
PF(e)=0.0767
\]

\[
RI(e)=0.0767
\]

raw score는 같지만,

- PF rank = 152
- RI rank = 2030

이라면 실질적으로는:

- PF에서는 상위 edge
- RI에서는 비상위 edge

로 평가된다.

이는 오류가 아니라 PF와 RI가 서로 다른 분포와 집계 구조를 갖기 때문이다.

---

## 4. 왜 분포와 순위가 달라지는가

### PF

\[
PF_{st}
=
\min_{e'\in P_1(s,t)}
RI_{st}(e')
\]

그 후:

\[
PF(e)
=
\operatorname{median}_{(s,t):e\in P_1(s,t)}
PF_{st}
\]

즉 OD별 최소 replacement penalty를 먼저 취한 뒤 shortest-path edge에 재귀속하고 집계한다.

### RI

\[
RI(e)
=
\operatorname{median}_{(s,t):e\in P_1(s,t)}
RI_{st}(e)
\]

즉 focal edge의 edge-specific replacement penalty를 OD에 걸쳐 직접 집계한다.

이 때문에 두 지표는 같은 기초 replacement-path 정보를 사용해도 서로 다른 분포와 순위를 만든다.

---

## 5. 해석의 핵심 전환

잘못된 비교:

> PF raw score가 RI raw score보다 큰가?

> high PF / low RI가 절대값 기준으로 존재하는가?

더 적절한 비교:

> PF 순위는 높지만 RI 순위는 높지 않은 edge가 존재하는가?

> RI 순위는 높지만 PF 순위는 높지 않은 edge가 존재하는가?

따라서 분류명은 다음처럼 사용한다.

- High PF / high RI
- High PF / non-high RI
- Non-high PF / high RI
- Non-high PF / non-high RI

`low RI`라는 표현은 절대값이 낮다는 오해를 만들 수 있으므로 피한다.

---

## 6. PF의 차별성은 rank divergence에 있음

현재 실증 결과:

- Spearman correlation = 0.327
- Top 10% Jaccard = 0.088
- Top 20% Jaccard = 0.186
- High PF / non-high RI edge 다수 존재
- Non-high PF / high RI edge 다수 존재

이 결과는 PF와 RI가 관련은 있지만 동일하지 않으며, 서로 다른 edge 우선순위를 생성함을 보여준다.

핵심 주장:

> PF와 RI는 동일한 replacement-path 정보를 기반으로 하지만, aggregation order가 다르기 때문에 서로 다른 network ranking을 생성한다.

---

## 7. 논문에서 강조할 수 있는 문장

### 한국어

> PF와 RI 모두 절대값 자체보다 네트워크 내부의 상대적 순위와 상위 링크 식별에 활용된다. 따라서 두 지표의 차별성은 raw score의 크기가 아니라, 동일한 edge를 서로 다른 우선순위로 평가한다는 데 있다.

> 동일한 replacement-path 정보에 대해 OD-first aggregation과 edge-first aggregation은 상이한 edge ranking을 생성하며, 이는 두 방식이 서로 다른 네트워크 구조적 우선순위를 포착함을 보여준다.

### 영어

> Both PF and RI are primarily interpreted through within-network rankings rather than their absolute magnitudes. Their distinction therefore lies not in raw score differences, but in the different edge priorities produced by their aggregation structures.

> Although PF and RI are derived from the same underlying replacement-path information, OD-first and edge-first aggregation yield substantially different edge rankings.

---

## 8. 분석에서 우선 확인할 항목

### 필수

- percentile rank
- Top 5/10/15/20% overlap
- rank difference
- representative high PF / non-high RI cases
- representative non-high PF / high RI cases
- \(n_{\text{path1}}\) threshold sensitivity

### 권장

- bootstrap rank stability
- top-k stability across OD resamples
- rank ties 확인
- graph version consistency
- edge median을 구성하는 OD 수 확인

---

## 9. 추가 강건성 검토

순위 차이가 단순한 왜도, ties, 작은 \(n_{\text{path1}}\) 때문에 생긴 것이 아닌지 확인해야 한다.

권장 검토:

1. \(n_{\text{path1}} \ge 3, 5, 10\) 비교
2. OD bootstrap 반복
3. percentile rank confidence interval
4. Top-k inclusion frequency
5. rank-difference stability
6. representative edge의 OD-level contribution 분포

---

## 10. Codex 작업 지침

- PF와 RI raw score를 직접 비교해 high/low를 정하지 말 것
- 각 지표 내부 percentile rank를 기준으로 분류할 것
- `high PF / low RI` 대신 `high PF / non-high RI`를 사용할 것
- rank difference와 top-k overlap을 핵심 결과로 유지할 것
- representative figure에는 반드시 PF rank, RI rank, percentile rank, \(n_{\text{path1}}\)을 함께 표시할 것
- 가능하면 해당 edge를 구성하는 OD-level PF와 RI 분포도 함께 출력할 것
- rank divergence가 \(n_{\text{path1}}\) threshold와 OD resampling에서도 유지되는지 확인할 것

---

## 11. 최종 해석

PF의 의미는 RI보다 더 큰 절대 위험값을 산출하는 데 있지 않다.

PF의 독립적 의미는:

> 동일한 replacement-path 정보에서도 OD-level minimum alternative penalty를 먼저 요약하고 edge에 재귀속함으로써, edge-specific removal impact ranking과 다른 네트워크 우선순위를 생성하는 것

에 있다.

따라서 논문의 실증적 중심은 다음이다.

\[
\operatorname{Rank}_{PF}(e)
\neq
\operatorname{Rank}_{RI}(e)
\]

그리고 이 차이가 구조적으로 해석 가능하고 강건한지를 검증하는 것이다.
