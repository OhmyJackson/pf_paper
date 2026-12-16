# Path Forcedness 아이디어 재검토 로그

작성일: 2026-07-18

## 1. 출발점

기존 작업은 Path Forcedness(PF)를 도로망에서 대안경로가 빈약한 최단경로에 대한 edge-level exposure measure로 제안하는 방향이었다.

초기 정의는 다음과 같았다.

\[
PF_{st}=\ln\left(\frac{L_2(s,t)}{L_1(s,t)}\right)
\]

\[
PF(e)=\operatorname{median}_{(s,t):e\in P_1(s,t)} PF_{st}
\]

여기서 \(L_1\)은 OD의 shortest path cost, \(L_2\)는 second-shortest path cost, \(P_1\)은 shortest path이다.

초기 의도는 특정 edge가 "비용경쟁력 있는 대안경로가 부족한 최단경로들"에 얼마나 노출되어 있는지를 측정하는 것이었다.

## 2. 핵심 문제의식

논의 과정에서 PF라는 개념이 너무 작위적으로 보일 수 있다는 우려가 제기되었다.

RI(replacement-based importance)는 다음처럼 매우 직관적인 질문을 갖는다.

\[
RI_{st}(e)=\ln\left(\frac{d_{G-e}(s,t)}{d_G(s,t)}\right)
\]

즉:

> edge \(e\)를 제거했을 때, 그 edge를 쓰던 OD들의 비용이 얼마나 증가하는가?

반면 PF는:

> edge \(e\)가 포함된 최단경로들이 전반적으로 얼마나 빈약한 대안을 갖는가?

라는 식으로 표현되는데, 이 설명은 edge 자체의 제거 효과를 묻는 것이 아니라 OD-level 대안경로 비용 격차를 edge에 투영하는 방식이므로, 독자가 "억지로 차별성을 만든 것"처럼 받아들일 위험이 있다.

## 3. PF와 RI의 수식적 관계

second-shortest path는 replacement path 관점에서 다음처럼 볼 수 있다.

\[
L_2(s,t)=\min_{e'\in P_1(s,t)} d_{G-e'}(s,t)
\]

따라서:

\[
PF_{st}
=\min_{e'\in P_1(s,t)} RI_{st}(e')
\]

edge-level로 쓰면:

\[
PF(e)
=
\operatorname{median}_{(s,t):e\in P_1(s,t)}
\left[
\min_{e'\in P_1(s,t)} RI_{st}(e')
\right]
\]

\[
RI(e)
=
\operatorname{median}_{(s,t):e\in P_1(s,t)}
\left[
RI_{st}(e)
\right]
\]

즉 PF와 RI의 차이는 기본 replacement-path 정보의 차이가 아니라 aggregation order의 차이에 가깝다.

- PF: OD별 best alternative penalty를 먼저 고른 뒤 shortest-path edge에 귀속
- RI: focal edge \(e\)의 removal penalty를 직접 OD에 걸쳐 집계

이 관계는 PF가 RI와 독립적인 새로운 개념이라기보다, RI 계열 정보의 한 요약/투영 방식일 수 있음을 보여준다.

## 4. PF novelty에 대한 판단

PF의 novelty는 약하다고 판단했다.

이유는 다음과 같다.

1. \(L_2/L_1\) 자체는 기존 alternative path gap, detour ratio, second-shortest path penalty와 겹친다.
2. OD-level 값을 shortest-path edge에 귀속하는 것은 select-link analysis 또는 exposure mapping처럼 보일 수 있다.
3. PF와 RI의 차이는 상당 부분 path overlap / route similarity / replacement path 문헌으로 설명될 수 있다.
4. "PF가 RI의 blind spot을 보완한다"는 논리 역시 route redundancy, link criticality, route diversity 문헌과 이미 강하게 연결된다.

따라서 PF를 "새로운 critical edge metric" 또는 "새로운 vulnerability measure"로 제시하는 것은 방어력이 낮다.

## 5. 검토한 대안 1: PF를 보조 지표로 낮추기

PF를 "Path Forcedness"라는 강한 이름 대신 다음과 같은 표현으로 낮추는 방안을 검토했다.

- Alternative-Route Gap Exposure
- Route-Alternative Exposure
- Alternative-Poor Trip Exposure
- Edge Exposure to Alternative-Route Gaps

이 경우 PF는 standalone criticality measure가 아니라:

> OD-level alternative-route gap을 shortest-path edge에 투영하여, 대안경로가 빈약한 이동들이 어느 구간에 집중되는지 보여주는 보조 진단 지표

가 된다.

하지만 이 방식도 novelty가 충분하지 않다고 판단했다. "기존 OD-level 대안경로 비용 격차를 edge map으로 투영한다"는 응용적 contribution은 가능하지만, 강한 논문 기여로 보기에는 약하다.

## 6. 검토한 대안 2: RI decomposition

RI를 두 성분으로 분해하는 방법도 검토했다.

\[
RI_{st}(e)=
\ln\left(\frac{L_2}{L_1}\right)
+
\ln\left(\frac{d_{G-e}}{L_2}\right)
\]

즉:

\[
RI_{st}(e)=
\text{OD-level alternative gap}
+
\text{edge-specific excess replacement penalty}
\]

이 분해는 높은 RI가 OD 자체의 대안 부족 때문인지, focal edge의 국소적 우회 곤란성 때문인지 구분할 수 있게 한다.

논리적으로는 방어력이 있지만, 이 역시 path overlap / route similarity / replacement path 해석의 연장선에 있어 novelty가 크지 않다고 보았다.

## 7. 검토한 대안 3: overlap-constrained alternative path

기존 \(L_2\)가 \(P_1\)과 매우 많이 겹치는 경로를 second-shortest path로 인정한다는 점에 주목하여 다음 정의를 검토했다.

\[
L_2^{\theta}(s,t)
=
\min_{P\neq P_1,\; overlap(P,P_1)\le \theta}
cost(P)
\]

이는 최단경로와 충분히 덜 겹치는 경로 중 가장 짧은 대안을 의미한다.

관련 아이디어:

\[
A^\theta_{st}
=
\ln\left(\frac{L_2^\theta(s,t)}{L_1(s,t)}\right)
\]

\[
A^\theta_{st}-A_{st}
=
\ln\left(\frac{L_2^\theta}{L_2}\right)
\]

이 값은 기존 second-shortest path를 대안으로 인정했을 때 route redundancy를 얼마나 과대평가했는지 나타낼 수 있다.

그러나 이 방향 역시 기존 alternative routing 문헌과 강하게 겹친다.

관련 문헌군:

- Alternative Routes in Road Networks
- k-shortest paths with limited overlap
- dissimilar paths
- path-size / route overlap correction
- route similarity in link criticality

따라서 \(L_2^\theta\) 자체를 새로운 방법론으로 제시하기는 어렵다고 판단했다.

## 8. 검토한 대안 4: cost-overlap trade-off frontier

\(L_2^\theta\)는 독립성과 효율성 사이의 trade-off를 포함한다.

각 경로 \(P\)에 대해:

\[
x(P)=overlap(P,P_1)
\]

\[
y(P)=\frac{cost(P)}{cost(P_1)}
\]

를 계산하면, OD별 대안경로의 cost-overlap frontier를 만들 수 있다.

연구 질문은 다음처럼 바뀔 수 있다.

> 도로망에서 route independence와 route efficiency 사이의 trade-off는 얼마나 가파른가?

하지만 이 역시 alternative route quality 평가에서 이미 많이 다뤄진 주제다. 단순히 \(\theta\)별 그래프를 그리거나 sensitivity를 제시하는 것은 novelty가 낮다.

## 9. 검토한 대안 5: edge addition으로 경로 의존성 완화

기존 RI가 edge removal을 본다면, 반대로 candidate edge addition을 통해 기존 경로 의존성을 낮추는 방향을 검토했다.

일반적인 network design objective는 다음과 같다.

\[
\min_{a\in C} \sum_{(s,t)} q_{st} L_{1,G+a}(s,t)
\]

또는 total travel time saving을 최대화한다.

반면 검토한 방향은:

> 전체 통행비용을 줄이는 edge가 아니라, 기존 최단경로 corridor에 대한 의존성을 낮추는 edge를 추가한다.

예시 objective:

\[
\Delta A^\theta(a)
=
\sum_{(s,t)} q_{st}
\left[
A^\theta_{st}(G)-A^\theta_{st}(G+a)
\right]
\]

그러나 이 역시 redundancy-oriented network design, route diversity network design, link addition for resilience 문헌과 겹친다.

관련 문헌군:

- enhancing network resilience by adding redundancy to road networks
- discrete network design problem
- segment-level redundancy with link addition
- route diversity / distinct alternative route optimization

따라서 "edge removal이 아니라 edge addition을 본다"만으로는 novelty가 부족하다.

## 10. 검토한 대안 6: \(\theta\)별 후보 edge 제시

정책 기준으로서 \(\theta\)를 여러 값으로 두고, 각 기준에서 좋은 added edge 후보를 제시하는 방안도 검토했다.

하지만 이 역시:

- limited-overlap alternative routing
- redundancy-oriented link addition
- parameter sensitivity analysis

의 조합으로 보일 가능성이 높다.

따라서 \(\theta\)별 후보 edge plot이나 ranking 자체는 실용적 결과물일 수 있으나, 논문의 핵심 novelty로는 약하다고 판단했다.

## 11. 남는 가능성: topology-only에서 가능한 연구 축

도메인 특수성, 수요, 재난, equity, 응급 접근성 등을 제외하고 topology-only로 남는 가능성은 주로 다음 쪽이다.

### 11.1 계산 방법론

모든 후보 edge addition에 대해 limited-overlap alternative redundancy 개선 효과를 naive하게 재계산하면 매우 무겁다.

가능한 질문:

> 모든 candidate edge \(a\)에 대해 \(\Delta A^\theta(a)\)를 빠르게 screening할 수 있는가?

즉:

\[
G \rightarrow G+a
\]

일 때, overlap-constrained alternative gap의 변화를 incremental하게 계산하거나 pruning할 수 있는 알고리즘이 있다면 방법론적 contribution이 될 수 있다.

### 11.2 기존 criticality 감소를 최소 edge addition으로 달성하는 augmentation 문제

예:

\[
\min_{S\subset C,\ |S|\le k}
\max_{e\in E}
RI_{G+S}(e)
\]

또는:

\[
\max_{S\subset C,\ |S|\le k}
\sum_{e\in E_{\text{critical}}}
\left[
RI_G(e)-RI_{G+S}(e)
\right]
\]

하지만 이것도 graph augmentation / resilience optimization 문헌과 겹치므로, 단순 formulation이 아니라 복잡도, approximation, greedy guarantee, pruning rule 등이 필요하다.

### 11.3 representation sensitivity

OSM 기반 도로망 분석은 다음 선택에 민감하다.

- intersection simplification
- one-way 처리
- parallel edge 처리
- turn restriction
- edge weight 정의
- candidate edge 생성 방식
- OD sampling 방식

따라서:

> topology-based redundancy-improving link recommendations are unstable under common graph construction choices

를 체계적으로 보이는 reproducibility/sensitivity 논문은 가능하다. 다만 여러 graph construction variant를 비교해야 한다.

## 12. 최종 판단

현재까지 논의한 내용만으로는 PF를 중심으로 한 논문을 만들기 어렵다고 판단했다.

특히 graph topology와 shortest-path family 안에서:

- second-shortest gap
- overlap-constrained alternative
- cost-overlap trade-off
- edge addition for redundancy
- theta sensitivity
- RI-removal vs edge-addition comparison

은 모두 기존 문헌과 강하게 연결된다.

따라서 PF는 논문 아이디어로는 폐기하는 것이 맞다.

단, 지금까지의 분석은 버릴 필요는 없다. LinkedIn 글이나 연구 회고로는 좋은 소재가 될 수 있다.

가능한 글의 주제:

1. "새 지표를 만들었다고 생각했지만, 기존 문헌을 따라가 보니 아이디어가 작아지는 과정"
2. "Research is often not about defending an idea, but learning when to retire it"
3. "Path Forcedness를 버리게 된 이유: novelty, interpretability, and literature overlap"
4. "논리적으로 방어 가능한 아이디어와 연구 필요성이 충분한 아이디어는 다르다"
5. "Graph metric 아이디어가 기존 topology literature에 흡수되는 과정"

## 13. 한 문장 결론

PF는 수식적으로 설명 가능하고 RI와 다른 ranking을 만들지만, 그 차이는 기존 alternative path, route overlap, redundancy, replacement path 문헌으로 충분히 설명될 수 있어 독립적인 논문 contribution으로는 약하다. 따라서 PF를 새 지표로 제안하는 논문은 중단하고, 향후에는 계산 방법론, 실제 정책 도메인, 외부 데이터, 또는 reproducibility/sensitivity 분석 중 하나를 추가하지 않는 한 topology-only 논문으로 확장하지 않는 것이 좋다.

