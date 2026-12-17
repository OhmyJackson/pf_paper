# Trip-Length Dependence of Road-Link Criticality

두 도시의 병합된 방향 도로에서 최소 일반화 비용 OD 경로의 물리적 길이와 도로 제거 영향을 비교한다. 결과 열람은 index.html에서 시작한다.

## 자료와 관측 단위

한 관측은 하나의 방향 도로와 그 도로를 최적 경로 중 하나 이상에 포함하는 하나의 ordered OD 쌍이다. 최적 경로가 여러 개여도 해당 도로–OD 조합은 한 번 집계한다. 해당 도로를 사용하지 않는 동률 최적 경로가 있으면 비용 증가분은 0이다. 도로 삭제 후 단절되면 유한 관측에서 제외하고 cut에 센다. 경로에 개입하기 전부터 도달 불가능한 OD와 자기 자신으로의 통행은 거리 분위 모집단에서 제외한다. 도로별 통행량이나 인구·종사자 가중치는 적용하지 않는다. 여러 도로에 걸친 관측치를 한꺼번에 요약한 표에서는 하나의 OD가 여러 도로 행에 나타날 수 있다.

원래 경로의 일반화 비용 C와 제거 후 최소비용 C′은 GCU다. 절대 증가량은 C′−C, 상대 증가율은 (C′−C)/C, 로그 비용비는 ln(C′/C)다. rel 결과는 원자료에서 비율로 저장한다. 각 산식은 같은 유효 관측으로 평균 및 중앙값을 별도로 구한다. 짝수 표본의 중앙값은 두 가운데 값의 산술평균이다.

거리 분위 경계는 ri_length의 지역별 기존 전수 OD 경계 그대로다. 최소비용 경로 동률 시 분위 배정에는 그중 물리적 길이가 가장 짧은 경로를 사용한다. 경계 동률은 하위 분위에 포함한다. 모든 길이는 미터로 저장한다. ALL은 유효 관측을 합쳐 직접 계산한다.

## 재현 절차

저장소 최상위의 독립 연구 폴더다. 보고서는 index.html, 분석표는 results/, 그림은 figures/에 있다. 공용 도로망과 전수 OD 자료는 road-network-vulnerability-map/experiments/od_scaling/에서 읽는다. 저장소에서 제외된 all_od 및 ri_length 바이너리 관측 캐시는 전체 재집계 시 필요하다. 이미 저장된 보고서·표·그림은 캐시 없이 열람할 수 있다. PowerShell 7에서 저장소 루트를 작업 경로로 하여 다음을 실행한다.

```powershell
Add-Type -Path trip_length_study/Recover.cs -CompilerOptions '/optimize'
foreach ($city in 'ilsan','junggu') {
    [Recover]::City((Resolve-Path 'road-network-vulnerability-map/experiments/od_scaling').Path,$city,"trip_length_study/cache/$city")
}
python trip_length_study/aggregate.py
python trip_length_study/analyze.py
python trip_length_study/profile_shapes.py
python trip_length_study/observation_quantiles.py
python trip_length_study/figures.py
python trip_length_study/report.py
```

Python 패키지는 numpy, pandas, scipy, matplotlib, shapely, pyogrio다. 그림은 맑은 고딕을 사용한다. 이전 결과·대시보드는 입력으로만 연다. all_od의 목적지 블록별 관측 로그비와 ri_length의 같은 순서의 분위 코드·단절 수를 재사용한다. Recover는 정수 비용 그래프의 SHA-256을 확인한다. 목적지별 최단거리 트리와 최단경로 DAG에서 관측별 OD 인덱스를 복원하며, 단절 수가 있는 엣지에만 트리 바깥으로의 연결성을 검사한다. 우회경로 비용은 저장 로그비와 원비용으로 정수 정밀도에서 복원한다. 분위 코드, 블록별 관측 수·단절 수, 기존 통합·분위별 산식이 일치해야 분석이 진행된다.

## 결과 읽기

- results/*_od.npz는 행=목적지, 열=출발지인 거리(m), 비용(GCU), 도달 가능 여부, 분위 배열이다. *_nodes.csv로 원래 노드 ID에 연결한다. 분위 0은 자기통행 또는 도달 불가다. 도달 불가 셀은 reachable 마스크를 사용한다.
- *_edge_RI.csv는 도로×분위별 n(유효 OD), cut(제거 후 단절 OD), RI 6개를 담는다. 4건 미만인 RI는 결측이다. 20건 기준은 같은 결과에서 n을 필터링한다.
- scope=common은 각 분위에서 모두 최소 건수를 충족한 교집합을 기준으로 ALL까지 다시 순위를 계산한다. available은 각 분위와 ALL의 실제 유효 도로 전체에서 각각 순위를 계산한다. available의 집합 비교에서는 적격성 변화도 결과에 반영된다. available의 Spearman은 두 목록에서 모두 관측되는 도로끼리 계산한다. available 범위에서 다섯 순위의 표준편차·범위는 완전 관측 프로파일에 한해 정의한다.
- 백분위 순위는 평균 동률 순위/집합 크기 × 100으로 높을수록 취약하다. 순위 표준편차는 5개 분위의 모집단 표준편차다. 상위는 90백분위 이상(경계 동점 포함)이다. 겹침률 표는 두 목록 크기, 교집합, Jaccard 및 양 방향 포함률을 제공한다. 누락률의 분모는 해당 분위 상위 목록이다.
- *_profiles.csv.gz에는 도로별 RI·백분위·변동성·비영 기울기의 방향 반전 횟수·상위 출현 패턴을, *_formula_rank_differences.csv.gz에는 뒤 산식에서 앞 산식을 뺀 백분위 차이를 저장한다. *_top_membership.csv.gz는 실제 상위 목록과 pooled_top을 저장한다.
- E는 모든 5비트 출현 패턴을 먼저 집계하고 관측된 패턴만 설명 목적으로 묶는다. always는 11111, short와 long은 각각 Q1 또는 Q5에서 시작하거나 끝나는 연속 상위, middle은 Q2~Q4 안에서 연속 상위, intermittent는 상위에서 이탈했다 재진입, never는 00000이다. 순위 자체의 불규칙성은 방향 반전 횟수와 범위로 별도 기록했다. 이 요약은 잠재 군집을 추정한 결과가 아니다. 유형별 동·도로종류는 빈도 및 분모별 비율을 함께 제공한다.
- 상위 포함 여부와 독립적으로 Q1→Q5의 네 번의 순위 변화를 +, −, 0으로 코딩했다. empirical_rank_shapes.csv는 실제 출현한 모든 시퀀스의 빈도, rank_shape_attributes.csv는 관측 시퀀스를 상승·하락·봉우리·골·다회 반전·평탄으로 묶은 구조 특성이다. 변화 무시 폭을 0 및 5%p로 비교한다. 5%p는 기술적 민감도 기준이며 통계적 유의성 기준이 아니다.
- 그래프·지도는 공통 도로 4건 기준이 기본이며 분포 그래프는 분위별 전체 유효 도로 4건 기준이다. 분포 그림에서 도시 공통 상한 밖의 관측은 표의 요약과 순위에는 포함된다. 지도에서 반대 방향 선을 구분할 수 있도록 6 m 평행 이동했고 위치·권역·계산 지표는 원본을 사용한다.
