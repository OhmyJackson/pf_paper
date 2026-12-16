# Road Network Vulnerability MVP 관리 계획

작성일: 2026-08-17

## 1. 방향 전환

LinkedIn 글 작성은 일단 보류한다.

우선순위는 다음으로 바꾼다.

> 행정구역을 선택하면 사전 계산된 도로망 취약성 결과를 지도에서 탐색할 수 있는 MVP URL을 만든다.

즉 지금부터의 작업은 콘텐츠 작성이 아니라, 실제로 보여줄 수 있는 데모 모델과 웹 MVP 구축이다.

## 2. 프로젝트를 두 트랙으로 분리

### Track A. Python 분석 패키지

GitHub repo:

`OhmyJackson/road-network-vulnerability-map`

역할:

- OSMnx/NetworkX 기반 도로망 분석
- 행정구역별 도로망 로드
- OD 샘플링
- betweenness / RI / PF-style exposure 계산
- GeoJSON / JSON / CSV export

패키지 이름:

`roadfrag`

핵심 CLI 목표:

```bash
roadfrag build-region "Pocheon-si, South Korea" --id pocheon-si
roadfrag build-index public/data
```

출력:

```text
public/data/
  regions.json
  pocheon-si/
    edges.geojson
    summary.json
    top_edges.json
```

### Track B. MVP 웹 데모

역할:

- 행정구역 선택 UI
- 사전 계산된 GeoJSON 로드
- 지도 네트워크 표시
- 지표별 취약 edge 색상/두께 표시
- Top-k 필터
- edge 클릭 시 상세 정보 표시

중요 원칙:

> 웹앱은 무거운 네트워크 계산을 하지 않는다. 웹앱은 사전 계산 결과를 조회하고 시각화만 한다.

권장 배포:

- 1차: GitHub Pages
- URL 예시: `https://ohmyjackson.github.io/road-network-vulnerability-map/`
- 2차: Vercel 또는 별도 도메인

## 3. 같은 repo 안에서 분리 관리

초기에는 별도 repo를 만들기보다, 현재 작업공간 안의 별도 디렉터리로 나눈다.

현재 MVP 작업 폴더:

`road-network-vulnerability-map/`

이유:

- Python package와 demo data의 관계가 강하다.
- GitHub Pages 배포가 간단하다.
- README에서 패키지와 데모를 한 번에 설명할 수 있다.
- MVP 단계에서는 repo를 나누면 관리 비용이 커진다.

추천 구조:

```text
road-network-vulnerability-map/
  README.md
  pyproject.toml
  src/
    roadfrag/
      __init__.py
      analysis.py
      cli.py
      export.py
      graph.py
      metrics.py
      od.py
  tests/
    test_metrics_small_graph.py
  examples/
    build_pocheon_demo.py
  public/
    data/
      regions.json
      pocheon-si/
        edges.geojson
        summary.json
        top_edges.json
  demo/
    package.json
    index.html
    src/
      App.tsx
      map.ts
      styles.css
```

나중에 사용자가 늘거나 웹앱이 커지면 다음처럼 분리한다.

- `roadfrag`: Python package
- `roadfrag-demo`: web viewer
- `roadfrag-data`: precomputed region datasets

## 4. MVP 범위

### MVP 0.1

목표:

> 포천시 하나를 대상으로, 사전 계산된 도로망 취약성 지도를 URL에서 볼 수 있게 한다.

포함:

- 포천시 도로망 edge GeoJSON
- betweenness score
- PF-style exposure score
- RI score는 계산량이 너무 크면 top sample 또는 pilot version으로 시작
- metric toggle
- Top 20 / Top 50 / Top 100 필터
- edge click popup
- summary panel

제외:

- 전국 행정구역 전체 지원
- 실시간 OSMnx 계산
- 사용자 업로드 OD
- 로그인/계정
- 서버 API
- DB

### MVP 0.2

목표:

> 여러 행정구역을 선택할 수 있게 한다.

후보 지역:

- 포천시
- 고양시 일산동구
- 부산 남구

추가 기능:

- `regions.json` 기반 행정구역 선택
- 지역별 summary 비교
- metric overlap 카드

### MVP 0.3

목표:

> 분석 패키지와 웹 데모를 하나의 반복 가능한 파이프라인으로 연결한다.

추가 기능:

- `roadfrag build-region`
- `roadfrag build-demo-data`
- GitHub Actions 또는 수동 script로 demo data 업데이트

## 5. 데이터 스키마

### `regions.json`

```json
[
  {
    "id": "pocheon-si",
    "name": "Pocheon-si",
    "label_ko": "포천시",
    "country": "South Korea",
    "edges_url": "data/pocheon-si/edges.geojson",
    "summary_url": "data/pocheon-si/summary.json",
    "top_edges_url": "data/pocheon-si/top_edges.json"
  }
]
```

### `edges.geojson`

각 edge feature의 properties:

```json
{
  "edge_id": "u_v_key",
  "u": 123,
  "v": 456,
  "key": 0,
  "name": "road name",
  "length": 82.4,
  "betweenness": 0.012,
  "ri": 0.083,
  "pf": 0.041,
  "betweenness_rank": 12,
  "ri_rank": 48,
  "pf_rank": 7,
  "betweenness_pct": 0.98,
  "ri_pct": 0.91,
  "pf_pct": 0.99
}
```

### `summary.json`

```json
{
  "region_id": "pocheon-si",
  "label_ko": "포천시",
  "node_count": 12000,
  "edge_count": 28000,
  "od_count": 1000,
  "metrics": ["betweenness", "ri", "pf"],
  "generated_at": "2026-08-17",
  "notes": "RI and PF are computed from sampled OD pairs."
}
```

## 6. 웹 MVP UX

첫 화면은 랜딩페이지가 아니라 바로 지도 화면이다.

화면 구성:

- 상단 바
  - 프로젝트 이름
  - 선택된 행정구역
  - 데이터 생성일

- 좌측 패널
  - 행정구역 선택
  - 지표 선택
    - Betweenness
    - Replacement Impact
    - Alternative-route Exposure
  - Top-k 선택
    - Top 20
    - Top 50
    - Top 100
    - Top 10%

- 지도
  - 전체 도로망: 얇은 회색
  - 선택 지표 상위 edge: 굵고 선명한 색
  - 클릭 가능한 edge popup

- 우측/하단 패널
  - top vulnerable segments table
  - metric score
  - rank
  - 간단 해석 문장

## 7. 구현 순서

1. 현재 GitHub repo의 package 구조를 로컬로 가져온다.
2. `roadfrag`에 export 모듈을 추가한다.
3. 포천시 하나에 대해 demo GeoJSON을 만든다.
4. `public/data/pocheon-si/`에 결과를 저장한다.
5. `demo/`에 정적 지도 앱을 만든다.
6. GitHub Pages 배포 설정을 한다.
7. URL에서 포천시 지도가 뜨는지 확인한다.
8. 이후 행정구역을 2-3개로 늘린다.

## 8. 작업 관리 원칙

- LinkedIn 글은 MVP URL이 나온 뒤 작성한다.
- 새 지표 설명보다 사용자가 지도에서 보는 경험을 먼저 만든다.
- 실시간 계산은 하지 않는다.
- 행정구역 선택은 조회 UI이며, 분석은 사전 계산 파이프라인이 담당한다.
- MVP에서는 정확한 전국 커버리지보다 end-to-end 완성도를 우선한다.
