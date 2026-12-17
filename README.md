# Path Forcedness

도로망에서 최단 경로와 두 번째로 짧은 경로의 길이 차이를 이용해, 우회 선택지가 제한된 통행이 어떤 도로 구간에 집중되는지 살펴봅니다. 두 경로가 존재하는 출발지·목적지 쌍마다 길이 비율의 자연로그를 구하고, 각 구간을 최단 경로로 이용하는 통행들의 중앙값을 계산합니다.

## 연구 자료

- [전수 OD 기반 최신 RI와 Betweenness](road-network-vulnerability-map/experiments/od_scaling/mean_ri/)에서는 도로 제거 전후의 일반화 비용 차이를 평균해 RI를 계산합니다. [RI 산식별 분류 성능](road-network-vulnerability-map/experiments/od_scaling/ri_class/summary.csv)도 비교할 수 있습니다.

- [일산동구·서울 중구 OD 규모별 계산시간과 XGBoost 정확도](road-network-vulnerability-map/experiments/od_scaling/)에서 5천·1만·2만 5천 쌍 실험과 RI 검증 결과를 확인할 수 있습니다.

- [분석 노트북](notebook.ipynb)과 [계산 코드](pf.py)에서 출발해 [기존 분석 결과](outputs/)를 확인할 수 있습니다.
- [PF와 도로 구간 제거 영향 비교](analysis/pf_vs_replacement_findings.md)에서는 같은 도로망에서 두 지표를 다시 계산했습니다. [순위 산점도](analysis/pf_current_vs_replacement_rank_rank.png)와 [상위 구간 중복률](analysis/pf_current_vs_replacement_topk_overlap.png)을 함께 볼 수 있습니다.
- [개념도](figures/), [논문 노트](notes/), [연구 과정 기록](docs/working-notes/)에는 초기 가설과 이후 재검토 내용이 함께 담겨 있습니다.
- [도로망 취약성 지도](road-network-vulnerability-map/)에는 Python 패키지, 실험 코드, 지도 뷰어 초안이 있습니다. 지역별 지도 데이터와 대용량 학습 결과는 포함하지 않았습니다.

## 비교 분석 실행

저장소 최상위에서 Python 환경에 NetworkX, NumPy, OSMnx, pandas, Matplotlib를 설치하고 실행합니다.

```sh
python3 analysis/compare_pf_replacement.py --max-od 50
```

전체 표본을 처리하려면 `--max-od 50`을 생략합니다. 후속 분석 스크립트는 전체 실행으로 생성한 `analysis/outputs/replacement_comparison/`의 파일을 사용합니다. OSMnx가 불러오는 도로망의 시점에 따라 저장된 결과와 차이가 날 수 있습니다.
