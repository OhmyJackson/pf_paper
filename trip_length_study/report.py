from html import escape
import json
import pandas as pd
from aggregate import here,out,metrics

names={'ilsan':'일산동구','junggu':'서울 중구'}
labels=dict(zip(metrics,['절대 평균','절대 중앙값','상대 평균','상대 중앙값','로그 상대 평균','로그 상대 중앙값']))
def read(name):return pd.read_csv(out/(name+'.csv'))
def table(df):
    return df.to_html(index=False,border=0,float_format=lambda x:f'{x:,.3f}')
def pivot_summary():
    rows=[]
    for c,city in names.items():
        def sub(name):
            d=read(name);return d[d.city==c]
        base=lambda d:d[(d.scope=='common')&(d.threshold==4)]
        od=sub('od_groups').set_index('group');coverage=sub('coverage')
        sets=base(sub('top_sets')).set_index('metric');sens=base(sub('sensitivity')).set_index('metric')
        om=base(sub('omission')).query("group=='Q1'").set_index('metric')
        dist=base(sub('distance_pairs')).query("a=='Q1' and b=='Q5'").set_index('metric')
        rows.append({'지역':city,'도달 가능 OD':od.at['ALL','od'],
            '공통 도로(4건)':coverage.query("group=='ALL' and threshold==4").common.iloc[0],
            '공통 도로(20건)':coverage.query("group=='ALL' and threshold==20").common.iloc[0],
            'Q1–Q5 ρ (절대 평균)':dist.at['abs_mean','rho'],
            'Q1–Q5 ρ (상대 평균)':dist.at['rel_mean','rho'],
            '순위 SD 중앙값 · 절대 평균':sens.at['abs_mean','median_rank_sd'],
            '순위 SD 중앙값 · 상대 평균':sens.at['rel_mean','median_rank_sd'],
            'Q1 상위 누락률(%) · 절대 평균':100*om.at['abs_mean','miss_share'],
            'Q1 상위 누락률(%) · 상대 평균':100*om.at['rel_mean','miss_share'],
            '한 분위 이상 상위 · 절대 평균':sets.at['abs_mean','union'],
            '다섯 분위 모두 상위 · 절대 평균':sets.at['abs_mean','intersection']})
    return pd.DataFrame(rows)

def main():
    summary=pivot_summary();summary.to_csv(out/'regional_summary.csv',index=False,encoding='utf-8-sig')
    observations=read('observation_distribution')
    for c in names:
        raw=read('od_groups').query("city==@c and group!='ALL'")
        for name,col in [('absolute','obs_abs_mean'),('relative','obs_rel_mean'),('log_relative','obs_log_mean')]:
            import numpy as np
            a=observations.query('city==@c and measure==@name')
            np.testing.assert_allclose(a['mean'],raw[col])
    panels={'hist':'분포 · 히스토그램','kde':'분포 · KDE','box':'분포 · 박스플롯','rho':'거리 집단 간 순위상관',
            'jaccard':'거리 집단 간 상위 도로 중복률','profiles':'동일 도로 순위 변화','volatility':'절대·상대 순위 변동성',
            **{'omitted_'+m:'통합 시 누락 지도 · '+labels[m] for m in metrics},'types':'거리 집단별 취약성 유형 지도'}
    captions={'hist':'분위마다 평가 가능한 방향 도로를 동일 가중했다. 빈도는 각 분위 전체 도로 수로 나눴다.',
              'kde':'0점 질량을 분리하고 양수 관측에 반사 KDE를 적용했다. 절대 지표와 상대 지표의 가로축 단위가 다르다.',
              'box':'수염은 1.5 IQR까지이며, 극단값을 포함한 백분위수는 분포표에서 확인할 수 있다.',
              'rho':'각 분위에서 모두 유효 관측 4건 이상인 도로의 Spearman 상관.',
              'jaccard':'두 분위 상위 도로 목록의 교집합 크기를 합집합 크기로 나눴다.',
              'profiles':'두 극단 사례와 같은 도로 100개의 순위 궤적을 보여준다. 각 도로의 전체 값은 프로파일 표에 있다.',
              'volatility':'도로별 다섯 백분위 순위의 표준편차를 구한 뒤 중앙값을 표시했다.',
              'types':'색은 공통 도로에서 관측된 상위 출현 패턴이다. 회색 배경은 전체 도로망이다.'}
    body=['''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>OD 통행거리와 도로 취약성</title><style>body{font:16px/1.65 system-ui,sans-serif;max-width:1120px;margin:32px auto;padding:0 18px;color:#20313b;background:#fcfcfa}h1{font-size:clamp(25px,4vw,40px);line-height:1.22}h2{margin-top:2em;color:#174e61}section,details{margin:1.3em 0}summary{cursor:pointer}a{color:#175777}figure{margin:18px 0}img{width:100%;height:auto}select{font:inherit;padding:.35em;margin-right:1em}table{border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:5px 12px;text-align:right;border-bottom:1px solid #d6dedf;white-space:nowrap}.scroll{overflow:auto}small,figcaption{color:#465f6c}li{margin-bottom:.5em}</style>
    <h1>Trip-Length Dependence of Road-Link Criticality</h1><p>A Comparison of Absolute and Relative Detour Costs · 일산동구와 서울 중구</p>
    <h2>두 지역 비교</h2>''',table(summary.set_index('지역').T.rename_axis('지표').reset_index()),
    '''<h2>연구질문별 결과</h2>
    <ol><li><b>분포.</b> 도로 제거–OD 관측 기준으로 Q1에서 Q5로 평균 절대 증가량은 일산동구 20.09→33.73 GCU, 서울 중구 12.83→15.22 GCU였다. 중간 분위의 움직임은 단조롭지 않았다. 같은 관측에서 평균 상대 증가율은 일산동구 20.50→5.31%, 서울 중구 20.07→4.69%로 두 지역 모두 다섯 분위에 걸쳐 감소했다. 이는 거리별로 원래 일반화 비용도 증가하는 상황에서의 기술통계다.</li>
    <li><b>같은 도로의 순위.</b> 공통 도로에서 절대 평균 RI의 Q1·Q5 순위상관은 일산동구 0.831, 서울 중구 0.800이었다. 같은 비교의 상위 목록 Jaccard는 0.597과 0.381이었다. 전체 순위의 유사성과 최상위 도로의 일치는 서로 다른 정도로 나타났다.</li>
    <li><b>정규화와 집계.</b> 평균을 고정하면 상대 증가율에서 거리별 순위 표준편차의 중앙값이 두 지역 모두 가장 컸고, 로그 변환 후 낮아졌다. 중앙값에서도 상대 지표가 절대 지표보다 높았으나 차이는 작아졌다. 20건 기준에서도 평균 지표의 순서는 유지됐다. 전체 OD에서 절대 평균을 중앙값으로 바꾸면 평균 절대 백분위 차이는 8.33·7.62%p였고, 상대 평균을 로그 상대 평균으로 바꾸면 1.61·1.45%p였다(일산동구·서울 중구 순).</li>
    <li><b>통합 시 누락.</b> 절대 평균 RI로 한 분위 이상 상위인 도로 중 통합 상위에서 빠진 수는 일산동구 140/517, 서울 중구 169/473이었다. 다섯 분위 모두 상위인 도로는 265개와 153개였다. 상대 평균 RI에서는 Q1 상위 누락률이 각각 40.8%, 37.9%였다. 전체 적격 도로에서 각자 순위를 산출하면 절대 평균 Q1 누락률은 19.5%, 23.4%로 달라진다.</li>
    <li><b>공간·구조적 특성.</b> 절대 평균 RI의 상위 출현 조합은 두 지역에서 각각 26·27개였다(00000 포함). 일산동구의 전 분위 상위 도로 265개 중 154개는 고봉동에 있었고, 서울 중구의 153개 중 39개는 을지로동에 있었다. 일산동구 전 분위 상위 도로의 길이 중앙값은 180.6 m, 어느 분위에서도 상위에 들지 않은 도로는 62.1 m였다. 서울 중구에서는 61.2 m와 48.7 m였다. 두 지역 모두 이 집단들의 시점 차수 중앙값은 3이었다. 동별 수는 방향 엣지 수이며, 인과효과나 개별 동의 위험률을 뜻하지 않는다.</li></ol>
    <h2>그림</h2><label>지역 <select id="city"><option value="ilsan">일산동구</option><option value="junggu">서울 중구</option></select></label><label>주제 <select id="panel">''',
    ''.join(f'<option value="{k}">{v}</option>' for k,v in panels.items()),
    '''</select></label><figure><img id="figure" src="figures/ilsan_hist.png" alt="거리 분위별 RI 분포"><figcaption id="caption"></figcaption></figure>
    <h2>비교 기준</h2><p>Q1과 Q5는 각 도시 내 물리적 통행거리의 하위·상위 20%다. 최소비용 경로에 동률이 있으면 그중 물리적 길이가 가장 짧은 경로의 길이로 분위만 정한다. 주 분석은 모든 분위에서 유효 OD가 4건 이상인 공통 도로 집합이다. 20건 기준과 분위별 전체 적격 집합도 같은 방식으로 산출했다. 지도에서 반대 방향을 구별할 수 있도록 선을 6 m 옆으로 표시했다.</p>''']
    for key,desc in [('od_groups','거리 경계·OD 수·기본비용·단절'),('observation_distribution','OD–도로 관측의 우회비용 분포'),
                      ('coverage','4건·20건 기준별 공통 도로와 제외율'),('sensitivity','산식별 순위 민감도'),('top_sets','합집합·교집합·분위 단독 상위')]:
        body+=['<details><summary>'+desc+'</summary><div class="scroll">'+table(read(key))+'</div></details>']
    body+=['<h2>전체 자료</h2><p><a href="README.md">산식·검증·재현 절차 및 데이터 설명</a></p><ul>']
    for path in sorted(out.iterdir()):
        body.append('<li><a href="results/'+escape(path.name)+'">'+escape(path.name)+'</a></li>')
    body+=['</ul><script>const captions='+json.dumps(captions,ensure_ascii=False)+''';
    function update(){let c=document.getElementById('city'),p=document.getElementById('panel'),f=document.getElementById('figure');
    f.src='figures/'+(p.value==='volatility'?'volatility':c.value+'_'+p.value)+'.png';
    f.alt=c.selectedOptions[0].text+' '+p.selectedOptions[0].text;
    document.getElementById('caption').textContent=captions[p.value]||'붉은 도로는 해당 분위에서 상위 10%이면서 전체 OD 상위 목록에서 빠진 방향 도로다.'}
    document.getElementById('city').onchange=update;document.getElementById('panel').onchange=update;update();</script></html>''']
    html=''.join(body).replace('<h2>그림</h2>','''<h2>관측별 집계와 도로별 집계</h2>
    <p>공통 도로마다 동일한 가중치를 주어 절대 평균 RI를 다시 평균하면 Q1→Q5에서 일산동구는 24.97→16.55 GCU, 서울 중구는 11.23→8.27 GCU였다. 반면 개별 도로–OD 관측에 동일한 가중치를 주면 두 도시 모두 Q5 값이 Q1보다 컸다. 후자의 평균에는 해당 분위에서 유효 OD가 많은 도로가 더 큰 비중으로 들어간다. 두 집계의 모집단과 가중치가 다르므로 구분해 해석한다.</p>
    <h2>순위 프로파일의 모양</h2><p>절대 평균 RI의 Q1→Q5 네 단계에서 5%p 이내 변화를 평탄으로 두고 순위 이동의 부호를 집계했다. 두 번 이상 방향이 바뀐 도로는 일산동구 201개, 서울 중구 33개였다. 상위 10% 이탈·재진입은 각각 29개, 23개다. 전체 순위의 굴곡과 상위 목록 재진입은 별개의 기준이다. 무시 폭이 0일 때의 결과도 별도 표에 포함했다.</p><h2>그림</h2>''')
    (here/'index.html').write_text(html,encoding='utf8')

if __name__=='__main__':main()
