from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde
import pyogrio
import shapely
from aggregate import out,root,metrics,here

figs=here/'figures';figs.mkdir(exist_ok=True)
names={'ilsan':'일산동구','junggu':'서울 중구'}
labels=dict(zip(metrics,['절대 · 평균','절대 · 중앙값','상대 · 평균','상대 · 중앙값','로그 상대 · 평균','로그 상대 · 중앙값']))
palette=['#1a6984','#4b918b','#a39045','#d27740','#a33f55']
types={'always':('전 분위 상위','#692963'),'short':('단거리 쪽 연속 상위','#007eae'),
       'long':('장거리 쪽 연속 상위','#d85629'),'middle':('중간 분위만 연속 상위','#349264'),
       'intermittent':('비연속 상위','#9174d1'),'never':('상위 이력 없음','#dbdfe1')}
qs=['Q1','Q2','Q3','Q4','Q5']
plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'font.size':9,
                     'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white'})
def save(fig,name):
    fig.savefig(figs/(name+'.png'),dpi=140,bbox_inches='tight');plt.close(fig)

def distfig(city,raw,method,limits):
    fig,axes=plt.subplots(2,3,figsize=(11,6),layout='constrained')
    for ax,m in zip(axes.flat,metrics):
        xmax=limits[m]
        samples=[raw.loc[(raw.group==q)&(raw.n>=4),m].dropna().to_numpy() for q in qs]
        if method=='box':
            bp=ax.boxplot(samples,tick_labels=qs,showfliers=False,patch_artist=True)
            for artist,color in zip(bp['boxes'],palette):artist.set_facecolor(color);artist.set_alpha(.65)
            ax.set_ylim(0,xmax)
        else:
            bins=np.linspace(0,xmax,38)
            for q,x,color in zip(qs,samples,palette):
                if method=='hist':
                    y=np.histogram(x,bins=bins)[0]/len(x)
                    ax.stairs(y,bins,color=color,label=q)
                else:
                    pos=x[x>0]
                    if len(pos)>2:
                        kde=gaussian_kde(pos);grid=np.linspace(0,xmax,170)
                        # Reflect at zero; the atom at zero is reported separately.
                        ax.plot(grid,(kde(grid)+kde(-grid))*len(pos)/len(x),color=color,label=q)
            ax.set_xlim(0,xmax)
        ax.set_title(labels[m])
        unit='GCU' if m.startswith('abs') else '무차원'
        if method=='box':ax.set_ylabel(unit)
        else:ax.set_xlabel(unit)
        ax.grid(axis='y',alpha=.15)
    if method!='box':axes.flat[0].legend(ncol=3,fontsize=7)
    titles={'box':'박스플롯 · 수염 1.5 IQR','hist':'히스토그램 · 구간별 도로 비율','kde':'양수부 커널밀도 · 0의 질량은 분포표에 별도 수록'}
    fig.suptitle(names[city]+' | 거리 분위별 RI '+titles[method]+'\n분위별 유효 도로 4건 이상 · 두 지역 공통 표시범위(합산 99백분위까지)')
    save(fig,city+'_'+method)

def heats(city,dist):
    for field,title,low in [('rho','Spearman 순위상관',-1),('jaccard','상위 10% 교집합 / 합집합',0)]:
        fig,axes=plt.subplots(2,3,figsize=(10,6.8),layout='constrained')
        for ax,m in zip(axes.flat,metrics):
            mx=np.eye(5)
            for row in dist[(dist.city==city)&(dist.threshold==4)&(dist.scope=='common')&(dist.metric==m)].itertuples():
                i,j=qs.index(row.a),qs.index(row.b);mx[i,j]=mx[j,i]=getattr(row,field)
            im=ax.imshow(mx,vmin=low,vmax=1,cmap='RdBu_r' if low==-1 else 'Blues')
            for i in range(5):
                for j in range(5):
                    ax.text(j,i,f'{mx[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if mx[i,j]>.7 else '#151515')
            ax.set(xticks=range(5),xticklabels=qs,yticks=range(5),yticklabels=qs,title=labels[m])
        fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.7);fig.suptitle(names[city]+' | '+title+' · 공통 도로, 4건 이상')
        save(fig,city+'_'+field)

def profilefig(city,p):
    fig,axes=plt.subplots(2,3,figsize=(11,6),layout='constrained')
    ids=p.edge_id.drop_duplicates().sample(n=min(100,p.edge_id.nunique()),random_state=42)
    for ax,m in zip(axes.flat,metrics):
        d=p[p.metric==m].set_index('edge_id');a=d.loc[ids,qs]
        ax.plot(qs,a.T,alpha=.13,color='#486477',lw=.65)
        changes=d.Q5_minus_Q1
        for idx,color in [(changes.idxmin(),palette[0]),(changes.idxmax(),palette[-1])]:
            ax.plot(qs,d.loc[idx,qs].astype(float),color=color,lw=2,label=f'도로 {idx}')
        ax.set_ylim(0,102);ax.set_title(labels[m]);ax.legend(fontsize=7);ax.set_ylabel('백분위 순위')
    fig.suptitle(names[city]+' | 동일 도로의 Q1~Q5 순위 · 회색은 공통 도로 100개 표본, 강조선은 양방향 극단 변화')
    save(fig,city+'_profiles')

def maps(city,p):
    _,_,w,ids=pyogrio.raw.read(root/f'node_cost/{city}.gpkg',layer='edges',columns=['edge_id'])
    shape=shapely.from_wkb(w)
    seg={int(i):shapely.get_coordinates(g) for i,g in zip(ids[0],shape)}
    # Shift opposite directed carriageways to opposite sides for legibility.
    shifted={int(i):shapely.get_coordinates(shapely.offset_curve(g,6)) for i,g in zip(ids[0],shape)}
    for i in shifted:
        if len(shifted[i])<2:shifted[i]=seg[i]
    bounds=shapely.total_bounds(shape)
    def base(ax):
        ax.add_collection(LineCollection(list(seg.values()),colors='#e3e6e7',linewidths=.35))
        ax.set(xlim=(bounds[0]-40,bounds[2]+40),ylim=(bounds[1]-40,bounds[3]+40),aspect='equal');ax.axis('off')
    def draw(ax,ids,color,width=.95):
        ax.add_collection(LineCollection([shifted[i] for i in ids],colors=color,linewidths=width))
    for m in metrics:
        d=p[p.metric==m].set_index('edge_id')
        fig,axes=plt.subplots(1,5,figsize=(14,3.9),layout='constrained')
        for j,(ax,q) in enumerate(zip(axes,qs)):
            base(ax); missed=d[d.top_pattern.str[j].eq('1')&~d.pooled_top];draw(ax,missed.index,'#b12f4f')
            ax.set_title(f'{q} · {len(missed):,}개 누락')
        fig.suptitle(names[city]+' | '+labels[m]+' · 해당 분위 상위지만 통합 상위에서 누락된 방향 도로')
        save(fig,city+'_omitted_'+m)
    fig,axes=plt.subplots(2,3,figsize=(11,8),layout='constrained')
    for ax,m in zip(axes.flat,metrics):
        base(ax);d=p[p.metric==m]
        for t,(title,color) in types.items():
            if t!='never':draw(ax,d.loc[d.profile_type==t,'edge_id'],color,.9)
        ax.set_title(labels[m])
    fig.suptitle(names[city]+' | 거리 분위별 상위 10% 출현 유형 · 공통 도로 4건 이상')
    fig.legend(handles=[Line2D([0],[0],color=c,lw=2,label=t) for k,(t,c) in types.items() if k!='never'],
               loc='outside lower center',ncol=5)
    save(fig,city+'_types')

def main():
    raw={c:pd.read_csv(out/f'{c}_edge_RI.csv') for c in names}
    both=pd.concat(raw.values());limits={m:both.loc[both.group!='ALL',m].quantile(.99) for m in metrics}
    dist=pd.read_csv(out/'distance_pairs.csv')
    vol=pd.read_csv(out/'sensitivity.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,city in zip(axes,names):
        for agg,color in [('mean',palette[0]),('median',palette[-1])]:
            for threshold,ls in [(4,'-'),(20,'--')]:
                v=vol[(vol.city==city)&(vol.scope=='common')&(vol.threshold==threshold)].set_index('metric')
                vals=[v.loc[f'{t}_{agg}','median_rank_sd'] for t in ['abs','rel','log']]
                ax.plot(['절대','상대','로그 상대'],vals,marker='o',ls=ls,color=color,label=f'{agg} · {threshold}건')
        ax.set_ylim(bottom=0);ax.legend(fontsize=8);ax.set_title(names[city]);ax.set_ylabel('도로별 순위 표준편차의 중앙값 (%p)')
    fig.suptitle('거리 분위에 따른 순위 변동성 · 공통 도로')
    save(fig,'volatility')
    for city in names:
        for method in ['hist','kde','box']:distfig(city,raw[city],method,limits)
        heats(city,dist)
        p=pd.read_csv(out/f'{city}_profiles.csv.gz',dtype={'top_pattern':str})
        p=p[(p.scope=='common')&(p.threshold==4)]
        profilefig(city,p);maps(city,p)
        print(city,flush=True)

if __name__=='__main__':main()
