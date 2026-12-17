from itertools import combinations
from collections import defaultdict
import numpy as np
import pandas as pd
from aggregate import out, root, metrics

groups=['Q1','Q2','Q3','Q4','Q5','ALL']
quints=groups[:5]
def pattern(bits):
    where=np.flatnonzero(bits)
    if not len(where):return 'never'
    if len(where)==5:return 'always'
    if np.any(np.diff(where)>1):return 'intermittent'
    if where[0]==0:return 'short'
    if where[-1]==4:return 'long'
    return 'middle'

def compare(a,b,ta,tb):
    ix=a.index.intersection(b.index)
    inter=len(ta&tb)
    return dict(paired=len(ix),rho=a.loc[ix].corr(b.loc[ix],method='spearman'),
                a_top=len(ta),b_top=len(tb),overlap=inter,jaccard=inter/len(ta|tb),
                share_a=inter/len(ta),share_b=inter/len(tb))

def main():
    tables=defaultdict(list)
    for city in ['ilsan','junggu']:
        raw=pd.read_csv(out/f'{city}_edge_RI.csv').set_index('edge_id')
        geometry=pd.read_csv(root/'all_od'/f'{city}_predictions.csv').set_index('edge_id')
        feat=pd.read_csv(root/'node_cost'/f'{city}_features.csv').set_index('edge_id')
        structure=geometry[['physical_id','length_m','dong','highway']].join(feat[['road_rank','major_share','area1pct_edges_rel','u_degree','v_degree']])
        profiles=[];diffs=[];members=[]
        for threshold in [4,20]:
            data={g:raw[(raw.group==g)&(raw.n>=threshold)].copy() for g in groups}
            common=sorted(set.intersection(*(set(data[g].index) for g in quints)))
            for g,d in data.items():
                tables['coverage'].append(dict(city=city,threshold=threshold,group=g,all_network=len(geometry),
                    eligible=len(d),common=len(common),excluded_from_eligible=len(d)-len(common),
                    excluded_fraction=1-len(common)/len(d),excluded_from_network=len(geometry)-len(common),
                    network_excluded_fraction=1-len(common)/len(geometry)))
            for scope in ['common','available']:
                sector={g:(d.loc[common] if scope=='common' else d) for g,d in data.items()}
                base=dict(city=city,threshold=threshold,scope=scope)
                ranks={g:sector[g][metrics].rank(method='average',pct=True)*100 for g in groups}
                top={g:{} for g in groups}
                for g,d in sector.items():
                    for m in metrics:
                        x=d[m];q=x.quantile([.01,.05,.1,.25,.5,.75,.9,.95,.99])
                        top[g][m]=set(x.index[x>=q[.9]])
                        tables['distribution'].append(dict(**base,group=g,metric=m,n=len(x),mean=x.mean(),
                            median=x.median(),sd=x.std(),zero_share=(x==0).mean(),top_n=len(top[g][m]),
                            **{f'p{round(100*k):02d}':v for k,v in q.items()}))
                    block={}
                    for a,b in combinations(metrics,2):
                        rec=compare(d[a],d[b],top[g][a],top[g][b])
                        diff=ranks[g][b]-ranks[g][a];block[b+'__minus__'+a]=diff
                        tables['formula_pairs'].append(dict(**base,group=g,a=a,b=b,mean_abs_rank_diff=diff.abs().mean(),**rec))
                    diffs.append(pd.DataFrame(block).assign(**base,group=g).reset_index())
                for m in metrics:
                    rank=pd.concat([ranks[g][m].rename(g) for g in quints],axis=1)
                    val=pd.concat([sector[g][m].rename('ri_'+g) for g in quints],axis=1)
                    rank['rank_sd']=rank[quints].std(axis=1,ddof=0,skipna=False)
                    rank['rank_range']=rank[quints].max(axis=1,skipna=False)-rank[quints].min(axis=1,skipna=False)
                    rank['Q5_minus_Q1']=rank.Q5-rank.Q1
                    rank['direction_reversals']=rank[quints].apply(lambda row:reversals(row.to_numpy()),axis=1)
                    for a,b in combinations(quints,2):
                        tables['distance_pairs'].append(dict(**base,metric=m,a=a,b=b,
                            **compare(sector[a][m],sector[b][m],top[a][m],top[b][m])))
                    for g in quints:
                        group=top[g][m];pooled=top['ALL'][m];retained=len(group&pooled)
                        tables['omission'].append(dict(**base,metric=m,group=g,top=len(group),retained=retained,
                            retained_share=retained/len(group),missed=len(group)-retained,miss_share=1-retained/len(group)))
                    flags=pd.DataFrame({g:rank.index.isin(top[g][m]) for g in quints},index=rank.index)
                    pooled_flag=rank.index.isin(top['ALL'][m])
                    code=flags.astype(int).astype(str).agg(''.join,axis=1)
                    category=flags.apply(lambda r:pattern(r.values),axis=1)
                    available=rank[quints].notna().sum(axis=1)
                    summary=dict(**base,metric=m,union=(flags.sum(axis=1)>0).sum(),intersection=flags.all(axis=1).sum(),
                        **{'only_'+g:(flags[g]&(flags.sum(axis=1)==1)).sum() for g in quints},
                        any_missed=((flags.sum(axis=1)>0)&~pooled_flag).sum())
                    tables['top_sets'].append(summary)
                    series=rank.rank_sd.dropna()
                    tables['sensitivity'].append(dict(**base,metric=m,complete=len(series),mean_rank_sd=series.mean(),
                            median_rank_sd=series.median(),median_range=rank.rank_range.median(),avg_abs_Q5_Q1=rank.Q5_minus_Q1.abs().mean()))
                    profiles.append(rank.join(val).assign(**base,metric=m,top_pattern=code,
                        profile_type=category.where(available==5,'incomplete'),eligible_groups=available,pooled_top=pooled_flag).reset_index())
                    members.append(flags.assign(**base,metric=m,pooled_top=pooled_flag,eligible_groups=available).reset_index())
                    if scope=='common':
                        design=structure.loc[rank.index].assign(profile_type=category,top_pattern=code)
                        for label,part in design.groupby('profile_type'):
                            tables['type_attributes'].append(dict(**base,metric=m,profile_type=label,n=len(part),
                                share=len(part)/len(design),**{k+'_median':part[k].median() for k in
                                ['length_m','road_rank','major_share','area1pct_edges_rel','u_degree','v_degree']}))
                        for col in ['dong','highway']:
                            stat=design.groupby(['profile_type',col],dropna=False).size().rename('n').reset_index().rename(columns={col:'value'})
                            stat['within_type_share']=stat.n/stat.groupby('profile_type').n.transform('sum')
                            stat['within_area_or_class_share']=stat.n/stat.groupby('value').n.transform('sum')
                            tables['type_locations_classes']+=stat.assign(**base,metric=m,attribute=col).to_dict('records')
                        tables['profile_patterns']+=design.top_pattern.value_counts().rename_axis('pattern').reset_index(name='n').assign(**base,metric=m).to_dict('records')
        pd.concat(profiles).to_csv(out/f'{city}_profiles.csv.gz',index=False)
        pd.concat(diffs).to_csv(out/f'{city}_formula_rank_differences.csv.gz',index=False)
        pd.concat(members).to_csv(out/f'{city}_top_membership.csv.gz',index=False)
        print(city,flush=True)
    for name,rows in tables.items():pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)

def reversals(x):
    if not np.isfinite(x).all():return np.nan
    d=np.sign(np.diff(x));d=d[d!=0]
    return int((d[1:]!=d[:-1]).sum())

if __name__=='__main__':main()
