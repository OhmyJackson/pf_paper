"""Exact percentiles over finite edge-removal × OD observations; independent of the 4-road screen."""
from aggregate import np,pd,root,here,out

rows=[]
for c in ['ilsan','junggu']:
    ranges=pd.read_csv(out/'od_groups.csv').query('city==@c').set_index('group')
    cache=here/'cache'/c
    cost=np.memmap(cache/'cost.i64',dtype='<i8',mode='r')
    m=len(pd.read_csv(root/'all_od'/f'{c}_targets.csv'))
    # Process one quintile and one measure at a time to bound memory use.
    for j in range(5):
        q='Q'+str(j+1)
        for mode in ['absolute','relative']:
            a=np.empty(int(ranges.at[q,'raw_valid_edge_od']),dtype=np.float64);pos=0
            for f in sorted((root/'all_od'/c).glob('*.bin')):
                bins=np.memmap(root/'ri_length'/c/f.name,dtype='u1',mode='r',offset=20*m)
                ix=bins==j
                lr=np.memmap(f,dtype='<f8',mode='r',offset=24+16*m)[ix]
                keys=np.memmap(cache/f.name,dtype='<i4',mode='r')[ix]
                base=cost[keys];delta=np.rint(base*np.expm1(lr))
                values=delta/(1e6 if mode=='absolute' else base)
                a[pos:pos+len(lr)]=values;pos+=len(lr)
            assert pos==len(a)
            for measure in ([mode,'log_relative'] if mode=='relative' else [mode]):
                if measure=='log_relative':np.log1p(a,out=a)
                quant=np.quantile(a,[.05,.25,.5,.75,.9,.95,.99],overwrite_input=True)
                rows.append(dict(city=c,group=q,measure=measure,n=pos,mean=a.mean(),sd=a.std(ddof=1),
                                 **dict(zip(['p05','p25','p50','p75','p90','p95','p99'],quant))))
        print(c,q,flush=True)
pd.DataFrame(rows).to_csv(out/'observation_distribution.csv',index=False)
