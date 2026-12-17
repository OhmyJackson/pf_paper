from pathlib import Path
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
root=here.parent/'road-network-vulnerability-map'/'experiments'/'od_scaling'
out=here/'results'
out.mkdir(exist_ok=True)
metrics=['abs_mean','abs_median','rel_mean','rel_median','log_mean','log_median']

def aggregate(city):
    cache=here/'cache'/city
    old=root/'all_od'/city
    lengths=root/'ri_length'/city
    edges=pd.read_csv(root/'ri_compare'/f'{city}_comparison.csv',float_precision='round_trip')
    prev=pd.read_csv(root/'ri_length'/f'{city}_ri.csv',float_precision='round_trip')
    graph=np.loadtxt(root/'node_cost'/city/'graph.txt',skiprows=1,dtype=np.int64)
    n=int(graph[:,:2].max()+1); m=len(edges)
    lookup=np.zeros(n,dtype=np.int64); lookup[graph[:,0]]=edges.u;lookup[graph[:,1]]=edges.v
    assert np.array_equal(lookup[graph[:,0]],edges.u) and np.array_equal(lookup[graph[:,1]],edges.v)
    pd.DataFrame({'matrix_index':np.arange(n),'node_id':lookup}).to_csv(out/f'{city}_nodes.csv',index=False)
    cost=np.memmap(cache/'cost.i64',dtype='<i8',mode='r'); length=np.memmap(cache/'length.i64',dtype='<i8',mode='r')
    ranges=pd.read_csv(lengths/'ranges.csv')
    bounds=np.rint(ranges.max_length_km*1e9).astype(np.int64)
    group=np.searchsorted(bounds,length).astype('uint8')
    assert len(cost)==len(length)==n*n and np.array_equal(cost>0,length>0)
    qcode=np.where(cost>0,group+1,0).astype('uint8')
    np.savez_compressed(out/f'{city}_od.npz',distance_m=length.reshape(n,n)/1e6,
                        cost_gcu=cost.reshape(n,n)/1e6,reachable=(cost>=0).reshape(n,n),quintile=qcode.reshape(n,n))
    chunks=[]; cut=np.zeros((m,5),dtype=np.int64)
    for f in sorted(old.glob('*.bin')):
        num=np.memmap(f,'<i4','r',offset=24+12*m,shape=(m,))
        lr=np.memmap(f,'<f8','r',offset=24+16*m)
        q=np.memmap(lengths/f.name,'u1','r',offset=20*m)
        key=np.memmap(cache/f.name,'<i4','r')
        assert num.sum()==len(lr)==len(key)==len(q) and np.array_equal(group[key],q)
        cut+=np.memmap(lengths/f.name,'<i4','r',shape=(m,5))
        chunks.append((np.r_[0,num.cumsum()],lr,key,q))
    obs=np.zeros((5,5));records=[]
    for i in range(m):
        vals=[(lr[ix[i]:ix[i+1]],keys[ix[i]:ix[i+1]],qs[ix[i]:ix[i+1]]) for ix,lr,keys,qs in chunks]
        lr,keys,qs=[np.concatenate(col) for col in zip(*vals)]
        c=cost[keys];delta=np.rint(c*np.expm1(lr)).astype(np.int64)
        rel=delta/c;ab=delta/1e6
        np.testing.assert_allclose(np.log1p(rel),lr,rtol=0,atol=2e-14)
        for j in range(6):
            ix=qs==j if j<5 else slice(None)
            aa,rr,ll=ab[ix],rel[ix],lr[ix];size=len(aa)
            row=dict(edge_id=i+1,group=f'Q{j+1}' if j<5 else 'ALL',n=size,cut=cut[i,j] if j<5 else cut[i].sum())
            if size>=4:
                for key,value in zip(['abs','rel','log'],[aa,rr,ll]):
                    row[key+'_mean']=value.mean();row[key+'_median']=np.median(value)
            if j<5:
                obs[j]+=[size,aa.sum(),rr.sum(),ll.sum(),(aa==0).sum()]
            records.append(row)
    df=pd.DataFrame(records)
    valid=df[metrics].notna()
    assert valid.eq(df.n.ge(4),axis=0).all().all()
    pooled=df[df.group=='ALL']
    check=[]
    def verify(label,a,b,atol):
        np.testing.assert_allclose(a,b,atol=atol,rtol=0,equal_nan=True)
        check.append(dict(city=city,item=label,max_error=np.nanmax(np.abs(np.asarray(a)-np.asarray(b)))))
    for key,ref in [('abs_mean','mean_abs'),('abs_median','median_abs'),('log_median','ri_median')]:
        verify(key,pooled[key],edges[ref].where(edges.n_ri>=4),1e-9)
    verify('n',pooled.n,edges.n_ri,0);verify('disconnect',pooled.cut,edges.n_disconnect,0)
    rows=[]
    for j in range(6):
        g=f'Q{j+1}' if j<5 else 'ALL';d=df[df.group==g]
        mask=(group==j)&(cost>0) if j<5 else cost>0
        cc=cost[mask]/1e6;mm=length[mask]/1e6
        if j<5:
            assert mask.sum()==ranges.od.iat[j]
            verify(g+'_logmedian',d.log_median,prev['ri_q'+str(j+1)],1e-12)
            verify(g+'_cut',d.cut,prev['cut_q'+str(j+1)],0)
        raw=obs[j] if j<5 else obs.sum(axis=0)
        rows.append(dict(city=city,group=g,od=len(cc),min_m=mm.min(),max_m=mm.max(),mean_cost=cc.mean(),median_cost=np.median(cc),
                         eligible4=(d.n>=4).sum(),eligible20=(d.n>=20).sum(),disconnected_edge_od=d.cut.sum(),
                         raw_valid_edge_od=int(raw[0]),obs_abs_mean=raw[1]/raw[0],obs_rel_mean=raw[2]/raw[0],
                         obs_log_mean=raw[3]/raw[0],obs_zero_share=raw[4]/raw[0]))
    df.insert(0,'city',city);df.to_csv(out/f'{city}_edge_RI.csv',index=False)
    return rows,check

if __name__=='__main__':
    rows=[];checks=[]
    for city in ['ilsan','junggu']:
        r,c=aggregate(city);rows+=r;checks+=c;print(city,flush=True)
    pd.DataFrame(rows).to_csv(out/'od_groups.csv',index=False)
    pd.DataFrame(checks).to_csv(out/'validation.csv',index=False)
