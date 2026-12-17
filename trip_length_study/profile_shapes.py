"""Describe observed changes across all five percentile ranks, independently of the top-decile screen."""
from aggregate import out,root,np,pd

def main():
    summaries=[];attributes=[]
    for city in ['ilsan','junggu']:
        p=pd.read_csv(out/f'{city}_profiles.csv.gz').query("scope=='common'").copy()
        cols=['Q1','Q2','Q3','Q4','Q5']
        diff=np.diff(p[cols].to_numpy(),axis=1)
        geom=pd.read_csv(root/'mean_ri'/f'{city}_edges.csv').set_index('edge_id')
        feat=pd.read_csv(root/'node_cost'/f'{city}_features.csv').set_index('edge_id')
        for k in ['length_m','dong']:p[k]=p.edge_id.map(geom[k])
        for k in ['road_rank','area1pct_edges_rel','u_degree','v_degree']:p[k]=p.edge_id.map(feat[k])
        for band in [0,5]:
            seq=np.where(diff>band,'+',np.where(diff < -band,'-','0'))
            p['signature']=[''.join(v) for v in seq]
            def classify(s):
                moving=s.replace('0','')
                if not moving:return 'flat'
                if '+' not in moving:return 'decreasing'
                if '-' not in moving:return 'increasing'
                changes=sum(a!=b for a,b in zip(moving,moving[1:]))
                return ('peak' if moving[0]=='+' else 'trough') if changes==1 else 'multiple_turns'
            p['shape']=p.signature.map(classify)
            p['band_pp']=band
            keys=['city','threshold','metric','band_pp']
            summaries.append(p.groupby(keys+['signature','shape']).size().reset_index(name='roads'))
            gr=p.groupby(keys+['shape'])
            attributes.append(gr.size().rename('n').to_frame().join(gr[cols+['length_m','road_rank','area1pct_edges_rel',
                'u_degree','v_degree']].median()).reset_index())
            if band==5:
                p[['edge_id','city','threshold','metric','signature','shape','band_pp']].to_csv(out/f'{city}_rank_shapes.csv.gz',index=False)
    pd.concat(summaries).to_csv(out/'empirical_rank_shapes.csv',index=False)
    pd.concat(attributes).to_csv(out/'rank_shape_attributes.csv',index=False)

if __name__=='__main__':main()
