"""Descriptive disjoint-child comparisons; no pair is treated as IID."""
from pathlib import Path
import argparse
from itertools import combinations
import numpy as np
import pandas as pd
from phase1_correlations import coefficient,select_scope

p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
if a.out.exists() and any(a.out.iterdir()):raise FileExistsError(a.out)
a.out.mkdir(parents=True,exist_ok=True);data=pd.read_csv(a.inputs)
keys=['level','condition','period','version','fixed_opponent']
if data[keys].isna().any().any() or data.duplicated(keys).any():raise ValueError('Missing/duplicate key')
rows=[];parentrows=[]
for (level,period,version,fixed),g in data.groupby(['level','period','version','fixed_opponent'],sort=True):
    if level=='cause':continue
    parents=[['cause_group']] if level!='cell' else [['cause_group'],['cause_group','procedure'],['cause_group','amount_bin']]
    specs=[]
    for direction,y in [('d0','h_D0'),('d1','h_D1'),('p0','h_P0'),('p1','h_P1')]:
        for prefix in ('condMJ','condM','marg','any_M'):
            for scope in ('all','positive','headroom5'):
                specs.append(('D',direction,'any_M' if prefix=='any_M' else prefix+'_'+direction,y,scope))
    for rep,target,y in [('D','D','h_D0'),('D','P','h_P_by_D'),('P','D','h_D_by_P'),('P','P','h_P0')]:
        specs.append(('E',target+'<-'+rep,'condMJ_'+rep.lower()+'0',y,'all'))
    for parent in parents:
        for family,direction,x,y,scope in specs:
            allstats=[];centered=[]
            for parent_key,h in g.groupby(parent,sort=True,dropna=False):
                include,_=select_scope(h,[x,y],scope,y);h=h[include]
                if len(h)<2:continue
                xv=h[x].to_numpy()*100;yv=h[y].to_numpy()
                z=np.array([(xv[i]-xv[j])*(yv[i]-yv[j]) for i,j in combinations(range(len(h)),2)])
                neg=int((z < -1e-9).sum());pos=int((z > 1e-9).sum());tie=len(z)-neg-pos
                allstats.append((neg,pos,tie));centered.extend(zip(xv-xv.mean(),yv-yv.mean()))
                value=parent_key if isinstance(parent_key,tuple) else (parent_key,)
                parentrows.append(dict(level=level,period=period,version=version,fixed_opponent=fixed,parent_fields='+'.join(parent),
                    parent_value=' & '.join(f'{k}={v}' for k,v in zip(parent,value)),family=family,direction=direction,predictor=x,outcome=y,scope=scope,
                    children=len(h),negative_pairs=neg,positive_pairs=pos,ties=tie))
            ar=np.array(allstats,dtype=int).reshape(-1,3);neg,pos,tie=ar.sum(axis=0) if len(ar) else (0,0,0)
            cc=pd.DataFrame(centered,columns=['x','y']);pearson,status=coefficient(cc,'x','y')
            shares=[n/(n+p) for n,p,t in allstats if n+p]
            rows.append(dict(level=level,period=period,version=version,fixed_opponent=fixed,parent_fields='+'.join(parent),
                family=family,direction=direction,predictor=x,outcome=y,scope=scope,groups=len(allstats),children=len(centered),
                negative_pairs=int(neg),positive_pairs=int(pos),ties=int(tie),negative_share=neg/(neg+pos) if neg+pos else np.nan,
                mean_parent_negative_share=np.mean(shares) if shares else np.nan,within_pearson=pearson,within_status=status,
                tie_rule='abs(delta_rate_percentage_points * delta_H) <= 1e-9'))
summary=pd.DataFrame(rows);detail=pd.DataFrame(parentrows)
summary.to_csv(a.out/'within_parent_summary.csv',index=False,encoding='utf-8-sig')
detail.to_csv(a.out/'within_parent_detail.csv',index=False,encoding='utf-8-sig')
for scope in ('all','positive','headroom5'):
    summary[(summary.family=='D') & (summary.scope==scope)].to_csv(a.out/f'D_{scope}_within_summary.csv',index=False,encoding='utf-8-sig')
    detail[(detail.family=='D') & (detail.scope==scope)].to_csv(a.out/f'D_{scope}_within_detail.csv',index=False,encoding='utf-8-sig')
print('within summaries',len(rows),'parent details',len(parentrows))
