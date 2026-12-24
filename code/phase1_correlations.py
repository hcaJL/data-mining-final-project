"""D/E descriptive point estimates and explicit membership; no IID inference."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import rankdata

def coefficient(frame,x,y,controls=(),rank=False):
    cols=[x,y,*controls]
    if len(set(cols))!=len(cols): raise ValueError('Repeated predictor/response/control')
    v=frame[cols].to_numpy(dtype=float)
    if not np.isfinite(v).all():raise ValueError('Nonfinite analysis input')
    if len(v)<3:return np.nan,'insufficient_n'
    if rank:v=np.column_stack([rankdata(v[:,i],method='average') for i in range(v.shape[1])])
    if controls:
        z=np.column_stack([np.ones(len(v)),v[:,2:]])
        v=v[:,:2]-z@np.linalg.lstsq(z,v[:,:2],rcond=None)[0]
        if np.any(v.std(axis=0)<=1e-12):return np.nan,'constant_or_degenerate'
    else:
        if np.any(np.ptp(v[:,:2],axis=0)==0):return np.nan,'constant_or_degenerate'
        v=v[:,:2]-v[:,:2].mean(axis=0)
    norms=np.sqrt((v*v).sum(axis=0))
    if np.any(norms==0):return np.nan,'constant_or_degenerate'
    return float(np.dot(v[:,0],v[:,1])/(norms[0]*norms[1])),'ok'

def select_scope(g,cols,scope,y):
    numeric=g[cols].apply(pd.to_numeric,errors='raise')
    finite=np.isfinite(numeric).all(axis=1)
    reason=pd.Series(np.where(g.status.ne('ok'),'invalid_H:'+g.status.astype(str),
        np.where(~finite,'missing_predictor_outcome_or_control','included')),index=g.index)
    if scope!='all':
        if y not in ('h_D0','h_D1','h_P0','h_P1'):raise ValueError('Filter undefined for direction')
        filter_col=('rd_'+y[2:]) if scope=='positive' else ('base_'+y[2]+'00')
        v=pd.to_numeric(g[filter_col],errors='raise')
        active=reason.eq('included')
        reason.loc[active & ~np.isfinite(v)]='missing_filter_value'
        active=reason.eq('included')
        if scope=='positive':reason.loc[active & (v<=0)]='filtered_RD_not_positive'
        elif scope=='headroom5':reason.loc[active & (v>.95)]='filtered_00_baseline_above_095'
        else:raise ValueError('Unknown scope')
    return reason.eq('included'),reason

def run(data):
    keys=['level','condition','period','version','fixed_opponent']
    if data[keys].isna().any().any() or data.duplicated(keys).any():raise ValueError('Missing or duplicate condition key')
    if data.loc[data.status.ne('ok'),['H_D','H_P','A_H','H']].notna().any().any():raise ValueError('Invalid H must be missing')
    results=[];members=[]
    for group,g in data.groupby(['level','period','version','fixed_opponent'],sort=True,dropna=False):
        specs=[]
        for suffix,y in [('d0','h_D0'),('d1','h_D1'),('p0','h_P0'),('p1','h_P1')]:
            for prefix in ('condMJ','condM','marg','any_M'):
                x='any_M' if prefix=='any_M' else prefix+'_'+suffix
                for method in ('pearson','spearman'):
                    for scope in ('all','positive','headroom5'):specs.append(('D',suffix,x,y,(),method,scope))
        for rep in ('D','P'):
            x='condMJ_'+rep.lower()+'0';other='condMJ_'+('p0' if rep=='D' else 'd0')
            for target in ('D','P'):
                y={('D','D'):'h_D0',('P','P'):'h_P0',('P','D'):'h_P_by_D',('D','P'):'h_D_by_P'}[(target,rep)]
                for controls,method in [((), 'spearman'),((other,),'partial_other'),((other,'base_'+target+'00'),'partial_other_base')]:
                    specs.append(('E',target+'<-'+rep,x,y,controls,method,'all'))
                own='h_D0' if target=='D' else 'h_P0'
                specs.append(('E_own',target+'<-'+rep,x,own,(),'spearman','all'))
        for family,direction,x,y,controls,method,scope in specs:
            cols=[x,y,*controls]
            absent=set(cols)-set(g.columns)
            if absent:raise ValueError('Missing columns '+str(absent))
            good,reason=select_scope(g,cols,scope,y)
            selected=g.loc[good]
            val,status=coefficient(selected,x,y,controls,rank=method!='pearson')
            meta=dict(zip(['level','period','version','fixed_opponent'],group))
            meta.update(family=family,direction=direction,predictor=x,outcome=y,controls='|'.join(controls),method=method,scope=scope)
            results.append({**meta,'n_total':len(g),'n_included':int(good.sum()),'n_excluded':int((~good).sum()),'value':val,'status':status})
            for condition,include,why in zip(g.condition,good,reason):members.append({**meta,'condition':condition,'included':bool(include),'reason':why})
    return pd.DataFrame(results),pd.DataFrame(members)

def main():
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):raise FileExistsError(a.out)
    a.out.mkdir(parents=True,exist_ok=True)
    data=pd.read_csv(a.inputs);result,members=run(data)
    result.to_csv(a.out/'correlation_points.csv',index=False,encoding='utf-8-sig')
    members.to_csv(a.out/'correlation_membership.csv',index=False,encoding='utf-8-sig')
    for scope in ('all','positive','headroom5'):
        result[(result.family=='D') & (result.scope==scope)].to_csv(a.out/f'D_{scope}_points.csv',index=False,encoding='utf-8-sig')
        members[(members.family=='D') & (members.scope==scope)].to_csv(a.out/f'D_{scope}_membership.csv',index=False,encoding='utf-8-sig')
    result[result.family.isin(['E','E_own'])].to_csv(a.out/'E_all_points.csv',index=False,encoding='utf-8-sig')
    members[members.family.isin(['E','E_own'])].to_csv(a.out/'E_all_membership.csv',index=False,encoding='utf-8-sig')
    print('points',len(result),'memberships',len(members))
if __name__=='__main__':main()
