"""Isolated D/E layer-level inputs reconstructed from raw cases; no correlations."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from h_metrics import calculate_h, QUADRANTS, PERIODS, STRATA, COUNT_PREFIXES
from h_cross_role import cross_role

p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
a=p.parse_args()
if a.out.exists() and any(a.out.iterdir()):raise FileExistsError(a.out)
a.out.mkdir(parents=True,exist_ok=True)
cols=['case_id','period','quadrant','in_Mj','result',*STRATA]
m=pd.read_parquet(a.data,columns=cols)
if m.case_id.isna().any() or m.case_id.duplicated().any():raise ValueError('case_id missing or duplicated')
if m[['period','quadrant','in_Mj',*STRATA]].isna().any().any():raise ValueError('Missing input field')
if not set(m.period).issubset(PERIODS) or not set(m.quadrant).issubset(QUADRANTS):raise ValueError('Invalid period/quadrant')
if not m.in_Mj.isin([True,False]).all() or not m.loc[m.in_Mj,'result'].isin(['原告勝訴','原告敗訴','勝敗互見']).all():raise ValueError('Invalid population or outcome')
m['n_M']=1;m['n_MJ']=m.in_Mj.astype(int)
for col,result in [('n_plaintiff_full','原告勝訴'),('n_defendant_full','原告敗訴'),('n_mixed','勝敗互見')]:m[col]=(m.in_Mj & m.result.eq(result)).astype(int)
counts=m.groupby(['period',*STRATA,'quadrant'],observed=True)[list(COUNT_PREFIXES)].sum().unstack('quadrant',fill_value=0)
counts=counts.reindex(columns=pd.MultiIndex.from_product([COUNT_PREFIXES,QUADRANTS]),fill_value=0)
counts.columns=[f'{c}_{q}' for c,q in counts.columns];counts=counts.reset_index()
levels={'cause':['cause_group'],'cause_amount':['cause_group','amount_bin'],
        'cause_proc':['cause_group','procedure'],'cell':list(STRATA)}
rows=[]
for level,cols in levels.items():
    for key,c in counts.groupby(cols,sort=True,dropna=False):
        key=key if isinstance(key,tuple) else (key,)
        identity=dict(zip(cols,key));condition=' & '.join(f'{k}={v}' for k,v in identity.items())
        for period in PERIODS:
            current=c[c.period==period]
            total=current[[f'n_M_{q}' for q in QUADRANTS]].sum()
            total_n=int(total.sum())
            marginal={'marg_p0':(total.n_M_01+total.n_M_11)/total_n if total_n else np.nan,
                      'marg_d0':(total.n_M_10+total.n_M_11)/total_n if total_n else np.nan,
                      'any_M':1-total.n_M_00/total_n if total_n else np.nan}
            marginal['marg_p1']=marginal['marg_p0'];marginal['marg_d1']=marginal['marg_d0']
            for version,fixed in [('period',False),('fixed',False),('fixed',True)]:
                result=calculate_h(c,period,version,fixed)
                row=dict(level=level,condition=condition,**identity,**result.summary,n_M_whole=total_n,**marginal)
                valid=result.layers[result.layers.eligible_H_both]
                if len(valid):
                    omega=valid.omega
                    for pop in ('M','MJ'):
                        n={q:valid[f'n_{pop}_{q}'] for q in QUADRANTS}
                        for suffix,num,den in [('p0',n['01'],n['00']+n['01']),('p1',n['11'],n['10']+n['11']),
                                               ('d0',n['10'],n['00']+n['10']),('d1',n['11'],n['01']+n['11'])]:
                            if (den<=0).any():raise ValueError('Invalid conditional representation denominator')
                            row[f'cond{pop}_{suffix}']=float((omega*num/den).sum())
                    for name in ('h_D0','h_D1','h_P0','h_P1'):
                        row[name]=float((omega*valid[name]).sum())
                    for name,role,q1,q0 in [('rd_D0','D','10','00'),('rd_D1','D','11','01'),
                                            ('rd_P0','P','01','00'),('rd_P1','P','11','10')]:
                        row[name]=float((omega*(valid[f'rate_{role}_full_{q1}']-valid[f'rate_{role}_full_{q0}'])).sum())
                    row['base_D00']=float((omega*valid.rate_D_full_00).sum())
                    row['base_P00']=float((omega*valid.rate_P_full_00).sum())
                    cross,_=cross_role(result)
                    row['h_P_by_D']=cross['h_P_by_D'];row['h_D_by_P']=cross['h_D_by_P']
                rows.append(row)
pd.DataFrame(rows).to_csv(a.out/'phase1_condition_inputs.csv',index=False,encoding='utf-8-sig')
print('input rows',len(rows),flush=True)
