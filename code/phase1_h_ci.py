"""Conditional H bootstrap for D/E whole-cell levels; no correlation CI."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from h_metrics import calculate_h,QUADRANTS,PERIODS,STRATA,COUNT_PREFIXES
from h_bootstrap import bootstrap_conditional

p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
p.add_argument('--seed',type=int,required=True);p.add_argument('--n-resamples',type=int,required=True);a=p.parse_args()
if a.out.exists() and any(a.out.iterdir()):raise FileExistsError(a.out)
a.out.mkdir(parents=True,exist_ok=True)
m=pd.read_parquet(a.data,columns=['period','quadrant','in_Mj','result',*STRATA])
if m[['period','quadrant','in_Mj',*STRATA]].isna().any().any() or not set(m.period).issubset(PERIODS) or not set(m.quadrant).issubset(QUADRANTS):raise ValueError('Invalid source')
if not m.loc[m.in_Mj,'result'].isin(['原告勝訴','原告敗訴','勝敗互見']).all():raise ValueError('Invalid outcome')
m['n_M']=1;m['n_MJ']=m.in_Mj.astype(int)
for col,value in [('n_plaintiff_full','原告勝訴'),('n_defendant_full','原告敗訴'),('n_mixed','勝敗互見')]:m[col]=(m.in_Mj & m.result.eq(value)).astype(int)
counts=m.groupby(['period',*STRATA,'quadrant'],observed=True)[list(COUNT_PREFIXES)].sum().unstack('quadrant',fill_value=0)
counts=counts.reindex(columns=pd.MultiIndex.from_product([COUNT_PREFIXES,QUADRANTS]),fill_value=0)
counts.columns=[f'{c}_{q}' for c,q in counts.columns];counts=counts.reset_index()
levels={'cause':['cause_group'],'cause_amount':['cause_group','amount_bin'],
        'cause_proc':['cause_group','procedure'],'cell':list(STRATA)}
rows=[];index=0
for level,cols in levels.items():
    for key,c in counts.groupby(cols,sort=True,dropna=False):
        key=key if isinstance(key,tuple) else (key,)
        condition=' & '.join(f'{k}={v}' for k,v in zip(cols,key))
        for period in PERIODS:
            for version,fixed in [('period',False),('fixed',False),('fixed',True)]:
                result=calculate_h(c,period,version,fixed)
                seed=int(np.random.SeedSequence([a.seed,index]).generate_state(1)[0]);index+=1
                meta,_=bootstrap_conditional(result,n_resamples=a.n_resamples,seed=seed)
                rows.append(dict(level=level,condition=condition,period=period,version=version,fixed_opponent=fixed,
                    **{k:result.summary[k] for k in ('H_D','H_P','A_H','H')},**meta))
        if index%600==0:print('processed',index//6,'conditions',flush=True)
pd.DataFrame(rows).to_csv(a.out/'h_conditional_ci.csv',index=False,encoding='utf-8-sig')
(a.out/'run_config.json').write_text(json.dumps({'root_seed':a.seed,'n_resamples':a.n_resamples,'confidence_level':.95,
    'method':'conditional percentile bootstrap with fixed support, quadrant counts, omega and opponent rates',
    'invalid_draw_policy':'withhold CI if any resample is invalid','correlation_ci':'not computed; method not confirmed'},indent=2),encoding='utf-8')
print('CI rows',len(rows),flush=True)
