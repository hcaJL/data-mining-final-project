"""Conditional percentile bootstrap for previously generated H stratum counts."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from h_metrics import PERIODS,calculate_h
from h_bootstrap import bootstrap_conditional

p=argparse.ArgumentParser()
p.add_argument('--counts',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--condition',action='append')
p.add_argument('--n-resamples',type=int,required=True)
p.add_argument('--seed',type=int,required=True)
a=p.parse_args()
if a.out.exists() and any(a.out.iterdir()):raise FileExistsError('Output directory must be empty')
a.out.mkdir(parents=True,exist_ok=True)
counts=pd.read_csv(a.counts,dtype={'z_id':str})
conditions=sorted(counts.condition.unique()) if not a.condition else list(dict.fromkeys(a.condition))
missing=set(conditions)-set(counts.condition)
if missing:raise ValueError('Missing conditions: '+', '.join(sorted(missing)))
rows=[];index=0
for condition in conditions:
    c=counts[counts.condition==condition]
    for period in PERIODS:
        for version,fixed in [('period',False),('fixed',False),('fixed',True)]:
            result=calculate_h(c,period,version,fixed)
            # Deterministic per ordered condition/period/scheme; seed and ordinal recorded.
            child=int(np.random.SeedSequence([a.seed,index]).generate_state(1)[0]);index+=1
            meta,_=bootstrap_conditional(result,n_resamples=a.n_resamples,seed=child)
            rows.append({'condition':condition,'period':period,'version':version,'fixed_opponent':fixed,
                         'H_D':result.summary['H_D'],'H_P':result.summary['H_P'],
                         'A_H':result.summary['A_H'],'H':result.summary['H'],**meta})
    if len(rows)%600==0:print('conditions',len(rows)//6,'/',len(conditions),flush=True)
pd.DataFrame(rows).to_csv(a.out/'h_conditional_bootstrap.csv',index=False,encoding='utf-8-sig')
(a.out/'run_config.json').write_text(json.dumps({'seed':a.seed,'n_resamples':a.n_resamples,'condition_count':len(conditions),
    'confidence_level':.95,'method':'percentile; multinomial outcomes within fixed quadrant/stratum counts; fixed support, omega and opponent weights',
    'invalid_draw_policy':'withhold CI if any replicate has zero denominator'},indent=2),encoding='utf-8')
print('Completed',len(rows),'condition/period/weight rows')
