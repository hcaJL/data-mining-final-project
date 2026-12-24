"""Compute four observed-outcome directions and common-opponent sensitivity."""
from pathlib import Path
import argparse
import json
import pandas as pd
from h_metrics import PERIODS,calculate_h
from h_cross_role import cross_role

p=argparse.ArgumentParser()
p.add_argument('--counts',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--condition',action='append')
a=p.parse_args()
if a.out.exists() and any(a.out.iterdir()):raise FileExistsError('Output directory must be empty')
a.out.mkdir(parents=True,exist_ok=True)
counts=pd.read_csv(a.counts,dtype={'z_id':str})
conditions=sorted(counts.condition.unique()) if not a.condition else list(dict.fromkeys(a.condition))
missing=set(conditions)-set(counts.condition)
if missing:raise ValueError('Missing conditions: '+', '.join(sorted(missing)))
rows=[];layerfile=a.out/'cross_role_layers.csv'
for index,condition in enumerate(conditions):
    c=counts[counts.condition==condition]
    for period in PERIODS:
        for version,fixed in [('period',False),('fixed',False),('fixed',True)]:
            result=calculate_h(c,period,version,fixed)
            summary,layers=cross_role(result)
            rows.append(dict(condition=condition,period=period,version=version,fixed_opponent=fixed,**summary))
            if not layers.empty:
                layers.insert(0,'condition',condition);layers.insert(1,'version',version);layers.insert(2,'fixed_opponent',fixed)
                layers.to_csv(layerfile,index=False,encoding='utf-8-sig',mode='a',header=not layerfile.exists())
    if (index+1)%100==0:print('conditions',index+1,'/',len(conditions),flush=True)
pd.DataFrame(rows).to_csv(a.out/'cross_role_summary.csv',index=False,encoding='utf-8-sig')
(a.out/'run_config.json').write_text(json.dumps({'indicator_version':'h_role_v1','rd_units':'fraction','h_units':'fraction',
    'sensitivity':'both roles weighted by v=(p+d)/2','condition_count':len(conditions)},indent=2),encoding='utf-8')
print('Completed',len(conditions),'conditions',len(rows),'rows')
