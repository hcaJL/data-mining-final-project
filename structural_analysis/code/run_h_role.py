"""Recompute role H from pre-aggregated individual cases in a fresh output directory."""
from pathlib import Path
import argparse
import json
import pandas as pd
from h_counts import FIELDS
from h_metrics import QUADRANTS, STRATA, PERIODS, COUNT_PREFIXES, calculate_h

PROJECT = Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser()
parser.add_argument('--data',type=Path,default=PROJECT/'data/cases_M.parquet')
parser.add_argument('--e2',type=Path,default=PROJECT/'experiments/E2/E2_四象限配對主紀錄.csv')
parser.add_argument('--local',type=Path,default=PROJECT/'simpson/local/results/local_simpson_summary.csv')
parser.add_argument('--frozen',type=Path,default=PROJECT/'v3/final_test/frozen_rules_v3_B.csv')
parser.add_argument('--output-root',type=Path,required=True)
parser.add_argument('--condition',action='append',help='Explicit condition; may repeat')
parser.add_argument('--all-e2',action='store_true')
parser.add_argument('--near-zero-threshold',type=float,default=None,help='Mark (never exclude) positive denominators <= threshold')
args=parser.parse_args()
if not args.all_e2 and not args.condition:parser.error('Specify --all-e2 or at least one --condition')
if args.output_root.exists() and any(args.output_root.iterdir()):raise FileExistsError('Output directory must be empty: '+str(args.output_root))
args.output_root.mkdir(parents=True,exist_ok=True)

def canonical(condition):
    if condition in ('ALL','全部案件'):return ()
    pairs=[]
    for part in condition.split(' & '):
        name,value=part.split('=',1)
        if name not in FIELDS or not value:raise ValueError('Invalid condition: '+condition)
        pairs.append((name,value))
    if len({x[0] for x in pairs})!=len(pairs):raise ValueError('Duplicate feature: '+condition)
    return tuple(sorted(pairs))

e2=pd.read_csv(args.e2,dtype={'z_id':str})
local=pd.read_csv(args.local,dtype={'z_id':str})
frozen=pd.read_csv(args.frozen,dtype={'target':str})
selected=set(local.z_id)
items={}
for r in e2.itertuples(index=False):
    key=canonical(r.condition)
    if key in items:raise ValueError('E2 conditions collide after normalization: '+r.condition)
    items[key]=dict(condition=r.condition,z_id=r.z_id,source_e2=True,source_v3_frozen=False,
                    selected_local=r.z_id in selected,frozen_rule_count=0,frozen_targets='')
frozen_meta={}
for r in frozen.itertuples(index=False):
    key=canonical(r.condition)
    entry=frozen_meta.setdefault(key,{'count':0,'targets':set(),'condition':r.condition})
    entry['count']+=1;entry['targets'].add(str(r.target))
for key,value in frozen_meta.items():
    item=items.setdefault(key,dict(condition=value['condition'],z_id='',source_e2=False,source_v3_frozen=False,selected_local=False))
    item.update(source_v3_frozen=True,frozen_rule_count=value['count'],frozen_targets='|'.join(sorted(value['targets'])))
items.setdefault((),dict(condition='ALL',z_id='',source_e2=False,source_v3_frozen=False,selected_local=False,frozen_rule_count=0,frozen_targets=''))
for key,item in items.items():
    item.setdefault('frozen_rule_count',0);item.setdefault('frozen_targets','')
if args.all_e2:
    selected_keys=list(items)
else:
    selected_keys=[]
    for condition in args.condition:
        key=canonical(condition)
        if key not in items:items[key]=dict(condition=condition,z_id='',source_e2=False,source_v3_frozen=False,selected_local=False,frozen_rule_count=0,frozen_targets='')
        if key not in selected_keys:selected_keys.append(key)

cols=['case_id','period','quadrant','in_Mj','result',*FIELDS.values()]
m=pd.read_parquet(args.data,columns=cols)
if m.case_id.isna().any() or m.case_id.duplicated().any():raise ValueError('case_id missing or duplicated')
if m[['period','quadrant',*FIELDS.values()]].isna().any().any():raise ValueError('Missing analysis fields')
if not set(m.period).issubset(PERIODS) or not set(m.quadrant).issubset(QUADRANTS):raise ValueError('Unexpected period/quadrant')
if m.in_Mj.isna().any() or not m.in_Mj.isin([True,False]).all():raise ValueError('Invalid M_J flag')
if not m.loc[m.in_Mj,'result'].isin(['原告勝訴','原告敗訴','勝敗互見']).all():raise ValueError('Invalid M_J result')
m['n_M']=1;m['n_MJ']=m.in_Mj.astype(int)
for prefix,result in [('n_plaintiff_full','原告勝訴'),('n_defendant_full','原告敗訴'),('n_mixed','勝敗互見')]:
    m[prefix]=(m.in_Mj & m.result.eq(result)).astype(int)
groupcols=['period',*FIELDS.values(),'quadrant']
g=m.groupby(groupcols,observed=True,sort=False)[list(COUNT_PREFIXES)].sum().reset_index()
del m
summaries=[];files={'counts':args.output_root/'stratum_counts.csv','layers':args.output_root/'layer_h.csv'}
for index,key in enumerate(selected_keys):
    meta=items[key]; mask=pd.Series(True,index=g.index)
    for name,value in key:mask &= g[FIELDS[name]].eq(value)
    subset=g.loc[mask]
    if subset.empty:
        for period in PERIODS:
            for version,fixed_opponent in [('period',False),('fixed',False),('fixed',True)]:
                summaries.append({**meta,'period':period,'version':version,'fixed_opponent':fixed_opponent,'status':'no_M_records'})
        continue
    count=subset.groupby(['period',*STRATA,'quadrant'],observed=True)[list(COUNT_PREFIXES)].sum().unstack('quadrant',fill_value=0)
    count=count.reindex(columns=pd.MultiIndex.from_product([COUNT_PREFIXES,QUADRANTS]),fill_value=0)
    count.columns=[f'{prefix}_{q}' for prefix,q in count.columns]
    count=count.reset_index()
    count.insert(0,'condition',meta['condition']);count.insert(0,'z_id',meta['z_id'])
    count.to_csv(files['counts'],index=False,encoding='utf-8-sig',mode='a',header=not files['counts'].exists())
    layers=[]
    for period in PERIODS:
        for version,fixed_opponent in [('period',False),('fixed',False),('fixed',True)]:
            result=calculate_h(count,period,version,fixed_opponent,near_zero_threshold=args.near_zero_threshold)
            summaries.append({**meta,**result.summary})
            layer=result.layers.copy()
            layer.insert(0,'fixed_opponent',fixed_opponent);layer.insert(0,'version',version)
            layer.insert(0,'condition',meta['condition']);layer.insert(0,'z_id',meta['z_id'])
            layers.append(layer)
    pd.concat(layers,ignore_index=True).to_csv(files['layers'],index=False,encoding='utf-8-sig',mode='a',header=not files['layers'].exists())
    if (index+1)%100==0:print('conditions',index+1,'/',len(selected_keys),flush=True)
summary=pd.DataFrame(summaries)
summary.to_csv(args.output_root/'label_h.csv',index=False,encoding='utf-8-sig')
summary[summary.status!='ok'].to_csv(args.output_root/'unavailable.csv',index=False,encoding='utf-8-sig')
(args.output_root/'run_config.json').write_text(json.dumps({'indicator_version':'h_role_v1','outcome':'full_win','conditions':len(selected_keys),'periods':list(PERIODS),'weight_versions':['period','fixed_current_opponent','fixed_main_opponent'],'near_zero_threshold':args.near_zero_threshold,'data':str(args.data),'frozen':str(args.frozen)},ensure_ascii=False,indent=2),encoding='utf-8')
print('Completed',len(selected_keys),'conditions',len(summary),'rows',flush=True)
