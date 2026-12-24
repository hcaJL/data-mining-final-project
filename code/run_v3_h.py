"""Parallel descriptive H for already frozen V3 rules; does not test H significance."""
from pathlib import Path
import argparse
import json
import pandas as pd
from h_counts import FIELDS
from h_metrics import QUADRANTS, STRATA, PERIODS, COUNT_PREFIXES, calculate_h

PROJECT=Path(__file__).resolve().parents[2]
pa=argparse.ArgumentParser()
pa.add_argument('--data',type=Path,default=PROJECT/'data/cases_M.parquet')
pa.add_argument('--segments',type=Path,default=PROJECT/'v3/data/segments.parquet')
pa.add_argument('--v3-root',type=Path,default=PROJECT/'v3')
pa.add_argument('--plan',choices=['A','B'],default='B')
pa.add_argument('--output-root',type=Path,required=True)
pa.add_argument('--limit-conditions',type=int,default=None,help='Smoke test only')
a=pa.parse_args()
if a.output_root.exists() and any(a.output_root.iterdir()):raise FileExistsError('Output directory must be empty')
a.output_root.mkdir(parents=True,exist_ok=True)

def canonical(condition):
    pairs=[]
    for term in condition.split(' & '):
        name,value=term.split('=',1)
        if name not in FIELDS or not value:raise ValueError('Unknown label: '+term)
        pairs.append((name,value))
    if len({x[0] for x in pairs})!=len(pairs):raise ValueError('Repeated label: '+condition)
    return tuple(sorted(pairs))

frozen=pd.read_csv(a.v3_root/f'final_test/frozen_rules_v3_{a.plan}.csv',dtype={'target':str})
frozen['condition_key']=frozen.condition.map(canonical)
if frozen.duplicated(['condition_key','target']).any():raise ValueError('Duplicate frozen condition/target')
e3=pd.read_parquet(a.v3_root/f'experiments/plan_{a.plan}/E3_rules.parquet')
e3['condition_key']=e3.condition.map(canonical)
if e3.duplicated(['condition_key','target']).any():raise ValueError('Duplicate E3 condition/target')
test=pd.read_csv(a.v3_root/'final_test/test_rules.csv',dtype={'target':str})
test=test[test['set'].eq('v3 B（主要）' if a.plan=='B' else 'v3 A（敏感度）')].copy()
test['condition_key']=test.condition.map(canonical)
if test.duplicated(['condition_key','target']).any():raise ValueError('Duplicate final condition/target')
cols=['case_id','period','quadrant','in_Mj','result',*FIELDS.values()]
m=pd.read_parquet(a.data,columns=cols)
s=pd.read_parquet(a.segments,columns=['case_id',f'seg_{a.plan}']).rename(columns={f'seg_{a.plan}':'segment'})
if m.case_id.isna().any() or m.case_id.duplicated().any() or s.case_id.isna().any() or s.case_id.duplicated().any():raise ValueError('Duplicate or missing case_id')
m=m.merge(s,on='case_id',how='left',validate='one_to_one',indicator=True)
if not m['_merge'].eq('both').all() or len(m)!=len(s):raise ValueError('Segment IDs do not match cases')
if not set(m.segment).issubset({'find','select','test'}):raise ValueError('Unknown segment')
if not ((m.segment=='test')==(m.period==PERIODS[1])).all():raise ValueError('Test/period isolation mismatch')
if m[['period','quadrant',*FIELDS.values()]].isna().any().any():raise ValueError('Missing data')
if not m.loc[m.in_Mj,'result'].isin(['原告勝訴','原告敗訴','勝敗互見']).all():raise ValueError('Unknown outcome')
m['n_M']=1;m['n_MJ']=m.in_Mj.astype(int)
for prefix,result in [('n_plaintiff_full','原告勝訴'),('n_defendant_full','原告敗訴'),('n_mixed','勝敗互見')]:m[prefix]=(m.in_Mj & m.result.eq(result)).astype(int)
g=m.groupby(['segment','period',*FIELDS.values(),'quadrant'],observed=True)[list(COUNT_PREFIXES)].sum().reset_index()
del m
unique=list(dict.fromkeys(frozen.condition_key))
if a.limit_conditions is not None:
    if a.limit_conditions<1:raise ValueError('limit must be positive')
    unique=unique[:a.limit_conditions]
summary=[]; layerfile=a.output_root/'v3_h_layers.csv'
for n,key in enumerate(unique):
    matches=frozen[frozen.condition_key.map(lambda x:x==key)]
    label=matches.condition.iloc[0]
    mask=pd.Series(True,index=g.index)
    for name,value in key:mask &= g[FIELDS[name]].eq(value)
    sub=g.loc[mask]
    for segment,period in [('find',PERIODS[0]),('select',PERIODS[0]),('test',PERIODS[1])]:
        part=sub[sub.segment==segment]
        if part.empty:
            summary.append(dict(condition=label,condition_key=key,segment=segment,period=period,status='no_M_records'));continue
        c=part.groupby(['period',*STRATA,'quadrant'],observed=True)[list(COUNT_PREFIXES)].sum().unstack('quadrant',fill_value=0)
        c=c.reindex(columns=pd.MultiIndex.from_product([COUNT_PREFIXES,QUADRANTS]),fill_value=0)
        c.columns=[f'{prefix}_{q}' for prefix,q in c.columns]
        result=calculate_h(c.reset_index(),period)
        summary.append(dict(condition=label,condition_key=key,segment=segment,**result.summary))
        layers=result.layers.copy();layers.insert(0,'segment',segment);layers.insert(0,'condition',label)
        layers.to_csv(layerfile,index=False,encoding='utf-8-sig',mode='a',header=not layerfile.exists())
    if (n+1)%10==0:print('frozen conditions',n+1,'/',len(unique),flush=True)
summary=pd.DataFrame(summary)
summary.drop(columns=['condition_key']).to_csv(a.output_root/'v3_h_condition_segment.csv',index=False,encoding='utf-8-sig')
if summary.duplicated(['condition_key','segment']).any():raise ValueError('Duplicate condition/segment result')
frozen_selected=frozen[frozen.condition_key.isin(unique)]
rules=frozen_selected.merge(summary.drop(columns='condition'),on='condition_key',how='left',validate='many_to_many')
if len(rules)!=len(frozen_selected)*3 or rules.segment.isna().any():raise ValueError('Missing rule/segment combinations')
e3cols=['condition_key','target','sel_p','sel_p_holm','sel_p_bh','sel_holm_pass','sel_bh_pass']
rules=rules.merge(e3[e3cols],on=['condition_key','target'],how='left',validate='many_to_one')
testcols=['condition_key','target','test_n_z','test_lift_vs_parent','enough','same_direction','still_strong']
rules=rules.merge(test[testcols],on=['condition_key','target'],how='left',validate='many_to_one')
rules=rules.drop(columns='condition_key')
rules.to_csv(a.output_root/'v3_frozen_rules_h.csv',index=False,encoding='utf-8-sig')
(a.output_root/'run_config.json').write_text(json.dumps({'plan':a.plan,'conditions':len(unique),'smoke':a.limit_conditions is not None,'segments':['find','select','test'],'weights':'within_segment_MJ','e3_and_final_test':'historical V3 rule results, not H significance'},ensure_ascii=False,indent=2),encoding='utf-8')
print('Completed',len(unique),'conditions',len(rules),'rule/segment rows',flush=True)
