"""Independently recompute the descriptive coefficients from the ZIP."""
from pathlib import Path
import argparse, hashlib, json, zipfile, xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from PIL import Image

p=argparse.ArgumentParser();p.add_argument('--zip',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
def read(name):return pd.read_csv(a.out/name,float_precision='round_trip')
with zipfile.ZipFile(a.zip) as z:
    with z.open('formal/phase1/phase1_condition_inputs.csv') as f:d=pd.read_csv(f,float_precision='round_trip')
meta=json.loads((a.out/'run_metadata.json').read_text(encoding='utf-8'))
zipsha=hashlib.sha256(a.zip.read_bytes()).hexdigest()
checks=[]
def check(name,condition,detail=''):checks.append({'check':name,'status':'PASS' if condition else 'FAIL','detail':detail})
check('ZIP hash unchanged',zipsha==meta['source_zip_sha256_before']==meta['source_zip_sha256_after'])
keys=['level','condition','period','version','fixed_opponent'];groups=['period','level','version','fixed_opponent']
check('source keys unique',not d.duplicated(keys).any())
d['abs_H_P']=abs(d.H_P);d['abs_H_D']=abs(d.H_D);d['H_abs']=(abs(d.H_P)+abs(d.H_D))/2
d['only_P']=d.any_M-d.marg_d0;d['only_D']=d.any_M-d.marg_p0;d['exactly_one']=d.only_P+d.only_D
members=read('correlation_membership.csv');stats=read('correlations_all_schemes.csv')
rates=['any_M','only_P','only_D','exactly_one'];qs=['condMJ_p0','condMJ_p1','condMJ_d0','condMJ_d1']
expected=set((x,y) for x in rates for y in ['abs_H_P','abs_H_D','H_abs'])|set((x,'H_abs') for x in qs)
check('all analyses included',set(zip(stats.predictor,stats.outcome))==expected and len(stats)==384 and len(members)==len(d)*16)
check('membership keys unique',not members.duplicated(keys+['predictor','outcome']).any())
out=[];valid_membership=True;valid_values=True
lookup=d.set_index(keys)
for s in stats.itertuples(index=False):
    src=d[(d.period==s.period)&(d.level==s.level)&(d.version==s.version)&(d.fixed_opponent==s.fixed_opponent)]
    valid=src[(src.status=='ok')&np.isfinite(src[s.predictor])&np.isfinite(src[s.outcome])]
    mm=members[(members.period==s.period)&(members.level==s.level)&(members.version==s.version)&(members.fixed_opponent==s.fixed_opponent)&(members.predictor==s.predictor)&(members.outcome==s.outcome)]
    actual=set(mm.loc[mm.included,'condition']);want=set(valid.condition)
    valid_membership &= len(mm)==len(src) and actual==want and mm.loc[~mm.included,'exclude_reason'].notna().all()
    if len(valid)>=2 and valid[s.predictor].nunique()>1 and valid[s.outcome].nunique()>1:
        rx=rankdata(valid[s.predictor].to_numpy());ry=rankdata(valid[s.outcome].to_numpy());value=float(np.corrcoef(rx,ry)[0,1]);state='ok'
    else:
        value=np.nan;state='insufficient_n' if len(valid)<2 else 'constant_sequence'
    same=np.isclose(value,s.rho,rtol=1e-12,atol=1e-12,equal_nan=True) and len(valid)==s.n and len(src)==s.n_total and s.n_excluded==len(src)-len(valid) and s.stat_status==state
    out.append({'period':s.period,'level':s.level,'version':s.version,'fixed_opponent':s.fixed_opponent,'predictor':s.predictor,'outcome':s.outcome,'n':len(valid),'independent_rho':value,'reported_rho':s.rho,'status':'PASS' if same else 'FAIL'})
ind=pd.DataFrame(out);ind.to_csv(a.out/'independent_correlation_check.csv',index=False,encoding='utf-8-sig')
check('384 Spearman recomputed',ind.status.eq('PASS').all(),'independent average ranks and Pearson correlation')
check('membership sets and reasons',valid_membership,'56064 rows')
joined=members.merge(d[keys+rates+qs+['abs_H_P','abs_H_D','H_abs']],on=keys,validate='many_to_one',suffixes=('','_source'))
for x in rates+qs:
    subset=joined[joined.predictor.eq(x)]
    valid_values &= np.allclose(subset.x,subset[x+'_source'],rtol=1e-12,atol=1e-12,equal_nan=True)
for y in ['abs_H_P','abs_H_D','H_abs']:
    subset=joined[joined.outcome.eq(y)]
    valid_values &= np.allclose(subset.y,subset[y+'_source'],rtol=1e-12,atol=1e-12,equal_nan=True)
check('all source predictor/outcome values',valid_values)
valid=d[d.status.eq('ok')]
check('M rates in [0,1]',all(valid[x].dropna().between(0,1).all() for x in rates))
f1=read('figure1_points.csv');sign=read('figure1_sign_counts.csv')
valid_sign=True
for row in sign.itertuples(index=False):
    g=f1[(f1.period==row.period)&(f1.level==row.level)&(f1.role==row.role)&f1.included]
    valid_sign &= len(g)==row.n and int(g.value.gt(0).sum())==row.positive and int(g.value.lt(0).sum())==row.negative and int(g.value.eq(0).sum())==row.zero and g.plot_x.notna().all()
check('figure1 counts, signs and point positions',valid_sign and not f1.duplicated(keys+['role']).any())
fig1_source=f1.merge(d[keys+['status','H_P','H_D']],on=keys,validate='many_to_one',suffixes=('_plot','_source'))
source_value=np.where(fig1_source.role.eq('P'),fig1_source.H_P_source,fig1_source.H_D_source)
expected_included=fig1_source.status_source.eq('ok') & np.isfinite(fig1_source.H_P_source) & np.isfinite(fig1_source.H_D_source)
check('figure1 source values and membership',np.allclose(fig1_source.value,source_value,atol=1e-12,rtol=1e-12,equal_nan=True) and fig1_source.included.eq(expected_included).all())
for i,period in enumerate(['2017–2022','2023–2025']):
    x=sign[(sign.period==period)&(sign.level=='cause')].set_index('role')
    check('figure1 cause anchor '+period,int(x.loc['P','negative'])==[7,5][i] and int(x.loc['D','positive'])==[16,14][i] and int(x.loc['P','n'])==[16,15][i])
for rate,expected_rho in [('any_M',[-.8323529411764706,-.7]),('exactly_one',[-.823529411764706,-.6892857142857142])]:
    for period,want in zip(['2017–2022','2023–2025'],expected_rho):
        row=stats[(stats.predictor==rate)&(stats.outcome=='H_abs')&(stats.period==period)&(stats.level=='cause')&(stats.version=='period')&(~stats.fixed_opponent)]
        check('figure2 anchor '+rate+' '+period,len(row)==1 and abs(row.rho.iloc[0]-want)<1e-12)
for rate in rates:
    f=read(f'figure2_{rate}_points.csv')
    subset=members[(members.predictor==rate)&(members.outcome=='H_abs')&(members.level=='cause')&(members.version=='period')&(~members.fixed_opponent)]
    cols=keys+['included','exclude_reason','x','y']
    a1=f[cols].sort_values(keys).reset_index(drop=True);b1=subset[cols].sort_values(keys).reset_index(drop=True)
    check('figure2 plotted data '+rate,a1.equals(b1))
f3=read('figure3_coefficients.csv')
target=stats[stats.predictor.isin(qs)&stats.outcome.eq('H_abs')]
fk=groups+['predictor','outcome'];merged=f3.merge(target,on=fk,validate='one_to_one',suffixes=('_plot','_stats'))
check('figure3 settings and coefficients',len(merged)==96 and all((f3.predictor==q).sum()==24 for q in qs) and f3.plot_x.notna().all() and np.allclose(merged.rho_plot,merged.rho_stats,rtol=1e-12,atol=1e-12))
for q,low,high in [('condMJ_p0',-.753,-.325),('condMJ_d0',-.594,-.328),('condMJ_p1',-.529,.041),('condMJ_d1',-.423,.159)]:
    x=f3[f3.predictor.eq(q)].rho;check('figure3 range '+q,abs(x.min()-low)<.001 and abs(x.max()-high)<.001,f'{x.min():.12g} to {x.max():.12g}')
png=list(a.out.glob('*.png'));svg=list(a.out.glob('*.svg'));files_ok=len(png)==6 and len(svg)==6
for path in png:
    with Image.open(path) as im:
        dpi=im.info.get('dpi',(0,0));files_ok &= all(abs(x-300)<.1 for x in dpi);im.verify()
for path in svg:ET.parse(path)
check('PNG 300 dpi and SVG readable',files_ok,'6 PNG + 6 SVG')
result=pd.DataFrame(checks);result.to_csv(a.out/'validation_checks.csv',index=False,encoding='utf-8-sig')
print(result.to_string(index=False))
if result.status.ne('PASS').any():raise SystemExit(1)
