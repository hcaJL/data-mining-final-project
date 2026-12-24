"""Independent numerical checks for the improved phase-one figures."""
from pathlib import Path
import argparse, hashlib, json, zipfile, xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from PIL import Image

p=argparse.ArgumentParser();p.add_argument('--formal-zip',type=Path,required=True);p.add_argument('--previous-zip',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
data=a.out/'data';figs=a.out/'figures';meta=json.loads((a.out/'run_metadata.json').read_text(encoding='utf-8'))
def read(p):return pd.read_csv(p,float_precision='round_trip')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
checks=[]
def check(name,ok,detail=''):checks.append({'check':name,'status':'PASS' if bool(ok) else 'FAIL','detail':str(detail)})
for pth in [a.formal_zip,a.previous_zip]:check('protected ZIP '+pth.name,digest(pth)==meta['source_zip_sha256_before'][str(pth.resolve())]==meta['source_zip_sha256_after'][str(pth.resolve())])
with zipfile.ZipFile(a.formal_zip) as z:
    with z.open('formal/phase1/phase1_condition_inputs.csv') as f:d=pd.read_csv(f,float_precision='round_trip')
with zipfile.ZipFile(a.previous_zip) as z:
    with z.open('20261221_v3/figure1_points.csv') as f:old=pd.read_csv(f,float_precision='round_trip')
    with z.open('20261221_v3/figure1_sign_counts.csv') as f:oldsign=pd.read_csv(f,float_precision='round_trip')
d=d[(d.version=='period')&(~d.fixed_opponent)].copy()
d['H_abs']=(abs(d.H_P)+abs(d.H_D))/2;d['abs_H_P']=abs(d.H_P);d['abs_H_D']=abs(d.H_D)
d['only_P']=d.any_M-d.marg_d0;d['only_D']=d.any_M-d.marg_p0;d['exactly_one']=d.only_P+d.only_D
valid=d[(d.status=='ok')&np.isfinite(d.H_P)&np.isfinite(d.H_D)]
check('no nonpositive H_abs for log',len(valid)==333 and valid.H_abs.gt(0).all(),f'n={len(valid)}; zero={(valid.H_abs==0).sum()}')
keys=['level','condition','period','version','fixed_opponent'];levels=['cause','cause_amount','cause_proc','cell'];periods=['2017–2022','2023–2025'];rates=['any_M','only_P','only_D','exactly_one']
check('rate bounds',all(valid[r].notna().all() and valid[r].between(0,1).all() for r in rates))
table=read(data/'correlations_and_loan_sensitivity.csv');detail=[]
def independent(g,x,y):
    g=g[(g.status=='ok')&np.isfinite(g[x])&np.isfinite(g[y])]
    if len(g)<2 or g[x].nunique()<2 or g[y].nunique()<2:return len(g),np.nan
    return len(g),float(np.corrcoef(rankdata(g[x]),rankdata(g[y]))[0,1])
for row in table.itertuples(index=False):
    g=d[(d.level==row.level)&(d.period==row.period)]
    n,r=independent(g,row.predictor,row.outcome);n2,r2=independent(g[g.cause_group.ne('借貸')],row.predictor,row.outcome)
    ok=n==row.n and n2==row.n_without_loan and row.excluded_loan_valid==n-n2 and np.isclose(r,row.rho,rtol=1e-12,atol=1e-12,equal_nan=True) and np.isclose(r2,row.rho_without_loan,rtol=1e-12,atol=1e-12,equal_nan=True)
    detail.append({'level':row.level,'period':row.period,'predictor':row.predictor,'outcome':row.outcome,'n':n,'rho_independent':r,'n_without_loan':n2,'rho_without_loan_independent':r2,'status':'PASS' if ok else 'FAIL'})
detail=pd.DataFrame(detail);detail.to_csv(a.out/'independent_correlations.csv',index=False,encoding='utf-8-sig')
check('all 160 correlations and exclusion sensitivity',len(detail)==160 and detail.status.eq('PASS').all(),'rankdata + Pearson; all and excluding cause 借貸')
anchor={'cause':[(16,-.832),(15,-.700)],'cause_amount':[(64,-.544),(50,-.271)],'cause_proc':[(33,-.588),(27,-.396)],'cell':[(73,-.483),(55,-.298)]}
for level in levels:
    for period,(n,want) in zip(periods,anchor[level]):
        row=table[(table.level==level)&(table.period==period)&(table.predictor=='any_M')&(table.outcome=='H_abs')]
        check('anchor '+level+' '+period,len(row)==1 and int(row.n.iloc[0])==n and abs(row.rho.iloc[0]-want)<.0005,f'n={int(row.n.iloc[0])}, rho={row.rho.iloc[0]:.12g}')
log_ok=True
for (level,period),g in valid.groupby(['level','period']):
    for rate in rates:
        _,r1=independent(g,rate,'H_abs');tmp=g.copy();tmp['log_H_abs']=np.log10(tmp.H_abs);_,r2=independent(tmp,rate,'log_H_abs')
        log_ok &= np.isclose(r1,r2,rtol=1e-12,atol=1e-12,equal_nan=True)
check('Spearman invariant under log',log_ok,'32 level/period/rate groups')
box=read(data/'figure1_original_box_statistics.csv');base=read(data/'figure1_symlog_0_1_points.csv')
pointkeys=keys+['role'];oldvalid=old[old.included].copy()
merge=base.merge(oldvalid,on=pointkeys,how='outer',validate='one_to_one',suffixes=('_new','_old'),indicator=True)
check('figure1 keys and raw values match earlier figure',len(merge)==666 and merge._merge.eq('both').all() and np.allclose(merge.value_new,merge.value_old,rtol=1e-12,atol=1e-12))
box_ok=True;sign_ok=True;outlier_ok=True
for row in box.itertuples(index=False):
    x=oldvalid[(oldvalid.period==row.period)&(oldvalid.level==row.level)&(oldvalid.role==row.role)].value.to_numpy()
    q1,median,q3=np.quantile(x,[.25,.5,.75]);lo=q1-1.5*(q3-q1);hi=q3+1.5*(q3-q1);whislo=x[x>=lo].min();whishi=x[x<=hi].max()
    box_ok &= len(x)==row.n and np.allclose([q1,median,q3,whislo,whishi],[row.q1,row.med,row.q3,row.whislo,row.whishi],rtol=1e-12,atol=1e-12)
    prior=oldsign[(oldsign.period==row.period)&(oldsign.level==row.level)&(oldsign.role==row.role)].iloc[0]
    sign_ok &= (row.positive,row.negative,row.zero)==(prior.positive,prior.negative,prior.zero) and row.below_minus_1==int((x < -1).sum()) and row.above_plus_1==int((x > 1).sum())
    b=base[(base.period==row.period)&(base.level==row.level)&(base.role==row.role)]
    outlier_ok &= b.is_outlier.eq((b.value<whislo)|(b.value>whishi)).all() and int(b.is_outlier.sum())==row.outliers
check('figure1 quartiles and whiskers in raw coordinates',box_ok)
check('figure1 positive negative zero counts',sign_ok)
check('figure1 outlier membership',outlier_ok)
f1_ok=True
for name in ['figure1_symlog_0_1','figure1_symlog_0_2','figure1_symlog_0_3','figure1_symlog_0_5','figure1_linear_zoom']:
    f=read(data/(name+'_points.csv'));joined=f.merge(base,on=pointkeys,validate='one_to_one',suffixes=('_file','_base'))
    f1_ok &= len(joined)==666 and np.allclose(joined.value_file,joined.value_base,rtol=1e-12,atol=1e-12) and np.allclose(joined.plot_x_file,joined.plot_x_base,rtol=1e-12,atol=1e-12)
    f1_ok &= f.visible_in_panel.eq(f.value.between(-1,1) if name.endswith('zoom') else True).all()
    f1_ok &= f.plot_color.eq(f.role.map({'P':'#c65c23','D':'#2376a6'})).all()
check('figure1 all scale sample/coordinates/color/zoom visibility',f1_ok,'5 plots; original values preserved')
check('symlog shared range includes all observations',base.value.between(-10,1).all(),'shared axis limits [-10,1]')
scatter_ok=True;trend_ok=True;colors=read(data/'cause_colors.csv').set_index('cause_group').color.to_dict();nplots=0
for level in levels:
    for rate in rates:
        for scale in (['log','linear'] if level=='cause' else ['log']):
            name='figure2_'+('a' if level=='cause' else 'b')+'_'+level+'_'+rate+'_'+scale
            f=read(data/(name+'_points.csv'));trend=read(data/(name+'_trend.csv'));nplots+=1
            src=d[d.level.eq(level)];m=f.merge(src,on=keys,how='outer',validate='one_to_one',suffixes=('_plot','_source'),indicator=True)
            expected=m.status_source.eq('ok') & np.isfinite(m[rate+'_source']) & np.isfinite(m.H_abs_source)
            scatter_ok &= m._merge.eq('both').all() and m.included.eq(expected).all()
            scatter_ok &= np.allclose(m.x,m[rate+'_source'],atol=1e-12,rtol=1e-12,equal_nan=True) and np.allclose(m.y,m.H_abs_source,atol=1e-12,rtol=1e-12,equal_nan=True)
            good=f[f.included]
            scatter_ok &= good.color.eq(good.cause_group.map(colors)).all() and good.alpha.eq(.75).all()
            for period in periods:
                group=good[good.period.eq(period)];line=trend[trend.period.eq(period)]
                current=table[(table.level==level)&(table.period==period)&(table.predictor==rate)&(table.outcome=='H_abs')].iloc[0]
                scatter_ok &= group.n.eq(current.n).all() and np.allclose(group.rho,current.rho,rtol=1e-12,atol=1e-12)
                design=np.column_stack([group.x,np.ones(len(group))]);coef=np.linalg.lstsq(design,np.log10(group.y),rcond=None)[0]
                pred=10**(coef[0]*line.x.to_numpy()+coef[1])
                trend_ok &= len(line)==120 and np.allclose(pred,line.trend_H_abs,rtol=1e-12,atol=1e-12) and line.n.eq(len(group)).all()
check('scatter source values, sample keys and category colors',scatter_ok,f'{nplots} figures')
check('descriptive log-linear trend and plotted line',trend_ok,'independent least squares; 120 coordinates per panel')
plot_ok=True
for rate in rates:
    for sens in [False,True]:
        name=('loan_sensitivity_' if sens else 'figure2c_')+rate
        f=read(data/(name+'_points.csv'))
        plot_ok &= len(f)==(16 if sens else 8)
        for row in f.itertuples(index=False):
            s=table[(table.level==row.level)&(table.period==row.period)&(table.predictor==rate)&(table.outcome=='H_abs')].iloc[0]
            rho=s.rho if row.sample=='all' else s.rho_without_loan;n=s.n if row.sample=='all' else s.n_without_loan
            want_x=levels.index(row.level)+(-.18 if row.period==periods[0] else .18)+(0 if not sens else (-.07 if row.sample=='all' else .07))
            plot_ok &= np.isclose(row.rho,rho,atol=1e-12,rtol=1e-12) and row.n==n and np.isclose(row.plot_x,want_x) and row.color==('#2376a6' if row.period==periods[0] else '#c65c23')
check('comparison plot statistics, coordinates and colors',plot_ok,'8 figures')
png=list(figs.glob('*.png'));svg=list(figs.glob('*.svg'));images=len(png)==33 and len(svg)==33
for path in png:
    with Image.open(path) as im:
        images &= all(abs(z-300)<.1 for z in im.info.get('dpi',(0,0)));im.verify()
for path in svg:ET.parse(path)
check('all PNG and SVG readable',images,f'{len(png)} PNG at 300 dpi; {len(svg)} SVG')
results=pd.DataFrame(checks);results.to_csv(a.out/'validation_checks.csv',index=False,encoding='utf-8-sig');print(results.to_string(index=False))
if results.status.ne('PASS').any():raise SystemExit(1)
