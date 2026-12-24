"""Descriptive phase-one visualizations; preserve original values and membership."""
from pathlib import Path
import argparse, hashlib, json, warnings, zipfile
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cbook, font_manager, ft2font
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, LogLocator, FuncFormatter

p=argparse.ArgumentParser()
p.add_argument('--formal-zip',type=Path,required=True)
p.add_argument('--previous-zip',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--font',type=Path,default=Path('C:/Windows/Fonts/msjh.ttc'))
a=p.parse_args()
if a.out.exists():raise FileExistsError(a.out)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
before={str(x.resolve()):sha(x) for x in [a.formal_zip,a.previous_zip]}
with zipfile.ZipFile(a.formal_zip) as z:
    source=z.read('formal/phase1/phase1_condition_inputs.csv')
    manifest=pd.read_csv(z.open('manifest.csv'))
    rec=manifest[manifest.zip_path.eq('formal/phase1/phase1_condition_inputs.csv')]
    if len(rec)!=1 or rec.sha256.iloc[0]!=hashlib.sha256(source).hexdigest():raise ValueError('Formal source manifest mismatch')
    with z.open('formal/phase1/phase1_condition_inputs.csv') as f:d=pd.read_csv(f,float_precision='round_trip')
with zipfile.ZipFile(a.previous_zip) as z:
    with z.open('20261221_v3/figure1_points.csv') as f:previous_fig1=pd.read_csv(f,float_precision='round_trip')
    with z.open('20261221_v3/correlations_all_schemes.csv') as f:previous_corr=pd.read_csv(f,float_precision='round_trip')
keys=['level','condition','period','version','fixed_opponent']
if d.duplicated(keys).any():raise ValueError('Duplicate source key')
levels=['cause','cause_amount','cause_proc','cell'];lnames={'cause':'案由','cause_amount':'案由×金額','cause_proc':'案由×程序','cell':'完整分層'}
periods=['2017–2022','2023–2025'];rates=['any_M','only_P','only_D','exactly_one']
rate_names={'any_M':'至少一方有律師','only_P':'只原告有律師','only_D':'只被告有律師','exactly_one':'恰一方有律師'}
d=d[(d.version=='period')&(~d.fixed_opponent)].copy()
d['H_abs']=(d.H_P.abs()+d.H_D.abs())/2;d['abs_H_P']=d.H_P.abs();d['abs_H_D']=d.H_D.abs()
d['only_P']=d.any_M-d.marg_d0;d['only_D']=d.any_M-d.marg_p0;d['exactly_one']=d.only_P+d.only_D
if set(d.period)!=set(periods) or set(d.level)!=set(levels):raise ValueError('Unexpected periods/levels')
valid=d.status.eq('ok') & np.isfinite(d.H_P) & np.isfinite(d.H_D)
if d.loc[valid,'cause_group'].isna().any():raise ValueError('Missing cause for valid condition')
for r in rates:
    x=d.loc[valid,r]
    if x.isna().any() or (~np.isfinite(x)).any() or not x.between(0,1).all():raise ValueError('Invalid rate '+r)
if d.loc[valid,'H_abs'].le(0).any():raise ValueError('H_abs zero or negative: stop and request a rule')
if (d.loc[valid,'n_M_whole']<=0).any() or d.loc[valid,'n_M_whole'].isna().any():raise ValueError('Invalid M denominator')
if not a.font.is_file():raise FileNotFoundError(a.font)
font_manager.fontManager.addfont(str(a.font));font_name=font_manager.FontProperties(fname=str(a.font)).get_name()
if any(ord(c) not in ft2font.FT2Font(str(a.font)).get_charmap() for c in '借貸案由金額程序原告被告律師'):raise ValueError('Font lacks required Chinese glyphs')
plt.rcParams.update({'font.family':font_name,'font.size':12,'axes.titlesize':14,'axes.labelsize':13,'svg.fonttype':'path','axes.unicode_minus':False})
a.out.mkdir(parents=True)
(a.out/'figures').mkdir();(a.out/'data').mkdir()
figdir=a.out/'figures';data=a.out/'data'
causes=sorted(d.loc[valid,'cause_group'].unique())
palette=plt.get_cmap('tab20').colors
if len(causes)>len(palette):raise ValueError('Not enough fixed cause colors')
cause_colors={cause:matplotlib.colors.to_hex(palette[i]) for i,cause in enumerate(causes)}
pd.DataFrame([{'cause_group':k,'color':v} for k,v in cause_colors.items()]).to_csv(data/'cause_colors.csv',index=False,encoding='utf-8-sig')
def save_csv(frame,path):frame.to_csv(path,index=False,encoding='utf-8-sig')
def save_fig(fig,name):
    fig.savefig(figdir/(name+'.svg'),bbox_inches='tight');fig.savefig(figdir/(name+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)
def corr(g,x,y):
    gg=g[(g.status=='ok')&np.isfinite(g[x])&np.isfinite(g[y])]
    if len(gg)<2:return len(gg),np.nan,'insufficient_n'
    if gg[x].nunique()<2 or gg[y].nunique()<2:return len(gg),np.nan,'constant_sequence'
    return len(gg),float(spearmanr(gg[x],gg[y]).statistic),'ok'
rows=[]
for (level,period),g in d.groupby(['level','period'],sort=True):
    for rate in rates:
        for y in ['H_P','H_D','abs_H_P','abs_H_D','H_abs']:
            n,value,status=corr(g,rate,y)
            n2,value2,status2=corr(g[g.cause_group.ne('借貸')],rate,y)
            rows.append({'level':level,'period':period,'version':'period','fixed_opponent':False,'predictor':rate,'outcome':y,'n_total':len(g),'n':n,'rho':value,'status':status,'n_without_loan':n2,'rho_without_loan':value2,'status_without_loan':status2,'excluded_loan_valid':n-n2})
table=pd.DataFrame(rows);save_csv(table,data/'correlations_and_loan_sensitivity.csv')
# Ensure old outputs' original H_abs, abs(H_P), abs(H_D) coefficients agree.
old=previous_corr[(previous_corr.version=='period')&(~previous_corr.fixed_opponent)&previous_corr.predictor.isin(rates)&previous_corr.outcome.isin(['H_abs','abs_H_P','abs_H_D'])]
new=table[table.outcome.isin(['H_abs','abs_H_P','abs_H_D'])]
joined=new.merge(old,on=['level','period','version','fixed_opponent','predictor','outcome'],validate='one_to_one',suffixes=('_new','_old'))
if len(joined)!=96 or not joined.n_new.eq(joined.n_old).all() or not np.allclose(joined.rho_new,joined.rho_old,atol=1e-12,rtol=1e-12,equal_nan=True):raise ValueError('Prior correlation mismatch')
# Figure 1: all box statistics are computed in original coordinates before axis transforms.
oldpoints=previous_fig1[(previous_fig1.version=='period')&(~previous_fig1.fixed_opponent)]
raw=[];boxes=[];fliers=[]
for (period,level),g in d.groupby(['period','level'],sort=True):
    for role in ['P','D']:
        good=g[(g.status=='ok')&np.isfinite(g.H_P)&np.isfinite(g.H_D)].sort_values('condition').copy()
        x='H_'+role
        stat=cbook.boxplot_stats(good[x].to_numpy(),whis=1.5)[0]
        q={k:float(stat[k]) for k in ['q1','med','q3','whislo','whishi']}
        offset=np.linspace(-.075,.075,len(good)) if len(good)>1 else np.array([0.])
        good['role']=role;good['value']=good[x];good['plot_x']=levels.index(level)+1+(-.19 if role=='P' else .19)+offset
        good['is_outlier']=(good.value<q['whislo'])|(good.value>q['whishi'])
        good['below_minus_1']=good.value.lt(-1);good['above_plus_1']=good.value.gt(1)
        raw.append(good)
        boxes.append({'period':period,'level':level,'role':role,'n':len(good),**q,'positive':int(good.value.gt(0).sum()),'negative':int(good.value.lt(0).sum()),'zero':int(good.value.eq(0).sum()),'outliers':int(good.is_outlier.sum()),'below_minus_1':int(good.below_minus_1.sum()),'above_plus_1':int(good.above_plus_1.sum())})
points=pd.concat(raw,ignore_index=True);boxes=pd.DataFrame(boxes)
points['plot_color']=points.role.map({'P':'#c65c23','D':'#2376a6'})
previous=oldpoints[oldpoints.included][keys+['role','value','plot_x']]
current=points[keys+['role','value','plot_x']]
chk=current.merge(previous,on=keys+['role'],how='outer',validate='one_to_one',suffixes=('_new','_old'),indicator=True)
if not chk._merge.eq('both').all() or not np.allclose(chk.value_new,chk.value_old,atol=1e-12,rtol=1e-12) or not np.allclose(chk.plot_x_new,chk.plot_x_old,atol=1e-12,rtol=1e-12):raise ValueError('Figure 1 original sample or positions differ')
save_csv(boxes,data/'figure1_original_box_statistics.csv')
role_colors={'P':'#c65c23','D':'#2376a6'}
def make_fig1(linthresh=None,zoom=False):
    name='figure1_linear_zoom' if zoom else 'figure1_symlog_'+str(linthresh).replace('.','_')
    frame=points.copy();frame['visible_in_panel']=frame.value.between(-1,1) if zoom else True
    save_csv(frame,data/(name+'_points.csv'))
    fig,axes=plt.subplots(1,2,figsize=(13,6),sharey=True,layout='constrained')
    for ax,period in zip(axes,periods):
        if not zoom:ax.set_yscale('symlog',base=10,linthresh=linthresh)
        ax.axhline(0,color='#444',ls='--',lw=1,zorder=0)
        for i,level in enumerate(levels):
            for role in ['P','D']:
                group=frame[(frame.period==period)&(frame.level==level)&(frame.role==role)]
                row=boxes[(boxes.period==period)&(boxes.level==level)&(boxes.role==role)].iloc[0]
                box={key:row[key] for key in ['q1','med','q3','whislo','whishi']};box['fliers']=[]
                bp=ax.bxp([box],positions=[i+1+(-.19 if role=='P' else .19)],widths=.27,showfliers=False,patch_artist=True,manage_ticks=False)
                for b in bp['boxes']:b.set(facecolor=role_colors[role],edgecolor=role_colors[role],alpha=.3)
                scatter=ax.scatter(group.plot_x,group.value,s=13,color=role_colors[role],alpha=.7,zorder=3,clip_on=True)
                if not np.allclose(scatter.get_offsets(),group[['plot_x','value']].to_numpy(),atol=1e-12,rtol=0):raise AssertionError('Figure 1 points')
        ax.set_xticks(range(1,5),[lnames[x]+'\nn='+str(int(boxes[(boxes.period==period)&(boxes.level==x)&(boxes.role=='P')].n.iloc[0])) for x in levels]);ax.set_title(('主期 ' if period==periods[0] else '延伸期 ')+period);ax.grid(axis='y',alpha=.16)
        if zoom:
            ax.set_ylim(-1,1)
            count=boxes[boxes.period.eq(period)].groupby('role')[['below_minus_1','above_plus_1']].sum()
            ax.text(.02,.03,f"圖外（跨層級）：原告 低 {int(count.loc['P','below_minus_1'])}／高 {int(count.loc['P','above_plus_1'])}；被告 低 {int(count.loc['D','below_minus_1'])}／高 {int(count.loc['D','above_plus_1'])}",transform=ax.transAxes,fontsize=9,va='bottom',bbox={'facecolor':'white','alpha':.85,'edgecolor':'none'})
        else:
            ax.set_ylim(-10,1);ax.yaxis.set_major_locator(FixedLocator([-10,-1,-.1,0,.1,1]));ax.yaxis.set_major_formatter(FixedFormatter(['-10','-1','-0.1','0','0.1','1']))
    axes[0].set_ylabel(r'綜合 $H$');fig.legend(handles=[Line2D([],[],marker='o',ls='',color=role_colors[x],label=label) for x,label in [('P',r'原告 $H_P$'),('D',r'被告 $H_D$')]],loc='outside lower center',ncols=2)
    fig.suptitle('各條件的原告與被告 H 分布'+('（線性放大）' if zoom else f'（symlog；線性區間 ±{linthresh:g}）'))
    save_fig(fig,name)
with warnings.catch_warnings():
    warnings.simplefilter('error',UserWarning)
    for threshold in [.1,.2,.3,.5]:make_fig1(threshold)
    make_fig1(zoom=True)
# Figure 2a/2b: generate 16 data sets, each log plot; cause also gets linear plots.
fit_rows=[]
for level in levels:
    for rate in rates:
        t=d[d.level.eq(level)].copy();t['predictor']=rate;t['x']=t[rate];t['y']=t.H_abs
        t['exclude_reason']=np.select([t.status.ne('ok'),~np.isfinite(t[rate]),~np.isfinite(t.H_abs)],['status:'+t.status.astype(str),'missing_or_nonfinite_'+rate,'missing_or_nonfinite_H_abs'],default='')
        t['included']=t.exclude_reason.eq('');t['color']=t.cause_group.map(cause_colors);t['alpha']=.75;t['label_text']=''
        # Explicit, deterministic labels: borrowing and the two largest H_abs points in each panel.
        if level=='cause':
            for period in periods:
                good=t[(t.period==period)&t.included]
                label_idx=good.nlargest(2,'H_abs').index.union(good[good.cause_group.eq('借貸')].index)
                t.loc[label_idx,'label_text']=t.loc[label_idx,'cause_group']
        ts=table[(table.level==level)&(table.predictor==rate)&(table.outcome=='H_abs')]
        t=t.merge(ts[['level','period','n','rho']],on=['level','period'],validate='many_to_one')
        fit=[]
        for period in periods:
            g=t[(t.period==period)&t.included]
            if len(g)<2 or g.x.nunique()<2:raise ValueError('Cannot fit trend '+level+' '+rate+' '+period)
            slope,intercept=np.polyfit(g.x,np.log10(g.y),1)
            grid=np.linspace(g.x.min(),g.x.max(),120);pred=np.power(10,intercept+slope*grid)
            for xx,yy in zip(grid,pred):fit.append({'period':period,'level':level,'predictor':rate,'x':xx,'trend_H_abs':yy,'slope_log10':slope,'intercept_log10':intercept,'n':len(g)})
            fit_rows.append({'period':period,'level':level,'predictor':rate,'n':len(g),'slope_log10':slope,'intercept_log10':intercept,'method':'OLS log10(H_abs) ~ representation; predicted H_abs=10**(intercept+slope*x)'})
        fit=pd.DataFrame(fit)
        scales=['log','linear'] if level=='cause' else ['log']
        for scale in scales:
            name='figure2_'+('a' if level=='cause' else 'b')+'_'+level+'_'+rate+'_'+scale
            save_csv(t,data/(name+'_points.csv'));save_csv(fit,data/(name+'_trend.csv'))
            fig,axes=plt.subplots(1,2,figsize=(13.7,5.8),sharex=True,sharey=True,layout='constrained')
            for ax,period in zip(axes,periods):
                g=t[(t.period==period)&t.included];trend=fit[fit.period.eq(period)];s=ts[ts.period.eq(period)].iloc[0]
                if scale=='log':ax.set_yscale('log',base=10);ax.yaxis.set_major_locator(LogLocator(base=10));ax.yaxis.set_major_formatter(FuncFormatter(lambda value,_: f'{value:g}'))
                for cause,gg in g.groupby('cause_group',sort=True):
                    sc=ax.scatter(gg.x,gg.y,s=25 if level=='cause' else 19,color=cause_colors[cause],alpha=.75,zorder=3)
                    if not np.allclose(sc.get_offsets(),gg[['x','y']].to_numpy(),atol=1e-12,rtol=0):raise AssertionError('Scatter mismatch')
                line=ax.plot(trend.x,trend.trend_H_abs,color='#303030',lw=1.4,ls='--',label='描述性趨勢線')[0]
                if not np.allclose(line.get_xydata(),trend[['x','trend_H_abs']].to_numpy(),atol=1e-12,rtol=0):raise AssertionError('Trend mismatch')
                if level=='cause':
                    for point in g[g.label_text.ne('')].itertuples():ax.annotate(point.label_text,(point.x,point.y),xytext=(4,5),textcoords='offset points',fontsize=9,bbox={'facecolor':'white','edgecolor':'none','alpha':.75})
                ax.set_title(('主期 ' if period==periods[0] else '延伸期 ')+period+f'\n$\\rho={s.rho:.3f},\\ n={int(s.n)}$')
                ax.set_xlabel(rate_names[rate]+'案件占比');ax.grid(alpha=.16,which='major')
            axes[0].set_ylabel(r'$H_{\mathrm{abs}}$');fig.suptitle(lnames[level]+'：代理率與 H 的幅度')
            handles=[Line2D([],[],ls='--',color='#303030',label='描述性趨勢線')]+[Line2D([],[],marker='o',ls='',markersize=6,color=cause_colors[c],label=c) for c in causes if c in set(t.loc[t.included,'cause_group'])]
            axes[1].legend(handles=handles,title='案由',loc='center left',bbox_to_anchor=(1.01,.5),fontsize=9,title_fontsize=10)
            save_fig(fig,name)
save_csv(pd.DataFrame(fit_rows),data/'trend_parameters.csv')
# Figure 2c and sensitivity: grouped points on a common correlation scale.
for rate in rates:
    sub=table[(table.predictor==rate)&(table.outcome=='H_abs')].copy()
    for sensitivity in [False,True]:
        name=('loan_sensitivity_' if sensitivity else 'figure2c_')+rate
        series=[]
        for period in periods:
            for level in levels:
                s=sub[(sub.period==period)&(sub.level==level)].iloc[0]
                for group in (['all','without_loan'] if sensitivity else ['all']):
                    series.append({'period':period,'level':level,'predictor':rate,'sample':group,'n':int(s.n if group=='all' else s.n_without_loan),'rho':float(s.rho if group=='all' else s.rho_without_loan),'excluded_loan_valid':int(s.excluded_loan_valid)})
        pl=pd.DataFrame(series)
        pl['plot_x']=[levels.index(row.level)+(-.18 if row.period==periods[0] else .18)+(0 if not sensitivity else (-.07 if row.sample=='all' else .07)) for row in pl.itertuples()]
        pl['color']=pl.period.map({periods[0]:'#2376a6',periods[1]:'#c65c23'})
        pl['marker']=pl['sample'].map({'all':'o','without_loan':'s'})
        save_csv(pl,data/(name+'_points.csv'))
        fig,ax=plt.subplots(figsize=(10.5,5.8),layout='constrained');ax.axhline(0,color='#444',ls='--',lw=1)
        for i,period in enumerate(periods):
            for j,sample in enumerate(['all','without_loan'] if sensitivity else ['all']):
                g=pl[(pl.period==period)&(pl['sample']==sample)].set_index('level').loc[levels].reset_index()
                xpos=g.plot_x.to_numpy()
                scatter=ax.scatter(xpos,g.rho,s=55,marker='o' if sample=='all' else 's',color=['#2376a6','#c65c23'][i],label=('主期' if i==0 else '延伸期')+(' 全部' if sample=='all' else ' 排除借貸'),zorder=3)
                if not np.allclose(scatter.get_offsets(),np.column_stack([xpos,g.rho]),atol=1e-12,rtol=0):raise AssertionError('Comparison point mismatch')
                for xx,rr,n in zip(xpos,g.rho,g.n):ax.annotate(f'{rr:.2f}\n({n})',(xx,rr),xytext=(0,5 if sample=='all' else -19),textcoords='offset points',ha='center',fontsize=8)
        ax.set_xticks(range(4),[lnames[x] for x in levels]);ax.set_ylim(-1.05,1.05);ax.set_ylabel(r'Spearman $\rho$');ax.set_title(rate_names[rate]+('：排除借貸敏感度' if sensitivity else '：各層級相關係數'));ax.grid(axis='y',alpha=.16);ax.legend(loc='upper left',fontsize=9)
        save_fig(fig,name)
after={str(x.resolve()):sha(x) for x in [a.formal_zip,a.previous_zip]}
if before!=after:raise ValueError('Source ZIP modified')
(a.out/'run_metadata.json').write_text(json.dumps({'source_zip_sha256_before':before,'source_zip_sha256_after':after,'font':str(a.font),'font_family':font_name,'H_abs_zero_count':0,'valid_conditions':int(valid.sum()),'figure1_box_whisker':'matplotlib cbook.boxplot_stats, original data, whis=1.5','trend':'OLS log10(H_abs) on representation, transformed back; descriptive, no CI','zoom':'full data statistics; points outside [-1,1] clipped by axes, not replaced','symlog_base':10,'symlog_linthresh':[.1,.2,.3,.5]},ensure_ascii=False,indent=2),encoding='utf-8')
print('Completed figures, data and source ZIP hash checks; valid conditions',int(valid.sum()))
