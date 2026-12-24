"""Produce descriptive phase-one figures directly from the verified handoff ZIP."""
from pathlib import Path
import argparse, hashlib, json, warnings, zipfile
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager, ft2font

p=argparse.ArgumentParser()
p.add_argument('--zip',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--font',type=Path,default=Path('C:/Windows/Fonts/msjh.ttc'))
a=p.parse_args()
if a.out.exists():raise FileExistsError(a.out)
if not a.font.is_file():raise FileNotFoundError(a.font)
a.out.mkdir(parents=True)
def sha_bytes(x):return hashlib.sha256(x).hexdigest()
zip_before=sha_bytes(a.zip.read_bytes())
with zipfile.ZipFile(a.zip) as z:
    member='formal/phase1/phase1_condition_inputs.csv'
    source=z.read(member)
    manifest=pd.read_csv(z.open('manifest.csv'))
    record=manifest[manifest.zip_path.eq(member)]
    if len(record)!=1 or record.sha256.iloc[0]!=sha_bytes(source):raise ValueError('ZIP member manifest mismatch')
    with z.open(member) as f:d=pd.read_csv(f,float_precision='round_trip')
keys=['level','condition','period','version','fixed_opponent']
if d.duplicated(keys).any():raise ValueError('Duplicate source key')
levels=['cause','cause_amount','cause_proc','cell']
level_names=['案由','案由×金額','案由×程序','完整分層']
periods=['2017–2022','2023–2025']
schemes={('period',False),('fixed',False),('fixed',True)}
if set(d.level)!=set(levels) or set(d.period)!=set(periods) or set(zip(d.version,d.fixed_opponent))!=schemes:raise ValueError('Unexpected analysis groups')
d['abs_H_P']=d.H_P.abs();d['abs_H_D']=d.H_D.abs();d['H_abs']=(d.abs_H_P+d.abs_H_D)/2
d['only_P']=d.any_M-d.marg_d0;d['only_D']=d.any_M-d.marg_p0;d['exactly_one']=d.only_P+d.only_D
ok=d.status.eq('ok')
for rate in ['any_M','only_P','only_D','exactly_one']:
    x=d.loc[ok,rate].dropna()
    if ((x<0)|(x>1)).any():raise ValueError('Rate outside [0,1]: '+rate)
if d.loc[ok,'n_M_whole'].isna().any() or (d.loc[ok,'n_M_whole']<=0).any():raise ValueError('Invalid M denominator')
font_manager.fontManager.addfont(str(a.font))
font_name=font_manager.FontProperties(fname=str(a.font)).get_name()
ft=ft2font.FT2Font(str(a.font));charmap=ft.get_charmap()
required='案由金額程序完整分層原告被告有律師至少一方恰只案件占比條件個數主期延伸幅度係跨設定資料共享非獨立實驗母體對造無'
missing=sorted(set(c for c in required if ord(c)>127 and ord(c) not in charmap))
if missing:raise ValueError('Font lacks glyphs: '+''.join(missing))
plt.rcParams.update({'font.family':font_name,'font.size':12,'axes.titlesize':14,'axes.labelsize':13,
                     'svg.fonttype':'path','axes.unicode_minus':False,'savefig.dpi':300})
cols=['level','condition','period','version','fixed_opponent','status','n_M_whole','n_valid_MJ','n_valid_strata',
      'H_P','H_D','abs_H_P','abs_H_D','H_abs','any_M','marg_p0','marg_d0','only_P','only_D','exactly_one',
      'condMJ_p0','condMJ_p1','condMJ_d0','condMJ_d1']
d=d[cols].copy()
def reasons(frame,x,y):
    return np.select([frame.status.ne('ok'),~np.isfinite(frame[x]),~np.isfinite(frame[y])],
                     ['status:'+frame.status.astype(str),'missing_or_nonfinite_'+x,'missing_or_nonfinite_'+y],default='')
def rho(x,y):
    if len(x)<2:return np.nan,'insufficient_n'
    if pd.Series(x).nunique()<2 or pd.Series(y).nunique()<2:return np.nan,'constant_sequence'
    return float(spearmanr(x,y).statistic),'ok'
groupkeys=['period','level','version','fixed_opponent']
membership=[];stats=[]
rates=['any_M','only_P','only_D','exactly_one']
outcomes=['abs_H_P','abs_H_D','H_abs']
for x in rates+['condMJ_p0','condMJ_p1','condMJ_d0','condMJ_d1']:
    for y in (outcomes if x in rates else ['H_abs']):
        t=d.copy();t['predictor']=x;t['outcome']=y;t['x']=t[x];t['y']=t[y]
        t['exclude_reason']=reasons(t,x,y);t['included']=t.exclude_reason.eq('')
        membership.append(t)
        for key,g in t.groupby(groupkeys,sort=True,dropna=False):
            valid=g[g.included];value,state=rho(valid.x,valid.y)
            stats.append(dict(zip(groupkeys,key))|dict(predictor=x,outcome=y,n_total=len(g),n=len(valid),n_excluded=len(g)-len(valid),rho=value,stat_status=state))
members=pd.concat(membership,ignore_index=True);stats=pd.DataFrame(stats)
members.to_csv(a.out/'correlation_membership.csv',index=False,encoding='utf-8-sig')
stats.to_csv(a.out/'correlations_all_schemes.csv',index=False,encoding='utf-8-sig')
main=d[(d.version=='period')&(~d.fixed_opponent)].copy()
fig1=[]
for role in ['P','D']:
    t=main.copy();t['role']=role;t['value']=t['H_'+role]
    t['exclude_reason']=np.select([t.status.ne('ok'),~np.isfinite(t.H_P),~np.isfinite(t.H_D)],['status:'+t.status.astype(str),'missing_or_nonfinite_H_P','missing_or_nonfinite_H_D'],default='')
    t['included']=t.exclude_reason.eq('');t['plot_x']=np.nan
    for (period,level),idx in t[t.included].groupby(['period','level']).groups.items():
        order=t.loc[idx].sort_values('condition').index
        jitter=np.linspace(-.075,.075,len(order)) if len(order)>1 else np.array([0.])
        t.loc[order,'plot_x']=levels.index(level)+1+(-.19 if role=='P' else .19)+jitter
    fig1.append(t)
fig1=pd.concat(fig1,ignore_index=True)
sign=[]
for k,g in fig1.groupby(['period','level','role'],sort=True):
    v=g.loc[g.included,'value'];sign.append(dict(zip(['period','level','role'],k))|{'n_total':len(g),'n':len(v),'positive':int(v.gt(0).sum()),'negative':int(v.lt(0).sum()),'zero':int(v.eq(0).sum()),'n_excluded':len(g)-len(v)})
sign=pd.DataFrame(sign);fig1.to_csv(a.out/'figure1_points.csv',index=False,encoding='utf-8-sig');sign.to_csv(a.out/'figure1_sign_counts.csv',index=False,encoding='utf-8-sig')
colors={'P':'#c65c23','D':'#2376a6'}
with warnings.catch_warnings():
    warnings.simplefilter('error',UserWarning)
    fig,axes=plt.subplots(1,2,figsize=(13,5.8),sharey=True,layout='constrained')
    for ax,period in zip(axes,periods):
        g=fig1[fig1.period.eq(period)];ax.axhline(0,color='#444444',lw=1,ls='--',zorder=0)
        for i,level in enumerate(levels):
            for role in ['P','D']:
                x=g[(g.level==level)&(g.role==role)&g.included];pos=i+1+(-.19 if role=='P' else .19)
                if len(x):
                    bp=ax.boxplot(x.value,positions=[pos],widths=.27,patch_artist=True,showfliers=False,manage_ticks=False)
                    for box in bp['boxes']:box.set(facecolor=colors[role],alpha=.30,edgecolor=colors[role])
                    pts=ax.scatter(x.plot_x,x.value,s=13,alpha=.72,color=colors[role],zorder=3)
                    if not np.allclose(pts.get_offsets(),x[['plot_x','value']].to_numpy(),rtol=0,atol=1e-12):raise AssertionError('Fig1 points')
        ax.set_xticks(range(1,5),[f'{name}\nn={int(sign[(sign.period==period)&(sign.level==level)&(sign.role=="P")].n.iloc[0])}' for level,name in zip(levels,level_names)])
        ax.set_title(('主期' if period==periods[0] else '延伸期')+' '+period);ax.grid(axis='y',alpha=.15)
    axes[0].set_ylabel('綜合 H');axes[0].legend(handles=[plt.Line2D([],[],marker='o',ls='',color=colors[x],label=label) for x,label in [('P','原告 H_P'),('D','被告 H_D')]],loc='lower left')
    fig.suptitle('各條件的原告與被告 H 分布');fig.savefig(a.out/'figure1_distribution.svg');fig.savefig(a.out/'figure1_distribution.png',dpi=300);plt.close(fig)
    titles={'any_M':'至少一方有律師','only_P':'只原告有律師','only_D':'只被告有律師','exactly_one':'恰一方有律師'}
    for rate in rates:
        t=members[(members.predictor==rate)&(members.outcome=='H_abs')&(members.level=='cause')&(members.version=='period')&(~members.fixed_opponent)].copy()
        s=stats[(stats.predictor==rate)&(stats.outcome=='H_abs')&(stats.level=='cause')&(stats.version=='period')&(~stats.fixed_opponent)]
        t=t.merge(s[groupkeys+['n','rho','stat_status']],on=groupkeys,validate='many_to_one')
        t.to_csv(a.out/f'figure2_{rate}_points.csv',index=False,encoding='utf-8-sig')
        fig,axes=plt.subplots(1,2,figsize=(11.8,5.4),sharey=True,layout='constrained')
        for ax,period in zip(axes,periods):
            g=t[(t.period==period)&t.included];st=s[s.period==period].iloc[0]
            pts=ax.scatter(g.x,g.y,s=34,color='#2376a6',alpha=.8)
            if not np.allclose(pts.get_offsets(),g[['x','y']].to_numpy(),rtol=0,atol=1e-12):raise AssertionError('Fig2 points')
            ax.set_title(('主期' if period==periods[0] else '延伸期')+' '+period+f"\nSpearman ρ = {st.rho:.3f}；n = {int(st.n)}")
            ax.set_xlabel(titles[rate]+'案件占比');ax.grid(alpha=.15)
        axes[0].set_ylabel('H_abs');fig.suptitle('代理率與兩角色 H 的平均幅度（案由）')
        fig.text(.5,-.02,'代理率分母：完整案由條件的配置母體 M；每個有效案由一點。',ha='center',fontsize=10)
        fig.savefig(a.out/f'figure2_{rate}.svg',bbox_inches='tight');fig.savefig(a.out/f'figure2_{rate}.png',dpi=300,bbox_inches='tight');plt.close(fig)
    qs=['condMJ_p0','condMJ_p1','condMJ_d0','condMJ_d1']
    s=stats[stats.predictor.isin(qs)&stats.outcome.eq('H_abs')].copy();s['plot_x']=np.nan
    for i,q in enumerate(qs):
        idx=s[(s.predictor==q)&s.rho.notna()].sort_values(groupkeys).index
        s.loc[idx,'plot_x']=i+1+(np.linspace(-.12,.12,len(idx)) if len(idx)>1 else np.array([0.]))
    s.to_csv(a.out/'figure3_coefficients.csv',index=False,encoding='utf-8-sig')
    fig,ax=plt.subplots(figsize=(9.8,6.8));fig.subplots_adjust(bottom=.30,top=.9);ax.axhline(0,color='#444444',ls='--',lw=1)
    for i,q in enumerate(qs):
        g=s[(s.predictor==q)&s.rho.notna()];color=colors['P' if '_p' in q else 'D']
        if len(g):
            bp=ax.boxplot(g.rho,positions=[i+1],widths=.43,patch_artist=True,showfliers=False,manage_ticks=False)
            for box in bp['boxes']:box.set(facecolor=color,alpha=.3,edgecolor=color)
            pts=ax.scatter(g.plot_x,g.rho,s=23,color=color,alpha=.72,zorder=3)
            if not np.allclose(pts.get_offsets(),g[['plot_x','rho']].to_numpy(),rtol=0,atol=1e-12):raise AssertionError('Fig3 points')
    ax.set_xticks(range(1,5),[r'$q_P^0$',r'$q_P^1$',r'$q_D^0$',r'$q_D^1$']);ax.set_ylabel('Spearman ρ');ax.set_title('對造有無律師與 H_abs 的相關係數');ax.grid(axis='y',alpha=.15)
    fig.text(.5,.035,'上標 0/1：對造無/有律師；分母為共同有效層的 M_J 條件母體。\n每點：期間 × 標籤層級 × 權重方案。\n設定間共享資料，盒狀圖描述設定分布，不是獨立實驗。',ha='center',fontsize=10)
    fig.savefig(a.out/'figure3_opponent.svg',bbox_inches='tight');fig.savefig(a.out/'figure3_opponent.png',dpi=300,bbox_inches='tight');plt.close(fig)
zip_after=sha_bytes(a.zip.read_bytes())
if zip_before!=zip_after:raise ValueError('Source ZIP changed')
(a.out/'run_metadata.json').write_text(json.dumps({'source_zip':str(a.zip.resolve()),'source_zip_sha256_before':zip_before,'source_zip_sha256_after':zip_after,'source_member':member,'source_member_sha256':sha_bytes(source),'font':str(a.font),'font_family':font_name,'python_packages':{'pandas':pd.__version__,'numpy':np.__version__,'matplotlib':matplotlib.__version__},'output_dpi':300,'correlation_ci':'not computed','jitter':'deterministic sorted-condition linear offset; coordinates retained in CSV'},ensure_ascii=False,indent=2),encoding='utf-8')
print('Produced six figure pairs;',len(stats),'correlation groups;',len(members),'membership rows; ZIP hash unchanged')
