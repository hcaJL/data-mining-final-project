from pathlib import Path
import argparse, zipfile
import pandas as pd
import numpy as np
from scipy.stats import spearmanr,pearsonr
from itertools import combinations
pa=argparse.ArgumentParser();pa.add_argument('input_file',type=Path);pa.add_argument('--out',type=Path,default=Path(__file__).parent/'outputs');a=pa.parse_args();O=a.out;O.mkdir(parents=True,exist_ok=True)
df=pd.read_csv(a.input_file)
V=['p0','p1','d0','d1'];modes=['full','part'];periods=['2017–2022','2023–2025']
for m in modes:
 for v in V:
  b=df[m+'_base_'+v];h=df[m+'_'+v]/(100-b).where(b<100-1e-8)
  assert np.allclose(h,df[m+'_H_'+v],equal_nan=True,atol=1e-10)
  assert ((h.dropna()<=1+1e-10)).all()
  df[m+'_H_'+v]=h
# common cell standardization sensitivity: first calculate H and RD inside cells then weight.
c=df[df.level=='cell'].copy();key=['cause_group','amount_bin','procedure']
main=c[(c.version=='fixed')&(c.period==periods[0])][key+['common_n']].rename(columns={'common_n':'fixed_weight'})
c=c.merge(main,on=key,how='left');c['w']=np.where(c.version=='fixed',c.fixed_weight,c.common_n);assert (c.w>0).all()
d2=[]
for (ver,period),g in c.groupby(['version','period']):
 for lev,keys in [('cause',['cause_group']),('cause_amount',['cause_group','amount_bin']),('cause_proc',['cause_group','procedure']),('cell',key)]:
  for kk,h in g.groupby(keys):
   kk=kk if isinstance(kk,tuple) else (kk,)
   row=dict(zip(keys,kk))|dict(version=ver,period=period,level=lev)
   for m in modes:
    for v in V:
     assert h[m+'_H_'+v].notna().all()
     row[m+'_H_'+v]=np.average(h[m+'_H_'+v],weights=h.w)
   d2.append(row)
keys=['version','period','level','cause_group','amount_bin','procedure']
r=pd.DataFrame(d2);assert len(r)==len(df)
df=df.merge(r,on=keys,suffixes=('','_layerfirst'),validate='one_to_one')
assert len(df)==625
for m in modes:
 for v in V:
  z=df[df.level=='cell'];assert np.allclose(z[m+'_H_'+v],z[m+'_H_'+v+'_layerfirst'])
df.to_csv(O/'完整條件標準化資料.csv',index=False,encoding='utf-8-sig')
cross=[];within=[];ind=[]
def corr(x,y):
 if len(x)<3 or x.nunique()<2 or y.nunique()<2:return np.nan,np.nan
 return pearsonr(x,y).statistic,spearmanr(x,y).statistic
def pair_stats(x,y):
 vals=[(x[i]-x[j])*(y[i]-y[j]) for i,j in combinations(range(len(x)),2)]
 neg=sum(v<-1e-9 for v in vals);pos=sum(v>1e-9 for v in vals);tie=len(vals)-neg-pos
 return neg,pos,tie
def metrics(mode,v):return {'RD':mode+'_'+v,'H':mode+'_H_'+v,'H_layerfirst':mode+'_H_'+v+'_layerfirst'}
def filter_pop(d,mode,v,pop):
 if pop=='positive': d=d[d[mode+'_'+v]>0]
 if pop=='headroom5': d=d[d[mode+'_base_'+v]<=95]
 return d
for (version,period,level),g in df.groupby(['version','period','level']):
 for mode in modes:
  for v in V:
   for rate in ['condJ_'+v,'condM_'+v,'marg_'+v,'any_M']:
    for pop in ['all','positive','headroom5']:
     h=filter_pop(g,mode,v,pop)
     for met,col in metrics(mode,v).items():
      x=h[[rate,col]].dropna(); y=x[col];p,s=corr(x[rate],y)
      cross.append(dict(version=version,period=period,level=level,outcome=mode,role=v,predictor=rate,pop=pop,metric=met,n=len(x),pearson=p,spearman=s))
   # same-parent comparisons; no combination across layers
   if level=='cause':continue
   for parent in [['cause_group']] if level!='cell' else [['cause_group'],['cause_group','procedure'],['cause_group','amount_bin']]:
    for rate in ['condJ_'+v,'condM_'+v,'marg_'+v,'any_M']:
     for pop in ['all','positive','headroom5']:
      h=filter_pop(g,mode,v,pop)
      for met,col in metrics(mode,v).items():
       stats=[];xc=[];yc=[]
       for k,s in h.groupby(parent):
        s=s[[rate,col]].dropna()
        if len(s)<2:continue
        xx=s[rate].to_numpy();yy=s[col].to_numpy();neg,pos,tie=pair_stats(xx,yy)
        stats.append((neg,pos,tie));xc.extend(xx-xx.mean());yc.extend(yy-yy.mean())
        # each cause individually, only main q and selected within-parent level for concise output
        if rate=='condJ_'+v and pop=='all' and parent==['cause_group']:
         pp,ss=corr(s[rate],s[col])
         ind.append(dict(version=version,period=period,level=level,outcome=mode,role=v,metric=met,cause_group=k[0] if isinstance(k,tuple) else k,n=len(s),negative_pairs=neg,positive_pairs=pos,ties=tie,spearman=ss))
       if not stats:continue
       ar=np.array(stats);neg,pos,tie=ar.sum(axis=0);p,s=corr(pd.Series(xc),pd.Series(yc))
       within.append(dict(version=version,period=period,level=level,parent='+'.join(parent),outcome=mode,role=v,predictor=rate,pop=pop,metric=met,groups=len(stats),children=len(xc),negative_pairs=neg,positive_pairs=pos,ties=tie,negative_share=neg/(neg+pos) if neg+pos else np.nan,avg_parent_negative_share=np.mean([n/(n+p) for n,p,t in stats if n+p]) if neg+pos else np.nan,within_pearson=p))
cross=pd.DataFrame(cross);within=pd.DataFrame(within);ind=pd.DataFrame(ind)
cross.to_csv(O/'跨情境代理率與勝率差相關性.csv',index=False,encoding='utf-8-sig')
within.to_csv(O/'父條件內代理率與勝率差比較.csv',index=False,encoding='utf-8-sig')
ind.to_csv(O/'各案由內子條件相關性.csv',index=False,encoding='utf-8-sig')
# verify prior RD trends (main tested independently by counts and known previous coefficients)
v=cross[(cross.version=='period')&(cross.period==periods[0])&(cross.level=='cause')&(cross.outcome=='full')&(cross.role=='d0')&(cross.predictor=='condJ_d0')&(cross['pop']=='all')&(cross.metric=='RD')];assert len(v)==1 and round(v.spearman.iloc[0],2)==-.68
v=within[(within.version=='period')&(within.period==periods[0])&(within.level=='cause_amount')&(within.parent=='cause_group')&(within.outcome=='full')&(within.role=='d0')&(within.predictor=='condJ_d0')&(within['pop']=='all')&(within.metric=='RD')];assert len(v)==1 and v.negative_pairs.iloc[0]==80 and v.positive_pairs.iloc[0]==39
print('Done',len(df),len(cross),len(within),len(ind))
