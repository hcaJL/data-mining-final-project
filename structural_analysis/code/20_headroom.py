from pathlib import Path
import argparse, zipfile
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
parser=argparse.ArgumentParser()
parser.add_argument('input_file',type=Path)
parser.add_argument('--out',type=Path,default=Path(__file__).parent/'outputs')
a=parser.parse_args(); O=a.out; O.mkdir(parents=True,exist_ok=True)
df=pd.read_csv(a.input_file)
V=['p0','p1','d0','d1']; modes=['full','part']
# baseline identities, RD measured in percentage points
assert np.allclose(df.part_d0,df.bp00-df.bp10)
assert np.allclose(df.full_d0,df.bp00-df.bp10+df.mix00-df.mix10)
assert np.allclose(df.part_base_d0,100-df.bp00)
assert np.allclose(df.full_base_d0,100-df.bp00-df.mix00)
for mode in modes:
 for role in V:
    b=df[mode+'_base_'+role]/100; p=b+df[mode+'_'+role]/100
    assert ((b>=-1e-10)&(b<=1+1e-10)&(p>=-1e-10)&(p<=1+1e-10)).all()
    df[mode+'_p1_'+role]=p
    df[mode+'_H_'+role]=(p-b)/(1-b).where(b<1-1e-10)
    df[mode+'_RR_'+role]=p/b.where(b>1e-10)
    df[mode+'_OR_'+role]=(p*(1-b))/(b*(1-p)).where((b>1e-10)&(b<1-1e-10)&(p<1-1e-10))
    assert (df[mode+'_H_'+role].dropna()<=1+1e-10).all()
 for j in ['0','1']:
    df[mode+'_H_A'+j]=df[mode+'_H_d'+j]-df[mode+'_H_p'+j]
df.to_csv(O/'標準化前後完整配對.csv',index=False,encoding='utf-8-sig')
corr=[];cnt=[];layer=[]
def rho(g,x,y):
 t=g[[x,y]].dropna()
 return len(t),spearmanr(t[x],t[y]).statistic if len(t)>2 and t[x].nunique()>1 and t[y].nunique()>1 else np.nan
for (version,period,level),g in df.groupby(['version','period','level']):
 for mode in modes:
  for x in ['bp00','condJ_d0','condM_d0','marg_d0']:
   for metric in ['d0','H_d0','RR_d0','OR_d0','A0','H_A0']:
    n,r=rho(g,x,mode+'_'+metric)
    corr.append(dict(version=version,period=period,level=level,outcome=mode,predictor=x,metric=metric,n=n,spearman=r))
  for j in ['0','1']:
   h=g.dropna(subset=[mode+'_H_A'+j])
   for pop in ['all','both_positive']:
    t=h if pop=='all' else h[(h[mode+'_d'+j]>0)&(h[mode+'_p'+j]>0)]
    cnt.append(dict(version=version,period=period,level=level,outcome=mode,j=j,pop=pop,n=len(t),rd_D_gt_P=int((t[mode+'_A'+j]>0).sum()),H_D_gt_P=int((t[mode+'_H_A'+j]>0).sum())))
pd.DataFrame(corr).to_csv(O/'比值指標相關性.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(cnt).to_csv(O/'角色差異方向核對.csv',index=False,encoding='utf-8-sig')
# sensitivity: first normalize inside each finest cell, then standardize with original common pooled weights (fixed = main period counts)
cell=df[df.level=='cell'].copy(); k=['cause_group','amount_bin','procedure']; wm=cell[(cell.period=='2017–2022')&(cell.version=='fixed')][k+['common_n']].rename(columns={'common_n':'fixed_weight'})
cell=cell.merge(wm,on=k,how='left');cell['weight']=np.where(cell.version=='fixed',cell.fixed_weight,cell.common_n)
assert (cell.weight>0).all()
fields=['bp00']+[m+'_H_'+v for m in modes for v in V]
for (version,period),g in cell.groupby(['version','period']):
 for lev,keys in [('cause',['cause_group']),('cause_amount',['cause_group','amount_bin']),('cause_proc',['cause_group','procedure'])]:
  # all finest-level H denominators nonzero
  assert g[fields].notna().all().all()
  agg=[]
  for key,h in g.groupby(keys):
   if not isinstance(key,tuple):key=(key,)
   agg.append(dict(zip(keys,key))|{c:np.average(h[c],weights=h.weight) for c in fields})
  b=pd.DataFrame(agg)
  for mode in modes:
   n,r=rho(b,'bp00',mode+'_H_d0')
   layer.append(dict(version=version,period=period,level=lev,outcome=mode,n=n,spearman_b00_H_d0=r,H_D_gt_P=int((b[mode+'_H_d0']>b[mode+'_H_p0']).sum())))
pd.DataFrame(layer).to_csv(O/'先逐層標準化再加權_敏感度.csv',index=False,encoding='utf-8-sig')
print('validated baseline identities and outcome probability range; rows',len(df))
