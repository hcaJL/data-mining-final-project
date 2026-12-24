import argparse, zipfile
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr
pa=argparse.ArgumentParser();pa.add_argument('input_file',type=Path);pa.add_argument('--out',type=Path,default=Path(__file__).parent/'outputs');a=pa.parse_args();O=a.out;O.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(a.input_file)
# target first, represented party second. Both initially 00.
for mode,opp in [('full','part'),('part','full')]:
 for t in 'dp':
  other='p' if t=='d' else 'd'
  d[mode+'_RD_'+t+t]=d[mode+'_'+t+'0']
  d[mode+'_RD_'+t+other]=-d[opp+'_'+other+'0']
  for rep in 'dp':
   b=d[mode+'_base_'+t+'0'];delta=d[mode+'_RD_'+t+rep]
   assert ((b+delta>=-1e-8)&(b+delta<=100+1e-8)).all()
   d[mode+'_H_'+t+rep]=delta/(100-b).where(b<100-1e-10)
   assert d[mode+'_H_'+t+rep].notna().all() # no undefined H in these four contrasts
  assert np.allclose(d[mode+'_H_'+t+t],d[mode+'_H_'+t+'0'])
# Independent full-win identities via mixed outcome changes.
assert np.allclose(d.full_RD_dp,-d.full_RD_pp-(d.mix01-d.mix00))
assert np.allclose(d.full_RD_pd,-d.full_RD_dd-(d.mix10-d.mix00))
assert np.allclose(d.full_base_d0+d.full_base_p0+d.mix00,100)
for a in 'dp':
 assert np.allclose(d['full_RD_d'+a],-d['part_RD_p'+a])
 assert np.allclose(d['full_RD_p'+a],-d['part_RD_d'+a])
d.to_csv(O/'四組單方代理_完整方向數據.csv',index=False,encoding='utf-8-sig')
def rho(x,y):return spearmanr(x,y).statistic
def partial(x,y,z):
 r=pd.DataFrame({'x':x,'y':y,**{str(i):v for i,v in enumerate(z)}}).rank().to_numpy()
 Z=np.c_[np.ones(len(r)),r[:,2:]];u=r[:,:2]-Z@np.linalg.lstsq(Z,r[:,:2],rcond=None)[0]
 return np.corrcoef(u.T)[0,1] if np.all(u.std(0)>1e-12) else np.nan
rows=[];within=[];rates=[];own=[];counts=[]
for (v,lev,per),g in d.groupby(['version','level','period']):
 rates.append(dict(version=v,level=lev,period=per,n=len(g),rho_qD0_qP0=rho(g.condJ_d0,g.condJ_p0)))
 for mode in ['full','part']:
  for rep in 'dp':
   q='condJ_'+rep+'0';other='condJ_'+('p' if rep=='d' else 'd')+'0'
   for target in 'dp':
    # Alternative interpretation: both q's compared against target's own-attorney H.
    own.append(dict(version=v,level=lev,period=per,outcome=mode,rate_role=rep,target=target,n=len(g),rho=rho(g[q],g[mode+'_H_'+target+target])))
    for metric in ['RD','H']:
     y=mode+'_'+metric+'_'+target+rep
     rows.append(dict(version=v,period=per,level=lev,outcome=mode,representation=rep,target=target,metric=metric,n=len(g),rho=rho(g[q],g[y]),rho_partial_other_q=partial(g[q],g[y],[g[other]]),rho_partial_other_q_and_base=partial(g[q],g[y],[g[other],g[mode+'_base_'+target+'0']])))
     counts.append(dict(version=v,period=per,level=lev,outcome=mode,representation=rep,target=target,metric=metric,n=len(g),positive=int((g[y]>0).sum()),negative=int((g[y]<0).sum()),zero=int((g[y]==0).sum())))
     if lev=='cause':continue
     for parents in [['cause_group']] if lev!='cell' else [['cause_group'],['cause_group','procedure'],['cause_group','amount_bin']]:
      data=[]
      for _,h in g.groupby(parents):
       if len(h)<2:continue
       x=h[q].to_numpy();w=h[y].to_numpy();i,j=np.triu_indices(len(x),k=1);z=(x[i]-x[j])*(w[i]-w[j]);n=int((z<-1e-9).sum());p=int((z>1e-9).sum());t=len(z)-n-p
       data.append((n,p,t))
      if not data:continue
      n,p,t=np.array(data).sum(0)
      good=n if target=='d' else p
      avg=np.mean([(n if target=='d' else p)/(n+p) for n,p,t in data if n+p])
      within.append(dict(version=v,period=per,level=lev,parent='+'.join(parents),outcome=mode,representation=rep,target=target,metric=metric,groups=len(data),negative_pairs=n,positive_pairs=p,ties=t,expected_direction_share=good/(n+p),mean_parent_share=avg))
for name,x in [('跨情境四方向相關',rows),('父標籤內方向核對',within),('兩方代理率相關',rates),('兩方代理率與本人勝率差相關',own),('代理前後變動正負件條件數',counts)]:
 pd.DataFrame(x).to_csv(O/(name+'.csv'),index=False,encoding='utf-8-sig')
print('validated',len(d),'rows: original own H, mixed outcome identities, probability bounds')
