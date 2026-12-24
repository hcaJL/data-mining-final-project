import argparse
from pathlib import Path
import zipfile
import pandas as pd
import numpy as np
from scipy.stats import spearmanr, pearsonr
from itertools import combinations
from io import BytesIO
P=Path(__file__).resolve().parent
arg=argparse.ArgumentParser();arg.add_argument('input_file',type=Path);arg.add_argument('--out',type=Path,default=P/'outputs');args=arg.parse_args();O=args.out;O.mkdir(exist_ok=True,parents=True)
M=pd.read_parquet(args.input_file,columns=['period','quadrant','in_Mj','result','cause_group','amount_bin','procedure'])
ST=['cause_group','amount_bin','procedure']; Q=['00','01','10','11']; RES=['原告勝訴','原告敗訴','勝敗互見']; PER=['2017–2022','2023–2025']; PAIR=[(1,0,0),(3,2,0),(2,0,1),(3,1,1)]; V=['p0','p1','d0','d1']
assert len(M)==1073085 and M.in_Mj.sum()==935285
assert all(M[ST].notna().all()); assert set(M.quadrant)==set(Q)
ix=pd.MultiIndex.from_frame(M[ST].drop_duplicates()).sort_values()
size=len(ix)
m=[];y=[]
for t in PER:
    g=M.loc[M.period==t]; sid=ix.get_indexer(pd.MultiIndex.from_frame(g[ST])); qq=pd.Categorical(g.quadrant,categories=Q).codes
    j=g.in_Mj.to_numpy(); res=pd.Categorical(g.result,categories=RES).codes
    assert (res[j]>=0).all()
    m.append(np.bincount(sid*4+qq,minlength=size*4).reshape(size,4))
    y.append(np.bincount(sid[j]*12+qq[j]*3+res[j],minlength=size*12).reshape(size,4,3))
n=[a.sum(2) for a in y];elig=[(a>=30).all(1) for a in n]; assert sum(elig[0])==73 and sum(elig[1])==55
frame=ix.to_frame(index=False)
levels={'cause':['cause_group'],'cause_amount':['cause_group','amount_bin'],'cause_proc':['cause_group','procedure'],'cell':ST}
out=[]
for level,cols in levels.items():
 for key,idx in frame.groupby(cols,sort=False).indices.items():
    sel=np.zeros(size,dtype=bool);sel[idx]=True
    for version in ['period','fixed']:
      for ti,t in enumerate(PER):
        ok=sel & (elig[ti] if version=='period' else (elig[0]&elig[1]))
        if not ok.any():continue
        nn=n[ti][ok]; yy=y[ti][ok];mm=m[ti][ok]
        w=n[ti if version=='period' else 0][ok].sum(1).astype(float);w/=w.sum()
        assert (nn>=30).all()
        wavg=lambda a:np.tensordot(w,a,axes=1)
        rf=yy[:,:,:2]/nn[:,:,None];rp=1-rf[:,:,[1,0]]
        r_full=wavg(rf);r_part=wavg(rp)
        marg=lambda a:np.array([a[...,1]+a[...,3],a[...,1]+a[...,3],a[...,2]+a[...,3],a[...,2]+a[...,3]])/a.sum(-1)
        def rate(a):return np.stack((a[:,1]/(a[:,0]+a[:,1]),a[:,3]/(a[:,2]+a[:,3]),a[:,2]/(a[:,0]+a[:,2]),a[:,3]/(a[:,1]+a[:,3])),axis=1)
        # marginal rates in entire M and standardized within eligible layers; conditional rates same layers and weights as outcomes
        mr=m[ti][sel].sum(0);mar=marg(mr); qm=wavg(rate(mm));qj=wavg(rate(nn))
        # standardized plaintiff no lawyer mixed defendant states; direct separate 00/10 available
        bpool=wavg((yy[:,0,0]+yy[:,2,0])/(nn[:,0]+nn[:,2]))
        row=dict(zip(cols,key if isinstance(key,tuple) else (key,)))|{'level':level,'period':t,'version':version,'n_M':int(mr.sum()),'n_J':int(n[ti][sel].sum()),'common_n':int(nn.sum()),'coverage':nn.sum()/n[ti][sel].sum(),'strata':int(ok.sum()),'bp00':r_full[0,0]*100,'bp10':r_full[2,0]*100,'bp_pool':bpool*100,'any_M':100*(1-mr[0]/mr.sum()),'mix00':100*(1-r_full[0].sum()),'mix01':100*(1-r_full[1].sum()),'mix10':100*(1-r_full[2].sum()),'mix11':100*(1-r_full[3].sum())}
        for v,a,b,c in zip(V,mar,qm,qj):
            row['marg_'+v]=a*100;row['condM_'+v]=b*100;row['condJ_'+v]=c*100
        for mode,r in [('full',r_full),('part',r_part)]:
            for v,(a,b,i) in zip(V,PAIR):
                row[mode+'_'+v]=(r[a,i]-r[b,i])*100
                row[mode+'_base_'+v]=r[b,i]*100
            row[mode+'_A0']=row[mode+'_d0']-row[mode+'_p0'];row[mode+'_A1']=row[mode+'_d1']-row[mode+'_p1']
            row[mode+'_absA0']=abs(row[mode+'_d0'])-abs(row[mode+'_p0']);row[mode+'_absA1']=abs(row[mode+'_d1'])-abs(row[mode+'_p1'])
        out.append(row)
df=pd.DataFrame(out)
df.to_csv(O/'分層代理率勝率差與基準.csv',index=False,encoding='utf-8-sig')
assert np.allclose(df.part_A0-df.full_A0,df.part_A1-df.full_A1)
def corr(x,y):
    if len(x)<3 or np.std(x)<1e-12 or np.std(y)<1e-12:return np.nan,np.nan
    return float(pearsonr(x,y).statistic),float(spearmanr(x,y).statistic)
def partial_rank(x,y,z):
    if len(x)<4:return np.nan
    x=pd.Series(x).rank().to_numpy();y=pd.Series(y).rank().to_numpy();z=pd.Series(z).rank().to_numpy()
    X=np.c_[np.ones(len(z)),z]
    xx=x-X@np.linalg.lstsq(X,x,rcond=None)[0];yy=y-X@np.linalg.lstsq(X,y,rcond=None)[0]
    return corr(xx,yy)[0]
cs=[];within=[]
for (ver,per,lev),g in df.groupby(['version','period','level']):
 for cov in [0,.8]:
  d=g[g.coverage>=cov]
  for mode in ['full','part']:
    for v in V:
      for rate in ['marg','condM','condJ','any_M']:
        x=d[rate if rate=='any_M' else rate+'_'+v];y=d[mode+'_'+v]
        if len(d)<3:continue
        p,s=corr(x,y);pa,sa=corr(x,abs(y))
        b=d[mode+'_base_'+v]
        cs.append(dict(version=ver,period=per,level=lev,coverage_threshold=cov,outcome=mode,metric=v,predictor=rate, n=len(d),pearson=p,spearman=s,abs_pearson=pa,abs_spearman=sa,partial_spearman_ownbaseline=partial_rank(x,y,b)))
      for rate in ['bp00','bp10','bp_pool',mode+'_base_'+v]:
        p,s=corr(d[rate],d[mode+'_'+v]);pa,sa=corr(d[rate],abs(d[mode+'_'+v]))
        cs.append(dict(version=ver,period=per,level=lev,coverage_threshold=cov,outcome=mode,metric=v,predictor=rate,n=len(d),pearson=p,spearman=s,abs_pearson=pa,abs_spearman=sa))
    for v in ['A0','A1']:
      for rate in ['bp00','bp10','bp_pool']:
        p,s=corr(d[rate],d[mode+'_'+v]);pa,sa=corr(d[rate],abs(d[mode+'_'+v]))
        cs.append(dict(version=ver,period=per,level=lev,coverage_threshold=cov,outcome=mode,metric=v,predictor=rate,n=len(d),pearson=p,spearman=s,abs_pearson=pa,abs_spearman=sa))
  # within disjoint children; every child pair with predictor and outcome change, no repeated observations interpreted as independent
  if lev=='cause':continue
  for parents in [['cause_group']] if lev!='cell' else [['cause_group'],['cause_group','procedure'],['cause_group','amount_bin']]:
   gp=[(key,h) for key,h in d.groupby(parents) if len(h)>1]
   for mode in ['full','part']:
    for v in V:
      for rate in ['marg_'+v,'condM_'+v,'condJ_'+v,'bp00','bp10','bp_pool']:
       for absval in [False,True]:
        zcol=mode+'_'+v; data=[];xs=[];ys=[]
        for key,h in gp:
          xx=h[rate].to_numpy();yy=h[zcol].to_numpy(); yy=abs(yy) if absval else yy
          xs.extend(xx-xx.mean());ys.extend(yy-yy.mean())
          diffs=[(xx[i]-xx[j])*(yy[i]-yy[j]) for i,j in combinations(range(len(h)),2)]
          neg=sum(x < -1e-9 for x in diffs);pos=sum(x>1e-9 for x in diffs)
          data.append([neg,pos,len(diffs)-neg-pos])
        if not data:continue
        a=np.array(data);neg,pos,tie=a.sum(0);p,s=corr(xs,ys)
        within.append(dict(version=ver,period=per,level=lev,parents='+'.join(parents),coverage_threshold=cov,outcome=mode,metric=v,predictor=rate,absolute=absval,groups=len(gp),children=len(xs),negative_pairs=neg,positive_pairs=pos,ties=tie,negative_share=neg/(neg+pos) if neg+pos else np.nan,within_pearson=p,within_rank=s,avg_group_negative_share=np.mean([n/(n+p) for n,p,t in a if n+p]) if neg+pos else np.nan))
# correlations between baseline and agency, including same-stratum sensitivity
base_rows=[]
for (ver,per,lev),g in df.groupby(['version','period','level']):
 for cov in [0,.8]:
  d=g[g.coverage>=cov]
  for b in ['bp00','bp10','bp_pool']:
   for x in ['any_M']+[q+'_'+v for q in ['marg','condM','condJ'] for v in V]:
    p,s=corr(d[x],d[b])
    base_rows.append(dict(version=ver,period=per,level=lev,coverage_threshold=cov,n=len(d),baseline=b,predictor=x,pearson=p,spearman=s))
pd.DataFrame(base_rows).to_csv(O/'代理率與原告基準勝率相關.csv',index=False,encoding='utf-8-sig')
# same amount-procedure across target causes and both periods
three=['損害賠償','所有權及占有','不當得利']
a=df[(df.version=='fixed')&(df.level=='cell')&df.cause_group.isin(three)].copy()
a=a[a.groupby(['amount_bin','procedure','period']).cause_group.transform('nunique')==3]
assert len(a)==18
a.to_csv(O/'三案由相同金額程序跨期核對.csv',index=False,encoding='utf-8-sig')
# common pooled main weights across causes; equal weighting across causes not required for this target
w=a[a.period==PER[0]].groupby(['amount_bin','procedure']).common_n.sum();w=w/w.sum()
a['cross_cause_weight']=[w.loc[x] for x in zip(a.amount_bin,a.procedure)]
cols=['cross_cause_weight','bp00','bp10','mix00','condJ_p0','condJ_p1','condJ_d0','condJ_d1']+[o+'_'+v for o in ['full','part'] for v in V+['A0','A1']]
shared=[]
for (ca,pe),g in a.groupby(['cause_group','period']):
 assert abs(g.cross_cause_weight.sum()-1)<1e-10
 shared.append({'cause_group':ca,'period':pe,**{col:sum(g[col]*g.cross_cause_weight) for col in cols if col!='cross_cause_weight'}})
pd.DataFrame(shared).to_csv(O/'三案由固定共同權重比較.csv',index=False,encoding='utf-8-sig')
w.to_csv(O/'三案由固定權重.csv',encoding='utf-8-sig')
pd.DataFrame(cs).to_csv(O/'跨情境相關.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(within).to_csv(O/'父條件內子群比較.csv',index=False,encoding='utf-8-sig')
print(df.groupby(['version','period','level']).size().to_string())
print('done')
# Conditional rank-correlation sensitivity for q_D^0 given plaintiff full-win baseline.
r=[]
for (ver,per,lev),g in df.groupby(['version','period','level']):
 for mode in ['full','part']:
  for b in ['bp00','full_base_d0',mode+'_base_d0']:
   r.append(dict(version=ver,period=per,level=lev,n=len(g),outcome=mode,baseline=b,partial_spearman_qd0_rd=partial_rank(g.condJ_d0,g[mode+'_d0'],g[b])))
pd.DataFrame(r).to_csv(O/'被告代理率與勝率差_基準敏感度.csv',index=False,encoding='utf-8-sig')
assert np.allclose(df.part_d0,df.bp00-df.bp10,atol=1e-10)
assert np.allclose(df.full_d0,df.bp00-df.bp10+df.mix00-df.mix10,atol=1e-10)
