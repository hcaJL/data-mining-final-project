from pathlib import Path
import pandas as pd,numpy as np,json,hashlib
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--data',type=Path,required=True)
parser.add_argument('--e2',type=Path,required=True)
parser.add_argument('--local',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
O=args.out
O.mkdir(parents=True,exist_ok=True)
M=pd.read_parquet(args.data); J=M[M.in_Mj].copy(); assert len(J)==935285
F={'案由':'cause_group','金額':'amount_bin','程序':'procedure','專業':'specialty','法院類型':'court_type','法院':'court'}
ST=['cause_group','amount_bin','procedure'];Q=['00','01','10','11'];pairs=[(1,0,0),(3,2,0),(2,0,1),(3,1,1)];comps=['01−00','11−10','10−00','11−01'];PER=['2017–2022','2023–2025'];MODE=['全勝','至少部分勝訴']
reg=pd.read_csv(args.e2,dtype={'z_id':str});existing=pd.read_csv(args.local);published=set(existing.z_id)
reg=pd.concat([pd.DataFrame([{'z_id':'ALL','condition':'全部案件','k':0}]),reg],ignore_index=True)
strata=pd.MultiIndex.from_frame(J[ST].drop_duplicates()).sort_values();ns=len(strata)
contexts=[]
for period in PER:
 d=J[J.period==period];g=d.groupby(list(F.values())+['quadrant','result'],observed=True).size().reset_index(name='n')
 g['sid']=strata.get_indexer(pd.MultiIndex.from_frame(g[ST])); qi=pd.Categorical(g.quadrant,categories=Q).codes;ri=pd.Categorical(g.result,categories=['原告勝訴','原告敗訴','勝敗互見']).codes
 assert min(ri)>=0
 contexts.append((g,(g.sid.to_numpy()*4+qi)*3+ri,g.n.to_numpy()))

def terms(cond):return [] if cond=='全部案件' else [tuple(x.split('=',1)) for x in cond.split(' & ')]
def data(cond,ip):
 g,ix,weights=contexts[ip];m=np.ones(len(g),bool)
 for name,v in terms(cond): m &= g[F[name]].eq(v).to_numpy()
 return np.bincount(ix[m],weights=weights[m],minlength=ns*12).reshape(ns,4,3)
def rates(cnt,mode):
 n=cnt.sum(2);v=cnt[:,:,:2].copy()
 if mode==1:v=n[:,:,None]-v[:,:,[1,0]]
 return np.divide(v,n[:,:,None],out=np.zeros_like(v,dtype=float),where=n[:,:,None]>0)
def rd(r,w):
 return np.array([np.sum(w*(r[:,a,role]-r[:,c,role]))*100 for a,c,role in pairs])
def vec(v):return dict(zip(['p0','p1','d0','d1'],v))|{'A0':v[2]-v[0],'A1':v[3]-v[1],'Tp':v[1]-v[0],'Td':v[3]-v[2]}
rows=[];source_rows=[];allcnt={};cache={};globaldetail=[];repro=[]
for row in reg.itertuples():
 cs=[data(row.condition,ip) for ip in range(2)]
 if row.z_id=='ALL':allcnt=cs
 if row.z_id in published or row.k==1:cache[row.condition]=cs
 for ip,cnt in enumerate(cs):
  n=cnt.sum(2);tot=n.sum(0);ok=(n>=30).all(1);w=n.sum(1)*ok;w=w/w.sum() if w.sum() else w
  # source-style comparisons use distinct lawyer weights
  for mode in range(2):
   r=rates(cnt,mode);v=rd(r,w) if ok.any() else np.full(4,np.nan)
   base={'z_id':row.z_id,'condition':row.condition,'period':PER[ip],'outcome':MODE[mode],'published':row.z_id in published,'n_Mj':int(n.sum()),'common_n':int(n[ok].sum()),'n_strata':int(ok.sum()),'coverage':n[ok].sum()/n.sum() if n.sum() else 0,'fingerprint':hashlib.sha256(cnt.tobytes()).hexdigest()}
   for q in range(4):base['cov'+Q[q]]=n[ok,q].sum()/tot[q] if tot[q] else np.nan
   for a,c,role in pairs:
    tag=comps[pairs.index((a,c,role))];elig=(n[:,a]>=30)&(n[:,c]>=30);ws=n[:,a]*elig;ws=ws/ws.sum() if ws.sum() else ws
    cval=np.sum(ws*(r[:,a,role]-r[:,c,role]))*100 if elig.any() else np.nan
    source_rows.append({'z_id':row.z_id,'condition':row.condition,'period':PER[ip],'outcome':MODE[mode],'comparison':tag,'C_pp':cval,'origin':'source_recomputed' if row.z_id in published else 'new','coverage_a':n[elig,a].sum()/tot[a] if tot[a] else np.nan,'coverage_c':n[elig,c].sum()/tot[c] if tot[c] else np.nan})
   rows.append(base|vec(v))
   if row.z_id=='ALL':
    for h in np.where(ok)[0]:globaldetail.append(dict(zip(ST,strata[h]))|{'period':PER[ip],'outcome':MODE[mode],'weight':w[h]}|vec(rd(r[h:h+1],np.array([1.]))))
 # temporal common support using main pooled weights, candidate eligible all conditions
 okboth=np.logical_and(*[(c.sum(2)>=30).all(1) for c in cs]); wt=cs[0].sum((1,2))*okboth;wt=wt/wt.sum() if wt.sum() else wt
 for ip,cnt in enumerate(cs):
  for mode in range(2):
   rr=rates(cnt,mode);v=rd(rr,wt) if okboth.any() else np.full(4,np.nan)
   rows.append({'z_id':row.z_id,'condition':row.condition,'period':PER[ip],'outcome':MODE[mode],'weight_version':'fixed_main_crossperiod','n_strata':int(okboth.sum()),'coverage':cnt[okboth].sum()/cnt.sum() if cnt.sum() else 0}|vec(v))
print('computed',len(reg),'conditions',flush=True)
R=pd.DataFrame(rows);R.weight_version=R.weight_version.fillna('pooled_within_period');R.to_csv(O/'共同基準_完整候選.csv',index=False,encoding='utf-8-sig')
SR=pd.DataFrame(source_rows);SR.to_csv(O/'各比較原權重_重算與新增.csv',index=False,encoding='utf-8-sig')
match=existing.merge(SR,on=['z_id','condition','period','outcome','comparison'],suffixes=('_source','_calc'))
err=np.nanmax(np.abs(match.C_pp_source-match.C_pp_calc));assert err<1e-8
assert match.C_pp_source.isna().equals(match.C_pp_calc.isna());print('source match',len(match),'max_error',err,flush=True)
# results and summary
E=existing.pivot(index=['z_id','condition','period','outcome'],columns='comparison',values='C_pp').reindex(columns=comps);E.columns=['p0','p1','d0','d1'];E=E.reset_index();E['A0']=E.d0-E.p0;E['A1']=E.d1-E.p1;E.to_csv(O/'來源既有_調整後向量.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(globaldetail).to_csv(O/'整體共同層_逐層貢獻.csv',index=False,encoding='utf-8-sig')
B=R[R.weight_version=='pooled_within_period'].copy()
# across source dimensions and common benchmark dimensions
for nm,d in [('source',E),('common_published',B[B.published==True]),('common_all',B[B.z_id!='ALL'])]:
 for key,g in d.groupby(['period','outcome']):
  valid=g.dropna(subset=['p0','p1','d0','d1']);u=valid.drop_duplicates('fingerprint') if 'fingerprint' in valid else valid
  print(nm,key,'complete',len(valid),'unique',len(u),'A0pos',sum(valid.A0>0),'A1pos',sum(valid.A1>0),'both',sum((valid.A0>0)&(valid.A1>0)),flush=True)
# common cross periods summary, 5pp exploratory margin
stats=[]
for cond,g in B[B.z_id!='ALL'].groupby('condition'):
 good=g.dropna(subset=['p0','p1','d0','d1']);stats.append({'condition':cond,'k':len(terms(cond)),'published':bool(g.published.iloc[0]),'valid_cells':len(good),'min_A0':good.A0.min(),'max_A0':good.A0.max(),'min_A1':good.A1.min(),'max_A1':good.A1.max(),'min_coverage':good.coverage.min(),'min_cov_any':good[['cov00','cov01','cov10','cov11']].min().min(),'main_n':g[g.period==PER[0]].n_Mj.iloc[0],'min_strata':good.n_strata.min(),'max_dp0':good.p0.max(),'max_dp1':good.p1.max()})
stats=pd.DataFrame(stats);stats.to_csv(O/'候選跨定義跨期摘要.csv',index=False,encoding='utf-8-sig')
print('COMMON SINGLE')
print(B[(B.condition.str.count(' & ')==0)&(B.z_id!='ALL')][['condition','period','outcome','n_strata','coverage','p0','p1','d0','d1','A0','A1']].round(2).to_string(index=False))
print('ROBUST REVERSE',stats[(stats.valid_cells==4)&(stats.max_A0<0)&(stats.max_A1<0)].sort_values('k').head(15).to_string(index=False))
# profiles source table reuse
reg.to_csv(O/'候選條件登錄.csv',index=False,encoding='utf-8-sig')
# specific subconditions export, public representative and broad single labels
names=['案由=不當得利','案由=保險事件','專業=保險','專業=勞動','案由=僱傭及勞動','案由=借貸','專業=金融','案由=損害賠償','案由=租賃','案由=所有權及占有','案由=契約及違約','案由=抵押權','案由=票據','案由=繼承','案由=分割共有物']
B[B.condition.apply(lambda c:any(set(terms(n)).issubset(set(terms(c))) for n in names))].to_csv(O/'主題父子條件_共同基準.csv',index=False,encoding='utf-8-sig')
# full cell counts for rerun without parquet in result package
# source M and J eligibility rates of published and main single condition
profiles=[]
for row in reg[(reg.condition.isin(names))|(reg.z_id.isin(published))].itertuples():
 for period in PER:
  d=M[M.period==period];mask=np.ones(len(d),bool)
  for name,v in terms(row.condition):mask &= d[F[name]].eq(v).to_numpy()
  d=d[mask];t=d.groupby('quadrant',observed=True).size().reindex(Q,fill_value=0);j=d[d.in_Mj].groupby('quadrant',observed=True).size().reindex(Q,fill_value=0)
  pr=t/t.sum();profiles.append({'condition':row.condition,'period':period,'n_M':int(t.sum()),'n_J':int(j.sum()),'any_lawyer':1-pr.iloc[0],'plaintiff_lawyer':pr.iloc[1]+pr.iloc[3],'defendant_lawyer':pr.iloc[2]+pr.iloc[3],'OR_L':t.iloc[3]*t.iloc[0]/(t.iloc[1]*t.iloc[2]) if t.iloc[1]*t.iloc[2] else np.nan,**{'pi'+q:pr.iloc[i] for i,q in enumerate(Q)},**{'J_rate'+q:j.iloc[i]/t.iloc[i] if t.iloc[i] else np.nan for i,q in enumerate(Q)}})
pd.DataFrame(profiles).to_csv(O/'配置與母體納排_主題條件.csv',index=False,encoding='utf-8-sig')
print('DONE',flush=True)
