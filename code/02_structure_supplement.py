from pathlib import Path
import pandas as pd,numpy as np,itertools,json
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--data',type=Path,required=True)
parser.add_argument('--e2',type=Path,required=True)
parser.add_argument('--local',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
O=args.out
O.mkdir(parents=True,exist_ok=True)
M=pd.read_parquet(args.data);J=M[M.in_Mj];ST=['cause_group','amount_bin','procedure'];Q=['00','01','10','11'];F={'案由':'cause_group','金額':'amount_bin','程序':'procedure','專業':'specialty','法院類型':'court_type','法院':'court'}
PER=['2017–2022','2023–2025'];modes=['全勝','至少部分勝訴'];pairs=[(1,0,0),(3,2,0),(2,0,1),(3,1,1)]
def mask(d,c):
 m=np.ones(len(d),bool)
 for t in c.split(' & '):
  k,v=t.split('=',1);m &= d[F[k]].eq(v).to_numpy()
 return m
names=['案由=損害賠償','案由=所有權及占有','案由=僱傭及勞動','專業=勞動','案由=保險事件','專業=保險','案由=不當得利','案由=分割共有物','案由=借貸','專業=金融','案由=契約及違約','案由=租賃','案由=抵押權']
cols=list(F.values())
profiles=[]
for period in PER:
 d=M[M.period==period];g=d.groupby(cols+['quadrant'],observed=True).agg(n=('in_Mj','size'),nj=('in_Mj','sum')).reset_index()
 for c in names:
  v=g[mask(g,c)];t=v.groupby('quadrant',observed=True)[['n','nj']].sum().reindex(Q,fill_value=0);pr=t.n/t.n.sum()
  profiles.append({'condition':c,'period':period,'n_M':t.n.sum(),'n_J':t.nj.sum(),'any_lawyer':1-pr.iloc[0],'p_lawyer':pr.iloc[1]+pr.iloc[3],'d_lawyer':pr.iloc[2]+pr.iloc[3],'OR_L':t.n.iloc[3]*t.n.iloc[0]/(t.n.iloc[1]*t.n.iloc[2]) if t.n.iloc[1]*t.n.iloc[2] else np.nan,**{'pi'+q:pr.iloc[i] for i,q in enumerate(Q)},**{'J_rate'+q:t.nj.iloc[i]/t.n.iloc[i] if t.n.iloc[i] else np.nan for i,q in enumerate(Q)}})
pd.DataFrame(profiles).to_csv(O/'候選配置核對.csv',index=False,encoding='utf-8-sig')
# overlap true case sets
ov=[]
for per in PER:
 for name,d in [('M',M[M.period==per]),('Mj',J[J.period==per])]:
  for a,b in [('案由=保險事件','專業=保險'),('案由=僱傭及勞動','專業=勞動'),('案由=借貸','專業=金融'),('案由=損害賠償','案由=所有權及占有')]:
   x,y=mask(d,a),mask(d,b);ov.append({'period':per,'population':name,'condition1':a,'condition2':b,'n1':x.sum(),'n2':y.sum(),'intersection':(x&y).sum(),'jaccard':(x&y).sum()/(x|y).sum()})
pd.DataFrame(ov).to_csv(O/'候選案件集合重疊.csv',index=False,encoding='utf-8-sig')
# parent-support-fixed contribution for partition labels
specs=[('案由=不當得利','金額=50萬–150萬'),('案由=僱傭及勞動','程序=通常'),('案由=保險事件','金額=10萬–50萬'),('案由=損害賠償','程序=簡易'),('案由=借貸','金額=500萬–1000萬')]
res=[]
for par,child in specs:
 for per in PER:
  d=J[J.period==per];d=d[mask(d,par)];g=d.groupby(ST+['quadrant','result'],observed=True).size().unstack(['quadrant','result'],fill_value=0)
  idx=pd.MultiIndex.from_product([Q,['原告勝訴','原告敗訴','勝敗互見']]);g=g.reindex(columns=idx,fill_value=0);cnt=g.to_numpy().reshape(-1,4,3).astype(float);n=cnt.sum(2);ok=(n>=30).all(1);w=n.sum(1)*ok;w=w/w.sum() if w.sum() else w
  h=g.index.to_frame(index=False);cf=mask(h,child);fraction=w[cf].sum()
  for mode in range(2):
   wins=cnt[:,:,:2] if mode==0 else n[:,:,None]-cnt[:,:,[1,0]];r=np.divide(wins,n[:,:,None],out=np.zeros_like(wins),where=n[:,:,None]>0)
   mat=np.stack([(r[:,a,role]-r[:,c,role])*100 for a,c,role in pairs],axis=1)
   for group,m in [('child',cf),('complement',~cf)]:
    wg=w*m;ww=wg.sum();v=wg@mat/ww if ww else np.full(4,np.nan)
    res.append({'parent':par,'new_label':child,'period':per,'outcome':modes[mode],'group':group,'weight_in_parent_common':ww,'p0':v[0],'p1':v[1],'d0':v[2],'d1':v[3],'A0':v[2]-v[0],'A1':v[3]-v[1],'contrib_A0':ww*(v[2]-v[0]),'contrib_A1':ww*(v[3]-v[1])})
pd.DataFrame(res).to_csv(O/'父條件固定合格層_子群與其餘案件.csv',index=False,encoding='utf-8-sig')
# cross-period same layers + fixed main weights subset from principal output
R=pd.read_csv(O/'共同基準_完整候選.csv');R[(R.weight_version=='fixed_main_crossperiod')&R.condition.isin(names+[a+' & '+b for a,b in specs]+['案由=僱傭及勞動 & 程序=簡易','案由=損害賠償 & 金額=50萬–150萬 & 程序=簡易','案由=分割共有物 & 程序=簡易','案由=分割共有物 & 金額=10萬–50萬'])].to_csv(O/'候選固定跨期基準核對.csv',index=False,encoding='utf-8-sig')
print('supplement done')
