from pathlib import Path
import argparse
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument('--data', type=Path, required=True)
parser.add_argument('--e2', type=Path, required=True)
parser.add_argument('--local', type=Path, required=True)
parser.add_argument('--out', type=Path, required=True)
a = parser.parse_args()
M = pd.read_parquet(a.data)
J = M[M.in_Mj]
F = {'案由': 'cause_group', '金額': 'amount_bin', '程序': 'procedure', '專業': 'specialty', '法院類型': 'court_type', '法院': 'court'}
ST = ['cause_group', 'amount_bin', 'procedure']
Q = ['00', '01', '10', '11']
PER = ['2017–2022', '2023–2025']
reg = pd.read_csv(a.e2, dtype={'z_id': str})
published = set(pd.read_csv(a.local, dtype={'z_id': str}).z_id)
strata = pd.MultiIndex.from_frame(J[ST].drop_duplicates()).sort_values()
contexts = []
for period in PER:
    g = J[J.period == period].groupby(list(F.values()) + ['quadrant', 'result'], observed=True).size().reset_index(name='n')
    sid = strata.get_indexer(pd.MultiIndex.from_frame(g[ST]))
    qi = pd.Categorical(g.quadrant, categories=Q).codes
    ri = pd.Categorical(g.result, categories=['原告勝訴', '原告敗訴', '勝敗互見']).codes
    if min(sid.min(), qi.min(), ri.min()) < 0:
        raise ValueError('未知層、象限或判決結果')
    contexts.append((g, (sid * 4 + qi) * 3 + ri, g.n.to_numpy()))

def counts(condition, i):
    g, ix, weights = contexts[i]
    mask = np.ones(len(g), dtype=bool)
    for term in condition.split(' & '):
        name, value = term.split('=', 1)
        mask &= g[F[name]].eq(value).to_numpy()
    return np.bincount(ix[mask], weights=weights[mask], minlength=len(strata) * 12).reshape(-1, 4, 3)

pairs = [('被告_10對00', 2, 0, 1), ('被告_11對01', 3, 1, 1),
         ('原告_01對00', 1, 0, 0), ('原告_11對10', 3, 2, 0)]
rows = []
for record in reg.itertuples(index=False):
    cs = [counts(record.condition, i) for i in range(2)]
    ns = [c.sum(axis=2) for c in cs]
    eligible = [(n >= 30).all(axis=1) for n in ns]
    for i, period in enumerate(PER):
        for fixed in (False, True):
            ok = eligible[0] & eligible[1] if fixed else eligible[i]
            n = ns[i]
            row = {'z_id': record.z_id, '標籤條件': record.condition, '是否精選': record.z_id in published,
                   '期間': period, '基準': '兩期共同合格層與固定主期權重' if fixed else '各期共同合格層與各期權重',
                   '計算狀態': '可比較' if ok.any() else '無共同合格層', '合格層數': int(ok.sum()),
                   '涵蓋率_%': 100 * n[ok].sum() / n.sum() if ok.any() and n.sum() else np.nan}
            weights = ns[0 if fixed else i][ok].sum(axis=1)
            if weights.size:
                weights = weights / weights.sum()
            for label, q1, q0, role in pairs:
                row[label + '_有律師組件數'] = n[ok, q1].sum() if ok.any() else np.nan
                row[label + '_無律師組件數'] = n[ok, q0].sum() if ok.any() else np.nan
                for mode, outcome in enumerate(('全勝', '至少部分勝訴')):
                    prefix = label + '_' + outcome
                    if ok.any():
                        c = cs[i][ok]
                        wins = c[:, :, :2] if mode == 0 else n[ok, :, None] - c[:, :, [1, 0]]
                        rates = wins[:, :, role] / n[ok]
                        p1, p0 = 100 * np.dot(weights, rates[:, q1]), 100 * np.dot(weights, rates[:, q0])
                        rd, space = p1 - p0, 100 - p0
                        h = 100 * rd / space if space > 0 else np.nan
                    else:
                        p1 = p0 = rd = space = h = np.nan
                    row.update({prefix + '_有律師勝率_%': p1, prefix + '_無律師勝率_%': p0,
                                prefix + '_RD_百分點': rd, prefix + '_可提升空間_百分點': space,
                                prefix + '_H_%': h})
            rows.append(row)
a.out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(a.out / '全候選標籤_勝率可提升空間檢查.csv', index=False, encoding='utf-8-sig')
