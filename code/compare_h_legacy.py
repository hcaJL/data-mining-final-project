"""Compare four corresponding legacy/new full-win directions; never invent legacy overall H."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument('--legacy', type=Path, required=True)
p.add_argument('--layers', type=Path, required=True)
p.add_argument('--labels', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
a = p.parse_args()
if a.out.exists(): raise FileExistsError(a.out)

def key(s):
    return 'ALL' if s == 'ALL' else ' & '.join(sorted(s.split(' & ')))

mapping = {'被告_10對00_全勝_H_%':'h_D0', '被告_11對01_全勝_H_%':'h_D1',
           '原告_01對00_全勝_H_%':'h_P0', '原告_11對10_全勝_H_%':'h_P1'}
old = pd.read_csv(a.legacy, dtype={'z_id':str})
old['condition_key'] = old['標籤條件'].map(key)
old['version'] = old['基準'].map({'各期共同合格層與各期權重':'period', '兩期共同合格層與固定主期權重':'fixed'})
if old.version.isna().any(): raise ValueError('Unknown legacy weighting scheme')
old = old.melt(id_vars=['condition_key','期間','version'], value_vars=list(mapping), var_name='direction', value_name='legacy_H_percent')
old['direction'] = old.direction.map(mapping)
old = old.rename(columns={'期間':'period'})
old['legacy_H'] = old.pop('legacy_H_percent') / 100

parts = []
cols = ['condition','period','version','fixed_opponent','eligible_H_both','omega',*mapping.values()]
for chunk in pd.read_csv(a.layers, usecols=cols, chunksize=100000):
    chunk = chunk[chunk.eligible_H_both & ~chunk.fixed_opponent].copy()
    for direction in mapping.values(): chunk[direction] *= chunk.omega
    parts.append(chunk.groupby(['condition','period','version'], as_index=False)[list(mapping.values())].sum())
layer = pd.concat(parts,ignore_index=True).groupby(['condition','period','version'],as_index=False)[list(mapping.values())].sum()
labels = pd.read_csv(a.labels)
labels = labels[~labels.fixed_opponent][['condition','period','version','status']].copy()
if labels.duplicated(['condition','period','version']).any(): raise ValueError('Duplicate new condition/period/weight key')
new = labels.merge(layer,on=['condition','period','version'],how='left',validate='one_to_one')
new['condition_key'] = new.condition.map(key)
new = new.melt(id_vars=['condition_key','condition','period','version','status'], value_vars=list(mapping.values()), var_name='direction', value_name='new_layer_first_H')
join = ['condition_key','period','version','direction']
if old.duplicated(join).any() or new.duplicated(join).any(): raise ValueError('Duplicate normalized comparison key')
out = new.merge(old,on=join,how='outer',validate='one_to_one',indicator=True)
out['new_minus_legacy'] = out.new_layer_first_H - out.legacy_H
both = out.new_layer_first_H.notna() & out.legacy_H.notna()
out['sign_disagrees'] = pd.Series(pd.NA,index=out.index,dtype='boolean')
out.loc[both,'sign_disagrees'] = np.sign(out.loc[both,'new_layer_first_H']) != np.sign(out.loc[both,'legacy_H'])
for value, name in [('legacy_H','legacy_rank'),('new_layer_first_H','new_rank')]:
    out[name] = out[value].where(both).groupby([out.period,out.version,out.direction]).rank(ascending=False,method='average')
out['rank_change'] = out.new_rank-out.legacy_rank
out.to_csv(a.out,index=False,encoding='utf-8-sig')
