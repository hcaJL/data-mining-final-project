"""Exploratory headroom exclusion; input is the unchanged layer-first output."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

STRATA = ['cause_group', 'amount_bin', 'procedure']

def sensitivity(frame, threshold):
    rows = []
    for (version, fixed_opponent), scheme in frame.groupby(['version', 'fixed_opponent'], sort=False):
        valid = scheme[scheme.eligible_H_both].copy()
        small = (valid.headroom_D_00 <= threshold + 1e-12) | (valid.headroom_P_00 <= threshold + 1e-12)
        bad = valid.loc[small, STRATA + ['period']]
        for period, group in scheme.groupby('period', sort=False):
            main = group[group.eligible_H_both].copy()
            excluded = bad if version == 'fixed' else bad[bad.period == period]
            excluded_keys = set(map(tuple, excluded[STRATA].to_numpy()))
            keep = ~pd.Series(list(map(tuple, main[STRATA].to_numpy())), index=main.index).isin(excluded_keys)
            kept = main[keep]
            row = dict(condition=group.condition.iloc[0], period=period, version=version,
                       fixed_opponent=fixed_opponent, threshold=threshold,
                       main_valid_strata=len(main), excluded_strata=int((~keep).sum()),
                       excluded_MJ=int(main.loc[~keep, 'n_total_MJ'].sum()),
                       retained_strata=len(kept), status='ok' if len(kept) else 'no_retained_strata')
            for prefix in ('main_', 'sensitivity_'):
                for name in ('H_D', 'H_P', 'A_H', 'H'): row[prefix + name] = np.nan
            if len(main):
                row['main_H_D'] = float((main.omega * main.g_D).sum())
                row['main_H_P'] = float((main.omega * main.g_P).sum())
                row['main_A_H'] = row['main_H_D'] - row['main_H_P']
                row['main_H'] = (row['main_H_D'] + row['main_H_P']) / 2
            if len(kept):
                weights = kept.omega / kept.omega.sum()
                for label, col in [('H_D', 'g_D'), ('H_P', 'g_P')]:
                    row['sensitivity_' + label] = float((weights * kept[col]).sum())
                for prefix in ('sensitivity_',):
                    row[prefix + 'A_H'] = row[prefix + 'H_D'] - row[prefix + 'H_P']
                    row[prefix + 'H'] = (row[prefix + 'H_D'] + row[prefix + 'H_P']) / 2
            rows.append(row)
    return rows

def main():
    p = argparse.ArgumentParser()
    p.add_argument('layers', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--threshold', type=float, default=.01)
    args = p.parse_args()
    if not 0 < args.threshold < 1: p.error('threshold must be between zero and one')
    if args.output.exists(): raise FileExistsError(args.output)
    columns = ['condition', 'period', 'version', 'fixed_opponent', *STRATA,
               'eligible_H_both', 'headroom_D_00', 'headroom_P_00', 'n_total_MJ', 'omega', 'g_D', 'g_P']
    pending = pd.DataFrame()
    for chunk in pd.read_csv(args.layers, usecols=columns, chunksize=100000):
        chunk = pd.concat([pending, chunk], ignore_index=True)
        last = chunk.condition.iloc[-1]
        pending = chunk[chunk.condition == last]
        completed = chunk[chunk.condition != last]
        rows = []
        for _, frame in completed.groupby('condition', sort=False): rows.extend(sensitivity(frame, args.threshold))
        if rows: pd.DataFrame(rows).to_csv(args.output, mode='a', index=False, encoding='utf-8-sig', header=not args.output.exists())
    if len(pending):
        pd.DataFrame(sensitivity(pending, args.threshold)).to_csv(args.output, mode='a', index=False, encoding='utf-8-sig', header=not args.output.exists())

if __name__ == '__main__': main()
