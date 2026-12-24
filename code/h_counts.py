"""Construct M and M_J outcome counts for one explicit label condition."""
import pandas as pd
from h_metrics import QUADRANTS, STRATA, PERIODS, COUNT_PREFIXES

FIELDS = {'案由':'cause_group','金額':'amount_bin','程序':'procedure','專業':'specialty','法院類型':'court_type','法院':'court'}
OUTCOMES = {'n_plaintiff_full':'原告勝訴','n_defendant_full':'原告敗訴','n_mixed':'勝敗互見'}


def condition_mask(cases, condition):
    if condition in ('ALL', '全部案件'):
        return pd.Series(True, index=cases.index)
    parts = condition.split(' & ')
    seen = set()
    mask = pd.Series(True, index=cases.index)
    for part in parts:
        if '=' not in part: raise ValueError('Invalid condition term: ' + part)
        feature, value = part.split('=', 1)
        if feature not in FIELDS or not value or feature in seen:
            raise ValueError('Unknown, empty or duplicated condition term: ' + part)
        seen.add(feature)
        if FIELDS[feature] not in cases: raise ValueError('Missing field: ' + FIELDS[feature])
        mask &= cases[FIELDS[feature]].eq(value)
    return mask


def build_counts(cases, condition):
    """Return complete quadrant counts for observed period/strata, no fabricated records."""
    required = {'period','quadrant','in_Mj','result',*STRATA}
    missing = required - set(cases.columns)
    if missing: raise ValueError('Missing input columns: ' + ', '.join(sorted(missing)))
    d = cases.loc[condition_mask(cases, condition)].copy()
    if d.empty: raise ValueError('No M records for condition: ' + condition)
    if d[['period','quadrant',*STRATA]].isna().any().any(): raise ValueError('Missing period, quadrant or stratum')
    if not set(d.period).issubset(PERIODS) or not set(d.quadrant).issubset(QUADRANTS):
        raise ValueError('Unknown period or quadrant')
    if d.in_Mj.isna().any() or not d.in_Mj.isin([True,False]).all(): raise ValueError('Invalid in_Mj')
    if not d.loc[d.in_Mj,'result'].isin(OUTCOMES.values()).all(): raise ValueError('Unknown M_J outcome')
    d['n_M'] = 1
    d['n_MJ'] = d.in_Mj.astype(int)
    for col, result in OUTCOMES.items(): d[col] = (d.in_Mj & d.result.eq(result)).astype(int)
    g = d.groupby(['period',*STRATA,'quadrant'],observed=True)[list(COUNT_PREFIXES)].sum().unstack('quadrant',fill_value=0)
    g = g.reindex(columns=pd.MultiIndex.from_product([COUNT_PREFIXES,QUADRANTS]),fill_value=0)
    g.columns = [f'{prefix}_{q}' for prefix,q in g.columns]
    return g.reset_index()
