"""Role-normalised layer-first H. Inputs are independently traceable stratum counts.

Rates and returned H values are fractions, not percentages. Counts must contain
M, M_J, plaintiff full-win, defendant full-win, and mixed outcomes for each
quadrant; labels and segmentation must already have been applied by the caller.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd

QUADRANTS = ('00', '01', '10', '11')
STRATA = ('cause_group', 'amount_bin', 'procedure')
PERIODS = ('2017–2022', '2023–2025')
COUNT_PREFIXES = ('n_M', 'n_MJ', 'n_plaintiff_full', 'n_defendant_full', 'n_mixed')


@dataclass
class HResult:
    summary: dict
    layers: pd.DataFrame


def calculate_h(counts, period, version='period', fixed_opponent=False, *, near_zero_threshold=None):
    """Compute one condition and period with period or fixed-main weights.

    In fixed mode, eligibility and both roles' valid denominators are intersected
    across periods. Opponent weights are current-period unless fixed_opponent is
    explicitly selected. near_zero_threshold only marks denominators; it never
    changes eligibility or values.
    """
    if period not in PERIODS or version not in ('period', 'fixed'):
        raise ValueError('Unknown period or weighting version')
    if fixed_opponent and version != 'fixed':
        raise ValueError('Fixed opponent weights require fixed cross-period support')
    if near_zero_threshold is not None and not 0 < near_zero_threshold < 1:
        raise ValueError('near_zero_threshold must be strictly between 0 and 1')
    required = ['period', *STRATA] + [f'{prefix}_{q}' for prefix in COUNT_PREFIXES for q in QUADRANTS]
    missing = set(required) - set(counts.columns)
    if missing: raise ValueError('Missing columns: ' + ', '.join(sorted(missing)))
    d = counts[required].copy()
    if d[['period', *STRATA]].isna().any().any() or d.duplicated(['period', *STRATA]).any():
        raise ValueError('Missing or duplicate period/stratum key')
    if not set(d.period).issubset(PERIODS): raise ValueError('Unknown input period')
    numcols = [f'{prefix}_{q}' for prefix in COUNT_PREFIXES for q in QUADRANTS]
    for col in numcols:
        d[col] = pd.to_numeric(d[col], errors='raise')
    values = d[numcols].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or not np.equal(values, np.floor(values)).all():
        raise ValueError('Counts must be finite nonnegative integers')
    for q in QUADRANTS:
        if (d[f'n_MJ_{q}'] > d[f'n_M_{q}']).any(): raise ValueError('M_J exceeds M')
        outcomes = sum(d[f'{p}_{q}'] for p in ('n_plaintiff_full','n_defendant_full','n_mixed'))
        if not outcomes.equals(d[f'n_MJ_{q}']): raise ValueError('Outcome counts do not sum to M_J')
    frames = {p: d[d.period == p].set_index(list(STRATA)).sort_index() for p in PERIODS}
    current = frames[period]

    def eligible(frame):
        return (frame[[f'n_MJ_{q}' for q in QUADRANTS]] >= 30).all(axis=1)

    def valid_roles(frame):
        return (frame['n_MJ_00'] > frame['n_plaintiff_full_00']) & (frame['n_MJ_00'] > frame['n_defendant_full_00'])

    support = current.index[eligible(current)]
    if version == 'fixed':
        other = frames[PERIODS[1] if period == PERIODS[0] else PERIODS[0]]
        support = support.intersection(other.index[eligible(other)])
    valid = support.intersection(current.index[valid_roles(current)])
    if version == 'fixed': valid = valid.intersection(other.index[valid_roles(other)])
    cur = current.copy()
    cur['n_total_MJ'] = cur[[f'n_MJ_{q}' for q in QUADRANTS]].sum(axis=1)
    cur['n_total_M'] = cur[[f'n_M_{q}' for q in QUADRANTS]].sum(axis=1)
    for q in QUADRANTS:
        denom = cur[f'n_MJ_{q}'].where(cur[f'n_MJ_{q}'] > 0)
        cur[f'rate_P_full_{q}'] = cur[f'n_plaintiff_full_{q}'] / denom
        cur[f'rate_D_full_{q}'] = cur[f'n_defendant_full_{q}'] / denom
    cur['headroom_D_00'] = 1 - cur['rate_D_full_00']
    cur['headroom_P_00'] = 1 - cur['rate_P_full_00']
    cur['invalid_D_current'] = (cur['n_MJ_00'] > 0) & (cur['n_MJ_00'] == cur['n_defendant_full_00'])
    cur['invalid_P_current'] = (cur['n_MJ_00'] > 0) & (cur['n_MJ_00'] == cur['n_plaintiff_full_00'])
    cur['invalid_D_other'] = False
    cur['invalid_P_other'] = False
    if version == 'fixed':
        other_aligned = other.reindex(cur.index)
        cur['invalid_D_other'] = (other_aligned['n_MJ_00'] > 0) & (other_aligned['n_MJ_00'] == other_aligned['n_defendant_full_00'])
        cur['invalid_P_other'] = (other_aligned['n_MJ_00'] > 0) & (other_aligned['n_MJ_00'] == other_aligned['n_plaintiff_full_00'])
    cur['eligible_four'] = cur.index.isin(support)
    cur['eligible_H_both'] = cur.index.isin(valid)
    cur['reason'] = np.where(~cur['eligible_four'], 'not_four_quadrant_support',
                             np.where(~cur['eligible_H_both'], 'zero_baseline_headroom_one_or_both_roles_or_periods', ''))
    cur['omega'] = np.nan
    for col in ['p','d','h_D0','h_D1','h_P0','h_P1','g_D','g_P','w_D0','w_D1','w_P0','w_P1']:
        cur[col] = np.nan
    cur['near_zero_D'] = False
    cur['near_zero_P'] = False
    total = float(cur['n_total_MJ'].sum())
    support_n = float(cur.loc[support, 'n_total_MJ'].sum())
    valid_n = float(cur.loc[valid, 'n_total_MJ'].sum())
    summary = dict(period=period, version=version, fixed_opponent=fixed_opponent, n_MJ_total=int(total),
                   n_four_strata=len(support), n_four_MJ=int(support_n), coverage_four=support_n/total if total else np.nan,
                   n_valid_strata=len(valid), n_valid_MJ=int(valid_n), coverage_H=valid_n/total if total else np.nan,
                   n_excluded_denominator_MJ=int(support_n-valid_n), near_zero_threshold=near_zero_threshold,
                   status=('no_M_records' if current.empty else 'no_common_valid_strata') if not len(valid) else 'ok',
                   H_D=np.nan, H_P=np.nan, A_H=np.nan, H=np.nan)
    if not len(valid): return HResult(summary, cur.reset_index())
    n = current.loc[valid, [f'n_MJ_{q}' for q in QUADRANTS]].to_numpy(dtype=float)
    pwin = current.loc[valid, [f'n_plaintiff_full_{q}' for q in QUADRANTS]].to_numpy(dtype=float) / n
    dwin = current.loc[valid, [f'n_defendant_full_{q}' for q in QUADRANTS]].to_numpy(dtype=float) / n
    weight_frame = frames[PERIODS[0]] if version == 'fixed' else current
    omega_n = weight_frame.loc[valid, [f'n_MJ_{q}' for q in QUADRANTS]].sum(axis=1).to_numpy(dtype=float)
    omega = omega_n / omega_n.sum()
    qn = frames[PERIODS[0]].loc[valid, [f'n_MJ_{q}' for q in QUADRANTS]].to_numpy(dtype=float) if fixed_opponent else n
    prob_p, prob_d = (qn[:,1]+qn[:,3])/qn.sum(axis=1), (qn[:,2]+qn[:,3])/qn.sum(axis=1)
    head_d, head_p = 1-dwin[:,0], 1-pwin[:,0]
    hd0, hd1 = (dwin[:,2]-dwin[:,0])/head_d, (dwin[:,3]-dwin[:,1])/head_d
    hp0, hp1 = (pwin[:,1]-pwin[:,0])/head_p, (pwin[:,3]-pwin[:,2])/head_p
    gd, gp = (1-prob_p)*hd0+prob_p*hd1, (1-prob_d)*hp0+prob_d*hp1
    vals = {'omega':omega,'p':prob_p,'d':prob_d,'h_D0':hd0,'h_D1':hd1,'h_P0':hp0,'h_P1':hp1,
            'g_D':gd,'g_P':gp,'w_D0':omega*(1-prob_p)/2,'w_D1':omega*prob_p/2,
            'w_P0':omega*(1-prob_d)/2,'w_P1':omega*prob_d/2}
    for name, value in vals.items(): cur.loc[valid, name] = value
    if near_zero_threshold is not None:
        cur.loc[valid, 'near_zero_D'] = head_d <= near_zero_threshold
        cur.loc[valid, 'near_zero_P'] = head_p <= near_zero_threshold
    HD, HP = float(np.dot(omega, gd)), float(np.dot(omega, gp))
    summary.update(H_D=HD, H_P=HP, A_H=HD-HP, H=(HD+HP)/2)
    return HResult(summary, cur.reset_index())
