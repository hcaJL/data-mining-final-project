"""Conditional bootstrap: fixed eligible layers, quadrant counts and weights.

Each quadrant's three outcomes are drawn jointly from a multinomial distribution.
Both roles use the same draws; A_H is computed within each resample. The procedure
does not account for uncertainty in layer eligibility, allocation, or the target
weights and does not claim case-cluster robust inference.
"""
import numpy as np
import pandas as pd
from h_metrics import QUADRANTS


def bootstrap_conditional(result, *, n_resamples, seed):
    if not isinstance(n_resamples,int) or n_resamples<1:raise ValueError('n_resamples must be a positive integer')
    layers=result.layers[result.layers.eligible_H_both].copy()
    metadata=dict(n_resamples=n_resamples,seed=seed,scheme='fixed_layers_quadrant_counts_omega_opponent',
                  status='unverified',invalid_draws=0,invalid_D=0,invalid_P=0)
    names=['H_D','H_P','A_H','H']
    if result.summary['status']!='ok' or layers.empty:
        metadata['status']='no_valid_layers'
        return metadata,pd.DataFrame(columns=names)
    rng=np.random.default_rng(seed)
    dsum=np.zeros(n_resamples);psum=np.zeros(n_resamples)
    invalid_d=np.zeros(n_resamples,dtype=bool);invalid_p=np.zeros(n_resamples,dtype=bool)
    for row in layers.itertuples(index=False):
        rates=[]
        for q in QUADRANTS:
            counts=np.array([getattr(row,f'n_plaintiff_full_{q}'),getattr(row,f'n_defendant_full_{q}'),getattr(row,f'n_mixed_{q}')],dtype=np.int64)
            n=int(counts.sum())
            if n<=0:raise ValueError('Non-positive count within valid support')
            rates.append(rng.multinomial(n,counts/n,size=n_resamples)/n)
        # Shape: resamples × quadrant × three mutually exclusive outcomes.
        r=np.stack(rates,axis=1);pw=r[:,:,0];dw=r[:,:,1]
        den_d=1-dw[:,0];den_p=1-pw[:,0]
        invalid_d |= den_d<=0; invalid_p |= den_p<=0
        with np.errstate(divide='ignore',invalid='ignore'):
            gd=((1-row.p)*(dw[:,2]-dw[:,0])+row.p*(dw[:,3]-dw[:,1]))/den_d
            gp=((1-row.d)*(pw[:,1]-pw[:,0])+row.d*(pw[:,3]-pw[:,2]))/den_p
        dsum+=row.omega*gd;psum+=row.omega*gp
    invalid=invalid_d|invalid_p|~np.isfinite(dsum)|~np.isfinite(psum)
    metadata.update(invalid_draws=int(invalid.sum()),invalid_D=int(invalid_d.sum()),invalid_P=int(invalid_p.sum()))
    draws=pd.DataFrame({'H_D':dsum,'H_P':psum,'A_H':dsum-psum,'H':(dsum+psum)/2})
    draws.loc[invalid,names]=np.nan
    if invalid.any():metadata['status']='unverified_invalid_resamples'
    elif n_resamples<1000:metadata['status']='smoke_only_insufficient_resamples'
    else:
        metadata['status']='conditional_percentile_95'
        for name in names:
            lo,hi=np.quantile(draws[name],[.025,.975]);metadata[name+'_ci_low']=float(lo);metadata[name+'_ci_high']=float(hi)
    return metadata,draws
