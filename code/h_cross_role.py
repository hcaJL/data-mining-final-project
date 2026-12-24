"""Actual-outcome cross-role contrasts and common-opponent-weight sensitivity."""
import numpy as np


def cross_role(result):
    layers=result.layers.copy()
    for name in ['rd_D_by_D','rd_P_by_D','rd_P_by_P','rd_D_by_P',
                 'h_P_by_D','h_D_by_P','opponent_common','g_D_common','g_P_common']:
        layers[name]=np.nan
    mask=layers.eligible_H_both
    summary=dict(status=result.summary['status'],H_D_common=np.nan,H_P_common=np.nan,A_H_common=np.nan,H_common=np.nan)
    if not mask.any():return summary,layers
    z=layers.loc[mask]
    dd=z.rate_D_full_10-z.rate_D_full_00
    pd=z.rate_P_full_10-z.rate_P_full_00
    pp=z.rate_P_full_01-z.rate_P_full_00
    dp=z.rate_D_full_01-z.rate_D_full_00
    hp_by_d=pd/z.headroom_P_00
    hd_by_p=dp/z.headroom_D_00
    v=(z.p+z.d)/2
    gd=(1-v)*z.h_D0+v*z.h_D1
    gp=(1-v)*z.h_P0+v*z.h_P1
    for name,value in [('rd_D_by_D',dd),('rd_P_by_D',pd),('rd_P_by_P',pp),('rd_D_by_P',dp),
                       ('h_P_by_D',hp_by_d),('h_D_by_P',hd_by_p),('opponent_common',v),('g_D_common',gd),('g_P_common',gp)]:
        layers.loc[mask,name]=value
    HD=float((z.omega*gd).sum());HP=float((z.omega*gp).sum())
    summary.update(H_D_common=HD,H_P_common=HP,A_H_common=HD-HP,H_common=(HD+HP)/2)
    for name,value in [('rd_D_by_D',dd),('rd_P_by_D',pd),('rd_P_by_P',pp),('rd_D_by_P',dp),
                       ('h_P_by_D',hp_by_d),('h_D_by_P',hd_by_p)]:
        summary[name]=float((z.omega*value).sum())
    return summary,layers
