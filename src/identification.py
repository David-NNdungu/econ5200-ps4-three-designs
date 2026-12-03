"""Covariate adjustment, just-identified IV, and fuzzy RD through one interface.

Outcomes and running variables use the units supplied by the caller. RD returns
bias-corrected estimates and robust inference; extras preserve uncorrected jumps.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Sequence
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm, t
from rdrobust import rdrobust

@dataclass
class Estimate:
    """An estimate, interval, analysis sample size and design-specific details."""
    method: str
    estimate: float
    se: float
    ci_low: float
    ci_high: float
    n: int
    extras: dict[str, Any] = field(default_factory=dict)


def estimate(data: pd.DataFrame, method: str, *, outcome: str = 'earnings',
             treatment: str = 'enrolled', covariates: Sequence[str] = (),
             instrument: str = 'distance', running: str = 'prior',
             cutoff: float = 25., bandwidth: float | None = None,
             bias_bandwidth: float | None = None, cluster: str | None = None,
             covariance: str = 'robust') -> Estimate:
    """Estimate adjustment, IV or fuzzy RD with a common call signature.

    ``rd`` flips the running variable so the positive side is eligible (below
    cutoff). With supplied h and b, default and clustered RD share identical
    bandwidths. Missing required observations are dropped. IV assumes monotonic
    distance response and exclusion; continuous IV targets weighted marginal
    compliers. RD targets eligibility compliers at the cutoff, not the ATE.
    """
    if method not in ('adjustment', 'iv', 'rd'):
        raise ValueError('method must be adjustment, iv, or rd')
    required = [outcome, treatment, *covariates]
    if method == 'iv': required += [instrument]
    if method == 'rd': required += [running]
    if cluster: required += [cluster]
    df = data.dropna(subset=list(dict.fromkeys(required))).copy()
    y = df[outcome].to_numpy(float)
    d = df[treatment].to_numpy(float)
    c = sm.add_constant(df[list(covariates)], has_constant='add').to_numpy(float)
    n = len(df)
    if method == 'adjustment':
        X = np.column_stack([c, d])
        fit = sm.OLS(y, X).fit()
        if cluster:
            fit = fit.get_robustcov_results(cov_type='cluster', groups=df[cluster], use_t=True)
        elif covariance == 'robust':
            fit = fit.get_robustcov_results(cov_type='HC1', use_t=True)
        ci = fit.conf_int()[-1]
        return Estimate(method, float(fit.params[-1]), float(fit.bse[-1]),
                        float(ci[0]), float(ci[1]), n, {'fit': fit})
    if method == 'iv':
        X = np.column_stack([c, d]); Z = np.column_stack([c, df[instrument]])
        zz = np.linalg.inv(Z.T @ Z)
        A = X.T @ Z @ zz @ Z.T @ X
        ai = np.linalg.inv(A)
        beta = ai @ X.T @ Z @ zz @ Z.T @ y
        residual = y - X @ beta
        score = Z * residual[:, None]
        if cluster:
            scores = pd.DataFrame(score).groupby(df[cluster].to_numpy()).sum().to_numpy()
            g = len(scores)
            meat = scores.T @ scores * g/(g-1) * (n-1)/(n-X.shape[1])
            critical = t.ppf(.975, g-1)
        elif covariance == 'robust':
            meat = score.T @ score * n/(n-X.shape[1]); critical = norm.ppf(.975)
        else:
            meat = Z.T @ Z * (residual @ residual)/(n-X.shape[1])
            critical = t.ppf(.975, n-X.shape[1])
        B = X.T @ Z @ zz
        vcov = ai @ B @ meat @ B.T @ ai
        se = float(np.sqrt(vcov[-1,-1]))
        first = sm.OLS(d, Z).fit()
        first_default = first
        if cluster:
            first = first.get_robustcov_results(cov_type='cluster', groups=df[cluster], use_t=True)
        elif covariance == 'robust':
            first = first.get_robustcov_results(cov_type='HC1', use_t=True)
        return Estimate(method, float(beta[-1]), se, float(beta[-1]-critical*se),
                        float(beta[-1]+critical*se), n,
                        {'first_coefficient':float(first.params[-1]),
                         'first_F':float(first.tvalues[-1]**2),
                         'first_F_default':float(first_default.tvalues[-1]**2),
                         'first_se':float(first.bse[-1]), 'residual':residual})
    x = cutoff - df[running].to_numpy(float)
    kwargs: dict[str, Any] = dict(y=y, x=x, fuzzy=d, p=1, q=2, kernel='triangular')
    if len(covariates): kwargs['covs'] = df[list(covariates)].to_numpy(float)
    if bandwidth is not None: kwargs['h'] = bandwidth
    if bias_bandwidth is not None: kwargs['b'] = bias_bandwidth
    if cluster: kwargs['cluster'] = df[cluster].to_numpy()
    result = rdrobust(**kwargs)
    h = result.bws.loc['h'].to_numpy(float)
    b = result.bws.loc['b'].to_numpy(float)
    # Separate local-linear fits, with exactly the ratio's sample and weights.
    # These are unadjusted jumps; with covariates use rdrobust's fuzzy point estimate.
    local = (x > -h[0]) & (x < h[1])
    side = (x[local] >= 0).astype(float); xx = x[local]
    hh = np.where(side > 0, h[1], h[0]); w = 1-np.abs(xx)/hh
    design = np.column_stack([np.ones(len(xx)), side, xx, side*xx])
    if len(covariates): design = np.column_stack([design, df.loc[local,list(covariates)]])
    jump_y = float(sm.WLS(y[local], design, weights=w).fit().params[1])
    jump_d = float(sm.WLS(d[local], design, weights=w).fit().params[1])
    return Estimate(method, float(result.coef.loc['Robust'].iloc[0]),
                    float(result.se.loc['Robust'].iloc[0]),
                    float(result.ci.loc['Robust'].iloc[0]),
                    float(result.ci.loc['Robust'].iloc[1]), int(sum(result.N_h)),
                    {'raw':result, 'h':h, 'b':b, 'jump_y':jump_y,
                     'jump_d':jump_d, 'ratio':jump_y/jump_d,
                     'conventional':float(result.coef.loc['Conventional'].iloc[0])})


def validate_estimators() -> pd.DataFrame:
    """Assert recovery on three distinct worlds with valid identifying assumptions.

    Tolerances are predeclared Monte Carlo accuracy bounds in outcome units,
    not tuned until each estimate passes. Heterogeneity distinguishes targets.
    """
    rng = np.random.default_rng(20261202)
    n = 60000
    x = rng.normal(size=n); v = rng.uniform(size=n)
    rows = []
    # All confounding is observed: average effect is 1.5.
    p = 1/(1+np.exp(-.7*x)); d = (v < p).astype(int)
    y = 2*x + 1.5*d + rng.normal(0,.3,n)
    frame = pd.DataFrame(dict(earnings=y,enrolled=d,x=x))
    r = estimate(frame,'adjustment',covariates=['x'])
    rows.append(('adjustment: ATE',1.5,r.estimate,.08))
    # Random encouragement z (short distance); heterogeneous effects depend on
    # latent resistance. The complier interval is [.2,.8), unlike all workers.
    z = rng.integers(0,2,n); d0 = (v < .2); d1 = (v < .8)
    d = np.where(z==1,d1,d0).astype(int); tau = 1 + 2*v**2
    y = x + v + tau*d + rng.normal(0,.2,n)
    frame = pd.DataFrame(dict(earnings=y,enrolled=d,distance=1-z,x=x))
    target = float(tau[d1 & ~d0].mean())
    r = estimate(frame,'iv',covariates=['x'])
    rows.append(('IV: distance compliers',target,r.estimate,.08))
    # Smooth running variable and outcome, fuzzy threshold with no direct jump.
    run = rng.uniform(-1,1,n); eligible = (run <= 0)
    d = (v < .2+.6*eligible).astype(int)
    tau = 1 + 2*v**2 + .5*run
    y = 2*run + v + tau*d + rng.normal(0,.2,n)
    frame = pd.DataFrame(dict(earnings=y,enrolled=d,prior=run))
    # Analytic local-complier effect at x=0: E[1+2V² | .2<V<.8].
    target = 1 + 2*(.8**3-.2**3)/(3*(.8-.2))
    r = estimate(frame,'rd',cutoff=0,bandwidth=.3,bias_bandwidth=.5)
    rows.append(('RD: cutoff compliers',target,r.estimate,.15))
    table = pd.DataFrame(rows,columns=['target_name','truth','estimate','tolerance'])
    table['error'] = table.estimate-table.truth
    for row in table.itertuples():
        assert abs(row.error) < row.tolerance, f'{row.target_name}: {row.error}'
    return table

if __name__ == '__main__':
    print(validate_estimators().to_string(index=False))
