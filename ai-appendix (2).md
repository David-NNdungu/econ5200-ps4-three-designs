# AI appendix — ECON 5200 PS4

**Model:** ChatGPT / Codex. **Session date:** 2 December 2026 (America/New_York).

## Scope of assistance

I used AI assistance to develop and check the simulation, estimator module, sensitivity calculations, written explanations, diagnostics, specification curve and memo. The work was executed in a Python/IPython runtime and the results were reviewed. This was broader than debugging or verification alone. The original brief restricted assistance in Phases 1–3; I asked to override that workflow in this session. This statement records my request and does not claim independent instructor approval.

## Phase 4 exchange record

The two responses below were composed by the assistant in this session against the two recorded prompt versions. They were not obtained by an additional, separately invoked model API. The first prompt reproduces the supplied prompt verbatim. The second applies it to the actual objects and corrects the draft's problems. The complete generated replies, including rejected code, follow.

### Version 1 prompt

```text
[Prep] Act as an applied economist who has been asked to referee an
impact evaluation for a foundation board.

[Request] I have three identification strategies on the same question:
covariate adjustment, IV using distance to office, and RD on an
eligibility cutoff. Write Python that runs a specification curve --
every reasonable combination of covariate set, bandwidth, and sample
restriction -- and plots the resulting estimates ordered by magnitude
with their confidence intervals, annotated by which choices produced
each one.

[Iterate] numpy, pandas, statsmodels, matplotlib. Reuse my data frame
and my estimator functions from src/identification.py.

[Mechanism Check] Explain what a specification curve can establish and
what it cannot -- in particular why a curve that is mostly positive is
not evidence that the effect is positive.

[Evaluate] Looking at my curve, which single analytical choice moves
the estimate most? That is the assumption my report has to defend.
```

### Version 1 generated reply — complete

The code below creates an initial grid using the shared estimator interface and orders the estimates by magnitude. It is a draft: the actual covariate names, valid combinations, dependence structure and plotting labels need to be checked against the notebook before use.

```python
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def draft_surface(df, ident, h, b):
    """Initial specification grid; revise controls and clustering before use."""
    rows=[]
    for method, controls, restriction in itertools.product(
            ['adjustment','iv','rd'], [[],['school'],['school','distance']],
            ['all','near_office']):
        sample=df if restriction=='all' else df.loc[df.distance<=8]
        for scale in ([.5,1.,2.] if method=='rd' else [1.]):
            r=ident.estimate(sample,method,covariates=controls,
                             bandwidth=h*scale,bias_bandwidth=b*scale)
            rows.append(dict(method=method,controls=str(controls),sample=restriction,
                             scale=scale,estimate=r.estimate,
                             low=r.ci_low,high=r.ci_high))
    out=pd.DataFrame(rows).sort_values('estimate').reset_index(drop=True)
    plt.errorbar(out.index,out.estimate,
                 yerr=np.array([out.estimate-out.low,out.high-out.estimate]),fmt='o')
    plt.axhline(0,color='black'); plt.ylabel('Effect'); plt.xlabel('Specification')
    return out
```

A specification curve describes how results change across the choices included in the grid. It cannot establish exclusion, conditional independence, continuity, or the validity of the sample restrictions. A mostly positive curve may simply repeat the same bias many times. Without running and inspecting the actual curve, I cannot identify which single choice moves this data's estimate most. That comparison should hold other choices fixed rather than count positive specifications.

### Version 2 prompt

```text
[Prep] Referee my actual simulated evaluation, retaining every specification and showing the choices next to each interval.

[Request] Revise the initial response for my data frame df, with earnings and prior in thousands of dollars, enrolled as treatment, office as the dependence group, distance as the candidate IV, and eligibility below prior=25. My interface is ident.estimate(df, method, covariates=..., cutoff=25, bandwidth=..., bias_bandwidth=..., cluster='office'); methods are adjustment, iv and rd. Results have estimate, se, ci_low, ci_high and n. Baseline estimation bandwidth h and bias bandwidth b have already been selected by the baseline clustered RD.

[Iterate] Fix the initial response: adjustment and IV must include prior; never put distance in the IV control set while using it as the excluded instrument; RD already includes local running-variable slopes and must not duplicate prior in its covariates. Cluster every interval by office. Use covariate labels prior, proxy (add school), and access (add distance); omit the invalid IV/access combination. Use the full sample, distance<=8 and prior in [10,40]. For RD use .5, 1 and 2 times BOTH h and b; for other methods use a neutral scale label of 1. Do not silently suppress failures. Expect 42 specifications.

[Mechanism Check] Sort estimates by magnitude, plot their confidence intervals, and annotate method, controls, restriction and bandwidth. Explain why these nominal intervals are not simultaneous and why a mostly positive curve cannot validate a causal claim.

[Evaluate] Compare analytical choices one at a time, holding other labels fixed. For design comparisons use scale=1 and common covariate labels. Report the largest absolute matched change for method, controls, restriction and bandwidth. Return reusable run_surface, matched_sensitivity and plot_surface functions. Tell me what identification claim I must defend; do not infer validity from which estimates look favourable.
```

### Version 2 generated reply — complete

The revised code respects the estimator's actual interface, keeps distance excluded in IV, and uses office clustering throughout. The control labels are nested; for RD, prior earnings enter through local slopes rather than as a duplicate covariate. The full grid contains 42 estimates. The first response is retained but should not be executed because it omits required prior-earnings controls, can put the IV instrument in its own control set, and ignores office dependence.

```python
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def run_surface(df, ident, h, b):
    """Declared grid; retain every result, fail visibly on estimation errors."""
    controls={'prior':['prior'], 'proxy':['prior','school'],
              'access':['prior','school','distance']}
    restrictions={'all':df, 'distance<=8':df.loc[df.distance<=8],
                  'prior10to40':df.loc[df.prior.between(10,40)]}
    rows=[]
    for method, control, (sample_name,sample) in itertools.product(
            ['adjustment','iv','rd'], controls, restrictions.items()):
        # Distance is the excluded instrument in IV; cannot also be a control.
        # The access label therefore duplicates proxy for IV and is omitted.
        if method=='iv' and control=='access':
            continue
        covs=controls[control].copy()
        # RD already controls for running earnings through its local slopes.
        if method=='rd': covs=[x for x in covs if x!='prior']
        for scale in ([.5,1.,2.] if method=='rd' else [1.]):
            result=ident.estimate(sample,method,covariates=covs,
                                  cutoff=25.,bandwidth=h*scale,
                                  bias_bandwidth=b*scale,cluster='office')
            rows.append(dict(method=method,control=control,sample=sample_name,
                             scale=scale,estimate=result.estimate,se=result.se,
                             low=result.ci_low,high=result.ci_high,n=result.n))
    out=pd.DataFrame(rows)
    assert len(out)==42, 'The predeclared grid must contain 42 estimates.'
    assert np.isfinite(out[['estimate','se','low','high']].to_numpy()).all()
    return out

def matched_sensitivity(specs):
    """Largest one-choice change, with the other specification labels fixed."""
    rows=[]
    all_choices=['method','control','sample','scale']
    for changed in all_choices:
        data=specs.copy()
        # Compare methods only at baseline bandwidth and common control labels.
        if changed=='method':
            data=data.loc[(data.scale==1)&data.control.isin(['prior','proxy'])]
        fixed=[c for c in all_choices if c!=changed]
        comparisons=[]
        for _,group in data.groupby(fixed,dropna=False):
            for ia,ib in itertools.combinations(group.index,2):
                a,b=group.loc[ia],group.loc[ib]
                comparisons.append((abs(a.estimate-b.estimate),
                                    str(a[changed]),str(b[changed]),
                                    '/'.join(str(a[x]) for x in fixed)))
        if comparisons:
            magnitude,a,b,held=max(comparisons)
            rows.append(dict(choice=changed,max_matched_change=magnitude,
                             contrast=f'{a} versus {b}',held_fixed=held))
    return pd.DataFrame(rows).sort_values('max_matched_change',ascending=False).reset_index(drop=True)

def plot_surface(specs):
    """Sorted point estimates, nominal intervals, and all choices annotated."""
    data=specs.sort_values('estimate').reset_index(drop=True)
    fig,ax=plt.subplots(figsize=(12,14))
    colours={'adjustment':'#0072B2','iv':'#D55E00','rd':'#009E73'}
    for method,group in data.groupby('method',sort=False):
        ax.errorbar(group.estimate,group.index,
                    xerr=np.array([group.estimate-group.low,group.high-group.estimate]),
                    fmt='o',markersize=4,capsize=2,color=colours[method],label=method)
    labels=[f'{r.method} | {r.control} | {r.sample} | h×{r.scale:g}' for r in data.itertuples()]
    ax.set_yticks(data.index,labels,fontsize=8)
    ax.axvline(0,color='black',lw=.9)
    ax.set(xlabel='Annual earnings effect ($000); nominal 95% intervals',
           ylabel='Specification, ordered by estimate',
           title='Specification curve: offices clustered throughout')
    ax.legend(loc='best'); ax.grid(axis='x',alpha=.2); fig.tight_layout()
    return fig
```

This curve gives a sensitivity description over the declared grid, not proof of identification. The intervals are nominal pointwise intervals; they are not simultaneous bands or an adjustment for searching specifications. Many positive estimates can share the same omitted variable or exclusion failure, and the different designs generally concern different populations. In this constant-effect simulation the true effects coincide, but their identification requirements do not. Defend the selected design's assumption, then report its uncertainty honestly. Use the matched_sensitivity output to name the largest observed choice; do not presume its identity before execution.

## Changes and decisions

- Replaced the initial loose grid with the declared 42-specification grid.
- Added prior earnings to adjustment and IV; allowed the RD local slopes to represent prior earnings.
- Removed the invalid IV/access specification because distance cannot be both an excluded instrument and an included control.
- Added office clustering to every fitted specification.
- Added the prior-earnings sample restriction while keeping the full and near-office samples.
- Scaled both RD estimation and bias-correction bandwidths together.
- Preserved failures as visible errors rather than silently dropping specifications.
- Replaced the unlabelled draft plot with a sorted plot annotating all choices and confidence intervals.
- Added matched one-choice comparisons to identify the largest sensitivity.
- Kept the revised response code unchanged when embedding it in the notebook; added only the execution calls and file exports around it.
- Retained the first reply in full, including the code I rejected; I did not execute that invalid draft.
- Revised the board interpretation after seeing wide clustered intervals; I did not change the simulated seed or tune it to force significance.

## Execution outcome

I executed the revised code on `df` with the shipped estimator module. It generated 42 estimates. The largest matched sensitivity was design (`method`), with a change of 7.077088 thousand dollars. The selected clustered robust RD estimate was 2.218356, with interval [-4.200787, 8.637498] in thousands of dollars. All three valid-design estimator recovery assertions passed. The notebook's final code cell prints the memo's numbers and their source cells.
