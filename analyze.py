"""Paired comparisons across seeds (same split per seed) + summary tables for the report."""
import sys, json
import numpy as np, pandas as pd
from scipy import stats

def paired(df, a, b, metric):
    pa = df[df['head']==a].set_index('seed')[metric]; pb = df[df['head']==b].set_index('seed')[metric]
    d = (pa - pb).dropna()
    t = stats.ttest_rel(pa.loc[d.index], pb.loc[d.index])
    try: w = stats.wilcoxon(d).pvalue
    except ValueError: w = float('nan')
    ci = stats.t.interval(0.95, len(d)-1, loc=d.mean(), scale=stats.sem(d)) if d.std() > 0 else (d.mean(), d.mean())
    return dict(a=a, b=b, metric=metric, n=len(d), mean_diff=d.mean(), ci_lo=ci[0], ci_hi=ci[1], p_ttest=t.pvalue, p_wilcoxon=w)

if __name__ == '__main__':
    fn = sys.argv[1]
    df = pd.read_csv(fn)
    rows = []
    for b in ['vqc_noent','mlp_matched','none','logreg','svm_rbf']:
        if b in set(df['head']):
            for m in ['acc','auc']:
                rows.append(paired(df, 'vqc', b, m))
    out = pd.DataFrame(rows)
    print(out.round(4).to_string(index=False))
    out.to_csv(fn.replace('.csv','_paired.csv'), index=False)
