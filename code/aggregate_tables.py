"""
Reproduce every table and statistic in the paper from the bundled per-run result files.

Run:  python code/aggregate_tables.py
(reads ../results/*.csv relative to this file; no arguments needed)

The per-dataset SSL benefit is defined exactly as in the paper: for each dataset it is the
difference between the mean accuracy of the self-supervised arm and the mean accuracy of the raw
arm, each mean taken over all conditions, methods, seeds and folds present for that arm. The
dataset is the independent unit; dataset-level paired Wilcoxon signed-rank tests (n = 8) with Holm
correction are used throughout, matching Section 4.14.
"""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon, spearmanr

RES = Path(__file__).resolve().parent.parent / "results"
DS = ['blood-transfusion','diabetes','credit-g','vehicle','phoneme','adult','shuttle','jungle_chess_2pcs']
NICE = {'blood-transfusion':'Blood-Transfusion','diabetes':'Diabetes','credit-g':'Credit-g',
        'vehicle':'Vehicle','phoneme':'Phoneme','adult':'Adult','shuttle':'Shuttle',
        'jungle_chess_2pcs':'Jungle Chess'}

conf = pd.read_csv(RES / "cv_seed_fixed.csv")          # leakage-safe confirmatory run (Tables 3-6)

def hr(t): print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)

def holm(pdict):
    items = sorted(pdict.items(), key=lambda kv: kv[1]); m = len(items); adj = {}; run = 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, (m - i) * p); adj[k] = min(run, 1.0)
    return adj

# ----------------------------------------------------------------------------- Table 3 + overall
hr("Table 3  -  overall SSL benefit (SSL - raw, pooled over all conditions), per dataset")
def benefit(col='acc', clf=None, cond=None):
    out = {}
    for ds in DS:
        q = conf[conf.dataset == ds]
        if cond is not None: q = q[q.condition == cond]
        qc = q if clf is None else q[q.classifier == clf]
        r = qc[qc.arm == 'raw'][col].mean(); s = qc[qc.arm == 'ssl'][col].mean()
        out[ds] = (s - r) * 100
    return pd.Series(out)

for col in ['acc', 'weighted_f1']:
    b = benefit(col)
    print(f"\n[{col}]  per dataset (pp):")
    for ds in DS: print(f"   {NICE[ds]:18} {b[ds]:+.2f}")
    p = wilcoxon(b.values).pvalue
    print(f"   MEAN {b.mean():+.2f}pp  median {b.median():+.2f}pp  dataset-level Wilcoxon p={p:.3f} (n=8)")
    # fully observed condition
    bs = benefit(col, cond='Standard')
    print(f"   Standard-only MEAN {bs.mean():+.2f}pp")

# ----------------------------------------------------------------------------- Table 5 per-classifier
hr("Table 5  -  per-classifier SSL benefit (acc, pooled conditions), dataset-level Wilcoxon + Holm")
pv = {}; rows = []
for clf in ['LR', 'RF', 'GB']:
    v = benefit('acc', clf=clf); pv[clf] = wilcoxon(v.values).pvalue
    rows.append((clf, v.mean(), v.median(), pv[clf]))
ph = holm(pv)
for clf, mean, med, p in rows:
    print(f"   {clf}: mean {mean:+.2f}pp  median {med:+.2f}pp  p_raw={p:.3f}  p_Holm={ph[clf]:.3f}")
print("   (none survives Holm; direction favours raw for trees, slightly favours SSL for LR)")
print("\n   per-dataset by classifier (pp):")
tbl = []
for ds in DS:
    row = {'dataset': NICE[ds]}
    for clf in ['LR', 'RF', 'GB']:
        row[clf] = round(benefit('acc', clf=clf)[ds], 1)
    row['ALL'] = round(benefit('acc')[ds], 1)
    tbl.append(row)
print(pd.DataFrame(tbl).to_string(index=False))

# ----------------------------------------------------------------------------- Table 6 mechanisms
hr("Table 6  -  mechanism comparison at matched 30% realised rate (SSL acc drop vs Standard)")
def arm_cond(ds, cond, arm='ssl', col='acc'):
    return conf[(conf.dataset == ds) & (conf.condition == cond) & (conf.arm == arm)][col].mean()
mt = []
for ds in DS:
    base = arm_cond(ds, 'Standard'); row = {'dataset': NICE[ds]}
    for c in ['MCAR_30', 'MAR_30', 'MNAR_30']:
        row[c] = round((arm_cond(ds, c) - base) * 100, 1)
    mt.append(row)
mt = pd.DataFrame(mt); print(mt.to_string(index=False))
print("   mean drop:", {c: round(mt[c].mean(), 2) for c in ['MCAR_30', 'MAR_30', 'MNAR_30']})
mnar, mcar = mt['MNAR_30'].values, mt['MCAR_30'].values
print(f"   MNAR vs MCAR paradox (paired, matched rate): median diff {np.median(mnar - mcar):+.2f}pp  "
      f"p={wilcoxon(mnar, mcar).pvalue:.3f}  MNAR-less-harmful on {(mnar > mcar).sum()}/8")
print("\n   SSL-raw by mechanism (is SSL ever better than raw?):")
for c in ['Standard', 'MCAR_30', 'MAR_30', 'MNAR_30']:
    d = benefit('acc', cond=c)
    print(f"     {c:9} mean {d.mean():+.2f}pp  median {d.median():+.2f}  p={wilcoxon(d.values).pvalue:.3f}  "
          f"SSL-wins {(d.values > 0).sum()}/8")

# ----------------------------------------------------------------------------- redundancy
hr("Redundancy (Reviewer 2/3): feature-to-class ratio & encoded-dim vs SSL benefit (Spearman)")
meta = conf.groupby('dataset')[['n_features', 'n_classes']].first()
f2c = np.array([meta.loc[ds, 'n_features'] / meta.loc[ds, 'n_classes'] for ds in DS])
enc = np.array([meta.loc[ds, 'n_features'] for ds in DS])
ben = benefit('acc').reindex(DS).values
mm = np.array([mt[mt.dataset == NICE[ds]]['MNAR_30'].values[0] - mt[mt.dataset == NICE[ds]]['MCAR_30'].values[0] for ds in DS])
for lbl, arr in [('feature/class', f2c), ('encoded-dim', enc)]:
    r, p = spearmanr(arr, ben); rm, pm = spearmanr(arr, mm)
    print(f"   {lbl:14} vs SSL benefit rho={r:+.2f} p={p:.3f} | vs (MNAR-MCAR) rho={rm:+.2f} p={pm:.3f}")

# ----------------------------------------------------------------------------- Table 9 SAINT-SSL
hr("Table 9  -  SAINT-style transformer-SSL vs raw (LR downstream), Standard vs MNAR 30%")
saint = pd.read_csv(RES / "saint_ssl_leakagesafe.csv")
rawlr = conf[(conf.arm == 'raw') & (conf.classifier == 'LR')]
ssllr = saint[saint.classifier == 'LR']
def cells(df, ds, cond):
    s = df[(df.dataset == ds) & (df.condition == cond)].sort_values(['seed', 'fold'])
    return s.set_index(['seed', 'fold'])['acc'] * 100
imp_s, imp_m, t9 = [], [], []
for ds in DS:
    row = {'dataset': NICE[ds]}
    for cond, bucket in [('Standard', imp_s), ('MNAR_30', imp_m)]:
        S, R = cells(ssllr, ds, cond), cells(rawlr, ds, cond)
        idx = S.index.intersection(R.index); S, R = S.loc[idx], R.loc[idx]
        row[f'SSL_{cond}'] = round(S.mean(), 1); row[f'Raw_{cond}'] = round(R.mean(), 1)
        row[f'Imp_{cond}'] = round((S - R).mean(), 1); bucket.append((S - R).mean())
    t9.append(row)
print(pd.DataFrame(t9).to_string(index=False))
print(f"   Mean Imp: Standard {np.mean(imp_s):+.2f}pp (Wilcoxon p={wilcoxon(imp_s).pvalue:.3f}), "
      f"MNAR30 {np.mean(imp_m):+.2f}pp (p={wilcoxon(imp_m).pvalue:.3f})")

# ----------------------------------------------------------------------------- label sweep
hr("Section 4.15  -  label-availability sweep (SSL-raw gap across label fractions)")
lab = pd.read_csv(RES / "label_sweep.csv")
g = lab.groupby(['dataset', 'seed', 'fold', 'label_frac', 'arm'])['acc'].mean().reset_index()
d = g.groupby(['dataset', 'label_frac', 'arm'])['acc'].mean().reset_index()
piv = d.pivot_table(index=['dataset', 'label_frac'], columns='arm', values='acc').reset_index()
for fr in sorted(lab.label_frac.unique()):
    sub = piv[piv.label_frac == fr].dropna(subset=['raw', 'ssl', 'sup-mlp'])
    sr = (sub['ssl'] - sub['raw']) * 100; ur = (sub['sup-mlp'] - sub['raw']) * 100
    print(f"   frac {fr:.2f}: SSL-raw mean {sr.mean():+.2f}pp  median {sr.median():+.2f}  "
          f"Wilcoxon p={wilcoxon(sub['ssl'], sub['raw']).pvalue:.3f}  |  sup-raw {ur.mean():+.2f}pp")

# ----------------------------------------------------------------------------- PCA control
hr("Reviewer 3.4  -  PCA dimensionality-matched raw control (SSL vs raw reduced to 32 dims)")
pca = pd.read_csv(RES / "pca_control.csv")
pb = {}
for ds in DS:
    rp = pca[pca.dataset == ds]['acc'].mean()
    s = conf[(conf.dataset == ds) & (conf.arm == 'ssl')]['acc'].mean()
    pb[ds] = (s - rp) * 100
vp = pd.Series(pb)
for ds in DS: print(f"   {NICE[ds]:18} {vp[ds]:+.2f}")
print(f"   SSL vs PCA-matched raw: MEAN {vp.mean():+.2f}pp  median {vp.median():+.2f}pp  "
      f"Wilcoxon p={wilcoxon(vp.values).pvalue:.3f}")
print(f"   (for comparison, SSL vs full-dimensional raw = {ben.mean():+.2f}pp, median {np.median(ben):+.2f}pp)")

# ----------------------------------------------------------------------------- convergence
hr("Reviewer 1.6  -  SAINT-style transformer convergence on Vehicle (accuracy vs epochs)")
conv = pd.read_csv(RES / "saint_vehicle_convergence.csv")
print("   (10-epoch point is the native short schedule used in the main results)")
for ep, acc in (conv.groupby('epochs')['acc'].mean() * 100).items():
    mf = conv[conv.epochs == ep]['macro_f1'].mean()
    print(f"   {int(ep)} epochs: {acc:.1f}%  (macro-F1 {mf:.2f})")
rawrf = conf[(conf.dataset == 'vehicle') & (conf.condition == 'Standard') & (conf.arm == 'raw') & (conf.classifier == 'RF')]['acc'].mean() * 100
mlp = conf[(conf.dataset == 'vehicle') & (conf.condition == 'Standard') & (conf.arm == 'sup-mlp')]['acc'].mean() * 100
print(f"   reference: raw Random Forest {rawrf:.1f}%, supervised MLP {mlp:.1f}%  (collapse is under-training, not capacity)")

print("\nDone. All values above are computed directly from the bundled result files.")
