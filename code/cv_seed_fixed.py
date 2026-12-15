"""
JADS #1676 revision — LEAKAGE-SAFE + RATE-CALIBRATED confirmatory protocol.

Fixes the two main reviewer concerns relative to cv_seed_experiments.py:
  (1) LEAKAGE: standardisation, imputation AND self-supervised pretraining are now fit on
      the TRAINING fold only and applied to the held-out fold (the original fit the scaler
      and the SSL encoder on the full matrix, then CV'd only the classifier).
  (2) RATE-MATCHING: MAR/MNAR use a logistic driver with the bias calibrated by bisection
      so every mechanism reaches the SAME realised rate (the original MAR overshot and MNAR
      undershot). MCAR is exact by construction.

Model architectures, hyperparameters, datasets, seeds, folds, classifiers and the
supervised arms are identical to cv_seed_experiments.py (imported from it).
Outputs are written incrementally and are resumable.  Loop order is condition-outer so the
Standard-condition results across all datasets land first.
"""
import argparse, csv, importlib.util, time, warnings
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
# import the original module to reuse the EXACT model classes + loaders
spec = importlib.util.spec_from_file_location("cvseed", HERE / "cv_seed_experiments.py")
cv = importlib.util.module_from_spec(spec); spec.loader.exec_module(cv)

DEVICE = cv.DEVICE
SEEDS = [42, 123, 2024]
N_FOLDS = 5
CONDITIONS = [("Standard", None, 0.0), ("MNAR_30", "MNAR", 0.3),
              ("MCAR_30", "MCAR", 0.3), ("MAR_30", "MAR", 0.3)]
SSL_STD = ["VIME", "SCARF", "SubTab"]
SSL_MISS = ["SubTab"]
SAINT_SUP = cv.SAINT_SUP_DATASETS
OUTDIR = HERE / "results" / "cv_seed_leakagesafe"
CSV_COLS = ["dataset","domain","n_samples","n_features","n_classes","condition","arm","method",
            "seed","fold","classifier","acc","weighted_f1","realized_missing_pct",
            "pretrain_time_s","timestamp"]


# ---------------- rate-calibrated missingness (injected on full X, pre-split) ----------------
def _sigmoid(z): return 1.0 / (1.0 + np.exp(-z))

def _calibrate_bias(w, rate, a=2.0):
    lo, hi = -20.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if np.mean(_sigmoid(a * w + mid)) < rate: lo = mid
        else: hi = mid
    return (lo + hi) / 2

def induce_missing_calibrated(X, mech, rate, rng):
    """NaN-mask at a calibrated realised `rate` for every mechanism."""
    if mech is None or rate <= 0: return X.copy()
    n, d = X.shape
    Xm = X.copy()
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    M = np.zeros((n, d), dtype=bool)
    if mech == "MCAR":
        M = rng.random((n, d)) < rate
    elif mech == "MAR":                       # driver = next column's value
        for j in range(d):
            w = Z[:, (j + 1) % d]; b = _calibrate_bias(w, rate)
            M[:, j] = rng.random(n) < _sigmoid(2.0 * w + b)
    elif mech == "MNAR":                      # self-masking on own value
        for j in range(d):
            w = Z[:, j]; b = _calibrate_bias(w, rate)
            M[:, j] = rng.random(n) < _sigmoid(2.0 * w + b)
    Xm[M] = np.nan
    return Xm


# ---------------- per-fold SSL pretrain (TRAIN only) returning a transform ----------------
def pretrain_ssl_on_train(X_tr, method, latent_dim=32, subset_ratio=0.7, temperature=0.5,
                          lr=0.001, epochs=50):
    t0 = time.time(); input_dim = X_tr.shape[1]
    if method == "VIME": model = cv.VIMEEncoder(input_dim, latent_dim=latent_dim).to(DEVICE)
    elif method == "SCARF": model = cv.SCARFEncoder(input_dim, projection_dim=latent_dim).to(DEVICE)
    else: model = cv.SubTabEncoder(input_dim, latent_dim=latent_dim).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=lr); aug = cv.TabAug()
    bs = min(64, max(8, len(X_tr) // 10))
    tl = DataLoader(TensorDataset(torch.FloatTensor(X_tr).to(DEVICE)), batch_size=bs,
                    shuffle=True, drop_last=True)
    for _ in range(epochs):
        model.train()
        for (xb,) in tl:
            opt.zero_grad()
            if method == "VIME":
                Xm, mask = aug.mask(xb.cpu().numpy(), 0.15)
                Xm = torch.FloatTensor(Xm).to(DEVICE); mt = torch.FloatTensor(mask).to(DEVICE)
                _, mp, fp = model(Xm)
                loss = nn.BCELoss()(mp, mt) + nn.MSELoss()(fp * mt, xb * mt)
            elif method == "SCARF":
                Xc = torch.FloatTensor(aug.corrupt(xb.cpu().numpy(), 0.3)).to(DEVICE)
                _, z1 = model(xb); _, z2 = model(Xc)
                loss = cv.NTXentLoss(temperature)(z1, z2)
            else:
                X1, _ = aug.subset(xb.cpu().numpy(), subset_ratio)
                X2, _ = aug.subset(xb.cpu().numpy(), subset_ratio)
                z1, r1, p1 = model(torch.FloatTensor(X1).to(DEVICE))
                z2, r2, p2 = model(torch.FloatTensor(X2).to(DEVICE))
                loss = (nn.MSELoss()(r1, xb) + nn.MSELoss()(r2, xb)
                        + cv.NTXentLoss(temperature)(p1, p2) + 0.1 * nn.MSELoss()(z1, z2))
            loss.backward(); opt.step()
    model.eval()
    def transform(X):
        with torch.no_grad():
            xt = torch.FloatTensor(X).to(DEVICE)
            out = model(xt)[0]
        return out.cpu().numpy()
    return transform, time.time() - t0


# ---------------- resumable writer ----------------
class Writer:
    def __init__(self, path):
        self.path = Path(path); self.done = set()
        if self.path.exists():
            import pandas as pd
            try:
                for _, r in pd.read_csv(self.path).iterrows():
                    self.done.add((r['dataset'], r['condition'], r['arm'], r['method'],
                                   int(r['seed']), int(r['fold']), r['classifier']))
                print(f"[resume] {len(self.done)} rows present", flush=True)
            except Exception: pass
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, 'w', newline='') as f: csv.writer(f).writerow(CSV_COLS)
    def is_done(self, *k): return k in self.done
    def write(self, row):
        with open(self.path, 'a', newline='') as f:
            csv.writer(f).writerow([row.get(c, '') for c in CSV_COLS])
        self.done.add((row['dataset'], row['condition'], row['arm'], row['method'],
                       int(row['seed']), int(row['fold']), row['classifier']))


def impute_scale(train, test):
    """Fit median impute + standardise on TRAIN; apply to both."""
    med = np.nanmedian(np.where(train == 0, np.nan, train), axis=0)  # treat prior 0-fill tolerant
    med = np.nan_to_num(med, nan=0.0)
    def imp(A):
        B = A.copy(); idx = np.isnan(B)
        B[idx] = np.take(med, np.where(idx)[1]); return B
    tr, te = imp(train), imp(test)
    mu, sd = tr.mean(0), tr.std(0) + 1e-9
    return (tr - mu) / sd, (te - mu) / sd


def run(datasets, seeds, out, log):
    writer = Writer(out)
    # preload
    data = {nm: cv.load_dataset(nm) for nm in datasets}
    for cond_label, mech, rate in CONDITIONS:
        for nm in datasets:
            X, y, domain, n_classes = data[nm]
            meta = dict(dataset=nm, domain=domain, n_samples=X.shape[0],
                        n_features=X.shape[1], n_classes=n_classes)
            for seed in seeds:
                # inject missingness once per (dataset,seed,condition) on the raw matrix
                rng = np.random.default_rng(cv.derived_seed(seed, nm, cond_label, 'missing'))
                Xc = induce_missing_calibrated(X, mech, rate, rng)
                realized = float(np.isnan(Xc).mean() * 100)
                skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
                folds = list(skf.split(X, y))
                clf_names = ['RF', 'LR', 'GB']
                # ---- RAW arm (impute+scale on train only) ----
                if not all(writer.is_done(nm, cond_label, 'raw', 'raw', seed, f, c)
                           for f in range(N_FOLDS) for c in clf_names):
                    for f, (tr, te) in enumerate(folds):
                        Xtr, Xte = impute_scale(Xc[tr], Xc[te])
                        for cn, clf in cv.make_classifiers(seed).items():
                            if writer.is_done(nm, cond_label, 'raw', 'raw', seed, f, cn): continue
                            clf.fit(Xtr, y[tr]); p = clf.predict(Xte)
                            writer.write({**meta, 'condition': cond_label, 'arm': 'raw', 'method': 'raw',
                                          'seed': seed, 'fold': f, 'classifier': cn,
                                          'acc': accuracy_score(y[te], p),
                                          'weighted_f1': f1_score(y[te], p, average='weighted'),
                                          'realized_missing_pct': round(realized, 2),
                                          'pretrain_time_s': 0, 'timestamp': datetime.now().isoformat(timespec='seconds')})
                # ---- SSL arms (pretrain on train fold only) ----
                for method in (SSL_STD if mech is None else SSL_MISS):
                    if all(writer.is_done(nm, cond_label, 'ssl', method, seed, f, c)
                           for f in range(N_FOLDS) for c in clf_names): continue
                    for f, (tr, te) in enumerate(folds):
                        Xtr, Xte = impute_scale(Xc[tr], Xc[te])
                        cv.set_seed(cv.derived_seed(seed, nm, cond_label, method, f))
                        tfm, pt = pretrain_ssl_on_train(Xtr, method)
                        Ztr, Zte = tfm(Xtr), tfm(Xte)
                        for cn, clf in cv.make_classifiers(seed).items():
                            if writer.is_done(nm, cond_label, 'ssl', method, seed, f, cn): continue
                            clf.fit(Ztr, y[tr]); p = clf.predict(Zte)
                            writer.write({**meta, 'condition': cond_label, 'arm': 'ssl', 'method': method,
                                          'seed': seed, 'fold': f, 'classifier': cn,
                                          'acc': accuracy_score(y[te], p),
                                          'weighted_f1': f1_score(y[te], p, average='weighted'),
                                          'realized_missing_pct': round(realized, 2),
                                          'pretrain_time_s': round(pt, 1),
                                          'timestamp': datetime.now().isoformat(timespec='seconds')})
                    log(f"[{nm}] {cond_label} s{seed} {method} done")
                # ---- supervised MLP (Standard only, per fold) ----
                if mech is None and not all(writer.is_done(nm, cond_label, 'sup-mlp', 'MLP', seed, f, 'E2E')
                                            for f in range(N_FOLDS)):
                    for f, (tr, te) in enumerate(folds):
                        if writer.is_done(nm, cond_label, 'sup-mlp', 'MLP', seed, f, 'E2E'): continue
                        Xtr, Xte = impute_scale(Xc[tr], Xc[te])
                        cv.set_seed(cv.derived_seed(seed, nm, cond_label, 'sup-mlp', f))
                        m = cv.SupervisedMLP(Xtr.shape[1], n_classes).to(DEVICE)
                        cv.train_supervised_nn(m, Xtr, y[tr], epochs=50)
                        p = cv.predict_nn(m, Xte)
                        writer.write({**meta, 'condition': cond_label, 'arm': 'sup-mlp', 'method': 'MLP',
                                      'seed': seed, 'fold': f, 'classifier': 'E2E',
                                      'acc': accuracy_score(y[te], p),
                                      'weighted_f1': f1_score(y[te], p, average='weighted'),
                                      'realized_missing_pct': round(realized, 2), 'pretrain_time_s': 0,
                                      'timestamp': datetime.now().isoformat(timespec='seconds')})
                # ---- supervised SAINT (Standard + MNAR, representative subset, per fold) ----
                if (nm in SAINT_SUP and mech in (None, 'MNAR')
                        and not all(writer.is_done(nm, cond_label, 'sup-saint', 'SAINT', seed, f, 'E2E')
                                    for f in range(N_FOLDS))):
                    for f, (tr, te) in enumerate(folds):
                        if writer.is_done(nm, cond_label, 'sup-saint', 'SAINT', seed, f, 'E2E'): continue
                        Xtr, Xte = impute_scale(Xc[tr], Xc[te])
                        cv.set_seed(cv.derived_seed(seed, nm, cond_label, 'sup-saint', f))
                        m = cv.SupervisedSaint(Xtr.shape[1], n_classes).to(DEVICE)
                        cv.train_supervised_nn(m, Xtr, y[tr], epochs=10, batch_size=128)
                        p = cv.predict_nn(m, Xte, batch_size=1024)
                        writer.write({**meta, 'condition': cond_label, 'arm': 'sup-saint', 'method': 'SAINT',
                                      'seed': seed, 'fold': f, 'classifier': 'E2E',
                                      'acc': accuracy_score(y[te], p),
                                      'weighted_f1': f1_score(y[te], p, average='weighted'),
                                      'realized_missing_pct': round(realized, 2), 'pretrain_time_s': 0,
                                      'timestamp': datetime.now().isoformat(timespec='seconds')})
            log(f"=== {cond_label} / {nm} complete (realized ~{realized:.1f}%) ===")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default=','.join(cv.DATASET_CONFIGS))
    ap.add_argument('--seeds', default=','.join(map(str, SEEDS)))
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', default=str(OUTDIR / 'cv_seed_fixed.csv'))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    def log(m): print(f"{datetime.now().strftime('%H:%M:%S')} {m}", flush=True)
    seeds = [int(s) for s in a.seeds.split(',')]
    datasets = [d.strip() for d in a.datasets.split(',') if d.strip()]
    log(f"LEAKAGE-SAFE protocol: {N_FOLDS}-fold, seeds={seeds}, datasets={datasets}, device={DEVICE}")
    t0 = time.time()
    run(datasets, seeds, a.out, log)
    log(f"ALL DONE in {(time.time()-t0)/3600:.2f} h")


if __name__ == '__main__':
    main()
