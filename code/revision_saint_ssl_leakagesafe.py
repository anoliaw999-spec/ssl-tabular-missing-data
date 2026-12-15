"""
JADS #1676 revision — LEAKAGE-SAFE SAINT-style TRANSFORMER-SSL arm (Table 9).

The confirmatory re-run (cv_seed_fixed.py) covered only the three MLP-based SSL
methods (VIME/SCARF/SubTab). Manuscript Table 9 is the SAINT-style transformer-SSL
arm, which that run did NOT include, so Table 9 was reverted to its original
(pre-correction) values pending this re-run.

This script reuses the EXACT confirmatory data pipeline from cv_seed_fixed.py
(same datasets, conditions, seeds, folds, per-fold median-impute + z-scale fit on
the training fold only, and the bisection-calibrated missingness) and plugs in the
SAINT transformer encoder (NT-Xent contrastive pretraining, dim=16/depth=1/heads=2)
pretrained on the TRAINING fold only, then evaluated with the same RF/LR/GB
downstream classifiers. Table 9 reports the LR cell.

Pretraining budget is matched to the MLP-SSL arm (50 epochs) so the transformer is
not disadvantaged by under-training (cf. Reviewer 1 Concern 6).

Resumable; incremental CSV writes. Output: results/revision_extra/saint_ssl_leakagesafe.csv
"""
import argparse, csv, importlib.util, time, warnings
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent

def _load(mod_name, fname):
    spec = importlib.util.spec_from_file_location(mod_name, HERE / fname)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m

# Reuse the confirmatory data pipeline (induce_missing_calibrated, impute_scale, cv module).
cvf = _load("cvfixed", "cv_seed_fixed.py")
cv = cvf.cv
DEVICE = cv.DEVICE


# ---------------- SAINT-style transformer-SSL architecture ----------------
# Inlined verbatim from run_saint_ssl.py (that module has F:\ import-time side effects).
class TokenEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(1, 100), nn.ReLU(), nn.Linear(100, dim))
    def forward(self, x):
        B, N = x.shape
        D = self.mlp[-1].out_features
        return self.mlp(x.reshape(B * N, 1)).reshape(B, N, D)

class MultiHeadAttention(nn.Module):
    def __init__(self, dim, heads=4, dropout=0.0):
        super().__init__()
        self.heads = heads
        self.dh = dh = max(8, dim // heads)
        inner = dh * heads
        self.scale = dh ** -0.5
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_out = nn.Linear(inner, dim)
        self.drop = nn.Dropout(dropout)
    def forward(self, x):
        B, L, _ = x.shape
        h = self.heads
        q, k, v = self.to_qkv(x).chunk(3, -1)
        q = q.view(B, L, h, -1).transpose(1, 2)
        k = k.view(B, L, h, -1).transpose(1, 2)
        v = v.view(B, L, h, -1).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop.p if self.training else 0.0)
        out = out.transpose(1, 2).reshape(B, L, -1)
        return self.to_out(out)

class GEGLU(nn.Module):
    def forward(self, x):
        x, gates = x.chunk(2, dim=-1)
        return x * F.gelu(gates)

class FeedForward(nn.Module):
    def __init__(self, dim, mult=4, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, dim * mult * 2), GEGLU(),
                                 nn.Dropout(dropout), nn.Linear(dim * mult, dim))
    def forward(self, x):
        return self.net(x)

class TransformerLayer(nn.Module):
    def __init__(self, dim, heads, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(dim, heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = FeedForward(dim, dropout=dropout)
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x

class SaintSSLEncoder(nn.Module):
    def __init__(self, n_features, dim=16, depth=1, heads=2):
        super().__init__()
        self.dim = dim; self.n_features = n_features
        self.embedder = TokenEmbedding(dim)
        self.pos_enc = nn.Embedding(n_features + 1, dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.blocks = nn.Sequential(*[TransformerLayer(dim, heads, dropout=0.1) for _ in range(depth)])
        self.projection = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
    def forward(self, x, return_projection=False):
        B = x.shape[0]
        tokens = self.embedder(x) + self.pos_enc(
            torch.arange(self.n_features, device=x.device).unsqueeze(0))
        cls = self.cls_token.expand(B, -1, -1) + self.pos_enc(
            torch.tensor([[self.n_features]], device=x.device))
        h = self.blocks(torch.cat([cls, tokens], dim=1))
        out = h[:, 0]
        if return_projection:
            return out, self.projection(out)
        return out

class NTXentLoss(nn.Module):
    def __init__(self, temperature=0.7):
        super().__init__()
        self.temp = temperature; self.crit = nn.CrossEntropyLoss()
    def forward(self, a, b):
        a, b = F.normalize(a, dim=1), F.normalize(b, dim=1)
        logits = a @ b.T / self.temp
        tgt = torch.arange(logits.size(0), device=logits.device)
        return (self.crit(logits, tgt) + self.crit(logits.T, tgt)) / 2

def corrupt_features(data, ratio=0.3):
    c = data.copy(); ns, nf = data.shape
    for i in range(ns):
        nj = max(1, int(nf * ratio))
        idx = np.random.choice(nf, nj, replace=False)
        c[i, idx] = data[np.random.randint(ns, size=nj), idx]
    return c

SEEDS = [42, 123, 2024]
N_FOLDS = 5
CONDITIONS = cvf.CONDITIONS                       # Standard / MNAR_30 / MCAR_30 / MAR_30
EPOCHS = 50
PRETRAIN_CAP = 5000   # cap transformer pretraining rows per fold for CPU tractability on large datasets;
                      # only triggers when a training fold exceeds this (adult, shuttle, jungle_chess).
                      # Downstream classifiers always train on the FULL labelled fold.
CLF_NAMES = ['RF', 'LR', 'GB']
OUTDIR = HERE / "results" / "revision_extra"
CSV_COLS = ["dataset","domain","n_samples","n_features","n_classes","condition","arm","method",
            "seed","fold","classifier","acc","weighted_f1","realized_missing_pct",
            "pretrain_time_s","timestamp"]


def pretrain_saint_on_train(X_tr, epochs=EPOCHS, dim=16, depth=1, heads=2, lr=1e-3, batch_size=128):
    """SAINT transformer encoder, NT-Xent contrastive pretraining on TRAIN fold only.
    Returns (transform, seconds). transform(X) -> [CLS] embedding (dim-D)."""
    t0 = time.time()
    nf = X_tr.shape[1]
    model = SaintSSLEncoder(nf, dim=dim, depth=depth, heads=heads).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=lr)
    criterion = NTXentLoss()
    bs = min(batch_size, len(X_tr))
    loader = DataLoader(TensorDataset(torch.FloatTensor(X_tr).to(DEVICE)),
                        batch_size=bs, shuffle=True, drop_last=True)
    if len(loader) == 0:  # tiny fold: fall back to a batch covering all rows
        loader = DataLoader(TensorDataset(torch.FloatTensor(X_tr).to(DEVICE)),
                            batch_size=len(X_tr), shuffle=True, drop_last=False)
    for _ in range(epochs):
        model.train()
        for (xb,) in loader:
            xc = torch.FloatTensor(corrupt_features(xb.cpu().numpy(), 0.3)).to(DEVICE)
            opt.zero_grad()
            _, z1 = model(xb, return_projection=True)
            _, z2 = model(xc, return_projection=True)
            loss = criterion(z1, z2)
            loss.backward(); opt.step()
    model.eval()
    def transform(X):
        with torch.no_grad():
            out = model(torch.FloatTensor(X).to(DEVICE))
        return out.cpu().numpy()
    return transform, time.time() - t0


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


def run(datasets, seeds, out, log):
    writer = Writer(out)
    data = {nm: cv.load_dataset(nm) for nm in datasets}
    for cond_label, mech, rate in CONDITIONS:
        for nm in datasets:
            X, y, domain, n_classes = data[nm]
            meta = dict(dataset=nm, domain=domain, n_samples=X.shape[0],
                        n_features=X.shape[1], n_classes=n_classes)
            for seed in seeds:
                rng = np.random.default_rng(cv.derived_seed(seed, nm, cond_label, 'missing'))
                Xc = cvf.induce_missing_calibrated(X, mech, rate, rng)
                realized = float(np.isnan(Xc).mean() * 100)
                skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
                folds = list(skf.split(X, y))
                if all(writer.is_done(nm, cond_label, 'ssl-saint', 'SAINT', seed, f, c)
                       for f in range(N_FOLDS) for c in CLF_NAMES):
                    continue
                for f, (tr, te) in enumerate(folds):
                    if all(writer.is_done(nm, cond_label, 'ssl-saint', 'SAINT', seed, f, c)
                           for c in CLF_NAMES):
                        continue
                    Xtr, Xte = cvf.impute_scale(Xc[tr], Xc[te])
                    cv.set_seed(cv.derived_seed(seed, nm, cond_label, 'SAINT', f))
                    # cap pretraining rows (encoder only); downstream still uses full Xtr/Xte
                    if Xtr.shape[0] > PRETRAIN_CAP:
                        sub_rng = np.random.default_rng(cv.derived_seed(seed, nm, cond_label, 'SAINT_sub', f))
                        sub = sub_rng.choice(Xtr.shape[0], PRETRAIN_CAP, replace=False)
                        Xpre = Xtr[sub]
                    else:
                        Xpre = Xtr
                    tfm, pt = pretrain_saint_on_train(Xpre)
                    Ztr, Zte = tfm(Xtr), tfm(Xte)
                    for cn, clf in cv.make_classifiers(seed).items():
                        if writer.is_done(nm, cond_label, 'ssl-saint', 'SAINT', seed, f, cn): continue
                        clf.fit(Ztr, y[tr]); p = clf.predict(Zte)
                        writer.write({**meta, 'condition': cond_label, 'arm': 'ssl-saint', 'method': 'SAINT',
                                      'seed': seed, 'fold': f, 'classifier': cn,
                                      'acc': accuracy_score(y[te], p),
                                      'weighted_f1': f1_score(y[te], p, average='weighted'),
                                      'realized_missing_pct': round(realized, 2),
                                      'pretrain_time_s': round(pt, 1),
                                      'timestamp': datetime.now().isoformat(timespec='seconds')})
                    log(f"[saint] {nm} {cond_label} s{seed} f{f} done (pt={pt:.0f}s)")
            log(f"=== {cond_label} / {nm} complete (realized ~{realized:.1f}%) ===")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default=','.join(cv.DATASET_CONFIGS))
    ap.add_argument('--seeds', default=','.join(map(str, SEEDS)))
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', default=str(OUTDIR / 'saint_ssl_leakagesafe.csv'))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    def log(m): print(f"{datetime.now().strftime('%H:%M:%S')} {m}", flush=True)
    seeds = [int(s) for s in a.seeds.split(',')]
    datasets = [d.strip() for d in a.datasets.split(',') if d.strip()]
    log(f"SAINT-SSL leakage-safe: {N_FOLDS}-fold, {EPOCHS}ep, seeds={seeds}, datasets={datasets}, device={DEVICE}")
    t0 = time.time()
    run(datasets, seeds, a.out, log)
    log(f"SAINT-SSL ALL DONE in {(time.time()-t0)/3600:.2f} h")


if __name__ == '__main__':
    main()
