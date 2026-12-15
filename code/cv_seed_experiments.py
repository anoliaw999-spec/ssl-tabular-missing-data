"""
CV + Multi-Seed Experiment Runner (journal revision protocol)
=============================================================
Implements the reviewer-requested evaluation protocol:

1. Stratified 5-fold cross-validation (replaces single 80/20 split)
2. Three random seeds (42, 123, 2024); every stochastic component
   (missingness draw, SSL initialisation, CV shuffling, classifiers)
   is re-seeded per run
3. Supervised deep baselines as a third comparison arm:
   - End-to-end supervised MLP (same encoder capacity as the SSL
     encoders) on all 8 datasets
   - End-to-end supervised SAINT-style transformer on a representative
     subset (adult, credit-g, vehicle, shuttle)

Design mirrors the original benchmark (comprehensive_runner.py):
- SSL pretraining is unsupervised and label-free; it is performed once
  per (dataset, condition, seed) on the full standardised matrix, then
  downstream classifiers are evaluated with stratified 5-fold CV on the
  extracted representations (raw features use identical folds).
- Conditions: Standard (0%), MCAR 30%, MAR 30%, MNAR 30%.
  Under Standard all three SSL methods run (method comparison);
  under the missing-data conditions SubTab runs (as in the original
  RQ1 design).
- Supervised arms are trained per fold (they consume labels).

Results are appended incrementally to cv_seed_results.csv (resumable).
"""

import argparse
import csv
import hashlib
import os
import sys
import time
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

warnings.filterwarnings('ignore')

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Directory holding the public TabZilla CSVs (adult.csv, vehicle.csv, ...).
# Download them from the TabZilla suite (UCI / OpenML) and point TABZILLA_DIR at that folder,
# e.g.  export TABZILLA_DIR=/path/to/tabzilla_datasets
# Defaults to ./tabzilla_datasets next to the repository root.
import os
TABZILLA_DIR = Path(os.environ.get(
    "TABZILLA_DIR", Path(__file__).resolve().parent.parent / "tabzilla_datasets"))
OUTPUT_DIR = Path(__file__).parent / "results" / "cv_seed"

DATASET_CONFIGS = {
    "blood-transfusion": {"domain": "healthcare",     "file": TABZILLA_DIR / "blood-transfusion.csv"},
    "diabetes":          {"domain": "healthcare",     "file": TABZILLA_DIR / "diabetes.csv"},
    "vehicle":           {"domain": "transportation", "file": TABZILLA_DIR / "vehicle.csv"},
    "credit-g":          {"domain": "finance",        "file": TABZILLA_DIR / "credit-g.csv"},
    "phoneme":           {"domain": "speech",         "file": TABZILLA_DIR / "phoneme.csv"},
    "adult":             {"domain": "demographics",   "file": TABZILLA_DIR / "adult.csv"},
    "shuttle":           {"domain": "space",          "file": TABZILLA_DIR / "shuttle.csv"},
    "jungle_chess_2pcs": {"domain": "game",           "file": TABZILLA_DIR / "jungle_chess_2pcs.csv"},
}

SEEDS = [42, 123, 2024]
N_FOLDS = 5
CONDITIONS = [
    ("Standard", None, 0.0),
    ("MCAR_30", "MCAR", 0.3),
    ("MAR_30", "MAR", 0.3),
    ("MNAR_30", "MNAR", 0.3),
]
SSL_METHODS_STANDARD = ["VIME", "SCARF", "SubTab"]
SSL_METHODS_MISSING = ["SubTab"]
SAINT_SUP_DATASETS = ["adult", "credit-g", "vehicle", "shuttle"]

CSV_COLUMNS = [
    "dataset", "domain", "n_samples", "n_features", "n_classes",
    "condition", "arm", "method", "seed", "fold", "classifier",
    "acc", "f1", "fit_time_s", "pretrain_time_s", "final_loss",
    "n_model_params", "timestamp",
]


# ============================================================================
# Models (identical architectures to comprehensive_runner.py / run_saint_ssl.py)
# ============================================================================

class VIMEEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dims=[128, 64], latent_dim=32):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(0.1)]
            prev = h
        self.encoder = nn.Sequential(*layers, nn.Linear(prev, latent_dim))
        self.mask_est = nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.ReLU(),
                                      nn.Linear(latent_dim, input_dim), nn.Sigmoid())
        dec = []
        prev = latent_dim
        for h in reversed(hidden_dims):
            dec += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(0.1)]
            prev = h
        self.feat_est = nn.Sequential(*dec, nn.Linear(prev, input_dim))

    def forward(self, x):
        z = self.encoder(x)
        return z, self.mask_est(z), self.feat_est(z)


class SCARFEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dims=[128, 64], projection_dim=32):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(0.1)]
            prev = h
        self.encoder = nn.Sequential(*layers)
        self.projection = nn.Sequential(nn.Linear(prev, projection_dim), nn.ReLU(),
                                        nn.Linear(projection_dim, projection_dim))

    def forward(self, x):
        h = self.encoder(x)
        return h, self.projection(h)


class SubTabEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dims=[128, 64], latent_dim=32):
        super().__init__()
        enc = []
        prev = input_dim
        for h in hidden_dims:
            enc += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(0.1)]
            prev = h
        self.encoder = nn.Sequential(*enc, nn.Linear(prev, latent_dim))
        dec = []
        prev = latent_dim
        for h in reversed(hidden_dims):
            dec += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(0.1)]
            prev = h
        self.decoder = nn.Sequential(*dec, nn.Linear(prev, input_dim))
        self.projection = nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.ReLU(),
                                        nn.Linear(latent_dim, latent_dim))

    def forward(self, x):
        z = self.encoder(x)
        return z, self.decoder(z), self.projection(z)


class NTXentLoss(nn.Module):
    def __init__(self, temperature=0.5):
        super().__init__()
        self.temp = temperature

    def forward(self, z_i, z_j):
        bs = z_i.shape[0]
        z_i = nn.functional.normalize(z_i, dim=1)
        z_j = nn.functional.normalize(z_j, dim=1)
        reps = torch.cat([z_i, z_j], dim=0)
        sim = torch.mm(reps, reps.T)
        mask = torch.eye(2 * bs, dtype=torch.bool, device=z_i.device)
        sim = sim[~mask].view(2 * bs, -1)
        pos = torch.cat([torch.diag(torch.mm(z_i, z_j.T)),
                         torch.diag(torch.mm(z_j, z_i.T))], dim=0)
        return -torch.log(torch.exp(pos / self.temp) /
                          torch.sum(torch.exp(sim / self.temp), dim=1)).mean()


class SupervisedMLP(nn.Module):
    """End-to-end supervised MLP with the same encoder capacity as the SSL encoders."""
    def __init__(self, input_dim, n_classes, hidden_dims=[128, 64], latent_dim=32):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(0.1)]
            prev = h
        self.encoder = nn.Sequential(*layers, nn.Linear(prev, latent_dim))
        self.head = nn.Linear(latent_dim, n_classes)

    def forward(self, x):
        return self.head(torch.relu(self.encoder(x)))


# --- SAINT-style transformer (from run_saint_ssl.py) ---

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
        dh = max(8, dim // heads)
        inner = dh * heads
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
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.drop.p if self.training else 0.0)
        out = out.transpose(1, 2).reshape(B, L, -1)
        return self.to_out(out)


class GEGLU(nn.Module):
    def forward(self, x):
        x, gates = x.chunk(2, dim=-1)
        return x * F.gelu(gates)


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * mult * 2), GEGLU(), nn.Dropout(dropout),
            nn.Linear(dim * mult, dim))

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


class SupervisedSaint(nn.Module):
    """SAINT-style transformer with a classification head on the [CLS] token."""
    def __init__(self, n_features, n_classes, dim=16, depth=1, heads=2):
        super().__init__()
        self.dim = dim
        self.n_features = n_features
        self.embedder = TokenEmbedding(dim)
        self.pos_enc = nn.Embedding(n_features + 1, dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.blocks = nn.Sequential(*[
            TransformerLayer(dim, heads, dropout=0.1) for _ in range(depth)])
        self.head = nn.Linear(dim, n_classes)

    def forward(self, x):
        B = x.shape[0]
        tokens = self.embedder(x) + self.pos_enc(
            torch.arange(self.n_features, device=x.device).unsqueeze(0))
        cls = self.cls_token.expand(B, -1, -1) + self.pos_enc(
            torch.tensor([[self.n_features]], device=x.device))
        h = self.blocks(torch.cat([cls, tokens], dim=1))
        return self.head(h[:, 0])


# ============================================================================
# Data utilities (identical to comprehensive_runner.py)
# ============================================================================

class TabAug:
    @staticmethod
    def mask(data, ratio=0.15):
        m = data.copy()
        mask = np.random.rand(*data.shape) < ratio
        m[mask] = 0
        return m, mask

    @staticmethod
    def corrupt(data, ratio=0.3):
        c = data.copy()
        ns, nf = data.shape
        for i in range(ns):
            idx = np.random.choice(nf, int(nf * ratio), replace=False)
            for j in idx:
                c[i, j] = data[np.random.randint(ns), j]
        return c

    @staticmethod
    def subset(data, ratio=0.7):
        nf = data.shape[1]
        idx = np.random.choice(nf, int(nf * ratio), replace=False)
        s = np.zeros_like(data)
        s[:, idx] = data[:, idx]
        return s, idx


def induce_missing(data, mech='MCAR', rate=0.1):
    d = data.copy()
    ns, nf = data.shape
    if mech == 'MCAR':
        d[np.random.rand(*data.shape) < rate] = np.nan
    elif mech == 'MAR':
        rank = np.argsort(np.argsort(data[:, 0]))
        prob = rank / ns
        for c in range(1, nf):
            d[np.random.rand(ns) < (prob * rate * nf), c] = np.nan
    elif mech == 'MNAR':
        for c in range(nf):
            thresh = np.percentile(data[:, c], 100 * (1 - rate))
            d[data[:, c] > thresh, c] = np.nan
    return d


def load_dataset(name):
    cfg = DATASET_CONFIGS[name]
    fp = cfg["file"]
    if not fp.exists():
        raise FileNotFoundError(f"{fp} not found")
    data = pd.read_csv(fp)
    label_col = None
    for col in data.columns:
        if col.lower() in ['target', 'label', 'class', 'y']:
            label_col = col
            break
    if label_col is None:
        raise ValueError(f"No label column in {name}: {list(data.columns)}")
    y = LabelEncoder().fit_transform(data[label_col].values)
    X_df = data.drop(columns=[label_col])
    num_cols = X_df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_df.select_dtypes(exclude=[np.number]).columns.tolist()
    X_parts = []
    if num_cols:
        X_parts.append(X_df[num_cols].fillna(X_df[num_cols].mean()).values)
    if cat_cols:
        enc = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        X_parts.append(enc.fit_transform(X_df[cat_cols].fillna("missing")))
    X = np.hstack(X_parts) if len(X_parts) > 1 else X_parts[0]
    X = np.nan_to_num(X, 0.0)
    return X.astype(np.float64), y, cfg["domain"], len(np.unique(y))


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def derived_seed(base_seed, *labels):
    """Deterministic per-cell seed derived from the base seed and cell labels."""
    key = "|".join(str(x) for x in labels)
    h = int(hashlib.md5(key.encode()).hexdigest()[:6], 16)
    return (base_seed * 100003 + h) % (2 ** 31 - 1)


# ============================================================================
# SSL pretraining (identical protocol to comprehensive_runner.py)
# ============================================================================

def train_ssl(X, method, latent_dim=32, subset_ratio=0.7, temperature=0.5,
              lr=0.001, epochs=50):
    t0 = time.time()
    input_dim = X.shape[1]
    if method == 'VIME':
        model = VIMEEncoder(input_dim, latent_dim=latent_dim).to(DEVICE)
    elif method == 'SCARF':
        model = SCARFEncoder(input_dim, projection_dim=latent_dim).to(DEVICE)
    else:
        model = SubTabEncoder(input_dim, latent_dim=latent_dim).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters())
    opt = optim.Adam(model.parameters(), lr=lr)
    aug = TabAug()
    batch_size = min(64, max(8, len(X) // 10))
    tl = DataLoader(TensorDataset(torch.FloatTensor(X).to(DEVICE)),
                    batch_size=batch_size, shuffle=True, drop_last=True)
    final_loss = 0.0
    for ep in range(epochs):
        model.train()
        epoch_loss, n_batches = 0.0, 0
        for batch in tl:
            X_batch = batch[0]
            opt.zero_grad()
            if method == 'VIME':
                Xm, mask = aug.mask(X_batch.cpu().numpy(), 0.15)
                Xm = torch.FloatTensor(Xm).to(DEVICE)
                mt = torch.FloatTensor(mask).to(DEVICE)
                _, mp, fp = model(Xm)
                loss = nn.BCELoss()(mp, mt) + nn.MSELoss()(fp * mt, X_batch * mt)
            elif method == 'SCARF':
                Xc = torch.FloatTensor(aug.corrupt(X_batch.cpu().numpy(), 0.3)).to(DEVICE)
                _, z1 = model(X_batch)
                _, z2 = model(Xc)
                loss = NTXentLoss(temperature)(z1, z2)
            else:
                X1, _ = aug.subset(X_batch.cpu().numpy(), subset_ratio)
                X2, _ = aug.subset(X_batch.cpu().numpy(), subset_ratio)
                z1, r1, p1 = model(torch.FloatTensor(X1).to(DEVICE))
                z2, r2, p2 = model(torch.FloatTensor(X2).to(DEVICE))
                loss = (nn.MSELoss()(r1, X_batch) + nn.MSELoss()(r2, X_batch) +
                        NTXentLoss(temperature)(p1, p2) +
                        0.1 * nn.MSELoss()(z1, z2))
            loss.backward()
            opt.step()
            epoch_loss += loss.item()
            n_batches += 1
        final_loss = epoch_loss / max(n_batches, 1)

    model.eval()
    with torch.no_grad():
        X_tensor = torch.FloatTensor(X).to(DEVICE)
        if method == 'VIME':
            feats, _, _ = model(X_tensor)
        elif method == 'SCARF':
            feats, _ = model(X_tensor)
        else:
            feats, _, _ = model(X_tensor)
    return feats.cpu().numpy(), time.time() - t0, final_loss, n_params


# ============================================================================
# Supervised deep arms (trained per fold)
# ============================================================================

def train_supervised_nn(model, X_tr, y_tr, epochs, lr=0.001, batch_size=None):
    if batch_size is None:
        batch_size = min(64, max(8, len(X_tr) // 10))
    opt = optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    ds = TensorDataset(torch.FloatTensor(X_tr).to(DEVICE),
                       torch.LongTensor(y_tr).to(DEVICE))
    tl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True)
    final_loss = 0.0
    for ep in range(epochs):
        model.train()
        epoch_loss, nb = 0.0, 0
        for xb, yb in tl:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            epoch_loss += loss.item()
            nb += 1
        final_loss = epoch_loss / max(nb, 1)
    return final_loss


def predict_nn(model, X, batch_size=4096):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            logits = model(torch.FloatTensor(X[i:i + batch_size]).to(DEVICE))
            preds.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(preds)


# ============================================================================
# Result writer with resume support
# ============================================================================

class ResultWriter:
    def __init__(self, csv_path):
        self.csv_path = Path(csv_path)
        self.done = set()
        if self.csv_path.exists():
            try:
                prev = pd.read_csv(self.csv_path)
                for _, r in prev.iterrows():
                    self.done.add(self._key_of(r))
                print(f"[resume] {len(prev)} rows already present")
            except Exception:
                pass
        else:
            with open(self.csv_path, 'w', newline='') as f:
                csv.writer(f).writerow(CSV_COLUMNS)

    @staticmethod
    def _key_of(r):
        return (r['dataset'], r['condition'], r['arm'], r['method'],
                int(r['seed']), int(r['fold']), r['classifier'])

    def is_done(self, dataset, condition, arm, method, seed, fold, classifier):
        return (dataset, condition, arm, method, int(seed), int(fold), classifier) in self.done

    def cell_done(self, dataset, condition, arm, method, seed):
        """True if all folds/classifiers for this cell are already recorded."""
        clfs = ['E2E'] if arm.startswith('sup') else ['RF', 'LR', 'GB']
        return all(self.is_done(dataset, condition, arm, method, seed, fold, c)
                   for fold in range(N_FOLDS) for c in clfs)

    def write(self, row):
        with open(self.csv_path, 'a', newline='') as f:
            csv.writer(f).writerow([row.get(c, '') for c in CSV_COLUMNS])
        self.done.add(self._key_of(row))


def make_classifiers(seed):
    return {
        'RF': RandomForestClassifier(100, random_state=seed, n_jobs=4),
        'LR': LogisticRegression(max_iter=1000, random_state=seed, n_jobs=4),
        'GB': GradientBoostingClassifier(n_estimators=100, random_state=seed),
    }


# ============================================================================
# Main experiment loops
# ============================================================================

def run_dataset(name, writer, seeds, log):
    X, y, domain, n_classes = load_dataset(name)
    meta = dict(dataset=name, domain=domain, n_samples=X.shape[0],
                n_features=X.shape[1], n_classes=n_classes)
    log(f"=== {name}: {X.shape[0]} samples, {X.shape[1]} features, {n_classes} classes ===")

    for seed in seeds:
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        folds = list(skf.split(X, y))

        for cond_label, mech, rate in CONDITIONS:
            # --- prepare condition matrix (missingness draw seeded per seed+condition)
            set_seed(derived_seed(seed, name, cond_label, 'missing'))
            X_exp = X.copy()
            if mech is not None:
                X_exp = np.nan_to_num(induce_missing(X, mech, rate), 0)
            X_norm = StandardScaler().fit_transform(X_exp)

            # --- RAW arm (CV over classifiers on raw standardized features)
            if not writer.cell_done(name, cond_label, 'raw', 'raw', seed):
                for fold, (tr, te) in enumerate(folds):
                    for clf_name, clf in make_classifiers(seed).items():
                        if writer.is_done(name, cond_label, 'raw', 'raw', seed, fold, clf_name):
                            continue
                        t0 = time.time()
                        clf.fit(X_norm[tr], y[tr])
                        pred = clf.predict(X_norm[te])
                        writer.write({**meta, 'condition': cond_label, 'arm': 'raw',
                                      'method': 'raw', 'seed': seed, 'fold': fold,
                                      'classifier': clf_name,
                                      'acc': accuracy_score(y[te], pred),
                                      'f1': f1_score(y[te], pred, average='weighted'),
                                      'fit_time_s': round(time.time() - t0, 3),
                                      'pretrain_time_s': 0, 'final_loss': '',
                                      'n_model_params': '',
                                      'timestamp': datetime.now().isoformat(timespec='seconds')})
                log(f"[{name}] seed={seed} {cond_label} raw arm done")

            # --- SSL arms
            methods = SSL_METHODS_STANDARD if mech is None else SSL_METHODS_MISSING
            for method in methods:
                if writer.cell_done(name, cond_label, 'ssl', method, seed):
                    continue
                set_seed(derived_seed(seed, name, cond_label, method))
                feats, pt_time, final_loss, n_params = train_ssl(X_norm, method)
                log(f"[{name}] seed={seed} {cond_label} {method} pretrained in {pt_time:.0f}s")
                for fold, (tr, te) in enumerate(folds):
                    for clf_name, clf in make_classifiers(seed).items():
                        if writer.is_done(name, cond_label, 'ssl', method, seed, fold, clf_name):
                            continue
                        t0 = time.time()
                        clf.fit(feats[tr], y[tr])
                        pred = clf.predict(feats[te])
                        writer.write({**meta, 'condition': cond_label, 'arm': 'ssl',
                                      'method': method, 'seed': seed, 'fold': fold,
                                      'classifier': clf_name,
                                      'acc': accuracy_score(y[te], pred),
                                      'f1': f1_score(y[te], pred, average='weighted'),
                                      'fit_time_s': round(time.time() - t0, 3),
                                      'pretrain_time_s': round(pt_time, 1),
                                      'final_loss': round(final_loss, 5),
                                      'n_model_params': n_params,
                                      'timestamp': datetime.now().isoformat(timespec='seconds')})
                log(f"[{name}] seed={seed} {cond_label} {method} CV done")

            # --- Supervised MLP arm (Standard condition only; trained per fold)
            if mech is None and not writer.cell_done(name, cond_label, 'sup-mlp', 'MLP', seed):
                for fold, (tr, te) in enumerate(folds):
                    if writer.is_done(name, cond_label, 'sup-mlp', 'MLP', seed, fold, 'E2E'):
                        continue
                    set_seed(derived_seed(seed, name, cond_label, 'sup-mlp', fold))
                    model = SupervisedMLP(X_norm.shape[1], n_classes).to(DEVICE)
                    n_params = sum(p.numel() for p in model.parameters())
                    t0 = time.time()
                    final_loss = train_supervised_nn(model, X_norm[tr], y[tr], epochs=50)
                    fit_time = time.time() - t0
                    pred = predict_nn(model, X_norm[te])
                    writer.write({**meta, 'condition': cond_label, 'arm': 'sup-mlp',
                                  'method': 'MLP', 'seed': seed, 'fold': fold,
                                  'classifier': 'E2E',
                                  'acc': accuracy_score(y[te], pred),
                                  'f1': f1_score(y[te], pred, average='weighted'),
                                  'fit_time_s': round(fit_time, 1),
                                  'pretrain_time_s': 0,
                                  'final_loss': round(final_loss, 5),
                                  'n_model_params': n_params,
                                  'timestamp': datetime.now().isoformat(timespec='seconds')})
                log(f"[{name}] seed={seed} {cond_label} sup-mlp done")

            # --- Supervised SAINT arm (Standard, representative subset)
            if (mech is None and name in SAINT_SUP_DATASETS
                    and not writer.cell_done(name, cond_label, 'sup-saint', 'SAINT', seed)):
                for fold, (tr, te) in enumerate(folds):
                    if writer.is_done(name, cond_label, 'sup-saint', 'SAINT', seed, fold, 'E2E'):
                        continue
                    set_seed(derived_seed(seed, name, cond_label, 'sup-saint', fold))
                    model = SupervisedSaint(X_norm.shape[1], n_classes).to(DEVICE)
                    n_params = sum(p.numel() for p in model.parameters())
                    t0 = time.time()
                    final_loss = train_supervised_nn(model, X_norm[tr], y[tr],
                                                     epochs=10, batch_size=128)
                    fit_time = time.time() - t0
                    pred = predict_nn(model, X_norm[te], batch_size=1024)
                    writer.write({**meta, 'condition': cond_label, 'arm': 'sup-saint',
                                  'method': 'SAINT', 'seed': seed, 'fold': fold,
                                  'classifier': 'E2E',
                                  'acc': accuracy_score(y[te], pred),
                                  'f1': f1_score(y[te], pred, average='weighted'),
                                  'fit_time_s': round(fit_time, 1),
                                  'pretrain_time_s': 0,
                                  'final_loss': round(final_loss, 5),
                                  'n_model_params': n_params,
                                  'timestamp': datetime.now().isoformat(timespec='seconds')})
                log(f"[{name}] seed={seed} {cond_label} sup-saint done")

    log(f"=== {name} COMPLETE ===")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', type=str, default=','.join(DATASET_CONFIGS))
    ap.add_argument('--seeds', type=str, default=','.join(map(str, SEEDS)))
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', type=str, default=str(OUTPUT_DIR / 'cv_seed_results.csv'))
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    writer = ResultWriter(args.out)

    def log(msg):
        line = f"{datetime.now().strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)

    seeds = [int(s) for s in args.seeds.split(',')]
    datasets = [d.strip() for d in args.datasets.split(',') if d.strip()]

    log(f"CV+seed protocol: {N_FOLDS}-fold, seeds={seeds}, datasets={datasets}")
    log(f"device={DEVICE}, torch_threads={args.threads}")
    t0 = time.time()
    for name in datasets:
        run_dataset(name, writer, seeds, log)
    log(f"ALL DONE in {(time.time() - t0) / 3600:.2f} h")


if __name__ == '__main__':
    main()
