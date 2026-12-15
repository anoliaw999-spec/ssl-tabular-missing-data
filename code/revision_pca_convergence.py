"""Revision experiments (fast): (A) PCA 32-dim raw control [R3.C4]; (B) SAINT-style Vehicle
convergence check [R1.C6]. Leakage-safe (per-fold fit). Resumable. Reuses cv_seed_fixed + cv."""
import argparse, csv, importlib.util, time, warnings
from pathlib import Path
from datetime import datetime
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score
warnings.filterwarnings("ignore")
HERE=Path(__file__).resolve().parent
def load_mod(name,fn):
    s=importlib.util.spec_from_file_location(name,HERE/fn); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
F=load_mod("cvfixed","cv_seed_fixed.py"); cv=F.cv
SEEDS=[42,123,2024]; NFOLDS=5
CONDS=[("Standard",None,0.0),("MNAR_30","MNAR",0.3),("MCAR_30","MCAR",0.3),("MAR_30","MAR",0.3)]
DS=['blood-transfusion','diabetes','credit-g','vehicle','phoneme','adult','shuttle','jungle_chess_2pcs']

def writer(path,cols):
    p=Path(path); done=set()
    if p.exists():
        import pandas as pd
        try:
            for _,r in pd.read_csv(p).iterrows(): done.add(tuple(str(r[c]) for c in cols[:ncols_key]))
        except Exception: pass
    else:
        p.parent.mkdir(parents=True,exist_ok=True)
        with open(p,'w',newline='') as f: csv.writer(f).writerow(cols)
    return p,done

def log(m): print(datetime.now().strftime("%H:%M:%S"),m,flush=True)

# ---------- (A) PCA 32-dim raw control ----------
def run_pca(out):
    cols=["dataset","condition","seed","fold","classifier","n_comp","acc","weighted_f1","timestamp"]
    global ncols_key; ncols_key=5
    p,done=writer(out,cols)
    for nm in DS:
        X,y,domain,ncl=cv.load_dataset(nm)
        for clabel,mech,rate in CONDS:
            for seed in SEEDS:
                rng=np.random.default_rng(cv.derived_seed(seed,nm,clabel,'pca'))
                Xc=F.induce_missing_calibrated(X,mech,rate,rng)
                skf=StratifiedKFold(n_splits=NFOLDS,shuffle=True,random_state=seed)
                for fi,(tr,te) in enumerate(skf.split(X,y)):
                    key=(nm,clabel,str(seed),str(fi))
                    if any(d[:4]==key for d in done): 
                        if all((nm,clabel,str(seed),str(fi),c) in done for c in ['RF','LR','GB']): continue
                    Xtr,Xte=F.impute_scale(Xc[tr],Xc[te])
                    nc=min(32,Xtr.shape[1],Xtr.shape[0]-1)
                    pca=PCA(n_components=nc,random_state=seed).fit(Xtr)
                    Ztr,Zte=pca.transform(Xtr),pca.transform(Xte)
                    for cn,clf in cv.make_classifiers(seed).items():
                        if (nm,clabel,str(seed),str(fi),cn) in done: continue
                        clf.fit(Ztr,y[tr]); pr=clf.predict(Zte)
                        with open(p,'a',newline='') as f:
                            csv.writer(f).writerow([nm,clabel,seed,fi,cn,nc,accuracy_score(y[te],pr),
                                f1_score(y[te],pr,average='weighted'),datetime.now().isoformat(timespec='seconds')])
                        done.add((nm,clabel,str(seed),str(fi),cn))
            log(f"[PCA] {nm} {clabel} done")
    log("PCA control COMPLETE")

# ---------- (B) SAINT-style Vehicle convergence ----------
def run_conv(out):
    cols=["dataset","epochs","seed","fold","acc","macro_f1","classwise_f1","timestamp"]
    global ncols_key; ncols_key=4
    p,done=writer(out,cols)
    nm='vehicle'; X,y,domain,ncl=cv.load_dataset(nm)
    EPOCHS=[10,25,50,100,200]
    skf=StratifiedKFold(n_splits=NFOLDS,shuffle=True,random_state=42)
    for ep in EPOCHS:
        for seed in SEEDS:
            skf=StratifiedKFold(n_splits=NFOLDS,shuffle=True,random_state=seed)
            for fi,(tr,te) in enumerate(skf.split(X,y)):
                if (nm,str(ep),str(seed),str(fi)) in done: continue
                Xtr,Xte=F.impute_scale(X[tr],X[te])
                cv.set_seed(cv.derived_seed(seed,nm,'conv','SAINT',fi))
                m=cv.SupervisedSaint(Xtr.shape[1],ncl).to(F.DEVICE)
                cv.train_supervised_nn(m,Xtr,y[tr],epochs=ep,batch_size=128)
                pr=cv.predict_nn(m,Xte,batch_size=1024)
                cf=f1_score(y[te],pr,average=None)
                with open(p,'a',newline='') as f:
                    csv.writer(f).writerow([nm,ep,seed,fi,accuracy_score(y[te],pr),
                        f1_score(y[te],pr,average='macro'),"/".join(f"{x:.3f}" for x in cf),
                        datetime.now().isoformat(timespec='seconds')])
                done.add((nm,str(ep),str(seed),str(fi)))
        log(f"[CONV] vehicle epochs={ep} done")
    log("SAINT convergence COMPLETE")

if __name__=="__main__":
    OUT=HERE/"results"/"revision_extra"; OUT.mkdir(parents=True,exist_ok=True)
    log("START PCA control")
    run_pca(str(OUT/"pca_control.csv"))
    log("START SAINT-Vehicle convergence")
    run_conv(str(OUT/"saint_vehicle_convergence.csv"))
    log("ALL FAST EXPERIMENTS DONE")
