"""Label-availability sweep [Reviewer 2, Concern 8], leakage-safe. SubTab pretrained once per
(dataset,seed,fold) on UNLABELLED train data; downstream classifiers + supervised MLP trained on a
stratified labelled subset of the train fold. Standard condition. Resumable. Reuses cv_seed_fixed + cv."""
import csv, importlib.util, warnings
from pathlib import Path
from datetime import datetime
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
warnings.filterwarnings("ignore")
HERE=Path(__file__).resolve().parent
def load_mod(name,fn):
    s=importlib.util.spec_from_file_location(name,HERE/fn); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
F=load_mod("cvfixed","cv_seed_fixed.py"); cv=F.cv
SEEDS=[42,123,2024]; NFOLDS=5
FRACS=[0.05,0.1,0.25,0.5,1.0]
DS=['blood-transfusion','diabetes','credit-g','vehicle','phoneme','adult','shuttle','jungle_chess_2pcs']
COLS=["dataset","seed","fold","label_frac","arm","classifier","acc","weighted_f1","n_labelled","timestamp"]
def log(m): print(datetime.now().strftime("%H:%M:%S"),m,flush=True)

def subset_idx(y_tr, frac, rng):
    if frac>=1.0: return np.arange(len(y_tr))
    idx=[]
    for c in np.unique(y_tr):
        ci=np.where(y_tr==c)[0]; k=max(1,int(round(frac*len(ci))))
        idx.append(rng.choice(ci,size=k,replace=False))
    return np.sort(np.concatenate(idx))

def main(out):
    p=Path(out); done=set()
    if p.exists():
        import pandas as pd
        try:
            for _,r in pd.read_csv(p).iterrows():
                done.add((r['dataset'],int(r['seed']),int(r['fold']),float(r['label_frac']),r['arm'],r['classifier']))
            log(f"[resume] {len(done)} rows")
        except Exception: pass
    else:
        p.parent.mkdir(parents=True,exist_ok=True)
        with open(p,'w',newline='') as f: csv.writer(f).writerow(COLS)
    def w(row):
        with open(p,'a',newline='') as f: csv.writer(f).writerow([row.get(c,'') for c in COLS])
        done.add((row['dataset'],row['seed'],row['fold'],row['label_frac'],row['arm'],row['classifier']))
    for nm in DS:
        X,y,domain,ncl=cv.load_dataset(nm)
        for seed in SEEDS:
            skf=StratifiedKFold(n_splits=NFOLDS,shuffle=True,random_state=seed)
            for fi,(tr,te) in enumerate(skf.split(X,y)):
                # skip whole fold if every cell done
                need=False
                for fr in FRACS:
                    for arm,cls in [('raw',['RF','LR','GB']),('ssl',['RF','LR','GB']),('sup-mlp',['E2E'])]:
                        for c in cls:
                            if (nm,seed,fi,fr,arm,c) not in done: need=True
                if not need: 
                    continue
                Xtr,Xte=F.impute_scale(X[tr],X[te])
                cv.set_seed(cv.derived_seed(seed,nm,'labelsweep','SubTab',fi))
                tfm,_=F.pretrain_ssl_on_train(Xtr,'SubTab')
                Ztr,Zte=tfm(Xtr),tfm(Xte)
                rng=np.random.default_rng(cv.derived_seed(seed,nm,'labelsweep','subset',fi))
                for fr in FRACS:
                    sub=subset_idx(y[tr],fr,rng); ys=y[tr][sub]
                    if len(np.unique(ys))<2: continue
                    # raw + ssl classifiers
                    for arm,Mtr,Mte in [('raw',Xtr,Xte),('ssl',Ztr,Zte)]:
                        for cn,clf in cv.make_classifiers(seed).items():
                            if (nm,seed,fi,fr,arm,cn) in done: continue
                            clf.fit(Mtr[sub],ys); pr=clf.predict(Mte)
                            w(dict(dataset=nm,seed=seed,fold=fi,label_frac=fr,arm=arm,classifier=cn,
                                   acc=accuracy_score(y[te],pr),weighted_f1=f1_score(y[te],pr,average='weighted'),
                                   n_labelled=len(sub),timestamp=datetime.now().isoformat(timespec='seconds')))
                    # supervised MLP on subset
                    if (nm,seed,fi,fr,'sup-mlp','E2E') not in done:
                        cv.set_seed(cv.derived_seed(seed,nm,'labelsweep','mlp',fi))
                        m=cv.SupervisedMLP(Xtr.shape[1],ncl).to(F.DEVICE)
                        cv.train_supervised_nn(m,Xtr[sub],ys,epochs=50)
                        pr=cv.predict_nn(m,Xte)
                        w(dict(dataset=nm,seed=seed,fold=fi,label_frac=fr,arm='sup-mlp',classifier='E2E',
                               acc=accuracy_score(y[te],pr),weighted_f1=f1_score(y[te],pr,average='weighted'),
                               n_labelled=len(sub),timestamp=datetime.now().isoformat(timespec='seconds')))
                log(f"[label] {nm} s{seed} f{fi} done")
    log("LABEL SWEEP COMPLETE")

if __name__=="__main__":
    main(str(HERE/"results"/"revision_extra"/"label_sweep.csv"))
