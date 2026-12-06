"""Small GRU over the last 48 hourly observations of five scaled inputs."""
import os, sys, json, time
import numpy as np, pandas as pd, optuna
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from btcml.data import load_dataset, walk_forward
from btcml.models import TorchNet, _logloss
from btcml.run import Prep, metrics
from sklearn.metrics import roc_auc_score

period, tag = sys.argv[1], sys.argv[2]
trials = int(sys.argv[3]) if len(sys.argv) > 3 else 10
P = {"dev": ("2019-01-01", "2022-12-01"), "oos": ("2023-01-01", "2026-12-05")}[period]
SEQ_COLS = ["ret_1h", "vol_24h", "logvol_z_168", "taker_buy_ratio_24h", "px_vs_30d"]
SEQ = 48
f = load_dataset("binance")
f["ret_1h"] = np.log(f.close).diff()
folds = walk_forward(f, *P)


def seqs(Z, idx):
    return np.stack([Z[i - SEQ + 1:i + 1] for i in idx]).astype(np.float32)


preds, diag = [], []
for fo in folds:
    t0 = time.time()
    lo = fo.full_idx.min() - SEQ
    Ptr = Prep("scaled", SEQ_COLS, []).fit(f.iloc[fo.train_idx])
    Z = Ptr.transform(f)  # scaling uses training-block statistics only
    Xtr, Xv = seqs(Z, fo.train_idx), seqs(Z, fo.val_idx)
    ytr, yv = f.y.values[fo.train_idx], f.y.values[fo.val_idx]

    def obj(t):
        p = dict(width=t.suggest_categorical("width", [8, 16, 32]), dropout=t.suggest_float("dropout", 0, .5),
                 wd=t.suggest_float("wd", 1e-6, 1e-1, log=True), lr=t.suggest_float("lr", 3e-4, 1e-2, log=True))
        m = TorchNet(gru=True, epochs=30, patience=5, **p).fit(Xtr, ytr, None, Xv, yv)
        t.set_user_attr("ep", m.best_epoch); t.set_user_attr("auc", roc_auc_score(yv, m.predict_proba(Xv)[:, 1]))
        return _logloss(yv, m.predict_proba(Xv)[:, 1])

    st = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=fo.k)); st.optimize(obj, n_trials=trials)
    bp, ep = st.best_params, st.best_trial.user_attrs["ep"]
    P2 = Prep("scaled", SEQ_COLS, []).fit(f.iloc[fo.full_idx]); Z2 = P2.transform(f)
    Xf, Xte = seqs(Z2, fo.full_idx), seqs(Z2, fo.test_idx)
    yf = f.y.values[fo.full_idx]
    m = TorchNet(gru=True, n_epochs_fixed=max(1, round(ep * 1.25)), **bp).fit(Xf, yf)
    pt, ptr = m.predict_proba(Xte)[:, 1], m.predict_proba(Xf)[:, 1]
    yt = f.y.values[fo.test_idx].astype(int)
    mt, mtr = metrics(yt, pt), metrics(yf.astype(int), ptr)
    diag.append(dict(model="GRU (48h seq)", fold=fo.k, test_start=str(fo.test_start.date()), n_train=len(fo.full_idx),
                     train_auc=mtr["auc"], train_logloss=mtr["logloss"], val_auc=st.best_trial.user_attrs["auc"],
                     val_logloss=st.best_value, test_auc=mt["auc"], test_logloss=mt["logloss"], test_acc=mt["acc"],
                     test_ba=mt["ba"], best_iter=ep, params=json.dumps(bp), secs=time.time() - t0))
    preds.append(pd.DataFrame(dict(model="GRU (48h seq)", fold=fo.k, row=fo.test_idx,
                                   timestamp_utc=f.timestamp_utc.values[fo.test_idx], y=yt,
                                   fwd_ret=f.fwd_ret.values[fo.test_idx], p=pt)))
    print(f"GRU fold {fo.k} auc {mt['auc']:.4f} ll {mt['logloss']:.4f} ({time.time()-t0:.0f}s)", flush=True)
os.makedirs(f"results/{tag}", exist_ok=True)
pd.concat(preds).to_parquet(f"results/{tag}/GRU_pred.parquet"); pd.DataFrame(diag).to_csv(f"results/{tag}/GRU_diag.csv", index=False)
