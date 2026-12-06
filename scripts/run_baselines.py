import os, sys, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from btcml.data import load_dataset, walk_forward, FX, F9
from btcml import baselines as B
period = sys.argv[1]; tag = sys.argv[2]
P = {"dev": ("2019-01-01", "2022-12-01"), "oos": ("2023-01-01", "2026-12-05")}[period]
f = load_dataset("binance"); folds = walk_forward(f, *P)
os.makedirs(f"results/{tag}", exist_ok=True)
for name, fn in [("Majority", lambda: B.majority(f, folds)), ("Momentum", lambda: B.momentum(f, folds)),
                 ("AR", lambda: B.ar_model(f, folds)), ("Kalman", lambda: B.kalman_llt(f, folds)),
                 ("KMeans", lambda: B.kmeans_clf(f, folds, FX))]:
    if os.path.exists(f"results/{tag}/{name}_diag.csv"): continue
    res = fn()
    pd.concat([r[0] for r in res]).to_parquet(f"results/{tag}/{name}_pred.parquet")
    d = pd.DataFrame([r[1] for r in res]); d.to_csv(f"results/{tag}/{name}_diag.csv", index=False)
    print(name, d[["test_auc","test_logloss","test_acc"]].mean().round(4).to_dict(), flush=True)
