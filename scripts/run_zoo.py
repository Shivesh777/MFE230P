"""Run the tuned model zoo over a walk-forward period. Usage:
python scripts/run_zoo.py --period dev --models "Logit L2 (ridge)" ... --tag main"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from btcml.data import load_dataset, walk_forward, FX, F9, F9S
from btcml.models import SPECS
MAIN = [m for m in SPECS if m != "CatBoost (one-hot calendar)"]
from btcml.run import run_model
from btcml.changepoint import add_cp_features, CP_COLS

PERIODS = {"dev": ("2019-01-01", "2022-12-01"), "oos": ("2023-01-01", "2026-12-05"), "ext": ("2021-01-01", "2026-12-05")}
FEATS = {"FX": FX, "F9": F9, "F9S": F9S, "FX+CP": FX + CP_COLS, "F9+CP": F9 + CP_COLS,
         "F9+N1": F9 + CP_COLS[:1], "FX+N1": FX + CP_COLS[:1]}
from btcml.extra import DER, ETH, OI, add_extra, relabel
FEATS.update({"FX+DER+ETH": FX + DER + ETH, "FX+DER+ETH+OI": FX + DER + ETH + OI, "FX+ETH": FX + ETH})
a = argparse.ArgumentParser()
a.add_argument("--period", default="dev"); a.add_argument("--models", nargs="+", default=MAIN)
a.add_argument("--feats", default="FX"); a.add_argument("--nocat", action="store_true")
a.add_argument("--trials", type=int, default=30); a.add_argument("--untuned", action="store_true")
a.add_argument("--filt", type=float, default=None); a.add_argument("--train_days", type=int, default=365)
a.add_argument("--source", default="binance"); a.add_argument("--tag", default="main")
a.add_argument("--folds", type=str, default=None); a.add_argument("--protocol", default="wf"); a.add_argument("--cv", type=int, default=1); a.add_argument("--horizon", type=int, default=24); a.add_argument("--step", type=int, default=3)
args = a.parse_args()
f = load_dataset(args.source)
if any(k in args.feats for k in ("DER", "ETH", "OI")):
    f = add_extra(f)
if args.horizon != 24:
    f = relabel(f, args.horizon)
if "CP" in args.feats or "N1" in args.feats:
    f = add_cp_features(f, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "raw", "detector_varied_10000.pt"))
num = FEATS[args.feats]
req = [c for c in num if c in f] if args.source == "binance" else F9 + F9S[:1]
folds = walk_forward(f, *PERIODS[args.period], step_months=args.step, train_days=args.train_days if args.train_days > 0 else None,
                     required=sorted(set(FX + F9)) if args.source == "binance" else F9 + ["px_vs_30d"])
if args.protocol == "paper":
    from btcml.data import paper_folds
    folds = paper_folds(f, "raw/paper_fold_boundaries.csv", required=num)
if args.folds:
    keep = [int(x) for x in args.folds.split(",")]; folds = [x for x in folds if x.k in keep]
out = os.path.join("results", args.tag); os.makedirs(out, exist_ok=True)
for m in args.models:
    fn = os.path.join(out, m.replace(" ", "_").replace("(", "").replace(")", ""))
    if os.path.exists(fn + "_diag.csv"):
        print("skip", m); continue
    try:
      p, d = run_model(m, f, folds, num, cat=() if args.nocat else ("hour", "dow"), n_trials=args.trials,
                     tuned=not args.untuned, filt=args.filt, cv=args.cv, log=lambda s: print(s, flush=True))
    except Exception as e:
      print("FAILED", m, repr(e), flush=True); continue
    p.to_parquet(fn + "_pred.parquet"); d.to_csv(fn + "_diag.csv", index=False)
