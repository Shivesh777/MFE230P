#!/bin/bash
# Reproduce every result in the paper. Two jobs run in parallel; about 10 CPU-hours in total.
set -e
cd "$(dirname "$0")"
Z="python3 scripts/run_zoo.py"
KEY=("Logit L2 (ridge)" "Random forest" "XGBoost" "CatBoost" "MLP 1x")
# 1. tuned zoo + baselines + GRU (development and final out-of-sample)
for P in dev oos; do
  $Z --period $P --tag ${P}_FX &
  (python3 scripts/run_baselines.py $P ${P}_FX && python3 scripts/run_gru.py $P ${P}_FX 8) ; wait
done
# 2. tuning diagnostics
$Z --period dev --tag dev_FX_default --untuned
$Z --period dev --tag dev_FX_cv3 --cv 3 --trials 20 --models "Logit L2 (ridge)" "Logit elastic net" kNN XGBoost LightGBM CatBoost "MLP 1x" "MLP 3x"
$Z --period oos --tag oos_FX_cv3 --cv 3 --trials 20 --models "Logit L2 (ridge)" XGBoost CatBoost "MLP 1x" "Random forest"
# 3. complexity curves, losses, kernels
for M in "Decision tree" "Random forest" kNN "Logit L2 (ridge)" XGBoost "RBF SVM" "MLP 1x" "MLP 3x"; do python3 scripts/complexity.py "$M"; done
for S in linear mlp xgb kernels; do python3 scripts/loss_kernel_study.py $S; done
# 4. features, categorical handling, window length
$Z --period dev --tag dev_F9 --feats F9 --models "${KEY[@]}"
$Z --period dev --tag dev_F9S --feats F9S --models "${KEY[@]}"
$Z --period dev --tag dev_FX_nocat --nocat --models "${KEY[@]}" "CatBoost (one-hot calendar)"
$Z --period dev --tag dev_FX_onehotcat --models "CatBoost (one-hot calendar)"
for D in 90 180 730 1460; do $Z --period dev --tag lc_$D --train_days $D --folds 10,11,12,13,14,15 --trials 15 --models "${KEY[@]}" kNN; done
# 5. change-point features and meta-labeling
$Z --period dev --tag dev_FXCP --feats FX+CP --models "${KEY[@]}"
$Z --period dev --tag dev_F9CP --feats F9+CP --models "${KEY[@]}"
$Z --period oos --tag oos_FXCP --feats FX+CP --models "${KEY[@]}"
python3 scripts/meta_study.py dev_FX,oos_FX
# 6. the original protocol (KuCoin, four sliding folds, |r|>1% fitting filter)
$Z --source kucoin --protocol paper --feats F9 --filt 0.01 --tag paper_F9
$Z --source kucoin --protocol paper --feats F9+CP --filt 0.01 --tag paper_F9CP --models "${KEY[@]}"
# 7. extensions (section 5.9)
M3=("Logit L2 (ridge)" "Extra trees" XGBoost CatBoost "MLP 1x")
$Z --period ext --feats FX+DER+ETH --tag ext_FXDE --models "${M3[@]}"
$Z --period oos --feats FX+DER+ETH+OI --tag oos_FXDEO --models "${M3[@]}"
$Z --period oos --train_days 0 --tag oos_expand --models "Logit L2 (ridge)" "Extra trees" XGBoost "MLP 1x"
$Z --period oos --step 1 --tag oos_monthly --models "Logit L2 (ridge)" "Extra trees" XGBoost "MLP 1x"
for h in 1 4 72 168; do for P in dev oos; do $Z --period $P --horizon $h --tag ${P}_h$h --trials 15 --models "Logit L2 (ridge)" "Extra trees"; done; done
python3 scripts/compare_extra.py
# 8. tables and figures
python3 scripts/make_figures.py
