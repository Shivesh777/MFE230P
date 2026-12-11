# What Can Machine Learning Learn About Bitcoin's Next-Day Direction?

Code, data and results for the paper by Wirachapong Suwanphibun, Shivesh Prakash and Xin Yang Soo (University of
California, Berkeley, December 2026). The paper is in [`paper_arxiv/main.pdf`](paper_arxiv/main.pdf); corresponding
author: Shivesh Prakash (shivesh_prakash@berkeley.edu).

Every hour we predict whether BTC/USDT will be higher 24 hours later. We compare 20 supervised learners (including a
GRU) from eight families, plus AR, Kalman-filter, k-means and momentum baselines. All are tuned the same way inside a
purged quarterly walk-forward over 2019–2022, and the frozen protocol is run once on 2023–2026. No model ranks
next-day direction much better than chance; the paper explains why, model by model.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash replicate.sh            # everything (about 10 CPU-hours on 2 cores); or run the steps below one at a time
python scripts/make_figures.py   # tables and figures only, from the saved predictions in results/ (about a minute)
```

The data are in the repository (`raw/`, about 40 MB), so no API keys are needed. To refresh the Binance archive, run
`python scripts/download_binance.py`; `python scripts/download_extra.py` fetches the funding-rate, ETH and
open-interest files.

## What each step produces

Table, figure and section numbers refer to the paper in `paper_arxiv/`.

| Step | Command | Output | Paper |
|---|---|---|---|
| Tuned model zoo, development | `python scripts/run_zoo.py --period dev --tag dev_FX` | `results/dev_FX/` | Table 2, Figs 2–4 |
| Tuned model zoo, final 2023–2026 | `python scripts/run_zoo.py --period oos --tag oos_FX` | `results/oos_FX/` | Table 2, Figs 2–3 |
| Classical baselines (majority, momentum, AR, Kalman, k-means) | `python scripts/run_baselines.py dev dev_FX` (and `oos oos_FX`) | same folders | Table 2 |
| GRU | `python scripts/run_gru.py dev dev_FX 8` | same folders | Table 2 |
| Complexity curves | `python scripts/complexity.py "Random forest"` etc. | `results/complexity/` | Fig 5 |
| Loss functions, labels, SVM kernels | `python scripts/loss_kernel_study.py linear\|mlp\|xgb\|kernels` | `results/losses/` | Fig 7 |
| Defaults, 3-block CV tuning, feature sets, window length | `run_zoo.py` with `--untuned`, `--cv 3`, `--feats`, `--train_days` | `results/<tag>/` | Table 3, Fig 6, Sections 6.3–6.4 |
| CatBoost's categorical handling | `run_zoo.py --nocat`; `"CatBoost (one-hot calendar)"` | `results/dev_FX_nocat/`, `results/dev_FX_onehotcat/` | Section 6.6 |
| Change-point features and meta-labeling gate | `run_zoo.py --feats FX+CP`; `python scripts/meta_study.py dev_FX,oos_FX` | `results/meta/` | Section 6.7, Fig 8 |
| Earlier protocol (KuCoin, 4 folds, \|r\|>1% filter) | `run_zoo.py --source kucoin --protocol paper --feats F9 --filt 0.01` | `results/paper_F9/` | Section 6.8 |
| Extensions: expanding window, monthly retraining, funding/ETH/open-interest features, 1h–1w horizons | `run_zoo.py` with `--train_days 0`, `--step 1`, `--feats FX+DER+ETH[+OI]`, `--horizon H`; `python scripts/compare_extra.py` | `results/extension_summary.csv` | Section 6.9, Fig 9 |
| All tables and figures | `python scripts/make_figures.py` | `paper_out/` | all |

## Layout

```
btcml/
  data.py          loading, 25 causal features, 24h label matched by clock time, purged walk-forward folds
  models.py        the model zoo: one builder, search space and default per model (sklearn, XGBoost, LightGBM, CatBoost, PyTorch MLP/GRU)
  run.py           tune on the inner validation block (Optuna TPE, log loss), refit on train+val, score the test quarter
  baselines.py     majority, momentum, AR(p) Box-Jenkins, Kalman local-linear trend, k-means regimes
  extra.py         funding-rate, ETH and open-interest features; re-labelling to other horizons
  changepoint.py   the frozen neural change-point detector (N1/NR features) from the earlier version of the study
  stats.py         pooled metrics with week-block bootstrap intervals
scripts/           one script per experiment (see table above)
raw/               Binance BTCUSDT 1h zips (2017-08 to 2026-12), ETHUSDT 1h, BTCUSDT perpetual funding and futures metrics,
                   the KuCoin series of the earlier version, detector weights, original fold boundaries
results/           predictions (`*_pred.parquet`) and per-quarter diagnostics (`*_diag.csv`) for every run in the paper
paper_out/         generated figures (PDF/PNG) and tables (CSV/LaTeX)
paper_arxiv/       LaTeX source of the paper (arXiv/SSRN version) and its build and submission files
paper/             LaTeX source of the shorter course version (MFE 230P), same results
```

## Protocol in one paragraph

Test blocks are calendar quarters. Each model is trained on the preceding 365 days. Training hours whose 24h label is
not complete before the test block starts are purged, and the same purge separates the inner-train and validation
blocks (the last 20% of the window). Hyperparameters are chosen by 30 Optuna trials that minimise validation log loss.
The model is then refitted on the full window, with boosting rounds and epochs scaled to the larger sample. SVM margins
are mapped to probabilities by Platt scaling on validation. Metrics are computed on pooled test predictions, with 95%
intervals from a bootstrap that resamples calendar weeks.

## Notes

* Seeds are fixed (`random_state=0`, Optuna seed = fold index). Some LightGBM and PyTorch results can still differ in
  the third decimal across machines. `scripts/make_figures.py` reproduces `paper_out/tables/numbers.tex` exactly from
  the saved predictions.
* The change-point detector in `btcml/changepoint.py` reproduces the archived features of the earlier version to
  2e-7 on all 28,969 KuCoin rows (Appendix B of the paper).
* Market data in `raw/` come from Binance's public data archive (data.binance.vision) and from KuCoin. They are
  included only so that the results can be reproduced and remain subject to the exchanges' terms of use.

## Citation

```bibtex
@misc{suwanphibun2026bitcoin,
  author = {Suwanphibun, Wirachapong and Prakash, Shivesh and Soo, Xin Yang},
  title  = {What Can Machine Learning Learn About Bitcoin's Next-Day Direction?},
  year   = {2026},
  note   = {Working paper, University of California, Berkeley},
  url    = {https://github.com/Shivesh777/MFE230P}
}
```

## License

The code is released under the MIT License (see `LICENSE`). The data in `raw/` are not covered by it.
