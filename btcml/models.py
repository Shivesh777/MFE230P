"""Model zoo: one uniform interface, a search space and a default for every model.

Each spec builds an estimator from a hyperparameter dict. `kind` says how inputs
are prepared:  'scaled'  -> winsorised + standardised numeric, one-hot calendar
               'tree'    -> raw numeric, calendar as integer codes
               'cat'     -> raw numeric, calendar passed as native categoricals (CatBoost)
"""
from __future__ import annotations

import warnings

import numpy as np
import optuna
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier
from torch import nn

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
torch.set_num_threads(1)


# ---------------------------------------------------------------- torch MLP / GRU
class TorchNet:
    """Small feed-forward net (or GRU over the last `seq` hours) with early stopping.

    loss: 'bce' (log loss), 'focal' (gamma=2), 'hinge' (on logit, labels +-1),
          'mse_ret' (regress standardised forward return, sign -> direction).
    """

    def __init__(self, layers=1, width=32, dropout=0.1, wd=1e-4, lr=1e-3, epochs=60,
                 batch=256, loss="bce", patience=8, seed=0, gru=False, seq=48, n_epochs_fixed=None):
        self.__dict__.update(locals())
        del self.__dict__["self"]

    def _net(self, d):
        torch.manual_seed(self.seed)
        if self.gru:
            return _GRU(d, self.width, self.dropout)
        mods, h = [], d
        for _ in range(self.layers):
            mods += [nn.Linear(h, self.width), nn.ReLU(), nn.Dropout(self.dropout)]
            h = self.width
        mods.append(nn.Linear(h, 1))
        return nn.Sequential(*mods)

    def _loss(self, z, y, r):
        if self.loss == "bce":
            return nn.functional.binary_cross_entropy_with_logits(z, y)
        if self.loss == "focal":
            p = torch.sigmoid(z)
            ce = nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")
            pt = p * y + (1 - p) * (1 - y)
            return ((1 - pt) ** 2 * ce).mean()
        if self.loss == "hinge":
            return torch.clamp(1 - (2 * y - 1) * z, min=0).mean()
        if self.loss == "mse_ret":
            return ((z - r) ** 2).mean()
        raise ValueError(self.loss)

    def fit(self, X, y, r=None, Xv=None, yv=None, rv=None):
        X = torch.tensor(np.asarray(X), dtype=torch.float32)
        y = torch.tensor(np.asarray(y), dtype=torch.float32)[:, None]
        r = torch.tensor(np.zeros(len(y)) if r is None else np.asarray(r), dtype=torch.float32)[:, None]
        self.net = self._net(X.shape[-1])
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        g = torch.Generator().manual_seed(self.seed)
        best, stale, best_state, self.best_epoch = np.inf, 0, None, 0
        self.curve = []
        epochs = self.n_epochs_fixed or self.epochs
        for ep in range(epochs):
            self.net.train()
            for ids in torch.randperm(len(X), generator=g).split(self.batch):
                opt.zero_grad()
                self._loss(self.net(X[ids]), y[ids], r[ids]).backward()
                opt.step()
            if Xv is not None and self.n_epochs_fixed is None:
                pv = self.predict_proba(Xv)[:, 1]
                vl = _logloss(yv, pv) if self.loss != "mse_ret" else -_auc(yv, pv)
                tl = _logloss(np.asarray(y).ravel(), self.predict_proba(X.numpy())[:, 1])
                self.curve.append((ep + 1, tl, _logloss(yv, pv)))
                if vl < best - 1e-5:
                    best, stale, self.best_epoch = vl, 0, ep + 1
                    best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
                else:
                    stale += 1
                    if stale >= self.patience:
                        break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        else:
            self.best_epoch = epochs
        # Platt-style recalibration is done outside for hinge / mse losses
        return self

    def decision_function(self, X):
        self.net.eval()
        with torch.no_grad():
            return self.net(torch.tensor(np.asarray(X), dtype=torch.float32)).numpy().ravel()

    def predict_proba(self, X):
        z = self.decision_function(X)
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        return np.c_[1 - p, p]


class _GRU(nn.Module):
    def __init__(self, d, h, dropout):
        super().__init__()
        self.gru = nn.GRU(d, h, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(h, 1)

    def forward(self, x):
        _, hN = self.gru(x)
        return self.out(self.drop(hN[-1]))


def _logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, s)


# ---------------------------------------------------------------- specs
def _lr(p):
    pen = p.get("penalty", "l2")
    if pen == "elasticnet":
        return LogisticRegression(penalty="elasticnet", C=p["C"], l1_ratio=p["l1_ratio"], solver="saga", max_iter=3000)
    if pen == "l1":
        return LogisticRegression(penalty="l1", C=p["C"], solver="liblinear", max_iter=3000)
    if pen == "none":
        return LogisticRegression(penalty=None, max_iter=3000)
    return LogisticRegression(C=p["C"], max_iter=3000)


def _xgb(p):
    import xgboost as xgb
    return xgb.XGBClassifier(n_estimators=p.get("n_estimators", 2000), learning_rate=p["learning_rate"],
                             max_depth=p["max_depth"], min_child_weight=p["min_child_weight"],
                             subsample=p["subsample"], colsample_bytree=p["colsample_bytree"],
                             reg_lambda=p["reg_lambda"], reg_alpha=p.get("reg_alpha", 0.0), gamma=p.get("gamma", 0.0),
                             tree_method="hist", n_jobs=1, random_state=0, eval_metric="logloss",
                             early_stopping_rounds=p.get("es", 50), objective=p.get("objective", "binary:logistic"))


def _lgb(p):
    import lightgbm as lgb
    return lgb.LGBMClassifier(n_estimators=p.get("n_estimators", 2000), learning_rate=p["learning_rate"],
                              num_leaves=p["num_leaves"], min_child_samples=p["min_child_samples"],
                              subsample=p["subsample"], subsample_freq=1, colsample_bytree=p["colsample_bytree"],
                              reg_lambda=p["reg_lambda"], n_jobs=1, random_state=0, verbose=-1)


def _cat(p):
    from catboost import CatBoostClassifier
    return CatBoostClassifier(iterations=p.get("n_estimators", 2000), learning_rate=p["learning_rate"],
                              depth=p["depth"], l2_leaf_reg=p["l2_leaf_reg"], random_strength=p.get("random_strength", 1.0),
                              bootstrap_type="Bernoulli", subsample=p.get("subsample", 0.8),
                              thread_count=1, random_seed=0, verbose=0, od_type="Iter", od_wait=p.get("es", 50),
                              one_hot_max_size=p.get("one_hot_max_size", 2))


SPECS = {
    # name: (family, kind, builder, search(trial)->dict, default dict)
    "Logit (no penalty)": ("Linear", "scaled", _lr, None, dict(penalty="none")),
    "Logit L2 (ridge)": ("Linear", "scaled", _lr,
                         lambda t: dict(penalty="l2", C=t.suggest_float("C", 1e-5, 10, log=True)), dict(penalty="l2", C=1.0)),
    "Logit L1 (lasso)": ("Linear", "scaled", _lr,
                         lambda t: dict(penalty="l1", C=t.suggest_float("C", 1e-4, 10, log=True)), dict(penalty="l1", C=1.0)),
    "Logit elastic net": ("Linear", "scaled", _lr,
                          lambda t: dict(penalty="elasticnet", C=t.suggest_float("C", 1e-4, 10, log=True),
                                         l1_ratio=t.suggest_float("l1_ratio", 0.05, 0.95)),
                          dict(penalty="elasticnet", C=1.0, l1_ratio=0.5)),
    "LDA": ("Generative", "scaled", lambda p: LinearDiscriminantAnalysis(solver="lsqr", shrinkage=p["shrinkage"]),
            lambda t: dict(shrinkage=t.suggest_float("shrinkage", 1e-4, 1.0, log=True)), dict(shrinkage=None)),
    "QDA": ("Generative", "scaled", lambda p: QuadraticDiscriminantAnalysis(reg_param=p["reg_param"]),
            lambda t: dict(reg_param=t.suggest_float("reg_param", 1e-3, 1.0, log=True)), dict(reg_param=1e-4)),  # sklearn default 0 is singular with one-hot calendar dummies
    "Gaussian NB": ("Generative", "scaled", lambda p: GaussianNB(), None, dict()),
    "kNN": ("Instance", "scaled",
            lambda p: KNeighborsClassifier(n_neighbors=p["k"], weights=p["weights"]),
            lambda t: dict(k=t.suggest_int("k", 5, 1500, log=True), weights=t.suggest_categorical("weights", ["uniform", "distance"])),
            dict(k=5, weights="uniform")),
    "Linear SVM": ("SVM", "scaled", lambda p: LinearSVC(C=p["C"], max_iter=20000),
                   lambda t: dict(C=t.suggest_float("C", 1e-5, 1, log=True)), dict(C=1.0)),
    "RBF SVM": ("SVM", "scaled", lambda p: SVC(C=p["C"], gamma=p["gamma"], kernel="rbf", cache_size=1000),
                lambda t: dict(C=t.suggest_float("C", 1e-2, 30, log=True), gamma=t.suggest_float("gamma", 1e-4, 1, log=True)),
                dict(C=1.0, gamma="scale")),
    "Decision tree": ("Tree", "tree",
                      lambda p: DecisionTreeClassifier(max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                                       ccp_alpha=p.get("ccp_alpha", 0.0), random_state=0),
                      lambda t: dict(max_depth=t.suggest_int("max_depth", 1, 20),
                                     min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 2000, log=True)),
                      dict(max_depth=None, min_samples_leaf=1)),
    "Random forest": ("Bagging", "tree",
                      lambda p: RandomForestClassifier(n_estimators=p.get("n_estimators", 300), max_depth=p["max_depth"],
                                                       min_samples_leaf=p["min_samples_leaf"], max_features=p["max_features"],
                                                       max_samples=p.get("max_samples"), n_jobs=1, random_state=0),
                      lambda t: dict(max_depth=t.suggest_int("max_depth", 2, 20),
                                     min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 1000, log=True),
                                     max_features=t.suggest_float("max_features", 0.05, 1.0),
                                     max_samples=t.suggest_float("max_samples", 0.1, 1.0)),
                      dict(max_depth=None, min_samples_leaf=1, max_features="sqrt")),
    "Extra trees": ("Bagging", "tree",
                    lambda p: ExtraTreesClassifier(n_estimators=p.get("n_estimators", 300), max_depth=p["max_depth"],
                                                   min_samples_leaf=p["min_samples_leaf"], max_features=p["max_features"],
                                                   n_jobs=1, random_state=0),
                    lambda t: dict(max_depth=t.suggest_int("max_depth", 2, 20),
                                   min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 1000, log=True),
                                   max_features=t.suggest_float("max_features", 0.05, 1.0)),
                    dict(max_depth=None, min_samples_leaf=1, max_features="sqrt")),
    "XGBoost": ("Boosting", "tree", _xgb,
                lambda t: dict(learning_rate=t.suggest_float("learning_rate", 0.005, 0.3, log=True),
                               max_depth=t.suggest_int("max_depth", 1, 8),
                               min_child_weight=t.suggest_float("min_child_weight", 1, 500, log=True),
                               subsample=t.suggest_float("subsample", 0.3, 1.0),
                               colsample_bytree=t.suggest_float("colsample_bytree", 0.2, 1.0),
                               reg_lambda=t.suggest_float("reg_lambda", 1e-3, 100, log=True),
                               gamma=t.suggest_float("gamma", 1e-4, 5, log=True)),
                dict(learning_rate=0.3, max_depth=6, min_child_weight=1, subsample=1.0, colsample_bytree=1.0,
                     reg_lambda=1.0, n_estimators=100, es=None)),
    "LightGBM": ("Boosting", "tree", _lgb,
                 lambda t: dict(learning_rate=t.suggest_float("learning_rate", 0.005, 0.3, log=True),
                                num_leaves=t.suggest_int("num_leaves", 2, 128, log=True),
                                min_child_samples=t.suggest_int("min_child_samples", 5, 1000, log=True),
                                subsample=t.suggest_float("subsample", 0.3, 1.0),
                                colsample_bytree=t.suggest_float("colsample_bytree", 0.2, 1.0),
                                reg_lambda=t.suggest_float("reg_lambda", 1e-3, 100, log=True)),
                 dict(learning_rate=0.1, num_leaves=31, min_child_samples=20, subsample=1.0, colsample_bytree=1.0,
                      reg_lambda=0.0, n_estimators=100)),
    "CatBoost": ("Boosting", "cat", _cat,
                 lambda t: dict(learning_rate=t.suggest_float("learning_rate", 0.005, 0.3, log=True),
                                depth=t.suggest_int("depth", 1, 8),
                                l2_leaf_reg=t.suggest_float("l2_leaf_reg", 0.1, 100, log=True),
                                random_strength=t.suggest_float("random_strength", 0.1, 10, log=True),
                                subsample=t.suggest_float("subsample", 0.3, 1.0)),
                 dict(learning_rate=0.03, depth=6, l2_leaf_reg=3.0, n_estimators=1000, es=None)),
    "CatBoost (one-hot calendar)": ("Boosting", "cat", lambda p: _cat({**p, "one_hot_max_size": 255}),
                 lambda t: dict(learning_rate=t.suggest_float("learning_rate", 0.005, 0.3, log=True),
                                depth=t.suggest_int("depth", 1, 8),
                                l2_leaf_reg=t.suggest_float("l2_leaf_reg", 0.1, 100, log=True),
                                random_strength=t.suggest_float("random_strength", 0.1, 10, log=True),
                                subsample=t.suggest_float("subsample", 0.3, 1.0)),
                 dict(learning_rate=0.03, depth=6, l2_leaf_reg=3.0, n_estimators=1000, es=None)),
    "MLP 1x": ("Neural net", "scaled", lambda p: TorchNet(layers=1, **p),
               lambda t: dict(width=t.suggest_categorical("width", [8, 16, 32, 64, 128]),
                              dropout=t.suggest_float("dropout", 0.0, 0.5),
                              wd=t.suggest_float("wd", 1e-6, 1e-1, log=True),
                              lr=t.suggest_float("lr", 1e-4, 1e-2, log=True)),
               dict(width=64, dropout=0.0, wd=0.0, lr=1e-3, epochs=60, patience=1000)),
    "MLP 3x": ("Neural net", "scaled", lambda p: TorchNet(layers=3, **p),
               lambda t: dict(width=t.suggest_categorical("width", [8, 16, 32, 64, 128]),
                              dropout=t.suggest_float("dropout", 0.0, 0.5),
                              wd=t.suggest_float("wd", 1e-6, 1e-1, log=True),
                              lr=t.suggest_float("lr", 1e-4, 1e-2, log=True)),
               dict(width=64, dropout=0.0, wd=0.0, lr=1e-3, epochs=60, patience=1000)),
    "MLP 5x": ("Neural net", "scaled", lambda p: TorchNet(layers=5, **p),
               lambda t: dict(width=t.suggest_categorical("width", [8, 16, 32, 64, 128]),
                              dropout=t.suggest_float("dropout", 0.0, 0.5),
                              wd=t.suggest_float("wd", 1e-6, 1e-1, log=True),
                              lr=t.suggest_float("lr", 1e-4, 1e-2, log=True)),
               dict(width=64, dropout=0.0, wd=0.0, lr=1e-3, epochs=60, patience=1000)),
}

HINGE_LIKE = {"Linear SVM", "RBF SVM"}
TREE_BOOST = {"XGBoost", "LightGBM", "CatBoost", "CatBoost (one-hot calendar)"}
