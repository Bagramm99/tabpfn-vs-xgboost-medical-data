"""Klassifikationsmodelle: Baselines + Tabular Foundation Models."""
import warnings
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
_WARNED = set()
_MODE = "standard"          # "standard" oder "tuned" (siehe set_mode)


def _note(msg):
    if msg not in _WARNED:
        print(f"[Hinweis] {msg}")
        _WARNED.add(msg)


def set_mode(mode):
    """'tuned': make_models liefert NUR die abgestimmten Baselines (RF_tuned, XGB_tuned)."""
    global _MODE
    assert mode in ("standard", "tuned")
    _MODE = mode


class Tuned:
    """Hyperparameter-Suche NUR auf den Trainingsdaten (innere stratifizierte CV, Kriterium AUROC)."""

    def __init__(self, estimator, grid, seed=0):
        self.estimator, self.grid, self.seed = estimator, grid, seed

    def fit(self, X, y):
        y = np.asarray(y)
        k = min(3, int(np.bincount(y).min()))
        if k < 2:                                   # zu wenige Fälle für eine innere CV
            self.best_ = clone(self.estimator).fit(X, y)
        else:
            cv = StratifiedKFold(k, shuffle=True, random_state=self.seed)
            gs = GridSearchCV(self.estimator, self.grid, cv=cv, scoring="roc_auc", n_jobs=1, refit=True)
            self.best_ = gs.fit(X, y).best_estimator_
            self.best_params_ = gs.best_params_
        return self

    def predict_proba(self, X):
        return self.best_.predict_proba(X)


def make_tuned_models(seed):
    rf = make_pipeline(SimpleImputer(strategy="median"),
                       RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1))
    xgb = XGBClassifier(eval_metric="logloss", random_state=seed, n_jobs=-1)
    return {
        "RF_tuned": Tuned(rf, {"randomforestclassifier__max_features": ["sqrt", 0.3],
                               "randomforestclassifier__min_samples_leaf": [1, 3, 5]}, seed),
        "XGB_tuned": Tuned(xgb, {"max_depth": [1, 3], "n_estimators": [100, 300],
                                 "learning_rate": [0.05, 0.2], "min_child_weight": [0.1, 1]}, seed),
    }


def make_models(seed, use_tabpfn=True, use_tabicl=False):
    if _MODE == "tuned":
        return make_tuned_models(seed)
    models = {
        "LogReg": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                LogisticRegressionCV(Cs=10, cv=3, max_iter=5000)),
        "RandomForest": make_pipeline(SimpleImputer(strategy="median"),
                                      RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1,
                                 eval_metric="logloss", random_state=seed, n_jobs=-1),
    }
    if use_tabpfn:
        try:
            from tabpfn import TabPFNClassifier
            models["TabPFN"] = TabPFNClassifier(random_state=seed)
        except Exception as e:
            _note(f"TabPFN nicht verfügbar ({e}).")
    if use_tabicl:
        try:
            from tabicl import TabICLClassifier
            models["TabICL"] = TabICLClassifier(random_state=seed)
        except Exception as e:
            _note(f"TabICL nicht verfügbar ({e}).")
    return models