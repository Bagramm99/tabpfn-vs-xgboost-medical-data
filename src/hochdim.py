"""Experimente für echte hochdimensionale Daten (F3): wenige Patienten, sehr viele Merkmale."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .experiments import _run_models


def reduce_random(X, k, seed=0):
    """Zufällige Teilmenge von k Merkmalen (kein Auswahlkriterium, daher keine Feature Selection)."""
    if X.shape[1] <= k:
        return X
    cols = np.random.default_rng(seed).choice(X.shape[1], size=k, replace=False)
    return X.iloc[:, np.sort(cols)]


def feature_subsets(X, y, ks, n_seeds=3, n_splits=5):
    """Merkmalszahl p wächst (zufällige Teilmengen der echten Merkmale), n bleibt fest.
    Pro Seed: neue Teilmenge + neue Fold-Aufteilung (stratifizierte k-fache CV)."""
    rows = []
    for k in ks:
        for seed in range(n_seeds):
            Xk = reduce_random(X, k, seed)
            skf = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
            for fold, (tr, te) in enumerate(skf.split(Xk, y)):
                rows += _run_models(Xk.iloc[tr], y.iloc[tr], Xk.iloc[te], y.iloc[te], seed,
                                    {"n_features": Xk.shape[1], "Seed": seed, "Fold": fold})
    return pd.DataFrame(rows)