"""Laden und Bereinigen aller Datensätze.

Klassifikation -> (X: DataFrame, y: Series mit 0/1)
"""
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

#  Klassifikation
def load_breast_cancer_wdbc():
    """UCI Breast Cancer Wisconsin (Diagnostic): 569 x 30, Ziel 1 = benigne, 0 = maligne. Kein Alter vorhanden."""
    d = load_breast_cancer(as_frame=True)
    return d.data, pd.Series(d.target, name="target")

def load_csv_classification(path, target, sep=",", decimal=".", encoding="utf-8", positive=None):
    """Beliebige CSV (z. B. aus R mit write.csv).
    Numerische Merkmale bleiben, Textspalten werden One-Hot kodiert (drop_first).
    `positive` = Klassenname, der als 1 gilt; ohne Angabe die kleinere Klasse."""
    df = pd.read_csv(path, sep=sep, decimal=decimal, encoding=encoding)
    t = df[target].astype(str)
    if positive is None:
        positive = t.value_counts().idxmin()
    if positive not in set(t):
        raise ValueError(f"Klasse '{positive}' nicht gefunden. Vorhanden: {sorted(set(t))}")
    print(f"Positive Klasse (=1): {positive}")
    y = (t == positive).astype(int).rename("target")
    X = df.drop(columns=[target])
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if cat:
        print(f"Kategoriale Merkmale (One-Hot): {cat}")
        X = pd.get_dummies(X, columns=cat, drop_first=True, dtype=float)
    return X.reset_index(drop=True), y

def load_openml_classification(name, positive=None):
    """Datensatz von OpenML (Internet nötig). `positive` = Name der Klasse, die als 1
    (Krankheit/Ereignis) gelten soll. Ohne Angabe gilt die kleinere Klasse als 1.
    Kategoriale Merkmale werden per One-Hot kodiert."""
    from sklearn.datasets import fetch_openml
    try:
        d = fetch_openml(name=name, as_frame=True, parser="auto")
    except TypeError:  # z. B. ILPD: Standard-Parser scheitert an numerischen Kategorien
        d = fetch_openml(name=name, as_frame=True, parser="liac-arff")
    X = d.data.reset_index(drop=True)
    cat = list(X.select_dtypes(exclude="number").columns)
    if cat:
        print("Kategoriale Merkmale (One-Hot):", cat)
        X = pd.get_dummies(X, columns=cat, drop_first=True, dtype=float)
    t = d.target.astype(str).reset_index(drop=True)
    if positive is None:
        positive = t.value_counts().idxmin()
    if positive not in set(t):
        raise ValueError(f"Klasse '{positive}' nicht gefunden. Vorhanden: {sorted(set(t))}")
    print(f"Positive Klasse (=1): {positive}")
    y = (t == positive).astype(int).rename("target")
    return X, y

# ---------------------------------------------------------------- Hilfsfunktion
def describe(X, y=None, name=""):
    """Eine Zeile für die Datensatztabelle der Arbeit."""
    miss = float(X.isna().mean().mean())
    return {"Datensatz": name, "n": len(X), "p": X.shape[1], "fehlende_Werte_Anteil": round(miss, 3)}
