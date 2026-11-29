"""Auswertung F1: Gesamttabellen + gepaarte Vergleiche TabPFN vs. Baselines.

Liest ergebnisse/<name>/1_cv.csv (Standardläufe) und ergebnisse/<name>_tuned/1_cv.csv (abgestimmte
RF/XGBoost), paart sie über (Seed, Fold) und schreibt nach ergebnisse/_auswertung/.
Aufruf (aus dem Projektordner):  python -m scripts.auswertung_f1
"""
import numpy as np
import pandas as pd
from scipy import stats

from src import config

DATASETS = {"breast_cancer": "Breast Cancer", "pima": "Pima", "leber_ilpd": "ILPD (Leber)", "hepatitis": "Hepatitis", "livertests": "livertests (Leber)"}
MODELS = ["LogReg", "RandomForest", "RF_tuned", "XGBoost", "XGB_tuned", "TabPFN"]
REF = "TabPFN"
RATIO = 0.25          # n_test / n_train bei 5-facher CV (Korrektur nach Nadeau & Bengio, 2003)
OUT = config.RESULTS / "_auswertung"; OUT.mkdir(parents=True, exist_ok=True)


def load(name):
    df = pd.read_csv(config.RESULTS / name / "1_cv.csv")
    tuned = config.RESULTS / f"{name}_tuned" / "1_cv.csv"
    if tuned.exists():
        df = pd.concat([df, pd.read_csv(tuned)], ignore_index=True)
    return df


def corrected_ttest(d):
    """Korrigierter gepaarter t-Test für wiederholte CV (Folds sind nicht unabhängig)."""
    d = np.asarray(d, float); J = len(d)
    m, v = d.mean(), d.var(ddof=1)
    se = np.sqrt((1 / J + RATIO) * v)
    if se == 0:
        return m, m, m, 1.0
    t = m / se
    p = 2 * stats.t.sf(abs(t), J - 1)
    h = stats.t.ppf(0.975, J - 1) * se
    return m, m - h, m + h, p


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for rank, i in enumerate(o):
        run = max(run, (len(p) - rank) * p[i]); adj[i] = min(run, 1.0)
    return adj


def summary(metric, digits=3):
    rows = {}
    for key, label in DATASETS.items():
        df = load(key)
        g = df.groupby("Modell")[metric].agg(["mean", "std"])
        rows[label] = {m: f"{g.loc[m, 'mean']:.{digits}f} ± {g.loc[m, 'std']:.{digits}f}" for m in MODELS if m in g.index}
    return pd.DataFrame(rows).T.reindex(columns=[m for m in MODELS if any(m in r for r in rows.values())])


paired = []
for key, label in DATASETS.items():
    df = load(key)
    wide = df.pivot_table(index=["Seed", "Fold"], columns="Modell", values="AUROC")
    rows = []
    for m in MODELS:
        if m == REF or m not in wide.columns or REF not in wide.columns:
            continue
        d = (wide[REF] - wide[m]).dropna()
        diff, lo, hi, p = corrected_ttest(d)
        rows.append({"Datensatz": label, "Vergleich": f"{REF} - {m}", "J": len(d), "Diff_AUROC": diff, "CI95_lo": lo, "CI95_hi": hi, "p": p})
    adj = holm([r["p"] for r in rows])
    for r, a in zip(rows, adj):
        r["p_Holm"] = a
    paired += rows
paired = pd.DataFrame(paired)

for metric, fname in [("AUROC", "f1_auroc"), ("Brier", "f1_brier"), ("Zeit_s", "f1_zeit")]:
    t = summary(metric, 1 if metric == "Zeit_s" else 3)
    print(f"\n=== {metric} (Mittelwert ± Std über Folds und Seeds) ===\n", t.to_string())
    t.to_csv(OUT / f"{fname}.csv"); t.to_latex(OUT / f"{fname}.tex", escape=True)

print("\n=== Gepaarte Vergleiche (Diff = TabPFN minus Modell; >0 heißt TabPFN besser) ===")
print(paired.round(4).to_string(index=False))
paired.round(4).to_csv(OUT / "f1_gepaart.csv", index=False)
paired.round(3).to_latex(OUT / "f1_gepaart.tex", index=False, escape=True)
print("\nErgebnisse in", OUT)