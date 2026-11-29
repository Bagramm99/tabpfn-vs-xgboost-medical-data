"""Hochdimensionale Daten (F3, real): wenige Patienten, viele Merkmale.

Zuerst TabPFN-Machbarkeit prüfen (ein Fit je Merkmalszahl, keine Auswertung):
  python -m scripts.run_hochdim --path data/raw/alon.csv --target target --positive t --name alon --probe

Dann der eigentliche Lauf:
  python -m scripts.run_hochdim --path data/raw/alon.csv --target target --positive t --name alon --seeds 3
Optional: --max_features 2000 (technische Reduktion auf zufällige Merkmale, für ALLE Modelle gleich).
"""
import argparse
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src import config, data_loading as dl, experiments as ex, hochdim as hd, plots
from src.evaluation import fit_predict_timed
from src.models import make_models

ap = argparse.ArgumentParser()
ap.add_argument("--path", required=True); ap.add_argument("--target", default="target")
ap.add_argument("--positive", default=None); ap.add_argument("--name", required=True)
ap.add_argument("--ks", type=int, nargs="+", default=[20, 50, 100, 500, 2000])
ap.add_argument("--sizes", type=int, nargs="+", default=[20, 30, 40])
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--max_features", type=int, default=None)
ap.add_argument("--probe", action="store_true", help="nur TabPFN-Machbarkeit testen")
a = ap.parse_args()

X, y = dl.load_csv_classification(a.path, a.target, positive=a.positive)
print(dl.describe(X, y, a.name), f"Positivanteil={y.mean():.2f}")
if a.max_features and X.shape[1] > a.max_features:
    X = hd.reduce_random(X, a.max_features, 0)
    print(f"[Technische Reduktion] zufällige {a.max_features} Merkmale für alle Modelle")

p_all = X.shape[1]
ks = sorted({min(k, p_all) for k in a.ks} | {p_all})

if a.probe:
    tr, te = train_test_split(np.arange(len(X)), test_size=0.3, stratify=y, random_state=0)
    for k in ks:
        Xk = hd.reduce_random(X, k, 0)
        m = make_models(0).get("TabPFN")
        if m is None:
            print("TabPFN nicht verfügbar"); break
        try:
            p, secs = fit_predict_timed(m, Xk.iloc[tr], y.iloc[tr], Xk.iloc[te])
            print(f"p={Xk.shape[1]:>5}: {secs:6.1f} s, AUROC={roc_auc_score(y.iloc[te], p):.3f}")
        except Exception as e:
            print(f"p={Xk.shape[1]:>5}: FEHLER {type(e).__name__}: {str(e)[:300]}")
    raise SystemExit

out = config.RESULTS / a.name; out.mkdir(parents=True, exist_ok=True)

r4 = hd.feature_subsets(X, y, ks, a.seeds)
r4.to_csv(out / "4_merkmalsteilmengen.csv", index=False)
print(r4.groupby(["n_features", "Modell"])["AUROC"].agg(["mean", "std"]).round(3).unstack())
plots.line_with_band(r4, "n_features", "AUROC", f"Echte Merkmale (Teilmengen) – {a.name}",
                     config.FIGURES / f"{a.name}_merkmalsteilmengen.png")

sizes = [s for s in a.sizes if s < len(X) * 0.7]
r5 = ex.learning_curve(X, y, sizes, a.seeds * 2)
r5.to_csv(out / "5_kleine_n.csv", index=False)
print(r5.groupby(["n_train", "Modell"])["AUROC"].agg(["mean", "std"]).round(3).unstack())
plots.line_with_band(r5, "n_train", "AUROC", f"Kleine n, alle {p_all} Merkmale – {a.name}",
                     config.FIGURES / f"{a.name}_kleine_n.png")
print("Ergebnisse in", out)