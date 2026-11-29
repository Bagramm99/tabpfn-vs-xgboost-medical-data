"""Auswertung F2 (Lernkurven) und F3 (viele Merkmale): Abbildungen + Tabellen.

Liest ergebnisse/<name>/ (Standardläufe) und ergebnisse/<name>_tuned/ (abgestimmte RF/XGBoost),
schreibt PNG + CSV nach figures/ bzw. ergebnisse/_auswertung/.
Aufruf (aus dem Projektordner):  python -m scripts.auswertung_f2_f3
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config

CLASSIC = {"breast_cancer": "Breast Cancer", "pima": "Pima", "leber_ilpd": "ILPD (Leber)", "hepatitis": "Hepatitis", "livertests": "livertests (Leber)"}
REAL = {"alon": "Alon (Darmkrebs, n=62, p=2000)", "golub": "Golub (Leukämie, n=72, p=7129)"}
ORDER = ["TabPFN", "LogReg", "RandomForest", "RF_tuned", "XGBoost", "XGB_tuned"]
LABEL = {"TabPFN": "TabPFN", "LogReg": "LogReg", "RandomForest": "RandomForest",
         "RF_tuned": "RandomForest (abgestimmt)", "XGBoost": "XGBoost", "XGB_tuned": "XGBoost (abgestimmt)"}
# Farbe = Modellfamilie (abgestimmte Variante: gleiche Farbe, gestrichelt); Marker trennen zusätzlich
STYLE = {"TabPFN": dict(color="#2a78d6", ls="-", marker="o", lw=2.6, ms=7),
         "LogReg": dict(color="#eb6834", ls="-", marker="s", lw=1.6, ms=6),
         "RandomForest": dict(color="#1baf7a", ls="-", marker="^", lw=1.6, ms=6),
         "RF_tuned": dict(color="#1baf7a", ls="--", marker="^", lw=1.6, ms=6),
         "XGBoost": dict(color="#eda100", ls="-", marker="D", lw=1.6, ms=5),
         "XGB_tuned": dict(color="#eda100", ls="--", marker="D", lw=1.6, ms=5)}
OUT = config.RESULTS / "_auswertung"; OUT.mkdir(parents=True, exist_ok=True)
config.FIGURES.mkdir(parents=True, exist_ok=True)


def load(name, fname, with_tuned=True):
    parts = []
    for folder in ([name, f"{name}_tuned"] if with_tuned else [name]):
        f = config.RESULTS / folder / fname
        if f.exists():
            parts.append(pd.read_csv(f))
    return pd.concat(parts, ignore_index=True) if parts else None


def aggregate(panels, xcol):
    """panels: Liste (Titel, DataFrame) -> langes DataFrame mit Mittelwert/Std je (Datensatz, x, Modell)."""
    rows = []
    for title, df in panels:
        g = df.groupby([xcol, "Modell"])["AUROC"].agg(["mean", "std", "count"]).reset_index()
        g.insert(0, "Datensatz", title)
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


def draw(agg, xcol, xlabel, outfile, ncols, logx=False, suptitle=None):
    titles = list(dict.fromkeys(agg["Datensatz"]))
    nrows = -(-len(titles) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.8 * nrows), squeeze=False)
    for ax, title in zip(axes.ravel(), titles):
        d = agg[agg["Datensatz"] == title]
        for m in ORDER:
            s = d[d["Modell"] == m].sort_values(xcol)
            if s.empty:
                continue
            st = STYLE[m]
            ax.plot(s[xcol], s["mean"], label=LABEL[m], color=st["color"], ls=st["ls"], marker=st["marker"],
                    lw=st["lw"], ms=st["ms"], markeredgecolor="white", markeredgewidth=0.8, zorder=3 if m == "TabPFN" else 2)
            if m == "TabPFN":                                   # Streuband nur für TabPFN (Übersichtlichkeit)
                ax.fill_between(s[xcol], s["mean"] - s["std"], s["mean"] + s["std"], color=st["color"], alpha=0.12, lw=0)
        if logx:
            ax.set_xscale("log")
        ax.set_title(title, fontsize=10); ax.set_xlabel(xlabel); ax.set_ylabel("AUROC")
        ax.grid(alpha=0.25, lw=0.6); ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.ravel()[len(titles):]:
        ax.set_visible(False)
    h, l = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9)
    if suptitle:
        fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 0.97 if suptitle else 1))
    fig.savefig(outfile, dpi=200); plt.close(fig)


def report(agg, xcol, name):
    wide = agg.pivot_table(index=["Datensatz", xcol], columns="Modell", values="mean")
    wide = wide[[m for m in ORDER if m in wide.columns]]
    others = [c for c in wide.columns if c != "TabPFN"]
    wide["Beste_andere"] = wide[others].max(axis=1)
    wide["Diff_TabPFN"] = wide["TabPFN"] - wide["Beste_andere"]
    print(f"\n=== {name}: mittlere AUROC; Diff_TabPFN = TabPFN minus bestes anderes Modell ===")
    print(wide.round(3).to_string())
    print(f"TabPFN ist in {(wide['Diff_TabPFN'] > 0).sum()} von {len(wide)} Punkten im Mittel vorn.")
    agg.round(4).to_csv(OUT / f"{name}.csv", index=False)


# ---------------------------------------------------------------- F2: Lernkurven (klassische Datensätze)
panels = [(lab, load(k, "2_lernkurve.csv")) for k, lab in CLASSIC.items()]
agg = aggregate(panels, "n_train")
draw(agg, "n_train", "Trainingsgröße n", config.FIGURES / "f2_lernkurven.png", 2, suptitle="F2: Lernkurven (AUROC, Mittelwert; Band = Std von TabPFN)")
report(agg, "n_train", "f2_lernkurven")

# ---------------------------------------------------------------- F3: simulierte Rauschmerkmale
panels = [(lab, load(k, "3_short_fat.csv")) for k, lab in CLASSIC.items()]
agg = aggregate(panels, "n_features")
draw(agg, "n_features", "Anzahl Merkmale (echte + Rauschmerkmale)", config.FIGURES / "f3_simuliert.png", 2, logx=True,
     suptitle="F3 (Simulation): wachsende Zahl an Rauschmerkmalen, n_train = 80 bzw. 50 % der Daten")
report(agg, "n_features", "f3_simuliert")

# ---------------------------------------------------------------- F3: echte hochdimensionale Daten
p_sub = [(lab, load(k, "4_merkmalsteilmengen.csv", with_tuned=False)) for k, lab in REAL.items()]
p_sub = [(t, d) for t, d in p_sub if d is not None]
p_n = [(lab, load(k, "5_kleine_n.csv", with_tuned=False)) for k, lab in REAL.items()]
p_n = [(t, d) for t, d in p_n if d is not None]
if p_sub:
    agg = aggregate(p_sub, "n_features")
    draw(agg, "n_features", "Anzahl zufälliger echter Gene", config.FIGURES / "f3_echt_merkmale.png", 2, logx=True,
         suptitle="F3 (real): zufällige Teilmengen der echten Merkmale, 5-fache CV")
    report(agg, "n_features", "f3_echt_merkmale")
if p_n:
    agg = aggregate(p_n, "n_train")
    draw(agg, "n_train", "Trainingsgröße n (alle Merkmale)", config.FIGURES / "f3_echt_kleine_n.png", 2,
         suptitle="F2/F3 (real): kleine Trainingsmengen, alle Merkmale")
    report(agg, "n_train", "f3_echt_kleine_n")

print("\nAbbildungen in", config.FIGURES, " Tabellen in", OUT)