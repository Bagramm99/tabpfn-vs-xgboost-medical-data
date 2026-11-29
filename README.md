# Masterprojekt: Tabular Foundation Models in der medizinischen Klassifikation

Vergleich von TabPFN mit Logistischer Regression, Random Forest und XGBoost auf kleinen und hochdimensionalen medizinischen Datensätzen.
F1: Klassifikationsgüte. F2: abnehmende Stichprobengröße (Lernkurven). F3: wenige Patienten, viele Merkmale (Short-fat).

Autor: Durio Ngnimpea. Betreuer: Prof. Dr. Frank Klawonn (Ostfalia Hochschule für angewandte Wissenschaften).
Der zugehörige Bericht liegt als PDF bzw. `main.tex` bei.

## Was in diesem Ordner liegt

- Der gesamte Code (`src/`, `scripts/`).
- Die Rohdaten der Genexpressionsdaten und von livertests als CSV (`data/raw/`). Breast Cancer kommt aus scikit-learn, Pima, ILPD und Hepatitis werden von OpenML geladen.
- Alle **Ergebnisse** der Läufe (`ergebnisse/`) und die Abbildungen (`figures/`). Die Zahlen im Bericht lassen sich also prüfen, **ohne** etwas neu zu rechnen.

## Weg A: Ergebnisse nachvollziehen (wenige Minuten, kein TabPFN nötig)

Dieser Weg liest nur die vorhandenen Ergebnisdateien und erzeugt daraus die Tabellen, die gepaarten Tests und die Abbildungen des Berichts.

1. Python installieren (getestet mit 3.14.0) und im Ordner `projekt` eine Umgebung anlegen:

        python -m venv .venv
        .venv\Scripts\Activate.ps1          (Windows PowerShell; Linux/macOS: source .venv/bin/activate)
        pip install -r requirements.txt

2. Auswertung starten:

        python -m scripts.auswertung_f1
        python -m scripts.auswertung_f2_f3

   `auswertung_f1` schreibt AUROC-, Brier- und Zeittabellen sowie die gepaarten Tests (korrigierter t-Test nach Nadeau und Bengio, Holm-Korrektur) nach `ergebnisse/_auswertung/`.
   `auswertung_f2_f3` erzeugt `figures/f2_lernkurven.png`, `f3_simuliert.png`, `f3_echt_merkmale.png` und `f3_echt_kleine_n.png`.

## Weg B: Alles neu rechnen (viele Stunden)

Zusätzlich zu Weg A wird für **TabPFN** ein kostenloses Konto bei Prior Labs gebraucht (Lizenz akzeptieren, persönlichen Token erzeugen). Der Token dient nur dem einmaligen Download der Modellgewichte beim ersten Start. Die Rechnung läuft lokal auf der CPU, Daten werden nicht gesendet. Der Token gehört nicht in den Code, sondern in die Umgebung (PowerShell):

    $env:TABPFN_TOKEN = "<Ihr Token>"
    $env:TABPFN_NO_BROWSER = "1"

Alle Befehle im Ordner `projekt` mit aktivierter Umgebung ausführen. Ergebnisse landen in `ergebnisse/<name>/`.

**Klassische Datensätze (F1, F2, F3 simuliert)**

    python -m scripts.run_klassifikation --dataset breast_cancer --seeds 5
    python -m scripts.run_klassifikation --dataset openml --target diabetes --positive tested_positive --name pima --seeds 3
    python -m scripts.run_klassifikation --dataset openml --target ilpd --positive 1 --name leber_ilpd --seeds 3
    python -m scripts.run_klassifikation --dataset openml --target hepatitis --positive DIE --name hepatitis --seeds 3
    python -m scripts.run_klassifikation --dataset csv --path data/raw/livertests.csv --target Category --positive patient --name livertests --seeds 3

**Abgestimmte Random Forest und XGBoost** (dieselben Befehle mit `--tuned`, Ergebnisordner `<name>_tuned`):

    python -m scripts.run_klassifikation --dataset breast_cancer --seeds 5 --tuned
    python -m scripts.run_klassifikation --dataset openml --target diabetes --positive tested_positive --name pima --seeds 3 --tuned
    python -m scripts.run_klassifikation --dataset openml --target ilpd --positive 1 --name leber_ilpd --seeds 3 --tuned
    python -m scripts.run_klassifikation --dataset openml --target hepatitis --positive DIE --name hepatitis --seeds 3 --tuned
    python -m scripts.run_klassifikation --dataset csv --path data/raw/livertests.csv --target Category --positive patient --name livertests --seeds 3 --tuned

**Genexpressionsdaten (F3 real)**

    python -m scripts.run_hochdim --path data/raw/alon.csv --target target --positive t --name alon --seeds 3
    python -m scripts.run_hochdim --path data/raw/golub.csv --target target --positive AML --name golub --seeds 3

Mit `--probe` statt `--seeds` gibt es einen kurzen Testlauf, der die TabPFN-Laufzeit je Merkmalszahl misst. Mit `--seeds 1` läuft ein klassischer Datensatz als Schnelltest durch.

Zum Schluss die Auswertung wie in Weg A.

**Laufzeiten** (Schätzung, Laptop ohne GPU): TabPFN braucht je Modellanpassung etwa 7 bis 26 Sekunden. Ein Lauf eines klassischen Datensatzes dauert deshalb etwa eine Stunde, der `--tuned`-Lauf ebenso lang. Die vier abgestimmten Läufe zusammen etwa drei Stunden. Laptop ans Netzteil und Ruhezustand ausschalten.

## Welche Datei enthält was

| Datei in `ergebnisse/<name>/` | Inhalt |
|---|---|
| `1_cv.csv` | F1: AUROC, PR-AUC, Brier, Rechenzeit je Aufteilung und Modell |
| `2_lernkurve.csv` | F2: Ergebnisse je Trainingsgröße |
| `3_short_fat.csv` | F3 simuliert: Ergebnisse je Zahl der Rauschmerkmale |
| `4_merkmalsteilmengen.csv`, `5_kleine_n.csv` | F3 real (nur Alon, Golub) |
| `tabelle_cv.tex` | LaTeX-Tabelle zu F1 |

`ergebnisse/_auswertung/` enthält die zusammengeführten Tabellen und die gepaarten Tests.

## Daten

| Datensatz | Quelle |
|---|---|
| Breast Cancer (WDBC) | scikit-learn, eingebaut |
| Pima, ILPD, Hepatitis | OpenML (Internet nötig, wird beim Lauf geladen) |
| livertests | R-Paket `reflimR`, Datensatz `livertests` (Export mit `write.csv`), in `data/raw/` |
| Alon, Golub | R-Paket `datamicroarray` (Export mit `write.csv`, Zielspalte `target`), in `data/raw/` |

R wird nur gebraucht, wenn man die CSVs selbst neu exportieren will. Sie liegen bereits bei.

## Struktur

    src/config.py          Pfade und Konstanten
    src/data_loading.py    Laden und Kodieren der Datensätze
    src/models.py          LogReg, RandomForest, XGBoost, TabPFN, abgestimmte Varianten
    src/hochdim.py         Experimente für Alon und Golub
    scripts/               Aufrufe (siehe oben)
    data/raw/              Rohdaten (nicht verändern)
    ergebnisse/            Ergebnisse je Datensatz, Auswertung in _auswertung/
    figures/               Abbildungen für den Bericht

## Fehlerbehebung

- `ModuleNotFoundError: No module named 'scripts'`: Befehl nicht im Ordner `projekt` ausgeführt. Erst `cd projekt`, dann `python -m scripts...`.
- TabPFN meldet fehlende Lizenz oder Token: `TABPFN_TOKEN` setzen (siehe Weg B) und die Lizenz bei Prior Labs akzeptieren.
- Browser öffnet sich beim ersten TabPFN-Start und stürzt ab: `$env:TABPFN_NO_BROWSER = "1"` setzen.

## Hinweise zur Methodik

- Rohdaten nicht verändern. Vorverarbeitung nur innerhalb der Folds, es gibt keine Merkmalsauswahl.
- Alle Modelle werden auf denselben Aufteilungen mit festen Zufallsstarts ausgewertet, damit gepaarte Tests möglich sind.
- Auf Alon und Golub sind Random Forest und XGBoost nicht abgestimmt.
- Golub (7129 Merkmale) liegt über der für TabPFN-3.5 empfohlenen Grenze von 6000 Merkmalen.
- Getestet mit Python 3.14.0, scikit-learn 1.9.1, XGBoost 3.4.1, pandas 3.1.1, NumPy 2.5.4 und TabPFN 9.2.0 (Gewichte `tabpfn-v3.5-20260909`), Intel Core i7-10510U ohne GPU.