# Hinweis: alte version von simulaiton_stagnant, inzwischen neue version

# Stagnierende Phase (SP) – Übersicht & Nutzung

Diese README beschreibt, wie die stagnierende Phase (SP) in diesem Projekt gewonnen, modelliert und synthetisch erzeugt wird. Sie richtet sich an alle, die die SP-Logik verstehen, anpassen oder eigenständig ausführen möchten.

## Zielsetzung
- Realistische stagnierende Abschnitte zwischen Ramp-Up (RU) und Ramp-Down (RD) erzeugen
- Kontinuität am RU→SP- und SP→RD-Übergang sicherstellen (L2-Norm-nahe 0)
- Statistiken aus Originaldaten nutzen (alle stagnierenden Subphasen), robust gegen Pickle-Inkompatibilitäten

## Datenquellen
- `data/raw/stagnantphase_data.pkl`: Originaldaten mit analysierten Phasen inkl. `stagnant_phs` (DataFrame) und `interpolated_phase_data`
- `data/processed/simulation_stagnant_data.pkl`: Abgeleitete Statistikdatei (wird erzeugt, falls nicht vorhanden)
Hinweis: Pfade sind via Env-Variablen konfigurierbar (`DATA_RAW_DIR`, `DATA_PROC_DIR`).

## Statistiken (prepare_stagnant_stats)
Datei: `simulation_stagnant.py`
- Funktion: `prepare_stagnant_stats(source_path, save_to)`
- Extrahiert alle stagnierenden Subphasen aus den Originaldaten:
	- bevorzugt über `anaInitiator.stagnant_phs.data` mit `current_phase.subphases[type=='stagnant']`
	- fallback: Heuristik auf gesamte `interpolated_phase_data`-Segmente via relative Steigung
	- letzter Fallback: rekursive Suche in Pickle-Strukturen nach 2D-Arrays mit stagnanter Struktur
- Berechnete Kennzahlen:
	- `duration_hist`: Histogramm (Dauer → Wahrscheinlichkeit)
	- `level_mean`, `level_std`, `level_min`, `level_max` pro Kanal (L1–L3)
- Persistiert nach `data/processed/simulation_stagnant_data.pkl`

## Generator (Simulation_SP)
Datei: `simulation_stagnant.py`
- Klasse: `Simulation_SP(stats_path=os.path.join(DATA_PROC_DIR,'simulation_stagnant_data.pkl'), source_path=os.path.join(DATA_RAW_DIR,'stagnantphase_data.pkl'))`
- Wichtige Methoden:
	- `summary()`: Kurzer Überblick über bekannte Dauern und Level-Stats
	- `generate_stagnant(n_samples=1, levels=None, lock_first=True)`: Erzeugt synthetische SP-Segmente
		- Dauer stochastisch basierend auf `duration_hist`
		- Werteverteilung um `level_mean`/`level_std`
		- `levels`: Startniveau pro Kanal (3er-Vektor). Bei `lock_first=True` wird der erste Zeitstempel exakt auf `levels` gesetzt, um RU→SP-Kontinuität sicherzustellen.
	- `plot_stagnant(arr, title=None, save_path=None)`: Plotten/Speichern eines Segments oder einer Sequenz

## Originalgetreue SP aus Interpolation
Datei: `simulation-tool.py`
- Funktion: `_stagnant_from_interpolated(source_path, target_levels)`
	- Durchsucht `stagnant_phs.data` nach `interpolated_phase_data` und wählt das Segment, dessen erster Wert am nächsten zu `target_levels` liegt
	- Aligniert das gefundene Segment additiv, sodass der erste Wert exakt `target_levels` wird
	- Fallback (im Orchestrator): synthetische Erzeugung via `Simulation_SP.generate_stagnant(..., lock_first=True)`

## Integration in die Pipeline
Datei: `simulation-tool.py`
- Orchestrierter Ablauf (pro Sequenz):
	1. RU generieren (`Simulation_RU.generate_simulated_ramp_up`)
	2. SP bestimmen:
	- bevorzugt via `_stagnant_from_interpolated(os.path.join(DATA_RAW_DIR,'stagnantphase_data.pkl'), ru_last)`
		 - sonst synthetisch via `Simulation_SP.generate_stagnant(..., levels=ru_last, lock_first=True)`
	3. RD generieren (`Simulation_RD.generate_simulated_ramp_down`), unter Berücksichtigung nächster Startwert-Cluster
	4. Plots und Arrays landen pro Lauf in `results/<run_id>/`

## Metriken (Kontinuität & Struktur)
Datei: `simulation-tool.py`
- RU→SP-Kontinuität: `||RU_last - SP_first||_2`
- SP→RD-Kontinuität: `||SP_last - RD_first||_2`
- SP-Dauer: Anzahl Zeitschritte der SP
- SP-Std-Mittel: Mittelwert der Kanal-Standardabweichungen über die SP
- SP-rela. Steigung: Mittelwert von (max-min)/max(|mean|, 1) pro Kanal
- Export: `results/summary.csv`, Details in `results/summary_detailed.csv`

## Ausführen
```powershell
\.\.venv\Scripts\Activate.ps1
python .\simulation-tool.py -n 10
```

## Troubleshooting
- Kein `data/processed/simulation_stagnant_data.pkl` vorhanden → wird automatisch erzeugt
- Pickle/Unpickle-Probleme → tolerante Deserialisierung und Heuristiken
- Hohe Kontinuitätsnormen (> 0.2) → Alignment/Clusterwahl prüfen

## Dateien im Kontext
- `simulation_stagnant.py`, `simulation-tool.py`
- `data/raw/stagnantphase_data.pkl`
- `results/summary.csv`, `results/<run_id>/index.html`