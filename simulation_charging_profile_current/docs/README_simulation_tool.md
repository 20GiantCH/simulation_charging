Mit den Methoden können Ladevorgänge mit einer oder drei Stromphasen generiert werden. 
Es werden syntehtische Stromkurven erstellt. Die Stromkurven bestehen aus ramp-up-, Stagnationsphasen (konstanter Strom) und ramp-down-Phasen. 
Letzere können fehlerhaft sein (hier empfiehlt sich die SImulation mithilfe von Batterie-modellen https://github.com/20Giant-CH/PyChargeModel_with_current)


markdown_str = """# Charging Simulation Pipeline – RampUp, Stagnant (Simulation_SP2), RampDown

Dieses Dokument beschreibt die komplette Ladeprofil-Simulations-Pipeline, wie sie im Python-Skript implementiert ist. 
Es dient als README.md für das Skript und bietet einen umfassenden Überblick über die Funktionsweise des packages und verdeutlicht, wie die Methoden verwendet werden können.
Mithilfe der Methode simulation(num_sequences) können vollständige synthetische Ladeprofile generiert werden, die aus einer Ramp-Up-Phase, einer stagnierenden Phase (entweder über Simulation_SP2 oder als Fallback über Simulation_SP) und einer Ramp-Down-Phase bestehen.
Die generierten Daten werden automatisch gespeichert und visualisiert. 
1. Überblick
------------
Das Skript führt eine vollständige Simulation eines Ladevorgangs aus:
- Ramp-Up Phase (Simulation_RU)
- Stagnant Phase (Simulation_SP2, fallback Simulation_SP)
- Ramp-Down Phase (Simulation_RD)
- Speicherung, Visualisierung und HTML-Viewer

2. Verzeichnis- und Pfadlogik
------------------------------
Das Skript nutzt Umgebungsvariablen, und fallback-Pfade aus dem Package.

3. Importierte Module
---------------------
Simulation_RU, Simulation_SP, Simulation_SP2, Simulation_RD, helpers, pkg_resources, data_pkg

4. Hilfsfunktionen
------------------
- _last_vector(): letzten 3D-Vektor extrahieren
- _first_vector(): ersten 3D-Vektor extrahieren
- _to_2d_first(): Sample in 2D konvertieren
- _nearest_start_clusters(): RampDown-Cluster bestimmen
- _write_headers_if_needed(): CSV-Struktur erstellen
- _append_metrics(): RU→SP, SP→RD, Dauer, STD, Slope berechnen
- _build_viewer(): interaktives HTML-Dashboard generieren

5. Hauptfunktion simulation(num_sequences)
------------------------------------------
Steuert die komplette Ladeprofilgenerierung.

5.1 Modelle laden:
- Simulation_RU
- Simulation_SP (legacy)
- Simulation_SP2 (Neural Hawkes CT-LSTM)
- Simulation_RD

5.2 Statistikdaten laden:
- Stagnantphase-Stats
- Clusterinformationen
- Modellkonfigurationen

6. Simulationsablauf
--------------------

6.1 Ramp-Up Phase:
ramp_up = sim_ru.generate_simulated_ramp_up(n_samples=1)
ru_last = _last_vector(ramp_up)

Es gibt auch die Möglichkeit, die anderen Parameter der Funktion zu nutzen (siehe README_simulation_ru.md), um die Simulation gezielt zu steuern: 
final_values ,    tol   und   preferred_clusters

6.2 Stagnant Phase:
Wenn SP2 verfügbar:
sample = sp2_gen.generate_continuous_sample(duration_seconds=10000, start_currents=ru_last)
stagnant = sample["currents"]
--> nutzt ru_last (den endvektor der Ramp-Up-Phase) als Startwerte für die SP-Simulation, um Kontinuität zu gewährleisten.

Sonst: sim_sp.generate_stagnant(...)


6.3 Ramp-Down Phase:
ramp_down = sim_rd.generate_simulated_ramp_down(start_values=st_last)
--> nutzt st_last (den endvektor der stagnanten Phase) als Startwerte für die RD-Simulation, um Kontinuität zu gewährleisten.


6.4 Plots erzeugen:
ramp_up_i.png, stagnant_i.png, ramp_down_i.png, combined_sequence_i.png

6.5 Rohdaten speichern:
ramp_up_i.npy, stagnant_i.npy, ramp_down_i.npy

6.6 Metriken speichern:
RU→SP Distanz, SP→RD Distanz, Dauer, STD, Slope
in summary.csv und summary_detailed.csv

6.7 HTML-Viewer generieren:
(run)/index.html + redirect über results/index.html

7. CLI-Nutzung
--------------
python main.py -n 20


9. Output-Struktur
------------------
results/
    RUN/
        ramp_up_i.png
        stagnant_i.png
        ramp_down_i.png
        combined_sequence_i.png
        .npy Dateien
        summary.csv
        summary_detailed.csv
        index.html
    index.html (redirect)

10. Fazit
---------
Die Pipeline erzeugt vollständige synthetische Ladeprofile:
- Ramp-Up → Stagnant → Ramp-Down
- moderne CT-LSTM basierte Stagnantphase
- automatische Speicherung und QA-Metriken
- interaktiver HTML-Viewer
- ideal für Forschung & Data Augmentation
"""

