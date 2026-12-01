# Simulation_RD – Synthetische Generierung multivariater Ramp-Down-Zeitreihen

Diese Klasse erlaubt die **realitätsnahe Simulation von dreikanaligen Ramp-Down-Zeitreihen**  auf Basis vortrainierter **Gaussian-Process-Modelle (GPs)** pro Cluster. 
Ziel ist es, synthetische Kurven mit realistischer Struktur zu erzeugen.
---

## Features

- Erzeugt **dreikanalige Zeitreihen** zum **Ramp-Down** von Ladevorgängen
- Unterstützt automatische **Clusterwahl** basierend auf gewünschten Start Werten
- Nutzt **skalierbare Modelle** für realistische Variation
- Optional: zufällige Clusterwahl bei fehlender Startwertvorgabe


---

## 🛠️ Voraussetzungen

Die `Simulation_RD`-Klasse benötigt vorbereitete Daten, die in `data/processed/simulation_model_data_rd.pkl` gespeichert sind (via `DATA_PROC_DIR` konfigurierbar).

| Objekt                          | Beschreibung                                                              |
|---------------------------------|---------------------------------------------------------------------------|
| `gp_models_by_cluster`          | Dictionary: Cluster → trainiertes GP-Modell                               |
| `norm_params_by_cluster`        | Dictionary: Cluster → (min, max) je Kanal zur Denormalisierung            |
| `maxlen_by_cluster`             | Dictionary: Cluster → maximale Samplelänge                                |
| `stats_start_values_by_cluster` | Dictionary: Cluster → Statistik über Start-Werte (Mittelwert, Intervall) |
| `frequency_by_cluster`          | Relative Häufigkeiten pro Cluster                                         |

Automatisch im Init durch `simulation_ramp_down(load=True)` ausgeführt wird.

---

## Beispiel: Nutzung der Klasse

```python
from simulation_rd import Simulation_RD
import importlib.resources as pkg_resources
import simulation_charging_profile_current.data.processed as data_pkg

sim = sim_ru = Simulation_RD( str(pkg_resources.files(data_pkg) / "simulation_model_data.pkl"))
sim.summary()
sim.print_stats_start_values_by_cluster()

# Simuliere ein Ramp-Down-Profil mit gegebenen Start Werten
start_values = [5.0, 3.0, 1.0]
ramp = sim.generate_simulated_ramp_down(start_values=start_values)

# Visualisierung
sim.plot_ramp_down(ramp)
```

---

## Methode: `generate_simulated_ramp_down`

Die Methode generiert in dieser Klasse realistisch **abfallende Ramp-Down-Profile**.

---

### Beschreibung

Die Methode erzeugt synthetische Ramp-Down-Zeitreihen auf Basis gespeicherter Cluster und GP-Modelle. 
Wenn 'start_values` angegeben werden, erfolgt die Auswahl eines geeigneten Clusters automatisch. 
Falls kein direkt passender Cluster gefunden wird, wird nach einem Cluster gesucht, dessen drei Kanäle so skaliert werden können,
dass sie die Start-Werte gegeben. Ist dies auch nicht möglich, werden die Kanäle einzeln anhand passender Cluster simuliert und zur Not skaliert.
Über 'preferred_cluster' kann eine Vorauswahl an möglichen Clustern beschrieben werden.
Über 'different_clusters' wird angegeben, ob im Falle von n_samples >1, unterschiedliche Clusters beim Generieren der syntethitischen Daten berücksichtigt werden.

Diese kann beispielsweise über nutzer-spezifische Methoden getroffen werden.

---

### Parameter

| Parameter            | Typ                  | Beschreibung                                                           | Optional | Standardwert |
|----------------------|----------------------|------------------------------------------------------------------------|----------|--------------|
| `start_values`       | `list[float]`        | Zielwerte für die drei Kanäle (z. B. `[current1, current2, current3]`) | ✅        | `None`       |
| `n_samples`          | `int`                | Anzahl der zu generierenden Samples                                    | ✅        | `1`          |
| `tol`                | `float`              | Toleranz bei der Anpassung an die Start- Werte                         | ✅        | `1e-2`       |
| `preferred_clusters` | `list[str]`          | Optional: Liste bevorzugter Cluster-IDs                                | ✅        | `None`       |

---

### Rückgabewert

- `np.ndarray`: Ein Array der Form `(T, 3)`, das das generierte Ramp-Down-Profil darstellt.

---

### Beispiel

```python
# Beispiel 1: Start-werte vorgeben
sim.generate_simulated_ramp_donw(start_values=[5.0, 5.0, 10.0])

# Beispiel 2: Ohne Start-werte – zufälliges realistisches Profil
sim.generate_simulated_ramp_down()

# Beispiel 3: Mit Cluster-Einschränkung
sim.generate_simulated_ramp_down(start_values=[15, 5, 10], preferred_clusters=["cluster_3"])
```

---

### Visualisierung

```python
sim.plot_ramp_down(ramp, title="Beispielhafte synthetische Ramp-Down-Zeitreihe")
```

---

## Zusatzfunktionen

- `summary()`: Überblick über Clusteranzahl, Frequenzen und Statistikdaten
- `print_stats_start_values_by_cluster()`: Ausgabe statistischer Endwerte pro Cluster
- `choose_cluster_with_fallbacks()`: interne Clusterwahl mit mehreren Matchingstrategien