# Synthetische Generierung multivariater Lade-Zeitreihen
MIt diesem Package werden Methoden zur Simulation von Stromprofilen von Ladevorgängen bereitgestellt. Dies betrifft insbesondere die ramp-up-Phase und die stagnante Phase (konstanter Strom).
Die Ramp-Down-Phase ist nur der Vollsändigkeit halber hinzugefügt, kann aber fehlerhaft sein (bzw. die zugrunde liegende Datenbasis ist zu gering). Deshalb für realistische Simulation der ramp-down-Phase (CV-Phase), könnte man batteriemodelle nutzen. Beispiel hierfür ist in [...](https://github.com/20Giant-CH/PyChargeModel_with_current) implementiert.

Doku ist im Ordner simulation_charging_prfoile_current/docs zu finden

# 🔄 Simulation – Synthetische Generierung multivariater Zeitreihen

Diese Klasse erlaubt die **realitätsnahe Simulation von multivariaten Zeitreihen** (z. B. Stromverläufe) auf Basis vortrainierter **Gaussian-Process-Modelle** (GPs) pro Cluster. Ziel ist es, synthetische Kurven mit realistischer Struktur zu erzeugen – z. B. für Ladevorgänge oder andere technische Zeitreihen.

---

## 🚀 Features

- Erzeugt  dreikanalige Zeitreihen zum Ramp-up von Ladevorgängen
- Berücksichtigt verschiedene Cluster-Modelle mit unterschiedlichen Mustern
- Unterstützt automatische Clusterwahl passend zu gewünschten Zielwerten
- Optional skalierbar, damit Endwert(e) der Zeitreihe realen Szenarien entsprechen

---

## 🛠️ Voraussetzungen

Die `Simulation`-Klasse benötigt folgende vorbereitete Daten:

| Objekt | Beschreibung |
|--------|--------------|
| `gp_models_by_cluster` | Dictionary: Cluster → list of GP models (je Kanal) |
| `norm_params_by_cluster` | Dictionary: Cluster → list of (min, max) pro Kanal |
| `maxlen_by_cluster` | Dictionary: Cluster → maximale Samplelänge |
| `final_values_by_cluster` | Dictionary: Cluster → np.array der finalen Werte aller Originalkurven |
| `cluster_keys` | Liste aller verfügbaren Clusterkeys, z. B. `[(0,1,2), (2,1,0)]` |
| `permutations` *(optional)* | Liste gültiger Permutationen der Kanäle |

---

## 📄 Beispiel: Nutzung der Klasse

Im Init werden entsprechende Dateien geladen, und die Parameter gesetzt. 
So können mithilfe der Methode 'generate_simulated_ramp_up()' syntethische Ramp-Up-Phasen der Ladevorgänge erstellt werden: 
```python
sim = Simulation('simulation_model_data.pkl')
sim.summary()
ramp = sim.generate_simulated_ramp_up()
sim.plot_ramp_up(ramp)
```
---

### Methode: `generate_simulated_ramp_up`

Erstellt ein synthetisches Ramp-Up-Profil für dreikanalige Zeitreihen (z. B. Stromstärken), basierend auf gespeicherten Clustern und GP-Modellen.

---

#### Beschreibung

Die Methode erzeugt ein oder mehrere synthetische Ramp-Up-Profile. Dabei kann der Nutzer optionale Ziel-Endwerte (`final_values`) für alle drei Kanäle angeben, um die Simulation gezielt zu steuern. Falls `final_values` vorgegeben sind, wird versucht, passende Cluster auszuwählen und eine Skalierung so durchzuführen, dass das erzeugte Profil nahe an diesen Zielwerten liegt. Falls keine `final_values` angegeben werden, wird ein zufälliges Cluster ausgewählt und ein Profil daraus generiert. Mithilfe von 'preferred_clusters' kann die Auswahl der Cluster eingeschränkt werden

---

#### Parameter

| Parameter          | Typ                | Beschreibung                                                                                   | Optional  | Standardwert   |
|--------------------|--------------------|-----------------------------------------------------------------------------------------------|-----------|----------------|
| `final_values`     | `list` oder `np.ndarray` | Ziel-Endwerte für alle 3 Kanäle (z.B. `[current1, current2, current3]`), zur Steuerung der Simulation. | Ja        | `None`         |
| `n_samples`        | `int`              | Anzahl der zu generierenden synthetischen Samples.                                           | Nein      | `1`            |
| `tol`              | `float`            | Toleranz für die Annäherung an die finalen Werte bei der Simulation.                         | Nein      | `1e-2`         |
| `preferred_clusters`| `list`             | Liste mit bevorzugten Cluster-Keys, aus denen die Auswahl erfolgt (wenn angegeben).          | Ja        | `None`         |

---

#### Rückgabewert

- `np.ndarray` – Ein Array mit Form `(T, 3)`, das das synthetisch erzeugte Ramp-Up-Profil enthält, wobei `T` die Anzahl der Zeitpunkte ist.

---

#### Verwendung

```python
# Beispiel 1: Simuliere ein Ramp-Up-Profil mit gegebenen finalen Stromwerten
final_values = [10.0, 5.0, 2.5]  # Ziel-Endwerte für current1, current2, current3
simulated_profile = simulation.generate_simulated_ramp_up(final_values=final_values, n_samples=1)

# Beispiel 2: Simuliere ein zufälliges Ramp-Up-Profil ohne Vorgabe finaler Werte
simulated_profile_random = simulation.generate_simulated_ramp_up(n_samples=3)

# Beispiel 3: Simuliere mit bevorzugten Clustern
preferred_clusters = ['cluster_1', 'cluster_3']
simulated_profile_pref = simulation.generate_simulated_ramp_up(preferred_clusters=preferred_clusters, n_samples=2)

```
---

### Visualisierung

Mithilfe der Methode plot_ramp_up kann ein Sample visualisiert werden

```python
sim.plot_ramp_up(simulated_profile)
```

---


