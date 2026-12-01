# Marked Neural Hawkes CT-LSTM – Simulation Framework

SIMULATION_RP2 erlaubt die Simulation der konstanten Stromphasen, während eines Ladevorgangs.
Dazu werden kontinuierliche zeitliche Ereignisprozesse mit kontinuierlichen Marks (z. B. Änderungen von Ladeströmen) abgebildet. 
Das Herzstück bildet ein Marked Neural Hawkes / CT‑LSTM kombiniert mit einem Mixture Density Network (MDN).

---

Dieses Dokument beschreibt: 
- den Simulation_SP2 Generator  
- alle wichtigen Methoden, Optionen und Nutzungsszenarien  
- das Marked Neural Hawkes CT-LSTM Modell 

---

# 1. Generator: Simulation_SP2

Der Generator ist eine flexible Simulations-Engine basierend auf dem trainierten Modell.

Er erledigt:

✅ Event-Simulation via Ogata-Thinning  
✅ Mark-Sampling aus MDN / Clustern / manuell  
✅ Rückskalierung von ΔL in reale Ampere  
✅ Rekonstruktion absoluter Ströme  
✅ Postprocessing gegen unphysikalische/rauschartefakte  
✅ kontinuierliche Simulation für beliebige Längen  
✅ Ausgabe in 1-Hz-Zeitreihen  

---

# 2. Nutzung des Generators

---
## 2.1 Generator initialisieren

    gen = Simulation_SP2(
        model_ckpt="marked_neural_hawkes.pt",
        model_cfg="nhp_config_marked.json",
        seq_length_file="sequence_lengths.npy",
        cluster_info_file="cluster_info.pkl"
    )

Der Generator lädt:
- das Modell (PT-Datei)
- die Config (Dimensionen, MDN-Parameter, Skalierung)
- Trainingslängen (für zufällige T_end Simulationen)
- Clusterinformationen (für sampling_mode="cluster")

---

# 2.2 Wichtige Methoden des Generators

------------------------------------------------------------
### 2.2.1 generate_continuous_sample(...)
Erzeugt ein plausibilisiertes kontinuierliches Ladeprofil beliebiger Dauer.

    sample = gen.generate_continuous_sample(
        duration_seconds=3600,
        start_currents=[15,15,15],
        block_duration_seconds=300
    )
Parameter:
- duration_seconds: Ziel-Dauer der gesamten Sequenz
- start_currents: Startwerte für die drei Kanäle (L1, L2, L3)

Dahinter steckt:
1. mithilfe von simulate_sequence wird eine Sequenz simuliert  
2. Diese Sequenzen werden rückskaliert und so Ströme rekonstruiert
3. Anschließend findet Postprocessing statt (Sequenz soll keinen Drift haben, oder dauerhafte Niveauveränderungen bei den einzelenne Kanälen), was potentiell die Sequenzdauer kürzt, weshalb meist mehrere Sequenzblöcke simuliert werden müssen, um die geforderte Zeitdauer zu erreichen
3.1. globales Zusammenfügen (letztze sequenz wird an die vorherige angehängt) um damit postprocessing durchzuführen
3.2. Jump-Filter : Alle Zeitpunkte entfernen, an denen die Änderung der letzten 100sekunden  über einem Schwellenwert liegt
3.3. MA-Filter + Kürzung : Alle Zeitpunkte entfernen, an denen die Abweichung zum MA über einem Schwellenwert liegt
4. erneutes Zusammenfügen: Sequenz, die postprocessing überstanden hat, wird an die vorherige angehängt und es geht mit 1 weiter, solandge bis Gesamtdauer erreicht ist
5. Trimmen auf Zielzeit  

Output:
- t          (Eventzeiten)
- x_std      (ΔL standardisiert)
- x_orig     (ΔL Ampere)
- currents   (absolute Ströme)

------------------------------------------------------------
### 2.2.2 convert_sim_output_to_1s(...)
Konvertiert output aus generate_continous_sample zu einem 1‑Hz Stromsignal. Zuvor ist die Sequenz event-basiert dargestellt

    sig = gen.convert_sim_output_to_1s(sample, 3600)

Gibt shape (3600, 3) für drei Phasen aus.

------------------------------------------------------------
### 2.2.3 generate_continuous_batch(...)
Mehrere Continuous-Samples erzeugen:

    batch = gen.generate_continuous_batch(
        n_samples=10,
        duration_seconds=3600,
        start_currents=[0,0,0]
    )

------------------------------------------------------------
### 2.2.4 postprocess_remove_nonreturn_jumps(...)
Sehr detaillierter Filter gegen:
- Sprünge > jump_threshold ohne Rückkehr
- Drifts über drift_rate_threshold
- MA-Abweichungen über ma_window_seconds
- Zero‑Channel Erkennung

Diese Methode wird in generate_continous_sample automatisch verwendet, um Sequenzen anzupassen


### 2.2.5 simulate_sequence(...)
Simuliert EINE Ereignissequenz basierend auf dem geladenen Modell.

Aufruf:
    gen.simulate_sequence(
        T_end=30.0,
        safety_mult=1.5,
        dt_min=0.02,
        sampling_mode="mdn"
    )

#### Parameter:
- T_end  
  *Wenn gesetzt → fixe Simulationsdauer (in Minuten)*  
  *Wenn None → zufällige Trainingslänge*

- safety_mult  
  Faktor für Ogata-Thinning (λ_max ≈ λ(t) * safety_mult)

- dt_min  
  Mindestabstand zwischen Events

- sampling_mode ∈ {"mdn", "cluster", "manual"}  
  Mark-Sampling-Modus

- manual_mean + manual_scale  
  nur für sampling_mode="manual"

Ergebnis:
- gen.sequence = {"t": ..., "x": ...}

------------------------------------------------------------
### 2.2.6 generate_synthetic_samples(...)
Erzeugt mehrere Sequenzen als ΔL + absolute Ströme.

    samples = gen.generate_synthetic_samples(
        n_samples=5,
        reconstruct_currents=True
    )

Ergebnis pro Sample:
- t        : Eventzeiten
- x_std    : ΔL (standardisiert)
- x_orig   : ΔL (Ampere)
- currents : absolute Ströme

------------------------------------------------------------
---

# 2.3 Fehlerbehandlung (Fault Injection)

SIMULATION_SP2 unterstützt die gezielte Erzeugung synthetischer Fehlerbilder auf den erzeugten Stromprofilen.

Die Fehler werden nach der Rekonstruktion der absoluten Ströme und nach dem vollständigen Postprocessing auf die gesamte zusammengesetzte Stagnationsphase angewendet.

Dadurch werden Fehler nicht auf einzelne Simulationsblöcke, sondern auf die komplette erzeugte Sequenz appliziert.

---

## 2.3.1 Aktivierung

Fehler können direkt über den Generator aktiviert werden:

```python
gen = Simulation_SP2(
    ...,
    fault_type=3,
    fault_channels=[0]
)
```

Parameter:

- fault_type
  - Auswahl des Fehlertyps

- fault_channels
  - betroffene Kanäle

```python
None
```

→ automatische Zufallsauswahl

```python
[0]
```

→ L1

```python
[1]
```

→ L2

```python
[2]
```

→ L3

```python
[0,2]
```

→ L1 und L3

```python
[0,1,2]
```

→ alle Kanäle

---

## 2.3.2 Zeitpunkt der Fehleranwendung

Die Fehler werden am Ende von
`generate_continuous_sample()`
angewendet:

```python
if self.fault_type != 0:
    full_currents_faulty = self._apply_fault(
        full_currents
    )
```

Ablauf:

```text
Simulationsblock 1
    +
Simulationsblock 2
    +
Simulationsblock 3
    +
...
    ↓
Postprocessing
    ↓
Zusammengefügte Stagnationsphase
    ↓
Fehlerinjektion
    ↓
Finales Ladeprofil
```

Dadurch können Fehler über mehrere intern zusammengesetzte Simulationsblöcke wirken.

---

## 2.3.3 Übersicht der Fehlertypen

### fault_type = 0

Kein Fehler

```python
fault_type=0
```

Die erzeugte Stagnationsphase bleibt unverändert.

---

### fault_type = 1

Fluctuation Fault

Kurze wiederkehrende starke Einbrüche des Stroms auf ausgewählten Kanälen.

Eigenschaften:

- betrifft einen oder mehrere Kanäle
- mehrere Fehlerereignisse innerhalb einer Sequenz möglich
- Strom fällt auf wenige Prozent seines ursprünglichen Niveaus ab

Standardparameter:

```python
shape=0.9364
scale=155.6527
duration_range=(8, 10)
minimum_range=(0.0, 0.05)
```

Bedeutung:

```python
minimum_range=(0.0,0.05)
```

entspricht

```text
0 % bis 5 % Reststrom
```

Beispiel:

```text
16A
16A
16A

0.5A
0.5A

16A
16A
```

---

### fault_type = 2

Long Fluctuation Fault

Länger andauernde Stromeinbrüche mit mehreren Fluktuations- und Erholungsphasen.

Eigenschaften:

- prozentuale Stromeinbrüche
- mehrere Fluktuationen innerhalb eines Fehlerfensters
- Rückkehr zum Ausgangsniveau

Standardparameter:

```python
fault_duration_range=(20, 100)
n_fluctuations_range=(3, 8)

normal_drop_range=(0.07, 0.20)

strong_drop_range=(0.20, 0.40)

strong_drop_probability=0.10
```

Beispiel:

```text
16A
↓
13A
↓
15A
↓
11A
↓
16A
```

---

### fault_type = 3

Asynchronous Fault 1

Erzeugt eine Asynchronität zwischen den Phasen.

Eigenschaften:

- ein Kanal wird als Hauptkanal verwendet
- Schwankungen des Hauptkanals werden verstärkt
- übrige Kanäle erhalten einen langsamen Drift

Standardparameter:

```python
fluctuation_amplification=0.10

max_trend=0.04
```

Bedeutung:

```python
fluctuation_amplification=0.10
```

→ 10 % stärkere Schwankungen

```python
max_trend=0.04
```

→ maximal ±4 % Drift relativ zum Kanalniveau

Beispiel:

```text
L1:
normale Schwankungen

L2:
langsame Drift nach oben

L3:
langsame Drift nach unten
```

---

### fault_type = 4

Asynchronous Fault 2

Erzeugt langsame Rampenereignisse auf einzelnen Kanälen.

Eigenschaften:

- ein oder mehrere Kanäle betroffen
- langsamer Anstieg
- langsamer Rückgang
- mehrere Rampenereignisse pro Sequenz möglich

Standardparameter:

```python
ramp_height_range=(0.04, 0.05)

ramp_duration_range=(250, 1750)

return_duration_range=(0, 100)

pause_range=(0, 150)

n_events_range=(2, 8)
```

Bedeutung:

```python
ramp_height_range=(0.04,0.05)
```

entspricht

```text
4 % bis 5 % des Kanalniveaus
```

Beispiel:

```text
16A
16A
16.4A
16.7A
16.9A
16.6A
16.2A
16.0A
```

---

### fault_type = 5

Phase Loss Fault

Ausfall einzelner Stromphasen.

Eigenschaften:

- ein oder mehrere Kanäle betroffen
- permanenter oder temporärer Ausfall möglich
- Strom der betroffenen Kanäle wird auf 0 A gesetzt

Parameter:

```python
temporary=False
```

→ permanenter Ausfall

```python
temporary=True
```

→ temporärer Ausfall

Zusätzlich:

```python
fault_duration_range=(100, 1000)
```

für temporäre Ausfälle.

Beispiele:

Permanenter Ausfall:

```text
L1:
0A über gesamte Sequenz
```

Temporärer Ausfall:

```text
16A
16A
16A

0A
0A
0A

16A
16A
```

Mehrphasiger Ausfall:

```python
fault_channels=[0,2]
```

```text
L1 = 0A
L3 = 0A
```

---

## 2.3.4 Fehlerparameter überschreiben

Alle Fehlermodelle unterstützen zusätzliche Parameter.

Dadurch können Intensität, Dauer und Anzahl der Fehlerereignisse gezielt gesteuert werden.

Beispiel:

```python
gen = Simulation_SP2(
    fault_type=4,
    fault_channels=[0,2]
)
```

Innerhalb der Fehlerfunktionen können u.a. folgende Parameter angepasst werden:

### Fluctuation Fault

```python
duration_range
minimum_range
shape
scale
```

### Long Fluctuation Fault

```python
fault_duration_range
n_fluctuations_range

normal_drop_range
strong_drop_range

strong_drop_probability
```

### Asynchronous Fault 1

```python
fluctuation_amplification
max_trend
```

### Asynchronous Fault 2

```python
ramp_height_range

ramp_duration_range

return_duration_range

pause_range

n_events_range
```

### Phase Loss Fault

```python
temporary

fault_duration_range
```

---

## 2.3.5 Debugging und Analyse

Für Debug-Zwecke werden sowohl die fehlerfreie als auch die fehlerhafte Sequenz bereitgestellt.

```python
sample["currents"]
```

Fehlerbehaftete Ströme

```python
sample["currents_clean"]
```

Originale Ströme ohne Fehler

Die reine Fehlerkomponente ergibt sich aus:

```python
fault_delta = (
    sample["currents"]
    - sample["currents_clean"]
)
```

Visualisierung:

```python
sim_sp.plot_stagnant(
    fault_delta,
    title="FAULT DELTA"
)
```

Der Delta-Plot zeigt ausschließlich den Beitrag des künstlich erzeugten Fehlers und eignet sich besonders zur Validierung der implementierten Fehlermodelle.

## 2.3.6 Parameterreferenz der Fehlermodelle

### Fluctuation Fault (fault_type = 1)

| Parameter | Beschreibung | Standardwert |
|------------|-------------|-------------|
| shape | Formparameter der Lognormalverteilung für Abstände zwischen Fehlerereignissen | 0.9364 |
| scale | Skalenparameter der Lognormalverteilung für Abstände zwischen Fehlerereignissen | 155.6527 |
| duration_range | Dauer eines einzelnen Aussetzers in Samples | (8, 10) |
| minimum_range | Verbleibender Stromanteil während des Aussetzers | (0.0, 0.05) |

Beispiel:

```python
minimum_range=(0.0,0.05)
```

bedeutet:

```text
0 % bis 5 % Reststrom
```

---

### Long Fluctuation Fault (fault_type = 2)

| Parameter | Beschreibung | Standardwert |
|------------|-------------|-------------|
| fault_duration_range | Gesamtdauer des Fehlerfensters | (20, 100) |
| n_fluctuations_range | Anzahl der Einbrüche innerhalb des Fehlerfensters | (3, 8) |
| normal_drop_range | Normale relative Stromeinbrüche | (0.07, 0.20) |
| strong_drop_range | Starke relative Stromeinbrüche | (0.20, 0.40) |
| strong_drop_probability | Wahrscheinlichkeit für starke Einbrüche | 0.10 |

Beispiel:

```python
normal_drop_range=(0.10,0.25)
```

→ Strom fällt um 10 % bis 25 %

```python
strong_drop_range=(0.40,0.60)
```

→ Strom fällt um 40 % bis 60 %

---

### Asynchronous Fault 1 (fault_type = 3)

| Parameter | Beschreibung | Standardwert |
|------------|-------------|-------------|
| fluctuation_channel | Hauptkanal mit verstärkten Schwankungen | zufällig |
| fluctuation_amplification | Verstärkungsfaktor der vorhandenen Schwankungen | 0.10 |
| max_trend | Maximaler Drift der übrigen Kanäle relativ zum Kanalniveau | 0.04 |
| noise_level | Zusätzliches relatives Rauschen | 0.005 |

Beispiel:

```python
fluctuation_amplification=0.25
```

→ Schwankungen werden um 25 % verstärkt

```python
max_trend=0.10
```

→ Drift bis ±10 % des Kanalniveaus

---

### Asynchronous Fault 2 (fault_type = 4)

| Parameter | Beschreibung | Standardwert |
|------------|-------------|-------------|
| affected_channels | Betroffene Kanäle | zufällig |
| n_affected_channels | Anzahl zufällig gewählter Kanäle | 1 oder 2 |
| ramp_height_range | Relative Höhe der Rampe | (0.04, 0.05) |
| ramp_duration_range | Dauer des Rampenanstiegs | (250, 1750) |
| return_duration_range | Dauer des Rückgangs | (0, 100) |
| pause_range | Pause zwischen zwei Rampenereignissen | (0, 150) |
| n_events_range | Anzahl der Rampenereignisse | (2, 8) |

Beispiel:

```python
ramp_height_range=(0.10,0.30)
```

→ Rampe erreicht 10 % bis 30 % des Kanalniveaus

Bei:

```text
16 A
```

ergibt sich:

```text
1.6 A ... 4.8 A Hub
```

---

### Phase Loss Fault (fault_type = 5)

| Parameter | Beschreibung | Standardwert |
|------------|-------------|-------------|
| affected_channels | Betroffene Kanäle | zufällig |
| n_affected_channels | Anzahl zufälliger Kanäle | 1 oder 2 |
| temporary | Temporärer oder permanenter Ausfall | False |
| fault_duration_range | Dauer des temporären Ausfalls | (100, 1000) |

Beispiel:

```python
temporary=False
```

→ kompletter Ausfall über gesamte Stagnationsphase

```python
temporary=True
```

→ temporärer Phasenausfall

```python
fault_duration_range=(200,500)
```

→ Ausfalldauer zwischen 200 und 500 Samples

---

### Kanalindizes

| Kanal | Index |
|---------|---------|
| L1 | 0 |
| L2 | 1 |
| L3 | 2 |

Beispiele:

```python
fault_channels=[0]
```

→ nur L1

```python
fault_channels=[1,2]
```

→ L2 und L3

```python
fault_channels=[0,1,2]
```

→ alle Phasen

# 3. Beispiel: Komplettlauf

    gen = Simulation_SP2(...)

    sample = gen.generate_continuous_sample(
        duration_seconds=7200,
        start_currents=[0, 0, 0],
        block_duration_seconds=300
    )

    signal_1hz = gen.convert_sim_output_to_1s(sample, 7200)

    print(signal_1hz.shape)



---


# 4. Modell: MarkedNeuralHawkesCTLL

Das Modell ist eine kontinuierliche Erweiterung eines LSTMs (CT‑LSTM) und beschreibt:
- zeitkontinuierliche Ereignisprozesse  
- mit kontinuierlichen „Marks“ (hier: Δ-Stromwerte in 3 Phasen)

Das Modell wurde mit Events und zugehörigen Zeitpunkten trainiert, um die Dynamik von Ladeprofilen zu erfassen.
Die Events sind als Änderungen der Ströme (ΔL) in den drei Stromphasen definiert, und die Zeitpunkte entsprechen den Momenten, in denen diese Änderungen auftreten.
Das Modell soll also die zeitliche Abfolge von Stromänderungen und deren Größenordnung lernen, um realistische Ladeprofile (konstante Stromprofile) zu generieren und zu simulieren.
So können die Abhängigkeiten zwischen den Stromänderungen und deren zeitlichen Abständen erfasst werden, was für die Simulation von Ladeprofilen entscheidend ist.

## 4.1 Komponenten

### • CT‑LSTM State
Der interne Zustand besteht aus:
- c(t)  (Cell State)
- c̄(t) (Drift-Zielwert)
- δ(t) (Decay-Rate)
- o(t) (Output-Gate)

Zwischen Ereignissen zerfällt der Zustand exponentiell:
    c(t) = c̄ + (c_prev – c̄) * exp(-δ * (t – t_prev))

### • Ereignis-Update
Wenn ein Ereignis mit Mark x_i eintritt:
    h_minus → h_plus  (über Gates und mark-basiertes MLP)

Das Mark x_i beeinflusst also direkt den Zustand.

### • Intensität λ_total(t)
    λ(t) = softplus(lam_head(h(t)))

Dies ist die Gesamt-Intensität des Punktprozesses.

### • Mark-Dichte p(x | h)
Ein Mixture Density Network (MDN) liefert:
- π_j   (Mixture Weights)
- μ_j   (Mittelwerte)
- σ_j   (Diag-Kovarianzen)

Verwendet wird ein GMM (diagonal).

### • Trainingsziel
Negative Log-Likelihood:

    NLL = Σ_i [ -log λ(t_i) - log p(x_i | h(t_i^-)) ]
          + Σ Intervalle ∫ λ(s) ds

Das Integral wird per Monte‑Carlo approximiert.

---


# 5. Ablauf der Simulation (Interne Nutzung des Modells)

Der Generator nutzt das Modell (siehe weiter unten) folgendermaßen:

1. **Startwerte setzen** (c0, cbar0, logdelta0, o0)
2. **Zwischen Events**  
    c(t) wird per exponentiellem Decay berechnet
3. **Intensität λ(t)** wird aus dem aktuellen h(t) berechnet
4. **Ogata-Thinning** bestimmt den nächsten Event-Zeitpunkt
5. **Mark-Sampling**
    - MDN → π, μ, σ → Stichprobe  
    - oder Cluster-Zentren  
    - oder manuell
6. **Event-Update**
    h_minus, mark → neues h(t_i^+)
7. **ΔL → Ampere** Rückskalierung
8. **Integration → absolute Ströme**
9. **Postprocessing** (Jump, Drift, MA)
10. **Continuous Concatenation** (optional)



---