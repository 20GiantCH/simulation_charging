import sys
import os
import warnings
from sklearn.exceptions import InconsistentVersionWarning

sys.path.append(os.path.abspath("../.."))
warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

from helpers import load_data

if __name__ == "__main__":
    import os
    DATA_RAW_DIR = os.environ.get('DATA_RAW_DIR') or ('data/raw' if os.path.exists('data/raw') else '.')
    analyzer4 = load_data(os.path.join(DATA_RAW_DIR,'stagnantphase_data.pkl'))

    stagnant_phases = analyzer4.anaInitiator.stagnant_phs.data
    # Anzahl der Zeilen/Elemente
    try:
        count = len(stagnant_phases)
    except TypeError:
        count = None
    if count is not None:
        print(f"Anzahl der erkannten Stagnant Phases: {count}")
    else:
        print("Anzahl der erkannten Stagnant Phases: unbekannt (kein len())")

    # Sicher den ersten Eintrag ausgeben (DataFrame, Liste, Dict, etc.)
    try:
        if count == 0:
            print("Keine Stagnant Phases vorhanden.")
        elif hasattr(stagnant_phases, 'head'):
            # Pandas DataFrame/Series: gebe die erste Zeile gut formatiert aus
            try:
                print("Erste Zeile (DataFrame):")
                print(stagnant_phases.head(1).to_string(index=False))
            except Exception:
                # Fallback: Wörterbuch-Record
                recs = stagnant_phases.head(1).to_dict(orient='records')
                print(recs[0] if recs else "<leer>")
        elif isinstance(stagnant_phases, (list, tuple)):
            print("Erstes Element (Sequenz):")
            print(stagnant_phases[0])
        elif isinstance(stagnant_phases, dict):
            print("Erstes Key/Value-Paar (Dict):")
            print(next(iter(stagnant_phases.items())))
        else:
            # Generischer Fallback
            it = iter(stagnant_phases)
            print("Erstes Element (Iterator):")
            print(next(it))
    except Exception as e:
        import traceback
        print(f"Fehler beim Zugriff auf das erste Element: {e!r}")
        print(f"Typ: {type(stagnant_phases)} | Shape: {getattr(stagnant_phases, 'shape', None)}")
        traceback.print_exc()

    print("-- Done --")

    #stagnant_phases enhält alle phasen, die als stagnant klassifiziert wurden:
    #process_id weist die phase dem Ladeprozess zu
    #interpolated_phase_data enthält die daten, wie sie interpoliert wurden
    # (d.h. strom jede sekunde, statt mit lücken, wie bei rohdaten)
    #voltage und power sind ega., es geht vor allem um current
    #spalte curren1, current2, current3 stehen die stromdaten auch interpoliert (ohne timestamps)
    #in spalte 'current_phase' ist die phase nochmal abgepsiechert mit "start", "end" und "type"
    # --> type == stagnant, start und end sind Start und Endzeit
    # in df_subset sind die rohdaten zu der phase abspeichert: allerdings auch noch die daten etwas davor und danach,
    # also kann man nochmal eingrenzen auf die richtigen zeitpunkte
    #subphasews enthält eine liste an "subphasesn: das ist ein relikt aus meiner phasenerkennung: hier sind evtl noch
    # phasen mit type "charging_changing_fluctuation",..., --> ist aber irrelevant


    # Es geht darum die Phasen current1, current2, current3 nachzubilden, nachzusimulieren
    # Bei ramp-up und ramp-down habe ich das mit Gauß-Prozessregression gemacht: in viele cluster eingeteilt und jedes cluster wird mit Gpr nachsimuliert
    # bei stagnant evtl mit ml? oder auch andere ansätze

