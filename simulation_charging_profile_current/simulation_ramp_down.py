from utils.find_gps2 import *
import os
import matplotlib.pyplot as plt
from itertools import permutations
import numpy as np
import importlib.resources as pkg_resources
import simulation_charging_profile_current.data.processed as data_pkg


# Helper print: only print when Simulation_RD.debug is False
def mprint(*args, **kwargs):
    try:
        debug_flag = getattr(Simulation_RD, "debug", False)
    except NameError:
        # If class not defined yet, assume debug off (so prints show)
        debug_flag = False
    if debug_flag:
        print(*args, **kwargs)


def simulation_ramp_down(load = False, test = False):
    if load:

            root = get_project_root()
            filepath = pkg_resources.files(data_pkg) / "simulation_model_data_rd.pkl"
            filepath = str(filepath)  # falls benötigter type
            # root = get_project_root()
            # DATA_PROC_DIR = os.path.join(root, "data", "processed")
            # filepath = os.path.join(DATA_PROC_DIR, "simulation_model_data.pkl")
            # sim = Simulation_RU(filepath)
            sim = Simulation_RD(filepath)
            sim.summary()
            sim.print_stats_start_values_by_cluster()
            if test:
                for start_value in [10,15]:
                    for start_value2 in [5,15]:
                        for start_value3 in [10,15]:
                            for tol in [1e-2]:

                                mprint(f'scenario with start values: {start_value, start_value2, start_value3} and tol: {tol}')
                                start_values = [start_value, start_value2, start_value3]

                                ramp = sim.generate_simulated_ramp_down(start_values, tol = tol, n_samples = 5, different_clusters=True)

                                mprint(f"Generiertes Ramp-Down mit Endwerten {start_values}:")
                                mprint(ramp[-1])  # Zeige die Endwerte

                                # Visualisierung hinzufügen
                                sim.plot_ramp_down(ramp)
            ramp = sim.generate_simulated_ramp_down(n_samples = 20)
            sim.plot_ramp_down(ramp)
            #simulation_data = load_data(os.path.join(DATA_PROC_DIR, 'simulation_model_data.pkl'))

    else:
            gp_models_by_cluster = load_data('../charging/discharginggp_models.pkl')
            norm_params_by_cluster = load_data('../charging/dischargingnorm_params.pkl')
            maxlen_by_cluster = load_data('../charging/dischargingmaxlen.pkl')


            # compute frequencies of gp_models
            frequency_by_cluster = {}
            TOTAL_num = 0
            for key in gp_models_by_cluster:
                model = gp_models_by_cluster[key]
                maxlen = maxlen_by_cluster[key]
                num_curves = model.X.shape[0] // maxlen  # Ganzzahliger Anteil
                frequency_by_cluster[key] = num_curves
                TOTAL_num += num_curves

            mprint(TOTAL_num)
            for key in frequency_by_cluster:
                frequency_by_cluster[key] = frequency_by_cluster[key] / TOTAL_num

            stats_start_values_by_cluster = plot_gp_original_vs_synthetic(gp_models_by_cluster, norm_params_by_cluster, maxlen_by_cluster, plot_synth=False)
            plot_distribution_of_start_values(stats_start_values_by_cluster)

            simulation_data = {
                "frequency_by_cluster": frequency_by_cluster,
                "stats_start_values_by_cluster": stats_start_values_by_cluster,
                "gp_models_by_cluster": gp_models_by_cluster,
                "norm_params_by_cluster": norm_params_by_cluster,
                "max_lens_by_cluster": maxlen_by_cluster,
                "total_num_curves": TOTAL_num
            }
            root = get_project_root()
            DATA_PROC_DIR = os.path.join(root, "data", "processed")
            save_data(simulation_data, os.path.join(DATA_PROC_DIR, 'simulation_model_data_rd.pkl'))
            #todo: kurvenverbesserung erstmal außen vor, simulierte kurven verbessern --> erster wert vor anstieg und nach anstieg, varieren (manchmal noch länger flach und dann aber steilerer ansteig,...) --> werte mit normalverteilung verrauschen


class Simulation_RD:
    # class-level debug flag; default False means prints are shown
    debug = False

    def __init__(self, filepath=None, debug=False):
        # Allow setting debug at construction time (updates class flag too)
        Simulation_RD.debug = debug
        self.debug = debug

        if filepath is None:
            filepath = pkg_resources.files(data_pkg) / "simulation_model_data.pkl"
            filepath = str(filepath)  # falls benötigter type
            # root = get_project_root()
            # DATA_PROC_DIR = os.path.join(root, "data", "processed")
            # filepath = os.path.join(DATA_PROC_DIR, "simulation_model_data.pkl")
            # sim = Simulation_RU(filepath)
        self.load_simulation_data(filepath)

    def load_simulation_data(self, filepath):
        simulation_data = load_data(filepath)

        self.frequency_by_cluster = simulation_data.get("frequency_by_cluster", {})
        self.stats_start_values_by_cluster = simulation_data.get("stats_start_values_by_cluster", {})
        self.gp_models_by_cluster = simulation_data.get("gp_models_by_cluster", {})
        self.norm_params_by_cluster = simulation_data.get("norm_params_by_cluster", {})
        self.maxlen_by_cluster = simulation_data.get("max_lens_by_cluster", {})
        self.total_num_curves = simulation_data.get("total_num_curves", 0)

    def print_stats_start_values_by_cluster(self):
        """
        Gibt die gespeicherten Statistik-Werte der starten Werte für jeden Cluster aus.
        Erwartet, dass self.stats_start_values_by_cluster ein Dictionary mit folgendem Aufbau ist:
            {
                'cluster_key_1': {'mean': ..., 'std': ..., 'min': ..., 'max': ...},
                'cluster_key_2': {...},
                ...
            }
        """
        if not self.stats_start_values_by_cluster:
            mprint("Keine Statistikdaten zu Start Werten vorhanden.")
            return

        mprint("Statistiken der Start-Werte pro Cluster:")
        for cluster_key, stats in self.stats_start_values_by_cluster.items():
            mprint(f"\nCluster: {cluster_key}")
            for stat_name, value in stats.items():
                mprint(f"  {stat_name}: {value:.4f}" if isinstance(value, (float, int)) else f"  {stat_name}: {value}")

    def summary(self):
        mprint(f"Total number of curves: {self.total_num_curves}")
        mprint(f"Number of clusters: {len(self.gp_models_by_cluster)}")
        mprint(f"Frequency by cluster keys: {list(self.frequency_by_cluster.keys())}")
        mprint(f"Stats start values keys: {list(self.stats_start_values_by_cluster.keys())}")

    def _validate_start_values(self, start_values):
        """Validiert die Eingabe-Endwerte"""
        start_values = np.asarray(start_values)
        if start_values.shape != (3,):
            raise ValueError("start_values muss Länge 3 haben")
        if np.any(start_values < 0):
            raise ValueError("start_values dürfen nicht negativ sein")
        return start_values

    def generate_synthetic_sample(self, cluster_key, n_samples=1):
        """
        Erzeugt synthetische Samples für einen gegebenen Cluster.
        Gibt ein numpy Array zurück mit Form (n_samples, maxlen, 3).
        """
        if cluster_key not in self.gp_models_by_cluster:
            raise ValueError(f"Cluster {cluster_key} nicht gefunden.")

        model = self.gp_models_by_cluster[cluster_key]
        maxlen = self.maxlen_by_cluster[cluster_key]
        min_vals, max_vals = self.norm_params_by_cluster[cluster_key]
        min_vals = np.array(min_vals)
        max_vals = np.array(max_vals)

        X_pred = np.arange(maxlen).reshape(-1, 1)
        synthetic_samples = model.posterior_samples_f(X_pred, size=n_samples)  # (T, D, S)
        synthetic_samples = np.transpose(synthetic_samples, (2, 0, 1))  # (S, T, D)

        # Denormalisieren
        synthetic_samples_denorm = np.array([
            denormalize(s, min_vals, max_vals) for s in synthetic_samples
        ])
        return synthetic_samples_denorm

    def generate_synthetic_sample_multi_cluster(
            self, clusters, scale_factors, start_values, perm=[0, 1, 2],
            tol=1e-2, n_samples=1, different_clusters=False
    ):
        """
        Erzeugt synthetische Samples für mehrere Cluster (je Kanal eins) mit Skalierungsfaktoren.
        Optional: Wenn different_clusters=True, wird jedes Sample mit zufälligen Clusterparametern neu generiert.

        Args:
            clusters (list): Liste von 3 Cluster-Keys, je einer pro Kanal.
            scale_factors (list): Liste von 3 Skalierungsfaktoren, je einer pro Kanal.
            start_values (list): Zielwerte für die drei Kanäle.
            perm (list): Permutation der Kanalzuordnung (z. B. [1,0,2]).
            tol (float): Toleranz für Abweichung beim Startwert.
            n_samples (int): Anzahl der zu generierenden Samples.
            different_clusters (bool): Wenn True, wird jeder Sample einzeln generiert.

        Returns:
            np.ndarray: Array der Form (n_samples, maxlen, 3)
        """

        def apply_min_plateau(channel_data):
            for i in range(channel_data.shape[0]):
                curve = channel_data[i]
                n = len(curve)
                for start in range(n - 2, -1, -1):
                    if np.all(np.diff(curve[start:]) >= 0):
                        curve[start:] = 0  # oder: curve[start]
                        break
                channel_data[i] = curve
            return channel_data

        if len(clusters) != 3 or len(scale_factors) != 3:
            raise ValueError("clusters und scale_factors müssen jeweils Länge 3 haben.")

        all_same = clusters[0] == clusters[1] == clusters[2]
        maxlen = max(self.maxlen_by_cluster[c] for c in clusters)
        samples_per_channel = np.zeros((n_samples, maxlen, 3))

        if different_clusters and n_samples > 1:
            # Sample für Sample individuell erzeugen
            for i in range(n_samples):
                single_sample = self.generate_synthetic_sample_multi_cluster(
                    clusters=clusters,
                    scale_factors=scale_factors,
                    start_values=start_values,
                    perm=perm,
                    tol=tol,
                    n_samples=1,
                    different_clusters=False
                )[0]  # Form: (maxlen, 3)
                samples_per_channel[i] = single_sample

            return samples_per_channel

        if all_same:
            cluster_key = clusters[0]
            model = self.gp_models_by_cluster[cluster_key]
            cl_maxlen = self.maxlen_by_cluster[cluster_key]
            min_vals, max_vals = map(np.array, self.norm_params_by_cluster[cluster_key])

            X_pred = np.arange(cl_maxlen).reshape(-1, 1)
            synthetic_samples = model.posterior_samples_f(X_pred, size=n_samples)
            synthetic_samples = np.transpose(synthetic_samples, (2, 0, 1))  # (n_samples, cl_maxlen, D)
            synthetic_samples_denorm = np.array([
                denormalize(s, min_vals, max_vals) for s in synthetic_samples
            ])

            for ch in range(3):
                channel_data = synthetic_samples_denorm[:, :, ch]
                start_diff = start_values[perm[ch]] - channel_data[:, 0]
                if np.any(np.abs(start_diff) > tol):
                    s = start_values[perm[ch]] / channel_data[:, 0]
                    channel_data = channel_data * s[:, np.newaxis]

                channel_data = apply_min_plateau(channel_data)
                if cl_maxlen < maxlen:
                    padding = np.zeros((n_samples, maxlen - cl_maxlen))
                    channel_data = np.concatenate([channel_data, padding], axis=1)

                samples_per_channel[:, :, perm[ch]] = channel_data

        else:
            for ch in range(3):
                cluster_key = clusters[ch]
                model = self.gp_models_by_cluster[cluster_key]
                cl_maxlen = self.maxlen_by_cluster[cluster_key]
                min_vals, max_vals = map(np.array, self.norm_params_by_cluster[cluster_key])

                X_pred = np.arange(cl_maxlen).reshape(-1, 1)
                synthetic_samples = model.posterior_samples_f(X_pred, size=n_samples)
                synthetic_samples = np.transpose(synthetic_samples, (2, 0, 1))  # (n_samples, cl_maxlen, D)
                synthetic_samples_denorm = np.array([
                    denormalize(s, min_vals, max_vals) for s in synthetic_samples
                ])

                channel_data = synthetic_samples_denorm[:, :, ch]
                start_diff = start_values[perm[ch]] - channel_data[:, 0]
                if np.any(np.abs(start_diff) > tol):
                    s = start_values[perm[ch]] / channel_data[:, 0]
                    channel_data = channel_data * s[:, np.newaxis]

                channel_data = apply_min_plateau(channel_data)
                if cl_maxlen < maxlen:
                    padding = np.zeros((n_samples, maxlen - cl_maxlen))
                    channel_data = np.concatenate([channel_data, padding], axis=1)

                samples_per_channel[:, :, perm[ch]] = channel_data

        return samples_per_channel

    def choose_cluster_random(self, preferred_clusters=None):
        """
        Wählt basierend auf den Frequenzen ein zufälliges Cluster aus.
        Berücksichtigt optional preferred_clusters.
        """
        clusters = list(self.frequency_by_cluster.keys())

        if preferred_clusters is not None:
            clusters = [c for c in clusters if c in preferred_clusters]

        if not clusters:
            return None

        frequencies = np.array([self.frequency_by_cluster[c] for c in clusters], dtype=float)
        frequencies /= frequencies.sum()

        chosen = np.random.choice(clusters, p=frequencies)
        return chosen

    def compute_phase_clusters(self, one_phase):
        clusters_1 = []
        clusters_2 = []
        clusters_3 = []
        for cluster_key in self.stats_start_values_by_cluster:
                zero_counter = 0
                for entry in self.stats_start_values_by_cluster[cluster_key]['mean']:
                    if entry == 0:
                        zero_counter += 1
                if zero_counter == 2:
                    clusters_1.append(cluster_key)
                elif zero_counter == 0:
                    clusters_3.append(cluster_key)
                elif zero_counter == 1:
                    clusters_2.append(cluster_key)



        if one_phase:
            return clusters_1
        else:
            return clusters_3

    def choose_cluster_by_start_value(self, start_values, preferred_clusters=None):
        start_values = np.array(start_values)

        candidates = []
        candidate_freqs = []
        candidate_perms = []
        candidate_perm_indices = []
        candidate_perm_index_lists = []

        for cluster_key in self.stats_start_values_by_cluster:
            if preferred_clusters and cluster_key not in preferred_clusters:
                continue

            stats = self.stats_start_values_by_cluster.get(cluster_key, None)
            if stats is None:
                continue

            min_start = np.array(stats.get('min_2sigma'))
            max_start = np.array(stats.get('max_2sigma'))

            if min_start is None or max_start is None:
                continue

            for i, perm_indices in enumerate(permutations([0, 1, 2])):
                permuted = start_values[list(perm_indices)]
                if np.all((permuted >= min_start) & (permuted <= max_start)):
                    candidates.append(cluster_key)
                    candidate_freqs.append(self.frequency_by_cluster.get(cluster_key, 0))
                    candidate_perms.append(permuted)
                    candidate_perm_indices.append(i)
                    candidate_perm_index_lists.append(list(perm_indices))
                    break

        if not candidates:
            return None, None

        candidate_freqs = np.array(candidate_freqs, dtype=float)
        candidate_freqs /= candidate_freqs.sum()

        chosen_idx = np.random.choice(len(candidates), p=candidate_freqs)
        chosen_cluster = candidates[chosen_idx]
        chosen_perm_indices = candidate_perm_index_lists[chosen_idx]

        return chosen_cluster, chosen_perm_indices

    def choose_cluster_by_start_value_single_channel(self, start_value, channel, preferred_clusters=None):
        """
        Wählt ein Cluster, bei dem der start_value im min/max-Bereich für den angegebenen Kanal liegt.

        Args:
            start_value (float): Gesuchter starter Wert.
            channel (int): Kanalindex (1, 2 oder 3).
            preferred_clusters (list, optional): Liste bevorzugter Cluster.

        Returns:
            cluster_key (str or int) oder None
        """
        # Anpassung an 0-basierte Indizierung
        channel_idx = channel
        if channel_idx not in [0, 1, 2]:
            raise ValueError("channel muss 1, 2 oder 3 sein")

        candidates = []
        candidate_freqs = []

        for cluster_key, stats in self.stats_start_values_by_cluster.items():
            if preferred_clusters and cluster_key not in preferred_clusters:
                continue

            if not isinstance(stats, dict):
                continue
            min_start = np.array(stats.get('min_2sigma')) if 'min_2sigma' in stats else None
            max_start = np.array(stats.get('max_2sigma')) if 'max_2sigma' in stats else None

            if min_start is None or max_start is None:
                continue

            if min_start[channel_idx] <= start_value <= max_start[channel_idx]:
                candidates.append(cluster_key)
                candidate_freqs.append(self.frequency_by_cluster.get(cluster_key, 0))

        if not candidates:
            return None

        candidate_freqs = np.array(candidate_freqs, dtype=float)

        if preferred_clusters:
            # Schnittmenge preferred_clusters und candidates
            preferred_set = set(preferred_clusters)
            filtered_candidates = [c for c in candidates if c in preferred_set]

            if filtered_candidates:
                # Frequenzen der gefilterten Kandidaten extrahieren
                filtered_freqs = np.array([self.frequency_by_cluster[c] for c in filtered_candidates], dtype=float)
                filtered_freqs /= filtered_freqs.sum()
                chosen = np.random.choice(filtered_candidates, p=filtered_freqs)
                return chosen

        # Normierte Wahrscheinlichkeiten für alle Kandidaten
        candidate_freqs /= candidate_freqs.sum()
        chosen = np.random.choice(candidates, p=candidate_freqs)
        return chosen

    def choose_cluster_by_scaled_start_values(self, start_values, preferred_clusters=None):
        start_values = np.array(start_values)
        if start_values.shape != (3,):
            raise ValueError("start_values muss eine Liste oder ein Array der Länge 3 sein")

        candidates = []
        candidate_freqs = []
        candidate_perms = []
        candidate_scales = []

        for cluster_key, stats in self.stats_start_values_by_cluster.items():
            if preferred_clusters and cluster_key not in preferred_clusters:
                continue

            cluster_mean = np.array(stats.get("mean"))
            cluster_min = np.array(stats.get("min_2sigma"))
            cluster_max = np.array(stats.get("max_2sigma"))

            if cluster_mean is None or cluster_min is None or cluster_max is None:
                continue

            for perm_indices in permutations([0, 1, 2]):
                perm = start_values[list(perm_indices)]

                nonzero_indices = np.where(perm != 0)[0]
                if len(nonzero_indices) == 0:
                    continue

                idx = nonzero_indices[0]
                if cluster_mean[idx] == 0:
                    continue

                scale_factor = perm[idx] / cluster_mean[idx]

                scaled_cluster_min = cluster_min * scale_factor
                scaled_cluster_max = cluster_max * scale_factor

                if np.all((perm >= scaled_cluster_min) & (perm <= scaled_cluster_max)):
                    candidates.append(cluster_key)
                    candidate_freqs.append(self.frequency_by_cluster.get(cluster_key, 0))
                    candidate_perms.append(list(perm_indices))
                    candidate_scales.append(scale_factor)
                    break

        if not candidates:
            return None

        candidate_freqs = np.array(candidate_freqs, dtype=float)
        candidate_freqs /= candidate_freqs.sum()

        chosen_idx = np.random.choice(len(candidates), p=candidate_freqs)
        return candidates[chosen_idx], candidate_scales[chosen_idx], candidate_perms[chosen_idx]

    def choose_random_cluster_and_get_scaling_factor(self, start_value, channel, preferred_clusters=None):
        if channel not in [0, 1, 2]:
            raise ValueError("Channel muss 0 (current1), 1 (current2) oder 2 (current3) sein")

        cluster_keys = list(self.frequency_by_cluster.keys())
        if preferred_clusters:
            cluster_keys = [c for c in cluster_keys if c in preferred_clusters]

        if not cluster_keys:
            return None, None

        freqs = np.array([self.frequency_by_cluster[k] for k in cluster_keys], dtype=float)
        freqs /= freqs.sum()

        chosen_cluster = np.random.choice(cluster_keys, p=freqs)
        cluster_mean = self.stats_start_values_by_cluster.get(chosen_cluster, {}).get('mean')

        if cluster_mean is None:
            return chosen_cluster, None

        if cluster_mean[channel] == 0:
            scale_factor = 1.0
        else:
            scale_factor = start_value / cluster_mean[channel]

        return chosen_cluster, scale_factor

    def get_similar_length_clusters(self, reference_cluster, tolerance=5):
        """
        Gibt eine Liste von Clustern zurück, deren Länge innerhalb ±tolerance des Referenzclusters liegt.

        Args:
            reference_cluster (str or int): Referenzcluster, dessen Länge als Vergleich dient.
            tolerance (int): Toleranzbereich (default: ±5).

        Returns:
            List[str or int]: Cluster-Keys mit ähnlicher Länge.
        """
        if reference_cluster not in self.maxlen_by_cluster:
            return list(self.maxlen_by_cluster.keys())  # Fallback: alle erlauben

        reference_length = self.maxlen_by_cluster[reference_cluster]
        similar_clusters = [
            cluster for cluster, length in self.maxlen_by_cluster.items()
            if abs(length - reference_length) <= tolerance
        ]
        return similar_clusters

    def choose_cluster_with_fallbacks(self, start_values, preferred_clusters = None):
        """
        Wählt ein passendes Cluster zu den gegebenen start values (für alle drei Kanäle).
        Rückgabe sind eine Clusterliste (je Kanal) und die Skalierungsfaktoren pro Kanal.

        Args:
            start_values (list or np.ndarray): Liste mit 3 start values [current1, current2, current3]

        Returns:
            (clusters, scale_factors) – Listen der Länge 3
        """
        start_values = np.array(start_values).astype(float)

        # 1. Exakter Bereichs-Match für alle Kanäle
        cluster, perm = self.choose_cluster_by_start_value(start_values, preferred_clusters)

        if cluster is not None:
            mprint(f'cluster with right start values is recognized: {cluster}')
            return [cluster] * 3, [1.0] * 3, perm

        # 2. Skalierbarer Match (gemeinsames Cluster mit globalem Faktor)
        result = self.choose_cluster_by_scaled_start_values(start_values, preferred_clusters)
        if result is not None:

            cluster, scale, perm = result
            mprint(f'cluster with scaled start values is recognized: {cluster}')
            return [cluster] * 3, [scale] * 3, perm


        # 3. Einzelkanal-Match (für jeden Kanal separat)
        clusters = []
        scale_factors = []
        preferred_clusters = None  # Wird nach dem ersten Match festgelegt

        for ch in range(3):
            cluster = self.choose_cluster_by_start_value_single_channel(start_values[ch], ch, preferred_clusters)

            if cluster is not None:
                cluster_mean = self.stats_start_values_by_cluster[cluster]['mean']
                scale = start_values[ch] / cluster_mean[ch] if cluster_mean[ch] != 0 else 1.0
                mprint(f'cluster with right start value for channel {ch} is determined')
                clusters.append(cluster)
                scale_factors.append(scale)

                if ch == 0:
                    # Nach dem ersten Match einschränken:
                    preferred_clusters = self.get_similar_length_clusters(cluster)
            else:
                # 4. Fallback: Zufälliges Cluster + Skalierung, unter Berücksichtigung ähnlicher Länge
                cluster, scale = self.choose_random_cluster_and_get_scaling_factor(start_values[ch], ch,
                                                                                   preferred_clusters)
                mprint(f'cluster with scaled start value for channel {ch} is determined')
                clusters.append(cluster)
                scale_factors.append(scale)

        return clusters, scale_factors, [0,1,2]

    def generate_simulated_ramp_down(self, start_values=None, n_samples=1, tol=1e-2, preferred_clusters=None, different_clusters = True):
        """
        Erstellt ein synthetisches Ramp-Down-Profil.
        - Mit optionalen start_values [current1, current2, current3]
        - Führt passende Cluster-Auswahl + Skalierung aus
        - Simuliert ein synthetisches Sample

        Args:
            start_values (list or np.ndarray, optional): Ziel-Endwerte für alle 3 Kanäle.
            n_samples (int): Anzahl zu generierender Samples.
            tol (float): Toleranz bei der Erzeugung.
            preferred_clusters (list, optional): Liste bevorzugter Cluster-Keys.

        Returns:
            np.ndarray: Synthetisch erzeugtes Ramp-Down-Profil (shape: [T, 3])
        """

        if start_values is not None:
            start_values = self._validate_start_values(start_values)
            mprint('simulate with given start values')
            if different_clusters:
                synthetic_sample = []

                for i in range(n_samples):
                    clusters, scale_factors, perm = self.choose_cluster_with_fallbacks(
                        start_values,
                        preferred_clusters=preferred_clusters
                    )

                    if clusters is None:
                        raise ValueError("Kein passendes Cluster für die start_values gefunden.")
                    else:
                        synthetic_sample1 = self.generate_synthetic_sample_multi_cluster(
                            clusters=clusters,
                            scale_factors=scale_factors,
                            perm=perm,
                            start_values=start_values,
                            tol=tol,
                            n_samples=1
                        )
                        synthetic_sample.append(synthetic_sample1[0])  # Form: (len_i, 3)

                # Bestimme maximale Länge
                maxlen = max(arr.shape[0] for arr in synthetic_sample)

                # Padding durchführen (rechts auffüllen)
                padded_samples = []
                for arr in synthetic_sample:
                    pad_len = maxlen - arr.shape[0]
                    if pad_len > 0:
                        pad = np.zeros((pad_len, arr.shape[1]))  # shape = (fehlende_zeilen, 3)
                        arr_padded = np.concatenate([arr, pad], axis=0)
                    else:
                        arr_padded = arr
                    padded_samples.append(arr_padded)

                # Jetzt ist Stapelung sicher möglich
                synthetic_sample = np.stack(padded_samples, axis=0)  # shape = (n_samples, maxlen, 3)

            else:
                clusters, scale_factors, perm = self.choose_cluster_with_fallbacks(start_values,
                                                                                  preferred_clusters=preferred_clusters)

                if clusters is None:
                    raise ValueError("Kein passendes Cluster für die start_values gefunden.")
                else:
                    synthetic_sample = self.generate_synthetic_sample_multi_cluster(
                        clusters,
                        scale_factors,
                        perm=perm,
                        start_values=start_values,
                        tol=tol,
                        n_samples=n_samples
                    )


        else:
            if different_clusters:
                synthetic_sample = list()
                for i in range(n_samples):
                    cluster = self.choose_cluster_random(preferred_clusters=preferred_clusters)
                    mprint(f'chosen random cluster: {cluster}')
                    synthetic_sample.append(self.generate_synthetic_sample(cluster_key=cluster, n_samples=1)[0])
            else:
                cluster = self.choose_cluster_random(preferred_clusters=preferred_clusters)
                mprint(f'chosen random cluster: {cluster}')
                synthetic_sample= self.generate_synthetic_sample(cluster_key=cluster, n_samples=n_samples)

        return synthetic_sample

    def plot_ramp_down(self, ramp, title="Synthetisches Ramp-Down", save_path=None):
        """Visualisiert ein Ramp-Down-Profil (list oder ndarray)."""
        def _iter_samples(data):
            if isinstance(data, list):
                for s in data:
                    yield np.asarray(s)
            else:
                arr = np.asarray(data)
                if arr.ndim == 2 and arr.shape[-1] == 3:
                    yield arr
                elif arr.ndim == 3 and arr.shape[-1] == 3:
                    for idx in range(arr.shape[0]):
                        yield arr[idx]
                else:
                    yield arr

        plt.figure(figsize=(10, 6))
        for sample_idx, sample in enumerate(_iter_samples(ramp)):
            if sample.ndim < 2 or sample.shape[-1] < 3:
                continue
            for i in range(3):
                plt.plot(sample[:, i], label=f'{sample_idx}_Current {i+1}')
        plt.title(title)
        plt.xlabel('Zeitschritte')
        plt.ylabel('Stromstärke')
        plt.legend()
        plt.grid(True)
        if save_path:
            os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
            plt.savefig(save_path, bbox_inches='tight')
            plt.close()
        else:
            plt.show()

def plot_distribution_of_start_values(stats_start_values_by_cluster, save_path=None):
    """
    Plottet die Verteilungen der starten Mittelwerte, Minima und Maxima pro Kanal über alle Cluster hinweg.

    Args:
        stats_start_values_by_cluster (dict):
            Dictionary mit cluster_id -> {"mean": [...], "min": [...], "max": [...]} 
        save_path (str, optional): Falls angegeben, wird der Plot gespeichert.
    """
    channel_names = ['current1', 'current2', 'current3']
    num_channels = len(channel_names)

    # Extrahiere die Werte für mean, min, max jeweils shape (num_clusters, 3)
    mean_values = np.array([v["mean"] for v in stats_start_values_by_cluster.values()])
    min_values = np.array([v["min_2sigma"] for v in stats_start_values_by_cluster.values()])
    max_values = np.array([v["max_2sigma"] for v in stats_start_values_by_cluster.values()])

    plt.figure(figsize=(12, 4 * num_channels))

    for i in range(num_channels):
        plt.subplot(num_channels, 1, i + 1)
        plt.hist(mean_values[:, i], bins=10, alpha=0.6, label='Mittelwert', color='blue', edgecolor='black')
        plt.hist(min_values[:, i], bins=10, alpha=0.4, label='Minimum', color='green', edgecolor='black')
        plt.hist(max_values[:, i], bins=10, alpha=0.4, label='Maximum', color='red', edgecolor='black')

        plt.title(f"Verteilung der starten Werte für {channel_names[i]}")
        plt.xlabel("Wert")
        plt.ylabel("Anzahl Cluster")
        plt.legend()
        plt.grid(True)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
    plt.show()


def plot_gp_original_vs_synthetic(
    gp_models_by_cluster,
    norm_params_by_cluster,
    maxlen_by_cluster,
    n_synthetic_samples=5,
    save_dir="plots_gp_vs_original",
    plot_synth=True
):
    os.makedirs(save_dir, exist_ok=True)
    channel_names = ['current1', 'current2', 'current3']
    stats_start_values_by_cluster = {}

    for key in gp_models_by_cluster:
        mprint(f"\nProcessing cluster: {key}")

        model = gp_models_by_cluster[key]
        maxlen = maxlen_by_cluster[key]
        min_vals, max_vals = norm_params_by_cluster[key]
        min_vals = np.array(min_vals)
        max_vals = np.array(max_vals)

        # Originale Trainingsdaten
        X_train = model.X
        Y_train = model.Y
        num_curves = X_train.shape[0] // maxlen

        # Reshape und Denormalisierung der Originaldaten
        original_data = Y_train.reshape(num_curves, maxlen, 3)
        original_data_denorm = denormalize(original_data, min_vals, max_vals)

        # GP-Mittelwert und Varianz (Unsicherheit)
        X_pred = np.arange(maxlen).reshape(-1, 1)
        mean_f, var_f = model.predict(X_pred)
        std_f = np.sqrt(var_f)

        # Denormalisieren des Mittelwerts
        mean_f_denorm = denormalize(mean_f, min_vals, max_vals)
        # Denormalisieren der Standardabweichung (nur Skalierung)
        std_f_denorm = std_f * (max_vals - min_vals)

        # Startwerte mit 2σ-Intervall
        mean_start_values = mean_f_denorm[0]
        min_start_values = mean_start_values - 2 * std_f_denorm[0]
        max_start_values = mean_start_values + 2 * std_f_denorm[0]

        # Speichern im Dict
        stats_start_values_by_cluster[key] = {
            "mean": mean_start_values,
            "min_2sigma": min_start_values,
            "max_2sigma": max_start_values
        }

        # Konsolenausgabe
        for i, name in enumerate(channel_names):
            mprint(f"{name}:  Mean = {mean_start_values[i]:.2f},  "
                  f"-2σ = {min_start_values[i]:.2f},  +2σ = {max_start_values[i]:.2f}")

        # Plot (optional)
        if plot_synth:
            plt.figure(figsize=(12, 8))
            for channel in range(3):
                plt.subplot(3, 1, channel + 1)
                for i in range(min(5, num_curves)):
                    plt.plot(
                        original_data_denorm[i, :, channel],
                        color='blue',
                        alpha=0.3,
                        label='Original' if i == 0 else None
                    )
                for s in range(n_synthetic_samples):
                    synthetic_sample = model.posterior_samples_f(X_pred, size=1)
                    synthetic_sample = synthetic_sample[:, :, 0]  # shape (T, D)
                    synthetic_sample_denorm = denormalize(synthetic_sample, min_vals, max_vals)
                    plt.plot(
                        synthetic_sample_denorm[:, channel],
                        linestyle='--',
                        linewidth=1.5,
                        label='Synthetisch' if s == 0 else None
                    )
                plt.ylabel(channel_names[channel])
                plt.legend()
            plt.suptitle(f"Cluster {key} – Originale und synthetische Daten")
            plt.xlabel("Timestep")
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            plt.savefig(os.path.join(save_dir, f"cluster_{key}.png"))
            plt.show()

    return stats_start_values_by_cluster


def denormalize(data, min_vals, max_vals, ensure_positivity = True):
    result = np.empty_like(data)
    for i in range(data.shape[-1]):
        result[..., i] = (data[..., i]+1) * (max_vals[i] - min_vals[i])/2 + min_vals[i]
        if ensure_positivity:
            result[..., i] = np.maximum(result[...,i], 0)
    return result


if __name__ == "__main__":
    simulation_ramp_down(load = True, test = True)
