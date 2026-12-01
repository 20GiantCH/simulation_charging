from utils.find_gps2 import *
import os
import matplotlib.pyplot as plt
from itertools import permutations
import numpy as np
import importlib.resources as pkg_resources
import simulation_charging_profile_current.data.processed as data_pkg


# Helper print: only print when Simulation_RU.debug is False
def mprint(*args, **kwargs):
    try:
        debug_flag = getattr(Simulation_RU, "debug", False)
    except NameError:
        debug_flag = False
    if debug_flag:
        print(*args, **kwargs)


def simulation_ramp_up(load = True, test = True, debug: bool = False):
    if load:

            root = get_project_root()

            filepath = pkg_resources.files(data_pkg) / "simulation_model_data.pkl"
            filepath = str(filepath)  # falls benötigter type
            # root = get_project_root()
            # DATA_PROC_DIR = os.path.join(root, "data", "processed")
            # filepath = os.path.join(DATA_PROC_DIR, "simulation_model_data.pkl")
            # sim = Simulation_RU(filepath)



            sim = Simulation_RU(filepath, debug=debug)
            sim.summary()
            sim.print_stats_final_values_by_cluster()
            clusters = sim.compute_phase_clusters(one_phase = True)
            if test:
                for final_value in [0,5,15]:
                    for final_value2 in [0,5,15]:
                        for final_value3 in [10,15]:
                            for tol in [1e-2]:

                                mprint(f'scenario with final values: {final_value, final_value2, final_value3} and tol: {tol}')
                                final_values = [final_value, final_value2, final_value3]

                                ramp = sim.generate_simulated_ramp_up(final_values, tol = tol, different_clusters=10, n_samples=10)

                                # optional show generated ramp end values
                                mprint(f"Generiertes Ramp-Up mit Endwerten {final_values}:")
                                mprint(ramp[-1])  # Zeige die Endwerte

                                # Visualisierung hinzufügen
                                sim.plot_ramp_up(ramp)
            sim.generate_simulated_ramp_up()
            #simulation_data = load_data(os.path.join(DATA_PROC_DIR, 'simulation_model_data.pkl'))

    else:

            gp_models_by_cluster, norm_params_by_cluster, maxlen_by_cluster = load_gps(path = "../ramp_up/")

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

            stats_final_values_by_cluster = plot_gp_original_vs_synthetic(gp_models_by_cluster, norm_params_by_cluster, maxlen_by_cluster, plot_synth=False)
            plot_distribution_of_final_values(stats_final_values_by_cluster)

            simulation_data = {
                "frequency_by_cluster": frequency_by_cluster,
                "stats_final_values_by_cluster": stats_final_values_by_cluster,
                "gp_models_by_cluster": gp_models_by_cluster,
                "norm_params_by_cluster": norm_params_by_cluster,
                "max_lens_by_cluster": maxlen_by_cluster,
                "total_num_curves": TOTAL_num
            }
            root = get_project_root()
            DATA_PROC_DIR = os.path.join(root, "data", "processed")

            save_data(simulation_data, os.path.join(DATA_PROC_DIR, 'simulation_model_data.pkl'))
            #todo: kurvenverbesserung erstmal außen vor, simulierte kurven verbessern --> erster wert vor anstieg und nach anstieg, varieren (manchmal noch länger flach und dann aber steilerer ansteig,...) --> werte mit normalverteilung verrauschen



class Simulation_RU:
    # class-level debug flag; default False means prints are shown
    debug = False

    def __init__(self, filepath=None, debug: bool = False):
        if filepath is None:


            filepath = pkg_resources.files(data_pkg) / "simulation_model_data.pkl"
            filepath = str(filepath)  # falls benötigter type
            #root = get_project_root()
            #DATA_PROC_DIR = os.path.join(root, "data", "processed")
            #filepath = os.path.join(DATA_PROC_DIR, "simulation_model_data.pkl")
            #sim = Simulation_RU(filepath)
        # set debug flag for instance
        Simulation_RU.debug = debug
        self.debug = debug

        self.load_simulation_data(filepath)

    def load_simulation_data(self, filepath):
        simulation_data = load_data(filepath)

        self.frequency_by_cluster = simulation_data.get("frequency_by_cluster", {})
        self.stats_final_values_by_cluster = simulation_data.get("stats_final_values_by_cluster", {})
        self.gp_models_by_cluster = simulation_data.get("gp_models_by_cluster", {})
        self.norm_params_by_cluster = simulation_data.get("norm_params_by_cluster", {})
        self.maxlen_by_cluster = simulation_data.get("max_lens_by_cluster", {})
        self.total_num_curves = simulation_data.get("total_num_curves", 0)

    def print_stats_final_values_by_cluster(self):
        """
        Gibt die gespeicherten Statistik-Werte der finalen Werte für jeden Cluster aus.
        Erwartet, dass self.stats_final_values_by_cluster ein Dictionary mit folgendem Aufbau ist:
            {
                'cluster_key_1': {'mean': ..., 'std': ..., 'min': ..., 'max': ...},
                'cluster_key_2': {...},
                ...
            }
        """
        if not self.stats_final_values_by_cluster:
            mprint("Keine Statistikdaten zu finalen Werten vorhanden.")
            return

        mprint("Statistiken der finalen Werte pro Cluster:")
        for cluster_key, stats in self.stats_final_values_by_cluster.items():
            mprint(f"\nCluster: {cluster_key}")
            for stat_name, value in stats.items():
                mprint(f"  {stat_name}: {value:.4f}" if isinstance(value, (float, int)) else f"  {stat_name}: {value}")

    def summary(self):
        mprint(f"Total number of curves: {self.total_num_curves}")
        mprint(f"Number of clusters: {len(self.gp_models_by_cluster)}")
        mprint(f"Frequency by cluster keys: {list(self.frequency_by_cluster.keys())}")
        mprint(f"Stats final values keys: {list(self.stats_final_values_by_cluster.keys())}")

    def _validate_final_values(self, final_values):
        """Validiert die Eingabe-Endwerte"""
        final_values = np.asarray(final_values)
        if final_values.shape != (3,):
            raise ValueError("final_values muss Länge 3 haben")
        if np.any(final_values < 0):
            raise ValueError("final_values dürfen nicht negativ sein")
        return final_values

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

    def generate_synthetic_sample_multi_cluster(self, clusters, scale_factors, final_values, perm=[0, 1, 2],
                                                tol=1e-2, n_samples=1, different_clusters = False):
        """
        Erzeugt synthetische Samples für mehrere Cluster (je Kanal eins) mit Skalierungsfaktoren.
        Optimiert für den Fall, dass alle Cluster identisch sind.

        Args:
            clusters (list): Liste von 3 Cluster-Keys, je einer pro Kanal.
            scale_factors (list): Liste von 3 Skalierungsfaktoren, je einer pro Kanal.
            final_values (list): Zielwerte für die drei Kanäle.
            perm (list): Permutation der Kanalzuordnung (z. B. [1,0,2]).
            tol (float): Toleranz für finale Wertabweichung.
            n_samples (int): Anzahl der zu generierenden Samples.

        Returns:
            np.ndarray: Array der Form (n_samples, maxlen, 3)
        """
        if len(clusters) != 3 or len(scale_factors) != 3:
            raise ValueError("clusters und scale_factors müssen jeweils Länge 3 haben.")

        all_same = clusters[0] == clusters[1] == clusters[2]
        maxlen = max(self.maxlen_by_cluster[c] for c in clusters)
        samples_per_channel = np.zeros((n_samples, maxlen, 3))

        if all_same:
            cluster_key = clusters[0]
            scale = scale_factors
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

                # Skalierung je nach final_value-Ziel
                final_diff = final_values[perm[ch]] - channel_data[:, -1]
                if np.any(np.abs(final_diff) > tol):
                    s = final_values[perm[ch]] / channel_data[:, -1]
                    channel_data = channel_data * s[:, np.newaxis]

                if cl_maxlen < maxlen:
                    padding = np.zeros((n_samples, maxlen - cl_maxlen))
                    channel_data = np.concatenate([padding, channel_data], axis=1)

                samples_per_channel[:, :, perm[ch]] = channel_data

        else:
            # Jeder Kanal bekommt sein eigenes Cluster-Modell
            for ch in range(3):
                cluster_key = clusters[ch]
                scale = scale_factors[ch]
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

                final_diff = final_values[perm[ch]] - channel_data[:, -1]
                if np.any(np.abs(final_diff) > tol):
                    s = final_values[perm[ch]] / channel_data[:, -1]
                    channel_data = channel_data * s[:, np.newaxis]

                if cl_maxlen < maxlen:
                    padding = np.zeros((n_samples, maxlen - cl_maxlen))
                    channel_data = np.concatenate([padding, channel_data], axis=1)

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
        for cluster_key in self.stats_final_values_by_cluster:
                zero_counter = 0
                for entry in self.stats_final_values_by_cluster[cluster_key]['mean']:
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

    def choose_cluster_by_final_value(self, final_values, preferred_clusters=None):
        final_values = np.array(final_values)

        candidates = []
        candidate_freqs = []
        candidate_perms = []
        candidate_perm_indices = []
        candidate_perm_index_lists = []

        for cluster_key in self.stats_final_values_by_cluster:
            if preferred_clusters and cluster_key not in preferred_clusters:
                continue

            stats = self.stats_final_values_by_cluster.get(cluster_key, None)
            if stats is None:
                continue

            min_final = np.array(stats.get('min'))
            max_final = np.array(stats.get('max'))

            if min_final is None or max_final is None:
                continue

            for i, perm_indices in enumerate(permutations([0, 1, 2])):
                permuted = final_values[list(perm_indices)]
                if np.all((permuted >= min_final) & (permuted <= max_final)):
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

    def choose_cluster_by_final_value_single_channel(self, final_value, channel, preferred_clusters=None):
        """
        Wählt ein Cluster, bei dem der final_value im min/max-Bereich für den angegebenen Kanal liegt.

        Args:
            final_value (float): Gesuchter finaler Wert.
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

        for cluster_key in self.stats_final_values_by_cluster:
            min_final = self.stats_final_values_by_cluster.get(cluster_key, None)['min']
            max_final = self.stats_final_values_by_cluster.get(cluster_key, None)['max']

            if min_final is None or max_final is None:
                continue

            if min_final[channel_idx] <= final_value <= max_final[channel_idx]:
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

    def choose_cluster_by_scaled_final_values(self, final_values, preferred_clusters=None):
        final_values = np.array(final_values)
        if final_values.shape != (3,):
            raise ValueError("final_values muss eine Liste oder ein Array der Länge 3 sein")

        candidates = []
        candidate_freqs = []
        candidate_perms = []
        candidate_scales = []

        for cluster_key, stats in self.stats_final_values_by_cluster.items():
            if preferred_clusters and cluster_key not in preferred_clusters:
                continue

            cluster_mean = np.array(stats.get("mean"))
            cluster_min = np.array(stats.get("min"))
            cluster_max = np.array(stats.get("max"))

            if cluster_mean is None or cluster_min is None or cluster_max is None:
                continue

            for perm_indices in permutations([0, 1, 2]):
                perm = final_values[list(perm_indices)]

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

    def choose_random_cluster_and_get_scaling_factor(self, final_value, channel, preferred_clusters=None):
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
        cluster_mean = self.stats_final_values_by_cluster.get(chosen_cluster, {}).get('mean')

        if cluster_mean is None:
            return chosen_cluster, None

        if cluster_mean[channel] == 0:
            scale_factor = 1.0
        else:
            scale_factor = final_value / cluster_mean[channel]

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

    def choose_cluster_with_fallbacks(self, final_values, preferred_clusters=None):
        """
        Wählt ein passendes Cluster zu den gegebenen final values (für alle drei Kanäle).
        Rückgabe sind eine Clusterliste (je Kanal), Skalierungsfaktoren und eine Permutation.

        Args:
            final_values (list or np.ndarray): Liste mit 3 final values [current1, current2, current3]
            preferred_clusters (list or None): Einschränkung auf bestimmte Cluster-Keys (optional)

        Returns:
            (clusters, scale_factors, perm): Listen der Länge 3 + Permutation
        """
        final_values = np.array(final_values).astype(float)

        # 1. Exakter Bereichs-Match für alle Kanäle
        cluster, perm = self.choose_cluster_by_final_value(final_values, preferred_clusters=preferred_clusters)
        if cluster is not None:
            mprint(f'cluster with right final values is recognized: {cluster}')
            return [cluster] * 3, [1.0] * 3, perm

        # 2. Skalierbarer Match (gemeinsames Cluster mit globalem Faktor)
        result = self.choose_cluster_by_scaled_final_values(final_values, preferred_clusters=preferred_clusters)
        if result is not None:
            cluster, scale, perm = result
            mprint(f'cluster with scaled final values is recognized: {cluster}')
            return [cluster] * 3, [scale] * 3, perm

        # 3. Einzelkanal-Match (für jeden Kanal separat)
        clusters = []
        scale_factors = []
        fallback_preferred = preferred_clusters  # wird im Kanal-Match ggf. eingeschränkt

        for ch in range(3):
            cluster = self.choose_cluster_by_final_value_single_channel(
                final_values[ch], ch, preferred_clusters=fallback_preferred
            )

            if cluster is not None:
                cluster_mean = self.stats_final_values_by_cluster[cluster]['mean']
                scale = final_values[ch] / cluster_mean[ch] if cluster_mean[ch] != 0 else 1.0
                mprint(f'cluster with right final value for channel {ch} is determined')
                clusters.append(cluster)
                scale_factors.append(scale)

                if ch == 0 and preferred_clusters is None:
                    # Nach erstem Match die möglichen Cluster einschränken (nur bei freier Wahl)
                    fallback_preferred = self.get_similar_length_clusters(cluster)
            else:
                # 4. Fallback: Zufälliges Cluster aus eingeschränkter Menge
                cluster, scale = self.choose_random_cluster_and_get_scaling_factor(
                    final_values[ch], ch, preferred_clusters=fallback_preferred
                )
                mprint(f'cluster with scaled final value for channel {ch} is determined')
                clusters.append(cluster)
                scale_factors.append(scale)

        return clusters, scale_factors, [0, 1, 2]

    def generate_simulated_ramp_up(self, final_values=None, n_samples=1, tol=1e-2, preferred_clusters=None, different_clusters = False):
        """
        Erstellt ein synthetisches Ramp-Up-Profil.
        - Mit optionalen final_values [current1, current2, current3]
        - Führt passende Cluster-Auswahl + Skalierung aus
        - Simuliert ein synthetisches Sample

        Args:
            final_values (list or np.ndarray, optional): Ziel-Endwerte für alle 3 Kanäle.
            n_samples (int): Anzahl zu generierender Samples.
            tol (float): Toleranz bei der Erzeugung.
            preferred_clusters (list, optional): Liste bevorzugter Cluster-Keys.

        Returns:
            np.ndarray: Synthetisch erzeugtes Ramp-Up-Profil (shape: [T, 3])
        """

        if final_values is not None:
            final_values = self._validate_final_values(final_values)
            mprint('simulate with given final values')

            if different_clusters and n_samples > 1:
                synthetic_sample = []

                for i in range(n_samples):
                    clusters, scale_factors, perm = self.choose_cluster_with_fallbacks(
                        final_values, preferred_clusters
                    )

                    if clusters is None:
                        raise ValueError("Kein passendes Cluster für die final_values gefunden.")

                    synthetic_sample1 = self.generate_synthetic_sample_multi_cluster(
                        clusters=clusters,
                        scale_factors=scale_factors,
                        perm=perm,
                        final_values=final_values,
                        tol=tol,
                        n_samples=1
                    )
                    synthetic_sample.append(synthetic_sample1[0])  # shape: (len_i, 3)

                # Padding auf gleiche Länge
                maxlen = max(arr.shape[0] for arr in synthetic_sample)
                padded_samples = []

                for arr in synthetic_sample:
                    pad_len = maxlen - arr.shape[0]
                    if pad_len > 0:
                        pad = np.zeros((pad_len, arr.shape[1]))
                        arr_padded = np.concatenate([pad, arr], axis=0)
                    else:
                        arr_padded = arr
                    padded_samples.append(arr_padded)

                synthetic_sample = np.stack(padded_samples, axis=0)
            else:
                clusters, scale_factors, perm = self.choose_cluster_with_fallbacks(
                    final_values, preferred_clusters
                )

                if clusters is None:
                    raise ValueError("Kein passendes Cluster für die final_values gefunden.")

                synthetic_sample = self.generate_synthetic_sample_multi_cluster(
                    clusters=clusters,
                    scale_factors=scale_factors,
                    perm=perm,
                    final_values=final_values,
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

                synthetic_sample = np.stack(synthetic_sample, axis=0)

            else:
                cluster = self.choose_cluster_random(preferred_clusters=preferred_clusters)
                mprint(f'chosen random cluster: {cluster}')
                synthetic_sample = self.generate_synthetic_sample(cluster_key=cluster, n_samples=n_samples)

        return synthetic_sample

    def plot_ramp_up(self, ramp, title="Synthetisches Ramp-Up", save_path=None):
        """Visualisiert ein Ramp-Up-Profil (list oder ndarray)."""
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

def plot_distribution_of_final_values(stats_final_values_by_cluster, save_path=None):
    """
    Plottet die Verteilungen der finalen Mittelwerte, Minima und Maxima pro Kanal über alle Cluster hinweg.

    Args:
        stats_final_values_by_cluster (dict):
            Dictionary mit cluster_id -> {"mean": [...], "min": [...], "max": [...]}
        save_path (str, optional): Falls angegeben, wird der Plot gespeichert.
    """
    channel_names = ['current1', 'current2', 'current3']
    num_channels = len(channel_names)

    # Extrahiere die Werte für mean, min, max jeweils shape (num_clusters, 3)
    mean_values = np.array([v["mean"] for v in stats_final_values_by_cluster.values()])
    min_values = np.array([v["min"] for v in stats_final_values_by_cluster.values()])
    max_values = np.array([v["max"] for v in stats_final_values_by_cluster.values()])

    plt.figure(figsize=(12, 4 * num_channels))

    for i in range(num_channels):
        plt.subplot(num_channels, 1, i + 1)
        plt.hist(mean_values[:, i], bins=10, alpha=0.6, label='Mittelwert', color='blue', edgecolor='black')
        plt.hist(min_values[:, i], bins=10, alpha=0.4, label='Minimum', color='green', edgecolor='black')
        plt.hist(max_values[:, i], bins=10, alpha=0.4, label='Maximum', color='red', edgecolor='black')

        plt.title(f"Verteilung der finalen Werte für {channel_names[i]}")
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
    stats_final_values_by_cluster = {}

    for key in gp_models_by_cluster:
        # Use mprint so output follows Simulation_RU.debug flag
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

        # Finalwerte mit 2σ-Intervall
        mean_final_values = mean_f_denorm[-1]
        min_final_values = mean_final_values - 2 * std_f_denorm[-1]
        max_final_values = mean_final_values + 2 * std_f_denorm[-1]

        # Speichern im Dict
        stats_final_values_by_cluster[key] = {
            "mean": mean_final_values,
            "min_2sigma": min_final_values,
            "max_2sigma": max_final_values
        }

        # Konsolenausgabe
        for i, name in enumerate(channel_names):
            mprint(f"{name}:  Mean = {mean_final_values[i]:.2f},  "
                  f"-2σ = {min_final_values[i]:.2f},  +2σ = {max_final_values[i]:.2f}")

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

    return stats_final_values_by_cluster


def denormalize(data, min_vals, max_vals, ensure_positivity = True):
    result = np.empty_like(data)
    for i in range(data.shape[-1]):
        result[..., i] = (data[..., i]+1) * (max_vals[i] - min_vals[i])/2 + min_vals[i]
        if ensure_positivity:
            result[..., i] = np.maximum(result[...,i], 0)
    return result


if __name__ == "__main__":
    simulation_ramp_up(load = True)