import numpy as np
import matplotlib as plt
from utils.helpers import*
#from compute_gp2 import *
#from multi_gp import*



def visualize_original_data_gp_clustered2(X_padded, norm_params_by_cluster,  gp_models, shifts, maxlens, mask=None,
                                         anomalies=None, min_vals2= None, max_vals2 = None, num_samples=12):
    """
    Visualisiert Original-Zeitreihen mit GP-Vorhersagen + Unsicherheiten (separat pro Kanal),
    mit feinen Mittelwerten und gestaffelten Unsicherheitsbereichen.
    Optional: nur die Einträge plotten, bei denen mask[i] == True ist.
    Zusätzlich: Zeichnet ggf. übergebene Anomalien als schwarze Linien ein.
    """


    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)




    count = 0  # wie viele Samples bereits geplottet wurden

    for i in range(len(X_padded)):
        if mask is not None and not mask[i]:
            continue
        if count >= num_samples:
            break

        original_data = X_padded[i, :, :].copy()
        shift = shifts[i]
        key = list(gp_models.keys())[i]
        maxlen = maxlens[key]

        X_pred = np.arange(original_data.shape[0])
        shifted_indices = X_pred - shift

        pad_left = np.where(shifted_indices < 0)[0]
        pad_right = np.where(shifted_indices >= maxlen)[0]
        valid_idx = np.where((shifted_indices >= 0) & (shifted_indices < maxlen))[0]

        gp = gp_models[key]
        mean, std = gp.predict(X_pred.reshape(-1, 1))

        max_vals = norm_params_by_cluster[list(norm_params_by_cluster.keys())[i]][1]
        min_vals = norm_params_by_cluster[list(norm_params_by_cluster.keys())[i]][0]


        mean_denorm = (mean + 1) / 2 * (max_vals - min_vals) + min_vals
        std_denorm = std * (max_vals - min_vals) / 2

        mean_shifted = []
        std_shifted = []
        for ch in range(3):
            ch_mean = mean_denorm[:, ch]
            ch_std = std_denorm[:, ch]

            pad_left_vals = np.full(len(pad_left), ch_mean[0])
            pad_left_std = np.full(len(pad_left), ch_std[0])

            last_valid_index = min(maxlen - 1, len(ch_mean) - 1)
            pad_right_vals = np.full(len(pad_right), ch_mean[last_valid_index])
            pad_right_std = np.full(len(pad_right), ch_std[last_valid_index])

            ch_shifted_mean = np.concatenate([pad_left_vals, ch_mean[valid_idx], pad_right_vals])
            ch_shifted_std = np.concatenate([pad_left_std, ch_std[valid_idx], pad_right_std])

            mean_shifted.append(ch_shifted_mean)
            std_shifted.append(ch_shifted_std)

        shifted_x = np.arange(len(mean_shifted[0]))



        for ch in range(3):
            ax = axes[ch]

            for scale, alpha in zip([3.0, 2.0, 1.0], [0.1, 0.2, 0.4]):
                ax.fill_between(
                    shifted_x,
                    mean_shifted[ch] - scale * std_shifted[ch],
                    mean_shifted[ch] + scale * std_shifted[ch],

                    alpha=alpha,
                    edgecolor='none'
                )

            ax.plot(
                shifted_x,
                mean_shifted[ch],

                linewidth=0.1,
                alpha=0.1,

            )

        count += 1

    # === Anomalien einzeichnen ===
    if anomalies is not None:
        for anomaly in anomalies:
            anomaly_denorm = (anomaly + 1) / 2 * (max_vals2 - min_vals2) + min_vals2

            for ch in range(3):
                axes[ch].plot(
                    np.arange(anomaly_denorm.shape[0]),
                    anomaly_denorm[:, ch],
                    color="black",
                    alpha=0.2,
                    linewidth=0.2,
                    linestyle='-',
                    label="Aussortiert" if count == 0 and ch == 0 else None
                )

    channel_names = ['Kanal 1', 'Kanal 2', 'Kanal 3']
    for ch in range(3):
        axes[ch].set_title(f"GP-Vorhersage + Unsicherheit  – {channel_names[ch]} und aussortierte Kurven")
        axes[ch].set_ylabel("Strom (A)")
        axes[ch].grid(True)
        axes[ch].legend(loc="upper right", ncol=2)

    axes[2].set_xlabel("Zeit (nach Shift + Padding)")
    plt.tight_layout()
    name = 'plot' + 'anomalies' + '.png'
    plt.savefig(name)
    plt.show()


def visualize_all_clusters_right_aligned2(gp_models_dict, norm_params_dict, maxlen_dict, labels=None):
    """
    Für jeden der 3 Kanäle ein separater Plot: GP-Mittelwertkurven + Unsicherheiten aller Cluster, rechtsbündig (aligned to the right).
    Die Unsicherheiten werden als schattierte Bereiche visualisiert (mittig dunkler, zu den Rändern transparenter).
    Die Mittelwerte werden nur dezent dargestellt.
    """
    num_channels = 3
    cluster_ids = sorted(gp_models_dict.keys())
    max_global_len = max(maxlen_dict.values())

    # Gut unterscheidbare, kräftige Farben
    strong_colors = [
        '#e41a1c',  # Rot
        '#377eb8',  # Blau
        '#4daf4a',  # Grün
        '#ff7f00',  # Orange
        '#984ea3',  # Violett
        '#00d2d5',  # Türkis
        '#a65628',  # Braun
        '#f781bf',  # Pink
        '#999999',  # Grau
    ]
    color_map_dict = {cid: strong_colors[i % len(strong_colors)] for i, cid in enumerate(cluster_ids)}

    for ch in range(num_channels):
        fig, ax = plt.subplots(figsize=(8, 5))
        shown_labels = set()

        for idx, cluster_id in enumerate(cluster_ids):
            gps = gp_models_dict[cluster_id]
            min_vals, max_vals = norm_params_dict[cluster_id]
            maxlen = maxlen_dict[cluster_id]

            X_pred = np.arange(maxlen).reshape(-1, 1)
            mean, std = gps.predict(X_pred)

            # Denormalisieren
            mean_denorm = (mean + 1) / 2 * (max_vals - min_vals) + min_vals
            std_denorm = std * (max_vals - min_vals) / 2

            # Mindestunsicherheit setzen
            epsilon = 0.01 * (max_vals - min_vals)
            std_denorm = np.maximum(std_denorm, epsilon)

            # Rechtsbündiges Padding
            padding = max_global_len - maxlen
            padded_mean = np.pad(mean_denorm[:, ch], (padding, 0), mode='constant', constant_values=np.nan)
            padded_std = np.pad(std_denorm[:, ch], (padding, 0), mode='constant', constant_values=np.nan)

            x_vals = np.arange(max_global_len)

            # Farbe und Label
            label = str(labels[idx]) if labels is not None else f'Cluster {cluster_id}'
            color = color_map_dict[cluster_id]

            # Einmalige Label-Zuweisung
            plot_label = label if label not in shown_labels else None
            shown_labels.add(label)

            # Mittelwertkurve
            # Mittelwertkurve – sehr dezent dargestellt
            ax.plot(x_vals, padded_mean, color=color, alpha=0.1, linewidth=0.1, label=plot_label)

            # Unsicherheitsbereich
            for alpha_scale in [1.0, 0.7, 0.4]:
                ax.fill_between(
                    x_vals,
                    padded_mean - alpha_scale * padded_std,
                    padded_mean + alpha_scale * padded_std,
                    color=color,
                    alpha=0.15 * alpha_scale,
                    edgecolor='none'
                )

        ax.set_title(f'Kanal {ch + 1}')
        ax.set_xlabel('Zeit')
        ax.set_ylabel('Strom (denormalisiert)')
        ax.grid(True)
        ax.legend(loc='upper left', fontsize='small', ncol=2, frameon=True)
        plt.tight_layout()
        plt.show()
def visualize_original_data_gp_clustered_no_labels(X_padded, min_vals, max_vals, gp_models, shifts, maxlens,
                                                   anomalies=None, min_vals2=None, max_vals2=None, num_samples=12):
    """
    Visualisiert GP-Vorhersagen (mean + Unsicherheiten) für mehrere Zeitreihen.
    Keine Cluster-/Label-Farben, alles neutral (grau/schwarz). Optional Anomalien.
    """

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    count = 0

    for i in range(len(X_padded)):
        if count >= num_samples:
            break

        original_data = X_padded[i, :, :].copy()
        shift = shifts[i]
        key = list(gp_models.keys())[i]
        maxlen = maxlens[int(key)] if isinstance(maxlens, dict) else maxlens[i]

        X_pred = np.arange(original_data.shape[0])
        shifted_indices = X_pred - shift

        pad_left = np.where(shifted_indices < 0)[0]
        pad_right = np.where(shifted_indices >= maxlen)[0]
        valid_idx = np.where((shifted_indices >= 0) & (shifted_indices < maxlen))[0]

        gp = gp_models[key]
        mean, std = gp.predict(X_pred.reshape(-1, 1))

        mean_denorm = (mean + 1) / 2 * (max_vals - min_vals) + min_vals
        std_denorm = std * (max_vals - min_vals) / 2

        mean_shifted = []
        std_shifted = []
        for ch in range(3):
            ch_mean = mean_denorm[:, ch]
            ch_std = std_denorm[:, ch]

            pad_left_vals = np.full(len(pad_left), ch_mean[0])
            pad_left_std = np.full(len(pad_left), ch_std[0])
            last_valid_index = min(maxlen - 1, len(ch_mean) - 1)
            pad_right_vals = np.full(len(pad_right), ch_mean[last_valid_index])
            pad_right_std = np.full(len(pad_right), ch_std[last_valid_index])

            ch_shifted_mean = np.concatenate([pad_left_vals, ch_mean[valid_idx], pad_right_vals])
            ch_shifted_std = np.concatenate([pad_left_std, ch_std[valid_idx], pad_right_std])

            mean_shifted.append(ch_shifted_mean)
            std_shifted.append(ch_shifted_std)

        shifted_x = np.arange(len(mean_shifted[0]))

        for ch in range(3):
            ax = axes[ch]
            for scale, alpha in zip([3.0, 2.0, 1.0], [0.1, 0.2, 0.4]):
                ax.fill_between(
                    shifted_x,
                    mean_shifted[ch] - scale * std_shifted[ch],
                    mean_shifted[ch] + scale * std_shifted[ch],
                    color='gray',
                    alpha=alpha,
                    edgecolor='none'
                )

            ax.plot(
                shifted_x,
                mean_shifted[ch],
                color='black',
                linewidth=0.3,
                alpha=0.3
            )

        count += 1

    # === Anomalien ===
    if anomalies is not None:
        for anomaly in anomalies:
            anomaly_denorm = (anomaly + 1) / 2 * (max_vals2 - min_vals2) + min_vals2
            for ch in range(3):
                axes[ch].plot(
                    np.arange(anomaly_denorm.shape[0]),
                    anomaly_denorm[:, ch],
                    color="black",
                    alpha=0.2,
                    linewidth=0.2,
                    linestyle='-'
                )

    channel_names = ['Kanal 1', 'Kanal 2', 'Kanal 3']
    for ch in range(3):
        axes[ch].set_title(f"GP Mittelwerte + Unsicherheit – {channel_names[ch]}")
        axes[ch].set_ylabel("Strom (A)")
        axes[ch].grid(True)

    axes[2].set_xlabel("Zeit (nach Shift + Padding)")
    plt.tight_layout()
    plt.savefig("gp_kurven_neutral.png")
    plt.show()

def load_gps(path = ""):
    def merge_dicts_safe(dict1, dict2, name=""):
        for key in dict2:
            if key in dict1:
                print(f"Achtung: Key '{key}' existiert bereits in {name}, wird überschrieben.")
            dict1[key] = dict2[key]
        return dict1
    name1 = path + "gp_models_an.pkl"
    name2 = path+ "norm_params_an.pkl"
    name3 = path + "maxlen_an.pkl"

    name4= path + "gp_models.pkl"
    name5 = path + "norm_params.pkl"
    name6 = path + "maxlen.pkl"

    gp_models_by_cluster1 = load_data(name1)
    norm_params_by_cluster1 = load_data(name2)
    maxlen_by_cluster1 = load_data(name3)

    gp_models_by_cluster2 = load_data(name4)
    norm_params_by_cluster2 = load_data(name5)
    maxlen_by_cluster2 = load_data(name6)

    # Führe alles zusammen
    gp_models_by_cluster = merge_dicts_safe(gp_models_by_cluster1, gp_models_by_cluster2,
                                            name="gp_models_by_cluster")
    norm_params_by_cluster = merge_dicts_safe(norm_params_by_cluster1, norm_params_by_cluster2,
                                              name="norm_params_by_cluster")
    maxlen_by_cluster = merge_dicts_safe(maxlen_by_cluster1, maxlen_by_cluster2, name="maxlen_by_cluster")

    return gp_models_by_cluster, norm_params_by_cluster, maxlen_by_cluster

def find_curves(load = True, visualize = False, b_find_curves =True, gp_clustering = False):
    if not load:
        gp_models_by_cluster, norm_params_by_cluster, maxlen_by_cluster = load_gps()

        #gp_models_by_cluster = load_data('gp_models_an.pkl')
        #print(len(gp_models_by_cluster))
        #norm_params_by_cluster = load_data('norm_params_an.pkl')
        #maxlen_by_cluster = load_data('maxlen_an.pkl')

        data = load_data('ramp_up/data_mgp_prepared_an2_an.pkl')

        all_data = load_data('ramp_up/data_mgp_prepared_an2_all.pkl')

        # visualisierung von gp-models (ohne anomalien)

        #visualize_all_clusters_right_aligned2(gp_models_by_cluster, norm_params_by_cluster, maxlen_by_cluster, labels=None)

        X_padded, min_vals2, max_vals2, max_id2 = load_and_preprocess_data(data=data)
        #maxlen folgend geht nur, weil X_padded len < len(gp_means_padded). Falls nicht, anders machen
        gp_means_padded, min_vals, max_vals, max_id = load_and_preprocess_data_mgp(gp_models_by_cluster,
                                                                                   norm_params_by_cluster,
                                                                                   maxlen_by_cluster, 3,
                                                                                   maxlen = X_padded[0].shape[1])


        all_padded = [
            np.concatenate([gp_means_padded[0], X_padded[0]], axis=0),
            gp_means_padded[1] + X_padded[1].tolist()
        ]

        combined_min_vals = np.minimum(min_vals, min_vals2)
        combined_max_vals = np.maximum(max_vals, max_vals2)

        all_aligned, shifts = preprocess_gp(all_padded, combined_min_vals, combined_max_vals, max_id, return_shifts=True)
        save_data([all_aligned,
                   gp_means_padded, # X_padded
            norm_params_by_cluster,  # norm_params_by_cluster
            gp_models_by_cluster,  # gp_models_by_cluster
            shifts,  # shifts
            maxlen_by_cluster,  # maxlens
            min_vals2, max_vals2], 'ramp_up/find_curves_data.pkl')

        print(shifts)
    else:
       curves_data = load_data('find_curves_data.pkl')
       all_aligned, gp_means_padded, norm_params_by_cluster, gp_models_by_cluster, shifts, maxlen_by_cluster,min_vals2, max_vals2 = curves_data


    if visualize:
        visualize_original_data_gp_clustered2(
            all_aligned[0][:len(gp_means_padded[0])],
            norm_params_by_cluster,
            gp_models_by_cluster,
            shifts=shifts[:len(gp_means_padded[0])],
            maxlens=maxlen_by_cluster,
            anomalies= all_aligned[0][len(gp_means_padded[0]):],
            min_vals2=min_vals2, max_vals2=max_vals2,
            num_samples=len(gp_models_by_cluster)
        )
    if b_find_curves:
        visualize_anomalies_with_best_gp_models(
            all_aligned[0][:len(gp_means_padded[0])],  # X_padded
            norm_params_by_cluster,  # norm_params_by_cluster
            gp_models_by_cluster,  # gp_models_by_cluster
            shifts[:len(gp_means_padded[0])],  # shifts
            maxlen_by_cluster,  # maxlens
            all_aligned[0][len(gp_means_padded[0]):],  # anomalies
            min_vals2, max_vals2,  # min/max values
            max_shift=10,  # maximaler Shiftbereich
            num_samples=len(all_aligned[0][:len(gp_means_padded[0]):])  # Anzahl der anzuzeigenden Anomalien
        )

    if gp_clustering:
            gp_means_padded, min_vals, max_vals, max_id = load_and_preprocess_data_mgp(gp_models_by_cluster,
                                                                                       norm_params_by_cluster,
                                                                                       maxlen_by_cluster, 3)
            gp_means_aligned, shifts = preprocess_gp(gp_means_padded, min_vals, max_vals, max_id, return_shifts=True)

            print(gp_means_aligned[1])
            labels = recursive_clustering(gp_means_aligned[0], max_cluster_size=30, method='average',
                                          dist_func=compute_entry_distance)
            save_data(labels, 'labels2.pkl')

            def get_indices_with_last_one(entries):
                return [i for i, entry in enumerate(entries) if entry.split('_')[-1] == '1']

            # Liste mit Indizes, die du ausschließen willst
            some_anomalies = get_indices_with_last_one(gp_means_aligned[1])

            # Umkehr-Maske erzeugen (True = behalten)
            mask = np.ones(len(gp_means_aligned[0]), dtype=bool)
            mask[some_anomalies] = False

            # Nur die gewünschten Einträge aus dem ndarray behalten
            gp_means_aligned_to_use = gp_means_aligned[0][mask]

            # visualisierung von gp-models (ohne anomalien)
            visualize_original_data_gp_clustered(gp_means_aligned_to_use, min_vals, max_vals, labels,
                                                 gp_models_by_cluster, shifts=shifts, maxlens=maxlen_by_cluster,
                                                 mask=mask, num_samples=len(gp_means_aligned[0]))

            # visulsierung von anomalien
            mask = np.zeros(len(gp_means_aligned[0]), dtype=bool)
            mask[some_anomalies] = True

            visualize_original_data_gp_clustered(gp_means_aligned_to_use, min_vals, max_vals, labels,
                                                 gp_models_by_cluster,
                                                 shifts=shifts, maxlens=maxlen_by_cluster, mask=mask,
                                                 num_samples=len(gp_means_aligned[0]))

            # visulaieriung der alten labels
            def extract_first_number_as_label(entries):
                return [int(entry.split('_')[0]) for entry in entries]

            labels2 = extract_first_number_as_label(gp_means_aligned[1])
            visualize_original_data_gp_clustered(gp_means_aligned[0], min_vals, max_vals, labels2, gp_models_by_cluster,
                                                 shifts=shifts, maxlens=maxlen_by_cluster,
                                                 num_samples=len(gp_means_aligned[0]))

            # ohne padding, alle nach rechs geschoben
            visualize_all_clusters_right_aligned(
                gp_models_by_cluster, norm_params_by_cluster, maxlen_by_cluster, labels
            )

def find_matching_gp_for_anomaly(anomaly, gp_models, norm_params_by_cluster, maxlens, max_vals2, min_vals2, max_shift=10, sigma=30.0):
    best_score = -np.inf
    best_gp_key = None
    best_shift = 0
    best_mean = None
    best_std = None
    best_match_mask = None

    fallback_best_overlap = 0
    fallback_gp_key = None
    fallback_shift = 0
    fallback_mean = None
    fallback_std = None
    fallback_match_mask = None

    anomaly_len = anomaly.shape[0]

    # Denormiere die Anomalie
    anomaly_denorm = (anomaly + 1) / 2 * (max_vals2 - min_vals2) + min_vals2

    # Alle GP-Modelle durchgehen
    for key, gp in gp_models.items():
        maxlen = maxlens[key]
        min_vals, max_vals = norm_params_by_cluster[key]

        X_pred = np.arange(maxlen).reshape(-1, 1)
        mean, std = gp.predict(X_pred)
        mean_denorm = (mean + 1) / 2 * (max_vals - min_vals) + min_vals
        std_denorm = std * (max_vals - min_vals) / 2

        for shift in range(-max_shift, max_shift + 1):
            if shift < 0:
                # vordere Werte würden abgeschnitten: prüfen, ob sie <= -0.9 sind
                if np.any(anomaly_denorm[:abs(shift), :] > 3):
                    continue
                start = 0
                end = anomaly_len + shift
                anomaly_cut = anomaly_denorm[abs(shift):, :]

                #if end > maxlen:
                #    continue

                gp_window = mean_denorm[start:end, :]
                std_window = std_denorm[start:end, :]

                # vorne ggf. mit erstem Wert padden
                pad_len = anomaly_cut.shape[0] - gp_window.shape[0]
                if pad_len > 0:
                    first_mean = mean_denorm[0:1, :]
                    first_std = std_denorm[0:1, :]
                    gp_window = np.vstack([gp_window, np.repeat(first_mean, pad_len, axis=0)])
                    std_window = np.vstack([std_window, np.repeat(first_std, pad_len, axis=0)])

            else:
                start = shift
                end = shift + anomaly_len
                anomaly_cut = anomaly_denorm[:min(anomaly_len, maxlen - shift), :]

                if start >= maxlen:
                    continue

                gp_window = mean_denorm[start:min(end, maxlen), :]
                std_window = std_denorm[start:min(end, maxlen), :]

                # hinten ggf. mit letztem Wert padden
                pad_len = anomaly_cut.shape[0] - gp_window.shape[0]
                if pad_len > 0:
                    last_mean = mean_denorm[maxlen - 1:maxlen, :]
                    last_std = std_denorm[maxlen - 1:maxlen, :]
                    gp_window = np.vstack([gp_window, np.repeat(last_mean, pad_len, axis=0)])
                    std_window = np.vstack([std_window, np.repeat(last_std, pad_len, axis=0)])

            if gp_window.shape[0] != anomaly_cut.shape[0]:
                continue

            # Innerhalb ±sigma*std Bereich?
            lower = gp_window - sigma * std_window
            upper = gp_window + sigma * std_window
            within_bounds = np.logical_and(anomaly_cut >= lower, anomaly_cut <= upper)
            within_bounds_ratio = np.mean(within_bounds)

            # Fallback-Modell speichern
            if within_bounds_ratio > fallback_best_overlap:
                fallback_best_overlap = within_bounds_ratio
                fallback_gp_key = key
                fallback_shift = shift
                fallback_mean = gp_window
                fallback_std = std_window
                fallback_match_mask = within_bounds

            # Nur speichern, wenn > 95% Überlappung
            if within_bounds_ratio >= 0.95:
                corr = np.mean([
                    np.corrcoef(gp_window[:, i], anomaly_cut[:, i])[0, 1]
                    for i in range(3)
                ])
                if corr > best_score:
                    best_score = corr
                    best_gp_key = key
                    best_shift = shift
                    best_mean = gp_window
                    best_std = std_window
                    best_match_mask = within_bounds

    # Rückfalloption, falls kein Match über 95% gefunden wurde
    if best_gp_key is None and fallback_gp_key is not None:
        print("fallback")
        best_gp_key = fallback_gp_key
        best_shift = fallback_shift
        best_mean = fallback_mean
        best_std = fallback_std
        best_match_mask = fallback_match_mask
        best_score = fallback_best_overlap  # ist hier eigentlich die Overlap-Rate

    # Best_mean und Best_std auf Laenge der Anomalie bringen
    # Best_mean und Best_std auf Laenge der Anomalie bringen
    # Best_mean, Best_std und Best_match_mask auf Laenge der Anomalie bringen
    if best_mean is not None and best_mean.shape[0] != anomaly.shape[0]:
        pad_len = anomaly.shape[0] - best_mean.shape[0]
        if pad_len > 0:
            # Letzte Werte holen
            last_mean = best_mean[-1:, :]  # shape (1, channels)
            last_std = best_std[-1:, :]
            if best_match_mask is not None:
                last_mask = best_match_mask[-1:, :]

            # Padding erstellen
            padding_mean = np.repeat(last_mean, pad_len, axis=0)
            padding_std = np.repeat(last_std, pad_len, axis=0)

            # Anhaengen
            best_mean = np.vstack([best_mean, padding_mean])
            best_std = np.vstack([best_std, padding_std])

            if best_match_mask is not None:
                padding_mask = np.repeat(last_mask, pad_len, axis=0)
                best_match_mask = np.vstack([best_match_mask, padding_mask])

    return best_gp_key, best_shift, best_mean, best_std, best_score, best_match_mask




def visualize_anomalies_with_best_gp_models(X_padded, norm_params_by_cluster, gp_models, shifts, maxlens, anomalies, min_vals2, max_vals2, max_shift=10, num_samples=12):
    count = 0

    for i, anomaly in enumerate(anomalies):
        print(i)
        if count >= num_samples:
            break

        best_gp_key, best_shift, best_mean, best_std, best_score, best_match_mask = find_matching_gp_for_anomaly(
            anomaly, gp_models, norm_params_by_cluster, maxlens, max_shift=max_shift, sigma=2, min_vals2=min_vals2, max_vals2 = max_vals2
        )

        if best_mean is None or best_std is None or best_score<0.9:
            print(f"Anomalie {i}: Kein passendes Modell gefunden.")
            continue


        anomaly_denorm = (anomaly + 1) / 2 * (max_vals2 - min_vals2) + min_vals2

        fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
        t = np.arange(anomaly.shape[0])

        for ch in range(3):
            ax = axes[ch]
            ax.fill_between(t, best_mean[:, ch] - 3 * best_std[:, ch], best_mean[:, ch] + 3 * best_std[:, ch],
                            alpha=0.2, color='blue', label='±3σ Unsicherheit')
            ax.plot(t, best_mean[:, ch], color='blue', linewidth=1, label='GP Mean')
            ax.plot(t, anomaly_denorm[:, ch], color='black', linewidth=1, linestyle='--', label='Anomalie')

            if best_match_mask is not None:
                ax.scatter(t[~best_match_mask[:, ch]], anomaly_denorm[~best_match_mask[:, ch], ch], color='red', s=10, label='Außerhalb')

            ax.set_title(f"Kanal {ch + 1}")
            ax.legend()

        plt.suptitle(f"Anomalie {i} – GP Modell: {best_gp_key}, Overlap: {best_score:.2f}" if best_score <= 1 else f"Anomalie {i} – GP Modell: {best_gp_key} (Fallback), Overlap: {best_score:.2f}")
        plt.tight_layout()
        plt.show()

        count += 1

def plot_anomaly_with_gp(anomaly, mean, std, match_mask=None):
    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
    t = np.arange(anomaly.shape[0])

    for ch in range(3):
        ax = axes[ch]
        ax.fill_between(t, mean[:, ch] - 2 * std[:, ch], mean[:, ch] + 2 * std[:, ch],
                        alpha=0.2, color='blue', label='±2σ Unsicherheit')
        ax.plot(t, mean[:, ch], color='blue', linewidth=1, label='GP Mean')
        ax.plot(t, anomaly[:, ch], color='black', linewidth=1, linestyle='--', label='Anomalie')

        if match_mask is not None:
            ax.scatter(t[~match_mask[:, ch]], anomaly[~match_mask[:, ch], ch], color='red', s=10, label='Außerhalb')

        ax.set_title(f"Kanal {ch+1}")
        ax.legend()

    plt.tight_layout()
    plt.show()
