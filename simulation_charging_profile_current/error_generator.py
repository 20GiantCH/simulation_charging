import numpy as np

#workflow: with stgnant_analyse_errors.py (main()), anomalies were detected and clustered. Cluster 32 to 42 for cluster_corr were identiefied as critical
# Going throug the anomalies revealed 3 important error anomalies:
#1) long fluctuations: several fluctuations in short distances from each other
# 2) large, but few fluctuations: fluctuations going down to 0.0, but only a few of them
# 3) asynchronous beaviour: current phases behave clearly asynchronous. 3 sub-classes
#3.1) asynchronous1: 1 phase schwankt, 2 anderen bewegen sich anderns mit gewissen trend oder hügel
#3.2) asycnhronous2: lassen wir weg (schwankungen aber im hochfrequenten bereich, eher nicht relevant)
#3.3) asynchronous3: analog zu 1 nur stärker ausgeprägt

#Es gibt nur sehr wneige biepsiele, deshalb ist Verallgemeinerung unter Vorbehalt

#zu 2)
#analyze_multiple_large_fluctuations(cluster_pickle) hat "mulitple large fluctuations / large, but few fluctuations" analyisiert. Damit wird feherl generiert:
# -->  "enerate_fluctuation_fault

#zu 1)
#noch weniger verallgemeinbaree muster zu erkennen wie bei 2)
# zu erkennen, meist einphasig: circa 20-100s schwankungen von unterschiedlicher intenisität (ausschlag nach unten) mit unterschiedlichen pausen dazischen.
# am ende wieder zurück zu urpsrünglichem niveau, dawzsichen aber nicht imer gleich viel hoch wie runter
#meist 0.2 weit runte (auf 0.8), einmal auch 0.4 zwischenwsankungsintenität von 0.07 bis 0.2

#45 sonderfall alle drei phasen stark schwnkend, länger dann konstant, dann wieder länger schwankend und mit ababsteigendem niveau nahc schwnkaung
#100-250s dauer, keine pausen zwishcen einzel fluktuationen. nach dauerschwnakung 30-75s pause, niveauverlust circa 0.05,
# schwankungen bei allen drei phasen bzw. zwei (eine phase hat sich abgechaltet), schwankungen 0.02 bis 0.1 stärke
#-->lass ich erstmal weg, gehört zu entladen

#zu 3.1)1 kanal schankungen im berie ch +-0.1. die anderen beiden sehr geringe schwankungen, aber mit leichten trend nach oben oder unten (+-0.04 auf 2000) wobei steigung unterschiedliche start

# zu 3.3) 1 oder zwei kanäle haben steigung im bereich 0.05 nach oben mit dauer von 250-1750 zeitschritten. dann abrupter nach unten (entweder direkt oder über bis zu 100 zeitrschirtte).wenn zwei kanäle, dann nicht parallelet zueinander notwendigerweise

# from ef analyze_multiple_large_fluctuations(cluster_pickle):
def generate_fluctuation_fault(
        signal,
        shape=0.9364,
        scale=155.6527,
        duration_range=(8, 10),
        minimum_range=(0.0, 0.05),
        random_state=None,
):
    """
    Fügt einer bestehenden Stromkurve wiederholt kurze Einbrüche hinzu.

    minimum_range:
        Anteil des verbleibenden Stroms
        z.B. (0.0, 0.05)

        0.00  -> kompletter Aussetzer
        0.05  -> 5 % Reststrom
    """

    rng = np.random.default_rng(random_state)

    faulty_signal = signal.copy().astype(float)

    length = len(faulty_signal)

    current_position = 0

    events = []

    while current_position < length:

        # Abstand bis zur nächsten Fluktuation
        distance = int(
            max(
                1,
                rng.lognormal(
                    mean=np.log(scale),
                    sigma=shape,
                )
            )
        )

        start = current_position + distance

        if start >= length:
            break

        duration = rng.integers(
            duration_range[0],
            duration_range[1] + 1,
        )

        end = min(
            start + duration,
            length,
        )

        #
        # Referenzniveau unmittelbar vor dem Fehler
        #
        if start > 0:
            reference_level = faulty_signal[start - 1]
        else:
            reference_level = np.median(signal)

        #
        # Verbleibender Anteil
        # z.B. 0.03 = 3 % Reststrom
        #
        remaining_fraction = rng.uniform(
            minimum_range[0],
            minimum_range[1],
        )

        minimum_value = (
            reference_level
            * remaining_fraction
        )

        faulty_signal[start:end] = minimum_value

        events.append(
            {
                "start": int(start),
                "end": int(end),
                "duration": int(end - start),
                "reference_level": float(reference_level),
                "remaining_fraction": float(
                    remaining_fraction
                ),
                "minimum_value": float(
                    minimum_value
                ),
                "distance_to_previous": int(
                    distance
                ),
            }
        )

        current_position = end

    return faulty_signal, events

def generate_long_fluctuation_fault(
        signal,
        fault_duration_range=(20, 100),
        n_fluctuations_range=(3, 8),
        normal_drop_range=(0.07, 0.20),
        strong_drop_range=(0.20, 0.40),
        strong_drop_probability=0.10,
        random_state=None,
):
    rng = np.random.default_rng(random_state)

    signal = np.asarray(signal, dtype=float)
    faulty = signal.copy()

    baseline = np.median(signal)

    fault_duration = rng.integers(
        fault_duration_range[0],
        fault_duration_range[1] + 1
    )

    fault_start = rng.integers(
        0,
        len(signal) - fault_duration
    )

    fault_end = fault_start + fault_duration

    n_fluctuations = rng.integers(
        n_fluctuations_range[0],
        n_fluctuations_range[1] + 1
    )

    # Stützstellen innerhalb des Fehlerfensters
    positions = np.sort(
        rng.choice(
            np.arange(fault_start + 1, fault_end - 1),
            size=n_fluctuations,
            replace=False
        )
    )

    points_x = [fault_start]
    points_y = [baseline]

    current_level = baseline

    for pos in positions:

        if rng.random() < strong_drop_probability:
            drop = rng.uniform(
                strong_drop_range[0],
                strong_drop_range[1]
            )
        else:
            drop = rng.uniform(
                normal_drop_range[0],
                normal_drop_range[1]
            )

        low_level = current_level * (1 - drop)

        # Zwischenerholung
        recovery_fraction = rng.uniform(0.2, 0.9)

        recovery_level = (
            low_level
            + recovery_fraction
            * (baseline - low_level)
        )

        points_x.extend([
            pos,
            pos + 1
        ])

        points_y.extend([
            low_level,
            recovery_level
        ])

        current_level = recovery_level

    # Letzte Rückkehr zum Ursprungsniveau
    points_x.append(fault_end)
    points_y.append(baseline)

    fault_curve = np.interp(
        np.arange(fault_start, fault_end + 1),
        points_x,
        points_y
    )

    faulty[fault_start:fault_end + 1] = fault_curve

    return faulty, {
        "fault_start": fault_start,
        "fault_end": fault_end,
        "fault_duration": fault_duration,
        "n_fluctuations": n_fluctuations,
    }

def generate_fluctuation_fault_multichannel(
        curves,
        channel=None,
        random_state=None,
):
    rng = np.random.default_rng(random_state)

    curves = curves.copy()

    if channel is None:
        channel = rng.integers(0, 3)

    curves[:, channel], events = (
        generate_fluctuation_fault(
            curves[:, channel],
            random_state=random_state,
        )
    )

    return curves, events

def generate_long_fluctuation_fault_multichannel(
        curves,
        channel=None,
        random_state=None,
):
    rng = np.random.default_rng(random_state)

    curves = curves.copy()

    if channel is None:
        channel = rng.integers(0, 3)

    curves[:, channel], info = (
        generate_long_fluctuation_fault(
            curves[:, channel],
            random_state=random_state,
        )
    )

    return curves, info

def generate_asynchronous_fault1(
        curves,
        fluctuation_channel=None,
        fluctuation_amplification=0.10,
        max_trend=0.04,
        noise_level=0.005,
        random_state=None,
):
    rng = np.random.default_rng(random_state)

    curves = np.asarray(curves, dtype=float)

    faulty = curves.copy()

    n_samples = curves.shape[0]

    if fluctuation_channel is None:
        fluctuation_channel = rng.integers(0, 3)

    other_channels = [
        c
        for c in range(3)
        if c != fluctuation_channel
    ]

    #
    # Hauptkanal:
    # Schwankungen verstärken
    #
    baseline = np.median(
        curves[:, fluctuation_channel]
    )

    deviation = (
        curves[:, fluctuation_channel]
        - baseline
    )

    faulty[:, fluctuation_channel] = (
        baseline
        + (1 + fluctuation_amplification)
        * deviation
    )

    #
    # Andere Kanäle:
    # langsamer Drift + kleines Rauschen
    # relativ zum Kanalniveau
    #
    for channel in other_channels:

        channel_baseline = np.median(
            curves[:, channel]
        )

        trend_fraction = rng.uniform(
            -max_trend,
            max_trend,
        )

        trend = np.linspace(
            0.0,
            channel_baseline * trend_fraction,
            n_samples,
        )



        faulty[:, channel] = (
            curves[:, channel]
            + trend

        )

    return (
        faulty,
        {
            "fault_type":
                "asynchronous_channel_fluctuation",
            "main_channel":
                int(fluctuation_channel + 1),
            "fluctuation_amplification":
                float(fluctuation_amplification),
            "max_trend":
                float(max_trend),
            "noise_level":
                float(noise_level),
        },
    )

def generate_asynchronous_fault2(
        curves,
        affected_channels=None,
        n_affected_channels=None,
        ramp_height_range=(0.04, 0.05),
        ramp_duration_range=(250, 1750),
        return_duration_range=(0, 100),
        pause_range=(0, 150),
        n_events_range=(2, 8),
        random_state=None,
):
    rng = np.random.default_rng(random_state)

    curves = np.asarray(curves, dtype=float)

    n_samples = curves.shape[0]

    faulty = curves.copy()

    if affected_channels is None:

        if n_affected_channels is None:
            n_affected_channels = rng.choice([1, 2])

        affected_channels = rng.choice(
            np.arange(3),
            size=n_affected_channels,
            replace=False,
        )
    else:
        affected_channels = np.asarray(
            affected_channels
        )

    events = []

    ramp_duration = rng.integers(
        ramp_duration_range[0],
        ramp_duration_range[1] + 1,
    )

    for channel in affected_channels:

        channel_baseline = np.median(
            curves[:, channel]
        )

        trend = np.zeros(n_samples)

        current_pos = rng.integers(0, 200)

        n_events = rng.integers(
            n_events_range[0],
            n_events_range[1] + 1,
        )

        return_duration = rng.integers(
            return_duration_range[0],
            return_duration_range[1] + 1,
        )

        pause = rng.integers(
            pause_range[0],
            pause_range[1] + 1,
        )

        for event_idx in range(n_events):

            #
            # Prozentuale Rampenhöhe
            #
            amplitude_fraction = rng.uniform(
                ramp_height_range[0],
                ramp_height_range[1],
            )

            amplitude = (
                channel_baseline
                * amplitude_fraction
            )

            start = current_pos

            if start >= n_samples - 5:
                break

            peak = min(
                start + ramp_duration,
                n_samples - 1,
            )

            #
            # Langsamer Anstieg
            #
            trend[start:peak] = np.linspace(
                0.0,
                amplitude,
                peak - start,
            )

            #
            # Rückkehr
            #
            return_end = min(
                peak + return_duration,
                n_samples,
            )

            if return_duration > 0:

                drop = np.linspace(
                    amplitude,
                    0.0,
                    return_end - peak,
                )

                noise = rng.normal(
                    0.0,
                    amplitude * 0.40,
                    len(drop),
                )

                if len(noise) > 7:
                    noise = np.convolve(
                        noise,
                        np.ones(7) / 7,
                        mode="same",
                    )

                drop = drop + noise

                drop = np.clip(
                    drop,
                    0.0,
                    amplitude,
                )

                trend[peak:return_end] = drop

            events.append(
                {
                    "channel": int(channel + 1),
                    "event": int(event_idx + 1),
                    "start": int(start),
                    "peak": int(peak),
                    "duration": int(ramp_duration),
                    "amplitude_fraction": float(
                        amplitude_fraction
                    ),
                    "amplitude": float(
                        amplitude
                    ),
                    "return_duration": int(
                        return_duration
                    ),
                    "pause": int(
                        pause
                    ),
                }
            )

            current_pos = return_end + pause

        faulty[:, channel] = (
            curves[:, channel]
            + trend
        )

    return faulty, events

def generate_phase_loss_fault(
        curves,
        affected_channels=None,
        n_affected_channels=None,
        temporary=False,
        fault_duration_range=(100, 1000),
        random_state=None,
):
    rng = np.random.default_rng(random_state)

    curves = np.asarray(curves, dtype=float)
    faulty = curves.copy()

    n_samples = curves.shape[0]

    if affected_channels is None:

        if n_affected_channels is None:
            n_affected_channels = rng.choice([1, 2])

        affected_channels = rng.choice(
            np.arange(3),
            size=n_affected_channels,
            replace=False,
        )

    affected_channels = np.asarray(
        affected_channels,
        dtype=int
    )

    if temporary:

        duration = rng.integers(
            fault_duration_range[0],
            fault_duration_range[1] + 1,
        )

        start = rng.integers(
            0,
            max(1, n_samples - duration)
        )

        end = min(
            start + duration,
            n_samples
        )

        for channel in affected_channels:
            faulty[start:end, channel] = 0.0

    else:

        start = 0
        end = n_samples

        for channel in affected_channels:
            faulty[:, channel] = 0.0

    return (
        faulty,
        {
            "fault_type": (
                "temporary_phase_loss"
                if temporary
                else "permanent_phase_loss"
            ),
            "affected_channels": [
                int(c + 1)
                for c in affected_channels
            ],
            "start": int(start),
            "end": int(end),
        }
    )

if __name__ == "__main__":
    ass1 = False
    ass3 = True
    import matplotlib.pyplot as plt
    if ass1:




            rng = np.random.default_rng(42)

            n = 2000

            curves = np.ones((n, 3))

            # leichtes Grundrauschen erzeugen
            for ch in range(3):
                noise = rng.normal(
                    0.0,
                    0.01,
                    n,
                )

                noise = np.convolve(
                    noise,
                    np.ones(25) / 25,
                    mode="same",
                )

                curves[:, ch] += noise

            faulty, meta = generate_asynchronous_fault1(
                curves

            )

            print(meta)

            fig, axes = plt.subplots(
                3,
                1,
                figsize=(14, 8),
                sharex=True,
            )

            for ch in range(3):
                axes[ch].plot(
                    curves[:, ch],
                    label=f"Original L{ch + 1}",
                    linewidth=2,
                    alpha=0.7,
                )

                axes[ch].plot(
                    faulty[:, ch],
                    label=f"Fault L{ch + 1}",
                    linewidth=1,
                )

                axes[ch].legend()
                axes[ch].grid(True)

            plt.tight_layout()
            plt.show()

    if ass3:
        if __name__ == "__main__":
            for i in range(1,10):
                rng = np.random.default_rng()

                curves = np.ones((2000, 3))

                base_noise = rng.normal(
                    0,
                    0.005,
                    2000,
                )

                base_noise = np.convolve(
                    base_noise,
                    np.ones(25) / 25,
                    mode="same",
                )

                for ch in range(3):
                    curves[:, ch] += base_noise

                faulty, events = generate_asynchronous_fault2(
                    curves
                )

                print(events)

                fig, axes = plt.subplots(
                    3,
                    1,
                    figsize=(14, 8),
                    sharex=True,
                )

                for ch in range(3):
                    axes[ch].plot(
                        curves[:, ch],
                        label=f"Original L{ch + 1}",
                    )

                    axes[ch].plot(
                        faulty[:, ch],
                        label=f"Fault L{ch + 1}",
                    )

                    axes[ch].legend()
                    axes[ch].grid(True)

                plt.tight_layout()
                plt.show()