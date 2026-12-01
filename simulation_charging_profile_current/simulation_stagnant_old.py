import os
import pickle
import numpy as np
import warnings
from typing import Any, Iterable, Dict
import importlib.resources as pkg_resources
import simulation_charging_profile_current.data.processed as data_pkg
from utils.helpers import save_data, load_data, get_project_root


class _PermissiveUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except Exception:
            # Unknown global (class or function). Provide stubs.
            # If it's an unpickling helper function (e.g. pandas' _unpickle_timestamp),
            # return a callable that accepts any args and returns a benign value.
            if (name.startswith("_unpickle") or name.startswith("unpickle") or "unpickle" in name):
                def _stub(*args, **kwargs):
                    return args[0] if args else None
                return _stub
            # Otherwise, map unknown classes to a permissive stub that tolerates any constructor/state.
            def __new__(cls, *args, **kwargs):
                return object.__new__(cls)

            def __init__(self, *args, **kwargs):
                # Swallow any constructor args
                pass

            def __setstate__(self, state):
                try:
                    if isinstance(state, dict):
                        self.__dict__.update(state)
                    else:
                        # store raw state for debugging/inspection
                        self.__dict__["_state"] = state
                except Exception:
                    pass

            return type(name, (object,), {
                "__new__": staticmethod(__new__),
                "__init__": __init__,
                "__setstate__": __setstate__,
            })


def safe_load_pickle(path: str) -> Any:
    with open(path, 'rb') as f:
        try:
            return pickle.load(f)
        except Exception:
            f.seek(0)
            return _PermissiveUnpickler(f).load()


def _iter_numpy_arrays(obj: Any, max_depth: int = 4) -> Iterable[np.ndarray]:
    """Recursively yield numpy arrays found within nested containers/objects."""
    from numpy import ndarray

    def _walk(x, depth):
        if depth < 0:
            return
        if isinstance(x, ndarray):
            yield x
            return
        if isinstance(x, dict):
            for v in x.values():
                yield from _walk(v, depth - 1)
        elif isinstance(x, (list, tuple, set)):
            for v in x:
                yield from _walk(v, depth - 1)
        else:
            # try object attributes
            for attr in ("data", "values", "X", "Y"):  # common attribute names
                if hasattr(x, attr):
                    try:
                        yield from _walk(getattr(x, attr), depth - 1)
                    except Exception:
                        pass

    yield from _walk(obj, max_depth)


def _is_stagnant_segment(arr: np.ndarray, max_rel_slope: float = 0.02) -> bool:
    """Heuristic: identify stagnant segments (near-constant over time).
    - expects shape (T, D) with D>=1, prefers D==3.
    - uses relative slope based on (max-min)/max(|mean|,1).
    """
    a = np.asarray(arr)
    if a.ndim != 2 or a.shape[0] < 3:
        return False
    T = a.shape[0]
    # compute per-channel variation
    with np.errstate(divide='ignore', invalid='ignore'):
        rng = np.nanmax(a, axis=0) - np.nanmin(a, axis=0)
        scale = np.maximum(np.abs(np.nanmean(a, axis=0)), 1.0)
        rel = np.where(scale > 0, rng / scale, 0.0)
    return np.all(rel <= max_rel_slope)



def prepare_stagnant_stats(source_path: str, save_to: str = None,
                           max_rel_slope: float = 0.02) -> Dict[str, Any]:
    """Extract stagnant segments from a pickle and compute duration/value stats.
    Returns the stats dict and saves it via save_data.
    """
    if save_to is None:
        save_to = str(pkg_resources.files(data_pkg) / "simulation_stagnant_data.pkl")
    try:
        data = safe_load_pickle(source_path)
    except Exception as e:
        warnings.warn(f"Falling back to default stagnant stats, failed to read {source_path}: {e}")
        stats = {
            'duration_hist': {20: 1.0},
            'level_mean': [10.0, 10.0, 10.0],
            'level_std': [0.5, 0.5, 0.5],
            'level_min': [0.0, 0.0, 0.0],
            'level_max': [20.0, 20.0, 20.0]
        }
        save_data(stats, save_to)
        return stats
    # First, try to extract from analyzer.stagnant_phs.data (preferred, uses all original stagnant subphases)
    candidates: list[np.ndarray] = []
    try:
        df = getattr(getattr(data, 'anaInitiator'), 'stagnant_phs').data
        # Iterate all rows and collect currents for subphases with type == 'stagnant'
        for _, row in df.iterrows():
            ip = row.get('interpolated_phase_data', None)
            if ip is None:
                continue
            # Identify columns
            ts_col = 'timestamp' if 'timestamp' in ip.columns else None
            c1 = 'current_l1' if 'current_l1' in ip.columns else None
            c2 = 'current_l2' if 'current_l2' in ip.columns else None
            c3 = 'current_l3' if 'current_l3' in ip.columns else None
            if not (ts_col and c1 and c2 and c3):
                continue
            current_phase = row.get('current_phase', {})
            subphases = current_phase.get('subphases', []) if isinstance(current_phase, dict) else []
            any_added = False
            for sub in subphases:
                try:
                    if not isinstance(sub, dict) or sub.get('type') != 'stagnant':
                        continue
                    start = sub.get('start')
                    end = sub.get('end')
                    if start is None or end is None:
                        continue
                    mask = (ip[ts_col] >= start) & (ip[ts_col] <= end)
                    seg = ip.loc[mask, [c1, c2, c3]].to_numpy(dtype=float)
                    if seg.shape[0] >= 3:
                        candidates.append(seg)
                        any_added = True
                except Exception:
                    continue
            # If no explicit 'stagnant' subphase: fallback to check entire interpolated segment by slope heuristic
            if not any_added:
                seg = ip[[c1, c2, c3]].to_numpy(dtype=float)
                if seg.shape[0] >= 3 and _is_stagnant_segment(seg, max_rel_slope=max_rel_slope):
                    candidates.append(seg)
    except Exception:
        # ignore and fallback to heuristic below
        pass

    # If still no candidates, fallback to recursive heuristic search in pickle content
    if not candidates:
        for arr in _iter_numpy_arrays(data, max_depth=5):
            a = np.asarray(arr)
            if a.ndim == 2 and a.shape[0] >= 3 and a.shape[1] >= 1:
                if _is_stagnant_segment(a, max_rel_slope=max_rel_slope):
                    a3 = a[:, :3] if a.shape[1] >= 3 else np.pad(a, ((0, 0), (0, 3 - a.shape[1])), 'edge')
                    candidates.append(a3)

    if not candidates:
        stats = {
            'duration_hist': {10: 1.0},
            'level_mean': [0.0, 0.0, 0.0],
            'level_std': [0.5, 0.5, 0.5],
            'level_min': [0.0, 0.0, 0.0],
            'level_max': [20.0, 20.0, 20.0]
        }
        save_data(stats, save_to)
        return stats

    levels = np.array([np.nanmean(c, axis=0) for c in candidates])  # (N, 3)
    durations = np.array([c.shape[0] for c in candidates], dtype=int)

    # histogram for durations
    unique, counts = np.unique(durations, return_counts=True)
    probs = counts / counts.sum()
    duration_hist = {int(k): float(p) for k, p in zip(unique, probs)}

    stats = {
        'duration_hist': duration_hist,
        'level_mean': levels.mean(axis=0).tolist(),
        'level_std': levels.std(axis=0).tolist(),
        'level_min': levels.min(axis=0).tolist(),
        'level_max': levels.max(axis=0).tolist(),
    }
    save_data(stats, save_to)
    return stats


class Simulation_SP:
    def __init__(self, stats_path: str = None, source_path: str | None = None, stats: Dict | None = None):
        """Simulation for stagnant phases.
        - stats: optional dict with precomputed stats (will be used directly if provided)
        - stats_path: path to persisted stats file (fallback)
        - source_path: raw source pickle to compute stats from if stats file missing
        """

        if stats is not None:
            # Use provided stats directly (avoids loading files / heavy processing)
            self.stats_path = pkg_resources.files(data_pkg) / "simulation_stagnant_data.pkl"
            self.stats = stats
            return
        if stats_path is None:
            stats_path = pkg_resources.files(data_pkg) / "simulation_stagnant_data.pkl"
            stats_path = str(stats_path)
        #if source_path is None and os.path.exists(os.path.join(DATA_RAW_DIR, 'stagnantphase_data.pkl')):
         #   source_path = os.path.join(DATA_RAW_DIR, 'stagnantphase_data.pkl')
        self.stats_path = stats_path
        if os.path.exists(stats_path):
            self.stats = load_data(stats_path)
        #elif source_path and os.path.exists(source_path):
           # self.stats = prepare_stagnant_stats(source_path, save_to=stats_path)
        else:
            # default stats if nothing found
            self.stats = {
                'duration_hist': {20: 1.0},
                'level_mean': [10.0, 10.0, 10.0],
                'level_std': [0.5, 0.5, 0.5],
                'level_min': [0.0, 0.0, 0.0],
                'level_max': [20.0, 20.0, 20.0]
            }

    def summary(self):
        dh = self.stats.get('duration_hist', {})
        print(f"Known durations (samples): {sorted(dh.keys())[:10]} …")
        print(f"Level mean: {self.stats.get('level_mean')} std: {self.stats.get('level_std')}")

    def _sample_duration(self) -> int:
        hist = self.stats.get('duration_hist', {20: 1.0})
        ks = np.array(list(hist.keys()), dtype=int)
        ps = np.array(list(hist.values()), dtype=float)
        ps = ps / ps.sum() if ps.sum() > 0 else np.ones_like(ps) / len(ps)
        return int(np.random.choice(ks, p=ps))

    def _sample_levels(self) -> np.ndarray:
        mean = np.array(self.stats.get('level_mean', [10.0, 10.0, 10.0]), dtype=float)
        std = np.array(self.stats.get('level_std', [0.5, 0.5, 0.5]), dtype=float)
        vmin = np.array(self.stats.get('level_min', [0.0, 0.0, 0.0]), dtype=float)
        vmax = np.array(self.stats.get('level_max', [20.0, 20.0, 20.0]), dtype=float)
        x = np.random.normal(loc=mean, scale=np.maximum(std, 1e-3))
        return np.clip(x, vmin, vmax)

    def generate_stagnant(self, n_samples: int = 1, duration: int | None = None,
                          levels: np.ndarray | None = None, noise_std: float = 0.05,
                          small_drift: float = 0.0, lock_first: bool = True) -> np.ndarray:
        """Generate stagnant segments (near-constant per channel).
        - duration: if None, sampled from histogram
        - levels: if provided, fixed 3-vector per sample; else sampled per sample
        - noise_std: additive Gaussian noise per timestep/channel
        - small_drift: linear drift amplitude (fraction of level), default 0
        Returns array of shape (n_samples, T, 3).
        """
        samples = []
        for s in range(n_samples):
            T = int(duration) if duration is not None else self._sample_duration()
            lvl = np.array(levels, dtype=float) if levels is not None else self._sample_levels()
            base = np.tile(lvl.reshape(1, 3), (T, 1))
            if small_drift:
                t = np.linspace(-0.5, 0.5, T).reshape(-1, 1)
                drift = (small_drift * lvl.reshape(1, 3)) * t
                base = base + drift
            if noise_std:
                base = base + np.random.normal(scale=noise_std, size=base.shape)
            if lock_first:
                base[0] = lvl  # ensure exact continuity at start
            base = np.clip(base, 0, None)
            samples.append(base)
        return np.stack(samples, axis=0)

    def plot_stagnant(self, segments: np.ndarray, title: str = "Synthetische Stagnation", save_path: str | None = None):
        import matplotlib.pyplot as plt
        plt.figure(figsize=(10, 6))
        arr = np.asarray(segments)
        if arr.ndim == 2 and arr.shape[1] == 3:
            arr = arr[np.newaxis, ...]
        for s in range(arr.shape[0]):
            for i in range(3):
                plt.plot(arr[s, :, i], label=f'{s}_Current {i+1}')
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
