import numpy as np

from ..config import FS


def detect_bvp_peaks(
    bvp: np.ndarray, sampling_rate: float = FS.WRIST_BVP
) -> np.ndarray:
    """Return pulse-peak indices from NeuroKit2's default PPG cleaning and detection."""
    import neurokit2 as nk

    rate = int(sampling_rate)
    cleaned = nk.ppg_clean(bvp, sampling_rate=rate)
    return np.asarray(nk.ppg_findpeaks(cleaned, sampling_rate=rate)["PPG_Peaks"])
