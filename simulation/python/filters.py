"""Filtres et métriques de l'axe 2 : passe-bande, NLMS, détection des pics R, SNR, biais d'amplitude."""
import numpy as np
from scipy import signal

FS = 256


def bandpass_sos(fs=FS):
    """Passe-bande 0,5 à 40 Hz (2 biquads Butterworth, réalisable en IIR sur le MCU)."""
    return signal.butter(2, [0.5, 40], btype="band", fs=fs, output="sos")


def nlms(ref, d, n_taps=32, mu=0.2, eps=1e-6):
    """Annuleur de bruit adaptatif NLMS.

    ref : référence de mouvement (IMU), d : ECG bruité. Retourne l'erreur e = d - y,
    c'est-à-dire l'ECG débruité. Coût : 2*N multiplications-accumulations par échantillon.
    """
    w = np.zeros(n_taps)
    xb = np.zeros(n_taps)
    e = np.zeros(len(d))
    for n in range(len(d)):
        xb[1:] = xb[:-1]
        xb[0] = ref[n]
        e[n] = d[n] - w @ xb
        w += mu * e[n] * xb / (xb @ xb + eps)
    return e


def snr_db(ref, est, skip=FS):
    """SNR de sortie en dB (la première seconde est ignorée : transitoires des filtres)."""
    r, e = ref[skip:], est[skip:]
    return 10 * np.log10(np.sum(r ** 2) / np.sum((r - e) ** 2))


def detect_r(x, fs=FS):
    """Détection des pics R de type Pan-Tompkins simplifié (version hors ligne, phase nulle).

    Passe-bande 5-15 Hz, dérivation, mise au carré, intégration glissante de 150 ms, seuil
    relatif, période réfractaire de 200 ms, puis recalage sur le maximum local de |x|.
    """
    sos = signal.butter(1, [5, 15], btype="band", fs=fs, output="sos")
    y = signal.sosfiltfilt(sos, x)
    s = np.diff(y, prepend=y[0]) ** 2
    w = int(0.15 * fs)
    mi = np.convolve(s, np.ones(w) / w, mode="same")
    thr = 0.25 * np.percentile(mi, 98)
    pk, _ = signal.find_peaks(mi, height=thr, distance=int(0.2 * fs))
    half = int(0.05 * fs)
    out = []
    for p in pk:
        lo, hi = max(0, p - half), min(len(x), p + half + 1)
        out.append(lo + int(np.argmax(np.abs(x[lo:hi]))))
    return np.array(sorted(set(out)), dtype=int)


def match_peaks(est, ref, tol):
    """Appariement des pics détectés et de référence. Retourne (vrais positifs, faux positifs, faux négatifs)."""
    est, ref = np.asarray(est), np.asarray(ref)
    used = np.zeros(len(est), bool)
    tp = 0
    for r in ref:
        if len(est) == 0:
            break
        i = int(np.argmin(np.abs(est - r)))
        if abs(est[i] - r) <= tol and not used[i]:
            used[i] = True
            tp += 1
    return tp, len(est) - tp, len(ref) - tp


def r_amplitude_bias(clean_bp, est, r_idx, skip=FS, half=4):
    """Biais relatif médian (en %) de l'amplitude des pics R ; négatif = pics écrasés."""
    vals = []
    for r in r_idx:
        if r < skip + half or r > len(est) - half - 1:
            continue
        a_ref = np.max(clean_bp[r - half:r + half + 1])
        a_est = np.max(est[r - half:r + half + 1])
        if a_ref > 0.2:
            vals.append(100.0 * (a_est - a_ref) / a_ref)
    return float(np.median(vals)) if vals else float("nan")
