"""Génération des signaux de l'axe 2 : ECG, mouvement (référence IMU) et artefacts.

Deux sources de données :
  - "synthetic" : ECG synthétique (modèle de gaussiennes P-Q-R-S-T) et mouvement simulé.
                  Fonctionne hors ligne, entièrement reproductible (graine fixée).
  - "mitbih"    : ECG réels de la base MIT-BIH Arrhythmia et bruit réel d'électrode « em »
                  de la base MIT-BIH Noise Stress Test (téléchargés depuis PhysioNet avec wfdb).

Dans les deux cas, l'artefact vu par l'ECG est construit à partir d'un signal de mouvement
m(t) (la « référence IMU ») :
  artefact = racine(1-rho) * composante corrélée  +  racine(rho) * composante non corrélée
  - composante corrélée = chemin linéaire inconnu (FIR) + terme non linéaire (m^2)
  - composante non corrélée = bruit de contact électrode-peau, absent de l'IMU
rho règle donc la part de l'artefact qu'un filtre à référence (NLMS) ne peut pas voir.
"""
import numpy as np
from scipy import signal

FS = 256            # Hz, fréquence d'échantillonnage du MAX30003 retenue
STRIDE = 128        # les durées sont des multiples de 128 échantillons (fenêtrage de l'AE)

# Paramètres d'un battement : (amplitude mV, décalage par rapport à R en s, écart-type en s)
_WAVES = {
    "P": (0.12, -0.20, 0.025),
    "Q": (-0.12, -0.035, 0.010),
    "R": (1.00, 0.000, 0.011),
    "S": (-0.20, 0.035, 0.010),
    "T": (0.30, 0.250, 0.050),
}


def _n_samples(duration_s):
    """Nombre d'échantillons, arrondi à un multiple de STRIDE."""
    return (int(round(duration_s * FS)) // STRIDE) * STRIDE


# ----------------------------------------------------------------------------
# ECG
# ----------------------------------------------------------------------------
# Battement ectopique (de type extrasystole ventriculaire) : large, ample, sans onde P, onde T inversée.
# Absent de l'apprentissage de l'auto-encodeur : sert au test hors distribution.
_ECTOPIC = {"R": (1.60, 0.000, 0.040), "S": (-0.50, 0.060, 0.030), "T": (-0.40, 0.300, 0.070)}


def synth_ecg(duration_s, rng, hr_bpm=None, ectopic=0.0, return_ectopic=False):
    """ECG synthétique en mV. Retourne (signal, indices des pics R[, indices des battements ectopiques])."""
    n = _n_samples(duration_s)
    tt = np.arange(n) / FS
    if hr_bpm is None:
        hr_bpm = rng.uniform(70, 160)               # effort : 70 à 160 bpm
    rr_mean = 60.0 / hr_bpm
    amp = {k: v[0] * rng.uniform(0.8, 1.2) for k, v in _WAVES.items()}   # morphologie propre au sujet

    times, t = [], rng.uniform(0.1, rr_mean)
    while t < n / FS - 0.4:
        times.append(t)
        t += max(0.25, rng.normal(rr_mean, 0.03 * rr_mean))               # variabilité RR faible à l'effort
    ecg = np.zeros(n)
    scale = min(1.0, rr_mean / 0.8)                  # P et T se rapprochent du QRS à fréquence élevée
    ect = []
    for i, tr in enumerate(times):
        is_ect = i > 0 and rng.random() < ectopic
        if is_ect:
            ect.append(int(round(tr * FS)))
            waves = {k: (a * 1.0, mu, sd) for k, (a, mu, sd) in _ECTOPIC.items()}
        else:
            waves = {k: (amp[k], mu * scale if k in ("P", "T") else mu, sd) for k, (_, mu, sd) in _WAVES.items()}
        for k, (a, mu_k, sd) in waves.items():
            lo = max(0, int((tr + mu_k - 5 * sd) * FS))
            hi = min(n, int((tr + mu_k + 5 * sd) * FS) + 1)
            ecg[lo:hi] += a * np.exp(-0.5 * ((tt[lo:hi] - (tr + mu_k)) / sd) ** 2)
    r_idx = np.round(np.array(times) * FS).astype(int)
    return (ecg, r_idx, np.array(ect, dtype=int)) if return_ectopic else (ecg, r_idx)


def load_mitbih_segment(record, duration_s, rng):
    """Segment d'un enregistrement MIT-BIH (réel), ré-échantillonné à 256 Hz. Retourne (ecg, r_idx).

    Nécessite `pip install wfdb` et un accès à physionet.org. NON TESTÉ dans l'environnement
    de développement de ce projet (sans accès réseau à PhysioNet) : à valider sur ta machine.
    """
    import wfdb
    fs0 = 360
    n0 = int(duration_s * fs0)
    hdr = wfdb.rdheader(record, pn_dir="mitdb")
    start = int(rng.integers(0, max(1, hdr.sig_len - n0 - 1)))
    rec = wfdb.rdrecord(record, pn_dir="mitdb", sampfrom=start, sampto=start + n0, channels=[0])
    ann = wfdb.rdann(record, "atr", pn_dir="mitdb", sampfrom=start, sampto=start + n0)
    beats = set("NLRBAaJSVrFejnE/fQ")
    r0 = np.array([s - start for s, sym in zip(ann.sample, ann.symbol) if sym in beats])
    x = signal.resample_poly(rec.p_signal[:, 0], 32, 45)        # 360 Hz -> 256 Hz
    n = _n_samples(duration_s)
    x = x[:n] - np.mean(x[:n])
    r_idx = np.round(r0 * FS / fs0).astype(int)
    return x, r_idx[(r_idx > 0) & (r_idx < n)]


# ----------------------------------------------------------------------------
# Mouvement (référence IMU)
# ----------------------------------------------------------------------------
def motion_synth(duration_s, rng):
    """Signal de mouvement de type course : cadence + harmoniques + bruit coloré + chocs."""
    n = _n_samples(duration_s)
    t = np.arange(n) / FS
    fc = rng.uniform(2.0, 3.2)                                           # cadence de pas (Hz)
    am = 1 + 0.3 * np.sin(2 * np.pi * rng.uniform(0.05, 0.2) * t + rng.uniform(0, 6.28))
    m = am * (np.sin(2 * np.pi * fc * t + rng.uniform(0, 6.28))
              + 0.6 * np.sin(2 * np.pi * 2 * fc * t + rng.uniform(0, 6.28))
              + 0.3 * np.sin(2 * np.pi * 3 * fc * t + rng.uniform(0, 6.28)))
    sos = signal.butter(2, 15, btype="low", fs=FS, output="sos")
    m += 0.5 * np.sqrt(FS / 30) * signal.sosfilt(sos, rng.standard_normal(n))
    for _ in range(int(rng.poisson(duration_s / 8))):                    # chocs : oscillations amorties
        t0, f, a = rng.uniform(0, duration_s - 0.5), rng.uniform(10, 25), rng.uniform(2, 5)
        k = t - t0
        mask = k >= 0
        m[mask] += a * np.exp(-k[mask] / 0.08) * np.sin(2 * np.pi * f * k[mask])
    return m / np.std(m)


def motion_from_em(duration_s, rng, em=None):
    """Bruit réel d'électrode « em » (MIT-BIH NSTDB), ré-échantillonné à 256 Hz (NON TESTÉ ici)."""
    import wfdb
    if em is None:
        em = wfdb.rdrecord("em", pn_dir="nstdb", channels=[0]).p_signal[:, 0]
    n0 = int(duration_s * 360)
    s = int(rng.integers(0, len(em) - n0 - 1))
    x = signal.resample_poly(em[s:s + n0], 32, 45)[:_n_samples(duration_s)]
    return (x - np.mean(x)) / np.std(x)


# ----------------------------------------------------------------------------
# Artefact et enregistrement complet
# ----------------------------------------------------------------------------
def artifact_from_motion(m, rng, rho=0.4, nl_frac=0.25):
    """Artefact (variance unitaire) construit à partir du mouvement m (voir l'en-tête du module)."""
    h = rng.standard_normal(24) * np.exp(-np.arange(24) / 6.0)          # chemin linéaire inconnu
    h /= np.linalg.norm(h)
    lin = signal.lfilter(h, 1, m)
    lin /= np.std(lin)
    nl = lin ** 2 - np.mean(lin ** 2)                                    # terme non linéaire (non annulable par un FIR)
    nl /= np.std(nl)
    corr = np.sqrt(1 - nl_frac) * lin + np.sqrt(nl_frac) * nl
    sos = signal.butter(2, [0.5, 30], btype="band", fs=FS, output="sos")
    unc = signal.sosfilt(sos, rng.standard_normal(len(m)))               # bruit de contact électrode-peau
    unc /= np.std(unc)
    art = np.sqrt(1 - rho) * corr + np.sqrt(rho) * unc
    return art / np.std(art)


def make_record(duration_s, snr_db, rng, rho=0.4, nl_frac=0.25, source="synthetic",
                mit_records=None, em=None, ectopic=0.0):
    """Enregistrement : ECG propre, ECG bruité, référence de mouvement, indices des pics R.

    snr_db : rapport ECG / artefact avant filtrage (puissances sur le signal brut).
    """
    ect_idx = np.array([], dtype=int)
    if source == "synthetic":
        clean, r_idx, ect_idx = synth_ecg(duration_s, rng, ectopic=ectopic, return_ectopic=True)
        m = motion_synth(duration_s, rng)
    else:
        rec = mit_records[int(rng.integers(0, len(mit_records)))]
        clean, r_idx = load_mitbih_segment(rec, duration_s, rng)
        m = motion_from_em(duration_s, rng, em)
    n = len(clean)
    art = artifact_from_motion(m, rng, rho, nl_frac)
    alpha = np.sqrt(np.mean(clean ** 2) / (np.mean(art ** 2) * 10 ** (snr_db / 10)))
    t = np.arange(n) / FS
    wander = 0.05 * np.sin(2 * np.pi * rng.uniform(0.2, 0.4) * t + rng.uniform(0, 6.28))   # dérive de ligne de base
    inst = 0.01 * rng.standard_normal(n)                                                  # bruit instrumental
    return {
        "clean": clean,
        "noisy": clean + wander + alpha * art + inst,
        "ref": m + 0.05 * rng.standard_normal(n),     # mesure IMU (légèrement bruitée)
        "r_idx": r_idx,
        "ect_idx": ect_idx,
        "snr_db": snr_db,
        "rho": rho,
    }
