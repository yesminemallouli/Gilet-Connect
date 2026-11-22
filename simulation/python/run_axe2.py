#!/usr/bin/env python3
"""Axe 2 : débruitage de l'ECG sous artefacts de mouvement.

Compare, à SNR d'entrée variable :
  - le passe-bande seul (0,5-40 Hz),
  - le filtre adaptatif NLMS (référence IMU),
  - l'auto-encodeur 1D en flottant (FP32) puis quantifié INT8,
  - la solution hybride (NLMS en continu, auto-encodeur seulement si l'énergie de l'IMU dépasse un seuil).

Sorties dans le dossier resultats/ : figures PNG, axe2_results.json, macros_axe2.tex,
tab_axe2.tex, ae_int8.tflite et ae_int8_model.h.

Usage :
    python run_axe2.py                       # données synthétiques (hors ligne)
    python run_axe2.py --source mitbih       # ECG et bruit réels (PhysioNet, accès internet requis)
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

import ecg_data as D
import filters as F

FS = D.FS
SOS = F.bandpass_sos()
SNR_LIST = [-3, 0, 3, 6, 9, 12, 15]
TOL = int(0.05 * FS)           # tolérance de détection des pics R : 50 ms
BLOCK = 256                    # décision hybride par bloc de 1 s

MIT_TRAIN = ["100", "101", "103", "105", "106", "108"]
MIT_VAL = ["109", "111"]
MIT_TEST = ["112", "113", "114", "115", "116", "117"]


def fr(x, nd=1):
    """Nombre au format français pour LaTeX (virgule décimale)."""
    s = f"{x:.{nd}f}".replace(".", ",")
    return "$-$" + s[1:] if s.startswith("-") else s


def bp(x):
    return signal.sosfilt(SOS, x)


# ----------------------------------------------------------------------------
# Jeux de données
# ----------------------------------------------------------------------------
class Factory:
    def __init__(self, source, rng):
        self.source, self.rng = source, rng
        self.em = None
        if source == "mitbih":
            import wfdb
            self.em = wfdb.rdrecord("em", pn_dir="nstdb", channels=[0]).p_signal[:, 0]

    def make(self, dur, snr, rho, split, ectopic=0.0):
        mit = {"train": MIT_TRAIN, "val": MIT_VAL, "test": MIT_TEST}[split]
        return D.make_record(dur, snr, self.rng, rho=rho, source=self.source, mit_records=mit, em=self.em, ectopic=ectopic)


def block_energy(ref_bp):
    nb = len(ref_bp) // BLOCK
    return np.mean(ref_bp[:nb * BLOCK].reshape(nb, BLOCK) ** 2, axis=1)


def apply_hybrid(nlms_out, ae_out, energy, thr):
    out = nlms_out.copy()
    for b, e in enumerate(energy):
        if e > thr:
            out[b * BLOCK:(b + 1) * BLOCK] = ae_out[b * BLOCK:(b + 1) * BLOCK]
    return out


def apply_guard(nlms_out, ae_out, ratio, floor=0.05):
    """Garde-fou : par bloc de 1 s, on revient à la sortie NLMS si elle contient un pic bien plus grand que
    celui de l'auto-encodeur (structure effacée par l'AE). Retourne (sortie, part de blocs en repli)."""
    out, nb, fb = ae_out.copy(), len(ae_out) // BLOCK, 0
    for b in range(nb):
        sl = slice(b * BLOCK, (b + 1) * BLOCK)
        if np.max(np.abs(nlms_out[sl])) > ratio * max(np.max(np.abs(ae_out[sl])), floor):
            out[sl] = nlms_out[sl]
            fb += 1
    return out, fb / max(1, nb)


def process(rec, nlms_cfg, den_f, den_q):
    """Sorties de toutes les méthodes pour un enregistrement."""
    d, ref, c = bp(rec["noisy"]), bp(rec["ref"]), bp(rec["clean"])
    return {"clean": c, "bp": d, "nlms": F.nlms(ref, d, *nlms_cfg),
            "ae_f": den_f.denoise(d), "ae_q": den_q.denoise(d), "energy": block_energy(ref)}


def evaluate(outs, recs, methods):
    """SNR moyen par enregistrement, sensibilité, précision positive et biais d'amplitude R par méthode."""
    res = {}
    for m in methods:
        snrs, tp, fp, fn, bias = [], 0, 0, 0, []
        for o, r in zip(outs, recs):
            est = o[m]
            snrs.append(F.snr_db(o["clean"], est))
            ref_idx = r["r_idx"][r["r_idx"] > FS]
            det = F.detect_r(est)
            det = det[det > FS]
            a, b, c = F.match_peaks(det, ref_idx, TOL)
            tp, fp, fn = tp + a, fp + b, fn + c
            bias.append(F.r_amplitude_bias(o["clean"], est, r["r_idx"]))
        res[m] = {"snr_mean": float(np.mean(snrs)), "snr_std": float(np.std(snrs)),
                  "se": 100.0 * tp / max(1, tp + fn), "pp": 100.0 * tp / max(1, tp + fp),
                  "bias": float(np.nanmedian(bias))}
    return res


# ----------------------------------------------------------------------------
# Programme principal
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["synthetic", "mitbih"], default="synthetic")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-train", type=int, default=60, help="enregistrements d'entraînement (60 s)")
    ap.add_argument("--n-test", type=int, default=20, help="enregistrements de test par SNR (30 s)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--out", default="resultats")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()

    import ae as A                                         # TensorFlow importé ici (chargement lent)
    import tensorflow as tf
    tf.keras.utils.set_random_seed(args.seed)          # reproductibilité (graines NumPy, Python, TensorFlow)
    tf.config.experimental.enable_op_determinism()
    rng = np.random.default_rng(args.seed)
    fac = Factory(args.source, rng)
    log = lambda *a: print(f"[{time.time() - t_start:6.0f} s]", *a, flush=True)

    # --- 1. Réglage du NLMS sur l'ensemble de validation -------------------------------------
    log("Réglage du NLMS (N, mu) sur la validation")
    val = [fac.make(30, float(rng.choice([0, 6, 12])), 0.4, "val") for _ in range(8)]
    val_bp = [(bp(r["noisy"]), bp(r["ref"]), bp(r["clean"])) for r in val]
    grid, best = {}, (None, -1e9)
    for n_taps in (16, 32, 64, 128):
        for mu in (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0):
            s = np.mean([F.snr_db(c, F.nlms(rf, d, n_taps, mu)) for d, rf, c in val_bp])
            grid[f"{n_taps}_{mu}"] = float(s)
            if s > best[1]:
                best = ((n_taps, mu), s)
    nlms_cfg = best[0]
    log(f"NLMS retenu : N={nlms_cfg[0]}, mu={nlms_cfg[1]} (SNR validation {best[1]:.2f} dB)")

    # --- 2. Entraînement de l'auto-encodeur ---------------------------------------------------
    log("Génération des données d'entraînement")
    xs, ys = [], []
    for _ in range(args.n_train + 10):
        r = fac.make(60, float(rng.uniform(-3, 15)), float(rng.uniform(0, 1)), "train")
        w_x, _ = A.make_windows(bp(r["noisy"]), stride=64)
        w_y, _ = A.make_windows(bp(r["clean"]), stride=64)
        xs.append(w_x), ys.append(w_y)
    n_val_rec = 10
    x_tr, y_tr = np.concatenate(xs[:-n_val_rec]), np.concatenate(ys[:-n_val_rec])
    x_va, y_va = np.concatenate(xs[-n_val_rec:]), np.concatenate(ys[-n_val_rec:])
    log(f"Fenêtres : {len(x_tr)} d'entraînement, {len(x_va)} de validation")
    model = A.build_model()
    cost = A.model_cost(model)
    hist = A.train(model, x_tr, y_tr, x_va, y_va, epochs=args.epochs)
    log(f"Entraînement terminé : {len(hist.history['loss'])} époques, perte val {min(hist.history['val_loss']):.5f}")

    tfl = A.to_tflite_int8(model, x_tr[np.random.default_rng(0).permutation(len(x_tr))[:300]])
    open(os.path.join(args.out, "ae_int8.tflite"), "wb").write(tfl)
    A.export_c_header(tfl, os.path.join(args.out, "ae_int8_model.h"))
    cost["tflite_bytes"] = len(tfl)
    log(f"Modèle INT8 : {len(tfl)} octets, {cost['params']} paramètres, {cost['macs']} MAC/fenêtre")
    den_f, den_q = A.FloatDenoiser(model), A.Int8Denoiser(tfl)

    # --- 3. Seuil de la solution hybride (validation) ----------------------------------------
    log("Choix du seuil hybride")
    val_outs = [process(r, nlms_cfg, den_f, den_q) for r in val]
    all_e = np.concatenate([o["energy"] for o in val_outs])
    best_h = (None, -1e9, None)
    for q in np.linspace(0, 1, 11):
        thr = np.quantile(all_e, q) if q < 1 else np.inf
        num = den = 0.0
        for o in val_outs:
            h = apply_hybrid(o["nlms"], o["ae_q"], o["energy"], thr)
            num += np.sum(o["clean"][FS:] ** 2)
            den += np.sum((o["clean"][FS:] - h[FS:]) ** 2)
        s = 10 * np.log10(num / den)
        if s > best_h[1] + 0.02:                           # à performance égale on préfère le moins d'AE
            best_h = (q, s, thr)
    q_h, thr_h = best_h[0], best_h[2]
    log(f"Seuil hybride : quantile {q_h:.1f} (énergie IMU > {thr_h:.3g})")

    log("Réglage du garde-fou (validation avec battements ectopiques)")
    val_o = [fac.make(30, 6.0, 0.4, "val", ectopic=0.2) for _ in range(8)]
    val_o_outs = [process(rc, nlms_cfg, den_f, den_q) for rc in val_o]
    best_g = (None, -1e9)
    for ratio in (1.2, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 1e9):
        num = den = 0.0
        for o in val_outs + val_o_outs:
            gout, _ = apply_guard(o["nlms"], o["ae_q"], ratio)
            num += np.sum(o["clean"][FS:] ** 2)
            den += np.sum((o["clean"][FS:] - gout[FS:]) ** 2)
        s = 10 * np.log10(num / den)
        if s > best_g[1]:
            best_g = (ratio, s)
    ratio_g = best_g[0]
    log(f"Garde-fou : rapport de pics {ratio_g:g} (SNR validation {best_g[1]:.2f} dB)")

    # --- 4. Évaluation sur le jeu de test ------------------------------------------------------
    log("Évaluation sur le jeu de test")
    methods = ["bp", "nlms", "ae_f", "ae_q", "hyb", "grd"]
    results, ae_fracs, example, fb_in = {}, [], None, []
    for snr in SNR_LIST:
        recs = [fac.make(30, float(snr), 0.4, "test") for _ in range(args.n_test)]
        outs = [process(r, nlms_cfg, den_f, den_q) for r in recs]
        for o in outs:
            o["hyb"] = apply_hybrid(o["nlms"], o["ae_q"], o["energy"], thr_h)
            ae_fracs.append(float(np.mean(o["energy"] > thr_h)))
            o["grd"], fb = apply_guard(o["nlms"], o["ae_q"], ratio_g)
            fb_in.append(fb)
        results[snr] = evaluate(outs, recs, methods)
        if snr == 0:
            example = (recs[0], outs[0])
        log(f"  SNR {snr:+3d} dB : " + ", ".join(f"{m}={results[snr][m]['snr_mean']:.1f}" for m in methods))
    ae_active = float(np.mean(ae_fracs))

    # --- 5. Sensibilité à la part d'artefact non corrélée à l'IMU --------------------------
    log("Sensibilité à rho")
    sens = {}
    for rho in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        recs = [fac.make(30, 6.0, rho, "test") for _ in range(8)]
        outs = [process(r, nlms_cfg, den_f, den_q) for r in recs]
        sens[rho] = {m: float(np.mean([F.snr_db(o["clean"], o[m]) for o in outs])) for m in ("bp", "nlms", "ae_q")}
        log(f"  rho={rho:.1f} : " + ", ".join(f"{m}={v:.1f}" for m, v in sens[rho].items()))

    # --- 5b. Test hors distribution : battements ectopiques (absents de l'apprentissage) -----------
    log("Test hors distribution (battements ectopiques)")
    recs_o = [fac.make(30, 6.0, 0.4, "test", ectopic=0.2) for _ in range(args.n_test)]
    outs_o = [process(r, nlms_cfg, den_f, den_q) for r in recs_o]
    fb_ood = []
    for o in outs_o:
        o["grd"], fb = apply_guard(o["nlms"], o["ae_q"], ratio_g)
        fb_ood.append(fb)
    ood = evaluate(outs_o, recs_o, ["bp", "nlms", "ae_q", "grd"])
    for m in ("bp", "nlms", "ae_q", "grd"):
        seg_c, seg_e, bias_e = [], [], []
        for o, rc in zip(outs_o, recs_o):
            ks = [int(k) for k in rc["ect_idx"] if FS < k < len(o["clean"]) - FS]
            for k in ks:
                lo, hi = k - int(0.15 * FS), min(len(o["clean"]), k + int(0.25 * FS))
                seg_c.append(o["clean"][lo:hi]), seg_e.append(o[m][lo:hi])
            if ks:
                bias_e.append(F.r_amplitude_bias(o["clean"], o[m], np.array(ks)))
        c_all, e_all = np.concatenate(seg_c), np.concatenate(seg_e)
        ood[m]["snr_ect"] = float(10 * np.log10(np.sum(c_all ** 2) / np.sum((c_all - e_all) ** 2)))
        ood[m]["bias_ect"] = float(np.nanmedian(bias_e))
        log(f"  {m:5s}: SNR global {ood[m]['snr_mean']:.1f} dB, SNR battements ectopiques {ood[m]['snr_ect']:.1f} dB, "
            f"biais R ectopique {ood[m]['bias_ect']:.1f} %, Se {ood[m]['se']:.1f} %")
    ex_o = None
    for o, rc in zip(outs_o, recs_o):
        ks = [int(k) for k in rc["ect_idx"] if 2 * FS < k < len(o["clean"]) - 2 * FS]
        if ks:
            ex_o = (o, ks[0])
            break

    # --- 6. Figures ----------------------------------------------------------------------------
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
    labels = {"bp": "Passe-bande seul", "nlms": f"NLMS (N={nlms_cfg[0]}, μ={nlms_cfg[1]:g})",
              "ae_f": "Auto-encodeur FP32", "ae_q": "Auto-encodeur INT8", "hyb": "Hybride (énergie IMU)",
              "grd": "Hybride garde-fou"}
    styles = {"bp": ("gray", "o", "--"), "nlms": ("tab:blue", "s", "-"), "ae_f": ("tab:green", "^", ":"),
              "ae_q": ("tab:red", "v", "-"), "hyb": ("black", "D", "-"), "grd": ("tab:orange", "P", "-")}

    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    for m in methods:
        c, mk, ls = styles[m]
        ax.plot(SNR_LIST, [results[s][m]["snr_mean"] for s in SNR_LIST], color=c, marker=mk, ls=ls, ms=4, label=labels[m])
    ax.plot(SNR_LIST, SNR_LIST, color="lightgray", lw=1, label="SNR d'entrée")
    ax.set_xlabel("SNR d'entrée (dB)"), ax.set_ylabel("SNR de sortie (dB)")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout(), fig.savefig(os.path.join(args.out, "fig_snr.png"), dpi=200), plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    rhos = sorted(sens)
    for m in ("bp", "nlms", "ae_q"):
        c, mk, ls = styles[m]
        ax.plot(rhos, [sens[r][m] for r in rhos], color=c, marker=mk, ls=ls, ms=4, label=labels[m])
    ax.set_xlabel("Part d'artefact non corrélée à l'IMU (ρ)"), ax.set_ylabel("SNR de sortie à 6 dB d'entrée (dB)")
    ax.legend(fontsize=7)
    fig.tight_layout(), fig.savefig(os.path.join(args.out, "fig_sensibilite.png"), dpi=200), plt.close(fig)

    rec, o = example
    t0, t1 = 10 * FS, 15 * FS
    t = np.arange(t0, t1) / FS
    fig, axs = plt.subplots(4, 1, figsize=(7.2, 4.6), sharex=True)
    for ax, (key, title, col) in zip(axs, [("clean", "ECG propre (référence, filtré)", "k"),
                                           ("bp", "ECG bruité (passe-bande seul), SNR d'entrée 0 dB", "gray"),
                                           ("nlms", "Sortie NLMS", "tab:blue"),
                                           ("ae_q", "Sortie auto-encodeur INT8", "tab:red")]):
        ax.plot(t, o[key][t0:t1], color=col, lw=0.8)
        ax.set_ylabel("mV"), ax.set_title(title, fontsize=8, loc="left", pad=2)
    axs[-1].set_xlabel("Temps (s)")
    fig.tight_layout(), fig.savefig(os.path.join(args.out, "fig_exemple.png"), dpi=200), plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    mus = sorted({float(k.split("_")[1]) for k in grid})
    for n_taps in (16, 32, 64, 128):
        ax.plot(mus, [grid[f"{n_taps}_{m}"] for m in mus], marker="o", ms=3, label=f"N = {n_taps}")
    ax.set_xscale("log"), ax.set_xlabel("Pas d'adaptation μ"), ax.set_ylabel("SNR de sortie, validation (dB)")
    ax.legend(fontsize=7)
    fig.tight_layout(), fig.savefig(os.path.join(args.out, "fig_nlms_mu.png"), dpi=200), plt.close(fig)


    if ex_o is not None:
        o, k = ex_o
        lo, hi = k - int(1.2 * FS), k + int(1.2 * FS)
        t = np.arange(lo, hi) / FS
        fig, ax = plt.subplots(figsize=(4.6, 3.3))
        ax.plot(t, o["clean"][lo:hi], color="k", lw=1.4, label="ECG propre (référence)")
        ax.plot(t, o["nlms"][lo:hi], color="tab:blue", lw=0.9, label="NLMS")
        ax.plot(t, o["ae_q"][lo:hi], color="tab:red", lw=0.9, label="Auto-encodeur INT8")
        ax.plot(t, o["grd"][lo:hi], color="tab:orange", lw=0.9, ls="--", label="Hybride garde-fou")
        ax.set_xlabel("Temps (s)"), ax.set_ylabel("mV"), ax.legend(fontsize=7)
        fig.tight_layout(), fig.savefig(os.path.join(args.out, "fig_ood.png"), dpi=200), plt.close(fig)

    # --- 7. Fichiers de résultats ------------------------------------------------------------
    source_txt = ("données synthétiques (ECG à base de gaussiennes PQRST et mouvement simulé)"
                  if args.source == "synthetic" else
                  "ECG réels MIT-BIH et bruit d'électrode réel (MIT-BIH NSTDB)")
    rows = [("bp", "Passe-bande 0,5--40\\,Hz seul"), ("nlms", f"NLMS ($N={nlms_cfg[0]}$, $\\mu={fr(nlms_cfg[1], 3).replace(',', '{,}')}$)"),
            ("ae_f", "Auto-encodeur FP32"), ("ae_q", "Auto-encodeur INT8"), ("hyb", "Hybride selon énergie IMU"),
            ("grd", "Hybride garde-fou (AE, repli NLMS)")]
    lines = ["\\begin{tabular}{@{}lcccccc@{}}", "\\toprule",
             "\\textbf{Méthode} & \\multicolumn{3}{c}{\\textbf{SNR de sortie (dB)}} & \\textbf{Se (\\%)} & \\textbf{P+ (\\%)} & \\textbf{Biais R (\\%)} \\\\",
             " & 0\\,dB & 6\\,dB & 12\\,dB & (0\\,dB) & (0\\,dB) & (0\\,dB) \\\\", "\\midrule"]
    for key, name in rows:
        r0, r6, r12 = results[0][key], results[6][key], results[12][key]
        lines.append(f"{name} & {fr(r0['snr_mean'])} & {fr(r6['snr_mean'])} & {fr(r12['snr_mean'])} & "
                     f"{fr(r0['se'])} & {fr(r0['pp'])} & {fr(r0['bias'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(args.out, "tab_axe2.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")

    names = {"bp": "Passe-bande seul", "nlms": "NLMS", "ae_q": "Auto-encodeur INT8", "grd": "Hybride garde-fou"}
    t_ood = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule",
             "\\textbf{Méthode} & \\textbf{SNR global (dB)} & \\textbf{SNR ectopiques (dB)} & \\textbf{Biais R ectopique (\\%)} & \\textbf{Se (\\%)} \\\\",
             "\\midrule"]
    for m in ("bp", "nlms", "ae_q", "grd"):
        t_ood.append(f"{names[m]} & {fr(ood[m]['snr_mean'])} & {fr(ood[m]['snr_ect'])} & {fr(ood[m]['bias_ect'])} & {fr(ood[m]['se'])} \\\\")
    t_ood += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(args.out, "tab_ood.tex"), "w", encoding="utf-8").write("\n".join(t_ood) + "\n")
    g = lambda m, s: results[s][m]["snr_mean"]
    cross = None                                           # rho au-delà duquel l'AE dépasse le NLMS
    for r in rhos:
        if sens[r]["ae_q"] > sens[r]["nlms"]:
            cross = r
            break
    mac = {
        "axeSource": source_txt,
        "nlmsN": str(nlms_cfg[0]), "nlmsMu": fr(nlms_cfg[1], 3),
        "aeParams": f"{cost['params']:,}".replace(",", "\\,"),
        "aeMACs": fr(cost["macs"] / 1e6, 2), "aeTflite": fr(cost["tflite_bytes"] / 1024, 1),
        "aePeak": fr(cost["peak_act_bytes"] / 1024, 1),
        "gainNLMSsix": fr(g("nlms", 6) - g("bp", 6)), "gainAEsix": fr(g("ae_q", 6) - g("bp", 6)),
        "gainHybsix": fr(g("hyb", 6) - g("bp", 6)),
        "pertequant": fr(g("ae_f", 6) - g("ae_q", 6), 2),
        "tauxAEhyb": fr(100 * ae_active, 0),
        "snrNLMSzero": fr(g("nlms", 0)), "snrAEzero": fr(g("ae_q", 0)), "snrBPzero": fr(g("bp", 0)),
        "snrHybzero": fr(g("hyb", 0)),
        "biaisAE": fr(results[0]["ae_q"]["bias"]), "biaisNLMS": fr(results[0]["nlms"]["bias"]),
        "seAE": fr(results[0]["ae_q"]["se"]), "seNLMS": fr(results[0]["nlms"]["se"]),
        "seBP": fr(results[0]["bp"]["se"]),
        "rhoCroisement": fr(cross, 1) if cross is not None else "1,0",
        "seAEmtrois": fr(results[-3]["ae_q"]["se"]), "seNLMSmtrois": fr(results[-3]["nlms"]["se"]),
        "biaisAEmtrois": fr(results[-3]["ae_q"]["bias"]),
        "ppAEzero": fr(results[0]["ae_q"]["pp"]), "ppNLMSzero": fr(results[0]["nlms"]["pp"]),
        "oodSnrNLMS": fr(ood["nlms"]["snr_mean"]), "oodSnrAE": fr(ood["ae_q"]["snr_mean"]),
        "oodSnrEctNLMS": fr(ood["nlms"]["snr_ect"]), "oodSnrEctAE": fr(ood["ae_q"]["snr_ect"]),
        "oodBiasEctNLMS": fr(ood["nlms"]["bias_ect"]), "oodBiasEctAE": fr(ood["ae_q"]["bias_ect"]),
        "oodSeNLMS": fr(ood["nlms"]["se"]), "oodSeAE": fr(ood["ae_q"]["se"]),
        "gainAEzero": fr(g("ae_q", 0) - g("bp", 0)), "gainNLMSzero": fr(g("nlms", 0) - g("bp", 0)),
        "gainGrdzero": fr(g("grd", 0) - g("bp", 0)), "gainGrdsix": fr(g("grd", 6) - g("bp", 6)),
        "grdRatio": fr(ratio_g, 1), "grdFallbackIn": fr(100 * float(np.mean(fb_in)), 0),
        "grdFallbackOOD": fr(100 * float(np.mean(fb_ood)), 0),
        "grdSnrSix": fr(g("grd", 6)), "grdSnrZero": fr(g("grd", 0)), "grdSeZero": fr(results[0]["grd"]["se"]),
        "oodSnrGrd": fr(ood["grd"]["snr_mean"]), "oodSnrEctGrd": fr(ood["grd"]["snr_ect"]),
        "oodBiasEctGrd": fr(ood["grd"]["bias_ect"]), "oodSeGrd": fr(ood["grd"]["se"]),
    }
    with open(os.path.join(args.out, "macros_axe2.tex"), "w", encoding="utf-8") as f:
        for k, v in mac.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

    dump = {"source": args.source, "seed": args.seed, "nlms": {"N": nlms_cfg[0], "mu": nlms_cfg[1]},
            "ae": cost, "hybrid": {"quantile": q_h, "threshold": float(thr_h), "ae_active_fraction": ae_active},
            "guard": {"ratio": ratio_g, "fallback_in": float(np.mean(fb_in)), "fallback_ood": float(np.mean(fb_ood))},
            "results": {str(s): results[s] for s in SNR_LIST},
            "sensibilite_rho": {str(r): sens[r] for r in sens}, "hors_distribution": ood, "nlms_grid": grid,
            "n_test_records_per_snr": args.n_test, "duration_s": time.time() - t_start}
    json.dump(dump, open(os.path.join(args.out, "axe2_results.json"), "w"), indent=2)
    log("Terminé. Fichiers écrits dans", args.out)


if __name__ == "__main__":
    main()
