#!/usr/bin/env python3
"""Calculs du projet Smart Vest : bilan énergétique, charge, thermique, antenne, liaison, SAR, débit.

Tous les courants sont des valeurs INDICATIVES à confirmer dans les datasheets (ligne « source »).
Le script lit resultats/axe2_results.json (produit par run_axe2.py) pour connaître la part de temps
pendant laquelle l'auto-encodeur est actif dans la solution hybride.

Sorties dans resultats/ : bilan.json, tab_bilan.tex, tab_config.tex, macros_bilan.tex.
Usage : python calculs.py
"""
import json
import math
import os

OUT = "resultats"
os.makedirs(OUT, exist_ok=True)


def fr(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",")


# ---------------------------------------------------------------------------
# 1. Hypothèses du bilan énergétique (courants côté batterie, en mA)
# ---------------------------------------------------------------------------
SENSORS = {                                   # capteurs allumés en continu pendant la séance
    "MAX30003 (ECG, 256 Hz)": 0.10,
    "ICM-42688-P (6 axes, 100 Hz, bas bruit)": 0.90,
    "ADXL375 (±200 g, 400 Hz)": 0.15,
    "TMP117 (1 Hz)": 0.004,
    "Chaîne de respiration (pont pulsé + ampli)": 0.10,
}
I_MCU_SLEEP = 0.005          # nRF5340 en veille avec RTC et RAM conservée
I_MCU_ACTIVE = 4.0           # cœur applicatif actif à 128 MHz
I_RADIO = 6.0                # courant supplémentaire pendant une activité radio (RX/TX à 0 dBm)
D_RADIO = 0.04               # part du temps radio active (synchronisation PAwR : ~1,2 ms toutes les 30 ms)
I_DEEP_SLEEP = 0.003         # veille profonde hors séance (System OFF + PMIC + fuites)

CPU_DUTY = {                 # part du temps CPU actif, hors auto-encodeur
    "Service des interruptions et FIFO capteurs": 0.020,
    "Passe-bande et NLMS": 0.001,
    "Détection d'impact": 0.002,
    "Pics R et indicateurs": 0.003,
}
T_AE_MS = 7.5                # durée d'une inférence de l'auto-encodeur (estimation, à mesurer sur carte)
AE_RATE = 2.0                # inférences par seconde (fenêtre de 1 s, recouvrement de 50 %)

CAP_NOMINAL = 150.0          # mAh, batterie Li-Po retenue
DEPTH, COLD, AGING = 0.85, 0.85, 0.80     # profondeur de décharge utile, perte à froid, vieillissement
V_BAT, V_CHARGE_IN = 3.7, 5.0
SESSION_H, MARGIN = 8.0, 0.30


def i_mode_b(f_ae):
    """Courant du mode « acquisition + inférence » (sans radio) selon la part f_ae de temps d'AE actif."""
    cpu = sum(CPU_DUTY.values()) + f_ae * AE_RATE * T_AE_MS / 1000.0
    return sum(SENSORS.values()) + I_MCU_SLEEP + I_MCU_ACTIVE * cpu


def i_avg(f_ae):
    """Courant moyen en séance, radio en rafale comprise."""
    return i_mode_b(f_ae) + D_RADIO * I_RADIO


f_hyb = 0.5
path = os.path.join(OUT, "axe2_results.json")
if os.path.exists(path):
    f_hyb = json.load(open(path))["hybrid"]["ae_active_fraction"]
else:
    print("Attention : axe2_results.json absent, part d'AE hybride fixée à 50 %.")

# Le garde-fou compare les sorties du NLMS et de l'AE : l'AE tourne donc en permanence (retenu ici).
K_RET = "NLMS + AE permanent (garde-fou)"
configs = {"NLMS seul": 0.0, "NLMS + AE 50 % du temps (hypothèse)": 0.5, K_RET: 1.0}
I_cfg = {k: i_avg(v) for k, v in configs.items()}
I_B_h, I_C_h = i_mode_b(1.0), i_mode_b(1.0) + I_RADIO
I_MOY = I_cfg[K_RET]

# ---------------------------------------------------------------------------
# 2. Capacité, autonomie, usage quotidien
# ---------------------------------------------------------------------------
cap_min = I_MOY * SESSION_H * (1 + MARGIN)
cap_usable_nom = CAP_NOMINAL * DEPTH
cap_usable_worst = CAP_NOMINAL * DEPTH * COLD * AGING
aut_nom, aut_worst = cap_usable_nom / I_MOY, cap_usable_worst / I_MOY
day_mAh = 4.0 * I_MOY + 20.0 * I_DEEP_SLEEP            # 2 séances de 2 h + veille profonde
days_between_charge = cap_usable_worst / day_mAh

# ---------------------------------------------------------------------------
# 3. Charge et thermique
# ---------------------------------------------------------------------------
I_CHG = 0.5 * CAP_NOMINAL / 1000.0                     # A, charge à 0,5 C
t_chg = 1.1 * CAP_NOMINAL / (I_CHG * 1000.0)           # h (CC/CV, facteur 1,1)
p_chg_linear = (V_CHARGE_IN - V_BAT) * I_CHG           # W dissipés si chargeur linéaire
H_CONV, A_POD = 10.0, 0.004                            # W/m²/K, m² (surface d'échange du pod)
dT_run = (I_MOY / 1000.0 * V_BAT) / (H_CONV * A_POD)
dT_chg = p_chg_linear / (H_CONV * A_POD)

# ---------------------------------------------------------------------------
# 4. Vérifications des sections 3 et 5 (débit, patch, liaison, SAR)
# ---------------------------------------------------------------------------
flux = {"ECG": 256 * 1 * 3, "IMU": 100 * 6 * 2, "ADXL375": 400 * 3 * 2, "Respiration": 25 * 2, "Température": 1 * 2}
debit = sum(flux.values())

c, f, er, h = 3e8, 2.45e9, 1.3, 3e-3
W = c / (2 * f) * math.sqrt(2 / (er + 1))
eeff = lambda e, w, hh: (e + 1) / 2 + (e - 1) / 2 * (1 + 12 * hh / w) ** -0.5
ee = eeff(er, W, h)
dL = 0.412 * h * ((ee + 0.3) * (W / h + 0.264)) / ((ee - 0.258) * (W / h + 0.8))
L = c / (2 * f * math.sqrt(ee)) - 2 * dL
bw = lambda hh: 3.77 * (er - 1) / er ** 2 * (W / L) * (hh / (c / f))
desacc = {d: f / 1e6 * (math.sqrt(ee / eeff(er + d, W, h)) - 1) for d in (0.05, 0.10, 0.20)}   # MHz
fspl = 20 * math.log10(50) + 20 * math.log10(2450) - 27.55
prx = 0 - 3 + 2 - fspl - 10
sar_bound = 1e-3 / 0.010

# ---------------------------------------------------------------------------
# 5. Sorties
# ---------------------------------------------------------------------------
print(f"Part d'AE du critère « énergie IMU » : {100 * f_hyb:.0f} % (le critère se réduit à l'AE seul)")
print(f"Mode B (acq.+inférence) : {I_B_h:.3f} mA | Mode C (radio) : {I_C_h:.3f} mA | I_moy séance : {I_MOY:.3f} mA")
for k, v in I_cfg.items():
    print(f"  {k:26s} : {v:.3f} mA")
print(f"Capacité mini 8 h (+30 %) : {cap_min:.1f} mAh | utile nominale {cap_usable_nom:.0f} mAh, pire cas {cap_usable_worst:.0f} mAh")
print(f"Autonomie : nominale {aut_nom:.0f} h, pire cas {aut_worst:.0f} h | recharge tous les {days_between_charge:.0f} jours (2 séances de 2 h/jour)")
print(f"Charge 0,5C : {I_CHG * 1000:.0f} mA, {t_chg:.1f} h, dissipation linéaire {p_chg_linear * 1000:.0f} mW (dT {dT_chg:.1f} K) | échauffement en séance : {dT_run:.2f} K")
print(f"Débit brut : {debit} octets/s = {debit * 8 / 1000:.1f} kbit/s")
print(f"Patch : W={W * 1e3:.1f} mm, eeff={ee:.3f}, dL={dL * 1e3:.2f} mm, L={L * 1e3:.1f} mm, BW(3 mm)={100 * bw(3e-3):.2f} %, BW(4,5 mm)={100 * bw(4.5e-3):.2f} %")
print("Désaccord (MHz) :", {k: round(v) for k, v in desacc.items()})
print(f"Liaison 50 m : FSPL {fspl:.1f} dB, Prx {prx:.1f} dBm, marge {prx + 95:.1f} dB | SAR borne sup. {sar_bound:.2f} W/kg")

json.dump({
    "courants_mA": {"mode_B": I_B_h, "mode_C": I_C_h, "moyen_seance": I_MOY, "configs": I_cfg, "veille_profonde": I_DEEP_SLEEP},
    "part_AE_hybride": f_hyb,
    "capacite_mAh": {"min_8h": cap_min, "utile_nominale": cap_usable_nom, "utile_pire_cas": cap_usable_worst},
    "autonomie_h": {"nominale": aut_nom, "pire_cas": aut_worst, "jours_entre_charges": days_between_charge},
    "charge": {"courant_mA": I_CHG * 1000, "duree_h": t_chg, "dissipation_mW": p_chg_linear * 1000, "dT_K": dT_chg},
    "thermique_seance_K": dT_run,
    "debit_octets_s": debit,
    "patch_mm": {"W": W * 1e3, "L": L * 1e3, "eeff": ee, "BW_3mm_pct": 100 * bw(3e-3), "BW_4_5mm_pct": 100 * bw(4.5e-3)},
    "desaccord_MHz": desacc,
    "liaison_50m": {"FSPL_dB": fspl, "Prx_dBm": prx, "marge_dB": prx + 95, "SAR_borne_W_kg": sar_bound},
}, open(os.path.join(OUT, "bilan.json"), "w"), indent=2)

# Tableau 1 : matrice de consommation dynamique
t1 = ["\\begin{tabular}{@{}lccc@{}}", "\\toprule",
      "\\textbf{Mode} & \\textbf{Courant (mA)} & \\textbf{Part du temps} & \\textbf{Contribution (mA)} \\\\", "\\midrule",
      f"Veille profonde (hors séance) & {fr(I_DEEP_SLEEP, 3)} & --- & --- \\\\",
      f"Acquisition et inférence & {fr(I_B_h, 2)} & {fr(100 * (1 - D_RADIO), 0)}\\,\\% & {fr(I_B_h * (1 - D_RADIO), 2)} \\\\",
      f"Transmission RF en rafale & {fr(I_C_h, 2)} & {fr(100 * D_RADIO, 0)}\\,\\% & {fr(I_C_h * D_RADIO, 2)} \\\\",
      "\\midrule", f"\\textbf{{Courant moyen en séance}} & & & \\textbf{{{fr(I_MOY, 2)}}} \\\\", "\\bottomrule", "\\end{tabular}"]
open(os.path.join(OUT, "tab_bilan.tex"), "w", encoding="utf-8").write("\n".join(t1) + "\n")

# Tableau 2 : comparaison des configurations de traitement
t2 = ["\\begin{tabular}{@{}lccc@{}}", "\\toprule",
      "\\textbf{Configuration} & \\textbf{I moyen (mA)} & \\textbf{Autonomie nominale (h)} & \\textbf{Pire cas (h)} \\\\", "\\midrule"]
for k, v in I_cfg.items():
    t2.append(f"{k.replace(chr(37), chr(92) + chr(37))} & {fr(v, 2)} & {fr(cap_usable_nom / v, 0)} & {fr(cap_usable_worst / v, 0)} \\\\")
t2 += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(OUT, "tab_config.tex"), "w", encoding="utf-8").write("\n".join(t2) + "\n")

save_vs_ae = 100 * (I_cfg[K_RET] - I_cfg["NLMS + AE 50 % du temps (hypothèse)"]) / I_cfg[K_RET]
cost_vs_nlms = 100 * (I_cfg[K_RET] - I_cfg["NLMS seul"]) / I_cfg["NLMS seul"]
sens_share = 100 * SENSORS["ICM-42688-P (6 axes, 100 Hz, bas bruit)"] / I_MOY
sensors_share = 100 * sum(SENSORS.values()) / I_MOY
macros = {
    "IMoy": fr(I_MOY, 2), "IModeB": fr(I_B_h, 2), "IModeC": fr(I_C_h, 2),
    "capMinHuit": fr(cap_min, 0), "capUtileNom": fr(cap_usable_nom, 0), "capUtilePire": fr(cap_usable_worst, 0),
    "autoNom": fr(aut_nom, 0), "autoPire": fr(aut_worst, 0), "joursCharge": fr(days_between_charge, 0),
    "chgCourant": fr(I_CHG * 1000, 0), "chgDuree": fr(t_chg, 1), "chgPuissance": fr(p_chg_linear * 1000, 0),
    "chgDT": fr(dT_chg, 1), "runDT": fr(dT_run, 2),
    "gainHybVsAE": fr(save_vs_ae, 1), "surcoutAEvsNLMS": fr(cost_vs_nlms, 1),
    "partIMU": fr(sens_share, 0), "partCapteurs": fr(sensors_share, 0), "partAEhyb": fr(100 * f_hyb, 0), "IModeBsans": fr(i_mode_b(0.0), 2),
}
with open(os.path.join(OUT, "macros_bilan.tex"), "w", encoding="utf-8") as fh:
    for k, v in macros.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print("Écrit :", ", ".join(sorted(os.listdir(OUT))))
