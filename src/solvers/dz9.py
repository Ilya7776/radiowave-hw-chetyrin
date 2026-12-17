# -*- coding: utf-8 -*-
"""ДЗ-9. Шум, добротность G/T, бюджет C/N0, деполяризация и обнаружение несущей.

Источники формул:
- Rec. ITU-R P.618-14, разд. 3, ф. (69), (70) (шумовая температура неба T_sky);
  разд. 4.1, шаги 1-8, ф. (71)-(78) (XPD в дожде и с учётом льда);
- Rec. ITU-R P.676-13, Приложение 1 (удельное затухание в газах, профиль и
  интегрирование - как в ДЗ-7, src/solvers/dz7.py); разд. 2.2.1 (R_З = 6371 км);
- Rec. ITU-R P.372-13, разд. 2 ф. (5) (коэффициент шума системы), разд. 5 ф. (13)
  + табл. 1 (техногенный шум), разд. 6 ф. (14) (галактический шум);
- геометрия трассы, шумовая цепочка «антенна-фидер-приёмник», бюджет линии и
  обнаружение несущей - формулы из условия ДЗ-9. Порог gamma = sqrt(2 ln(1/P_лт));
  функция Маркума Q_1(sqrt z, gamma) - это хвост нецентрального хи-квадрата
  с 2 степенями свободы и параметром смещения z: scipy.stats.ncx2.sf(gamma^2, 2, z).
"""
import math
import pathlib

import numpy as np
from scipy.optimize import brentq
from scipy.stats import ncx2, norm

from common import (C, R_EARTH, esat, temp_profile, press_profile,
                    vapour_profile, gamma_gas, setup_mpl)

# ---------------------------------------------------------------- константы
TMR = 275.0          # средняя температура атмосферы в (69), К (P.618-14, разд. 3)
TCMB = 2.7           # реликтовый фон, К (ф. (69))
TFEED = 290.0        # температура фидера T_ф, К (условие)
P_LT = 1.0e-3        # вероятность ложной тревоги (условие)
PD_REQ = 0.9         # требуемая вероятность обнаружения (условие)
SIGMA_P = 10.0       # разброс углов капель для p = 0.01 %, град (P.618-14, шаг 6)
P_PERCENT = 0.01     # процент времени для XPD, % (условие)
# Стандартная атмосфера для газов: T0 = 15 °C, p0 = 1013 гПа, W = 0.5 (как в ДЗ-7)
GAS_T0C, GAS_P0, GAS_W = 15.0, 1013.0, 0.5
GAS_HV, GAS_HTROP = 2.0, 11.0
# (c, d) для F_am = c - d·lg f, P.372-13, табл. 1: 0 город, 1 жилая, 2 сельская
ENV_AM = ((76.8, 27.7), (72.5, 27.7), (67.2, 27.7))


# ------------------------------------------------------------------- газы
def zenith_gas(f_ghz):
    """Зенитное затухание в газах A_z, дБ (как в ДЗ-7).

    Стандартный профиль: T0 = 15 °C, p0 = 1013 гПа, W = 0.5 ->
    e0 = 0.5·esat(15, 1013); T(h), p(h), e(h) из common.py, h_trop = 11 км,
    H_v = 2 км; интеграл gamma_gas(f, p-e, e, T) по 0..20 км, трапеции, шаг 0.1 км.
    """
    T0 = GAS_T0C + 273.15
    e0 = GAS_W * esat(GAS_T0C, GAS_P0)
    hh = np.arange(0, 200.0 + 1e-9, 1.0) / 10.0          # 0..20 км, шаг 0.1 км
    prof = np.array([
        gamma_gas(f_ghz,
                  press_profile(h, GAS_P0, T0, GAS_HTROP)
                  - vapour_profile(h, e0, GAS_HV),
                  vapour_profile(h, e0, GAS_HV),
                  temp_profile(h, T0, GAS_HTROP))
        for h in hh])
    tr = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(tr(prof, hh))


def t_sky(a_db):
    """Шумовая температура неба, К: P.618-14, ф. (69), (70), T_mr = 275 К."""
    x = 10.0 ** (-a_db / 10.0)
    return TMR * (1.0 - x) + TCMB * x


# ----------------------------------------------------------------- решение
def solve(v):
    """v: f (ГГц), el (°), D (м), hs (км), EIRP (дБВт), B (МГц), F (дБ),
    Lf (дБ), Tgr (К, шум земли), psi (°), Ar (дБ), CNreq (дБ), tau (°),
    CN0w (дБ·Гц), Tacc (с), fv (МГц), env (0 город / 1 жилая / 2 сельская)."""
    f, el = float(v["f"]), float(v["el"])
    D, hs = float(v["D"]), float(v["hs"])
    EIRP, B = float(v["EIRP"]), float(v["B"])
    F, Lf = float(v["F"]), float(v["Lf"])
    Tgr = float(v["Tgr"])                                # T_зем, К
    psi, Ar = float(v["psi"]), float(v["Ar"])
    CNreq = float(v["CNreq"])
    tau, CN0w = float(v["tau"]), float(v["CN0w"])
    Tacc = float(v["Tacc"])                              # с
    fv, env = float(v["fv"]), int(v["env"])
    thr = math.radians(el)

    # --- п. 1. Геометрия: наклонная дальность и потери в свободном пространстве
    r = math.sqrt((R_EARTH + hs) ** 2 - (R_EARTH * math.cos(thr)) ** 2) \
        - R_EARTH * math.sin(thr)                        # км
    f_mhz = f * 1000.0
    Lfs = 20.0 * math.log10(r) + 20.0 * math.log10(f_mhz) + 32.44

    # --- п. 2. Газы: зенитное затухание и пересчёт на трассу
    Az = zenith_gas(f)
    Agas = Az / math.sin(thr)

    # --- п. 3. Шум неба (ясно / дождь), P.618-14 ф. (69)-(70)
    Tsky_clear = t_sky(Agas)
    Tsky_rain = t_sky(Agas + Ar)

    # --- п. 4. Шумовая температура цепочки (L_ф в разах, T_ф = 290 К)
    Trx = TFEED * (10.0 ** (F / 10.0) - 1.0)             # T_пр
    Lfr = 10.0 ** (Lf / 10.0)                            # L_ф в разах
    Tfeed_add = TFEED * (Lfr - 1.0)
    Tsys_clear = (Tsky_clear + Tgr) + Tfeed_add + Lfr * Trx
    Tsys_rain = (Tsky_rain + Tgr) + Tfeed_add + Lfr * Trx

    # --- п. 5. Усиление антенны (eta = 0.6) и добротность G/T
    lam = C / (f * 1e9)                                  # длина волны, м
    G = 10.0 * math.log10(0.6 * (math.pi * D / lam) ** 2)
    GT_clear = G - 10.0 * math.log10(Tsys_clear)
    GT_rain = G - 10.0 * math.log10(Tsys_rain)

    # --- п. 6. Бюджет линии: C/N0 и C/N, ясная погода и дождь
    Lpol = -20.0 * math.log10(abs(math.cos(math.radians(psi))))
    Ltot_clear = Lfs + Agas + Lpol
    Ltot_rain = Lfs + Agas + Ar + Lpol
    CN0_clear = EIRP + GT_clear - Ltot_clear + 228.6
    CN0_rain = EIRP + GT_rain - Ltot_rain + 228.6
    dCN0 = CN0_clear - CN0_rain
    dT_dB = 10.0 * math.log10(Tsys_rain / Tsys_clear)
    B_dB = 10.0 * math.log10(B * 1e6)
    CN_clear = CN0_clear - B_dB
    CN_rain = CN0_rain - B_dB
    M_rain = CN_rain - CNreq

    # --- п. 7. XPD в дожде, p = 0.01 %, sigma = 10° (P.618-14, шаги 1-8)
    # Cf: формула (71) верна для 9 <= f <= 36 ГГц; у всех вариантов f = 12..22 ГГц
    Cf = 26.0 * math.log10(f) + 4.1
    # V(f): (72); для 9 <= f <= 20 ГГц 12.8 f^0.19, для 20 < f <= 40 ГГц V = 22.6
    Vf = 12.8 * f ** 0.19 if f <= 20.0 else 22.6
    CA = Vf * math.log10(Ar)                             # (73), десятичный lg
    Ctau = -10.0 * math.log10(
        1.0 - 0.484 * (1.0 + math.cos(math.radians(4.0 * tau))))   # (74)
    Cth = -40.0 * math.log10(math.cos(thr))              # (75)
    Csig = 0.0053 * SIGMA_P ** 2                         # (76)
    XPD_rain = Cf - CA + Ctau + Cth + Csig
    Cice = XPD_rain * (0.3 + 0.1 * math.log10(P_PERCENT)) / 2.0     # (77)
    XPD_p = XPD_rain - Cice                              # (78)

    # --- п. 8. Обнаружение слабой несущей (Tacc в секундах)
    EN0 = CN0w + 10.0 * math.log10(Tacc)                 # E/N0, дБ
    z = 2.0 * 10.0 ** (EN0 / 10.0)                       # z = 2E/N0, разы
    gam = math.sqrt(2.0 * math.log(1.0 / P_LT))          # порог
    gam2 = gam ** 2
    sqz = math.sqrt(z)
    Pd_nc = float(ncx2.sf(gam2, 2, z))                   # Маркум Q_1(sqrt z, gam)
    Pd_known = float(norm.sf(norm.isf(P_LT) - sqz))      # известная фаза
    Pd_ray = P_LT ** (1.0 / (1.0 + 10.0 ** (EN0 / 10.0)))  # рэлеевские замирания

    # E/N0, нужные для P_обн = 0.9
    # нецентральный хи-квадрат: численно по z, затем EN0 = 10 lg(z/2)
    z_req = brentq(lambda zz: ncx2.sf(gam2, 2, zz) - PD_REQ, 1.0e-3, 5.0e3)
    EN0_req_nc = 10.0 * math.log10(z_req / 2.0)
    # известная фаза: sqrt(z) = Q^{-1}(P_лт) - Q^{-1}(0.9), где Q^{-1}(0.9) < 0
    sqrtz_req = norm.isf(P_LT) - norm.isf(PD_REQ)
    EN0_req_known = 10.0 * math.log10(sqrtz_req ** 2 / 2.0)
    # замирания: P_лт^(1/(1+EN0)) = 0.9 -> 1 + EN0(разы) = ln(P_лт)/ln(0.9)
    EN0_req_ray = 10.0 * math.log10(math.log(P_LT) / math.log(PD_REQ) - 1.0)
    # время накопления для неизвестной фазы при заданном C/N0 слабой несущей
    T_req_ms = 10.0 ** ((EN0_req_nc - CN0w) / 10.0) * 1000.0

    # --- п. 9. Внешний шум на УКВ (P.372-13): ф. (13), табл. 1, ф. (14), ф. (5)
    c_am, d_am = ENV_AM[env]
    Fam = c_am - d_am * math.log10(fv)                   # техногенный шум
    Fag = 52.0 - 23.0 * math.log10(fv)                   # галактический шум
    Fa_tot = 10.0 * math.log10(10.0 ** (Fam / 10.0)
                               + 10.0 ** (Fag / 10.0))
    fa = 10.0 ** (Fa_tot / 10.0)                         # внешний f_a, разы
    Ta_ext = TFEED * fa                                  # T_а = 290 f_a
    fr = 10.0 ** (F / 10.0)                              # f_пр приёмника
    F_sys = 10.0 * math.log10(fa - 1.0 + 1.0 * Lfr * fr)  # ф. (5): f_c = 1
    D_ext = 10.0 * math.log10((fa - 1.0 + Lfr * fr) / (Lfr * fr))

    return {
        # п. 1-2
        "r": r, "Lfs": Lfs, "Az": Az, "Agas": Agas,
        # п. 3-4
        "Tsky_clear": Tsky_clear, "Tsky_rain": Tsky_rain,
        "Trx": Trx, "Tsys_clear": Tsys_clear, "Tsys_rain": Tsys_rain,
        # п. 5-6
        "G": G, "GT_clear": GT_clear, "GT_rain": GT_rain, "Lpol": Lpol,
        "CN0_clear": CN0_clear, "CN0_rain": CN0_rain, "dCN0": dCN0,
        "dT_dB": dT_dB, "CN_clear": CN_clear, "CN_rain": CN_rain,
        "M_rain": M_rain,
        # п. 7
        "Cf": Cf, "CA": CA, "Ctau": Ctau, "Cth": Cth, "Csig": Csig,
        "XPD_rain": XPD_rain, "Cice": Cice, "XPD_p": XPD_p,
        # п. 8
        "EN0": EN0, "z": z, "gam": gam,
        "Pd_nc": Pd_nc, "Pd_known": Pd_known, "Pd_ray": Pd_ray,
        "EN0_req_nc": EN0_req_nc, "EN0_req_known": EN0_req_known,
        "EN0_req_ray": EN0_req_ray, "T_req_ms": T_req_ms,
        # п. 9
        "Fam": Fam, "Fag": Fag, "Fa_tot": Fa_tot, "Ta_ext": Ta_ext,
        "F_sys": F_sys, "D_ext": D_ext,
    }


# ---------------------------------------------------------------- make_plots
def make_plots(v, res, outdir=None, variant=33):
    """Два графика ДЗ-9: P_обн(E/N0) для трёх случаев и бюджет-водопад (ясно).

    Сохраняет figures/dz9_detection.png и figures/dz9_budget.png (dpi=150),
    возвращает список путей.
    """
    plt = setup_mpl()
    root = pathlib.Path(__file__).resolve().parents[2]
    outdir = pathlib.Path(outdir) if outdir is not None else root / "figures"
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []

    # --- 1. Вероятность обнаружения от E/N0 при P_лт = 1e-3 -----------------
    en0_db = np.linspace(0.0, 25.0, 500)
    en0_lin = 10.0 ** (en0_db / 10.0)
    zz = 2.0 * en0_lin
    gam2 = res["gam"] ** 2
    a_lt = norm.isf(P_LT)
    pd_nc = ncx2.sf(gam2, 2, zz)
    pd_known = norm.sf(a_lt - np.sqrt(zz))
    pd_ray = P_LT ** (1.0 / (1.0 + en0_lin))

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.plot(en0_db, pd_nc, color="tab:blue", lw=2,
            label="неизвестная фаза (Маркум $Q_1$)")
    ax.plot(en0_db, pd_known, color="tab:green", lw=2,
            label="известная фаза")
    ax.plot(en0_db, pd_ray, color="tab:red", lw=2,
            label="релеевские замирания")
    ax.axhline(PD_REQ, color="k", ls="--", lw=1.2,
               label="требуемые $P_{обн}$ = 0.9")
    for key, color, lbl in (("EN0_req_nc", "tab:blue", "неизв. фаза"),
                            ("EN0_req_known", "tab:green", "изв. фаза"),
                            ("EN0_req_ray", "tab:red", "замирания")):
        ax.axvline(res[key], color=color, ls=":", lw=1.2,
                   label=f"$E/N_0$ для 0.9, {lbl}: {res[key]:.2f} дБ")
    ax.set_xlim(0.0, 25.0)
    ax.set_ylim(0.0, 1.03)
    ax.set_xlabel("$E/N_0$, дБ")
    ax.set_ylabel("$P_{обн}$")
    ax.set_title(f"ДЗ-9, вариант {variant}: обнаружение слабой несущей "
                 f"($P_{{лт}} = 10^{{-3}}$)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    p = outdir / "dz9_detection.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(str(p))

    # --- 2. Бюджет-водопад ясной погоды -------------------------------------
    labels = ["ЭИИМ", "+G/T", "−Lосн", "−Aгаз", "−Lпол", "+228.6",
              "$C/N_0$ ясно"]
    deltas = [float(v["EIRP"]), res["GT_clear"], -res["Lfs"], -res["Agas"],
              -res["Lpol"], 228.6]
    cum = np.concatenate([[0.0], np.cumsum(deltas)])     # cum[-1] = CN0_clear

    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    colors = ["#2e7d32" if d >= 0 else "#c62828" for d in deltas]
    for i, d in enumerate(deltas):
        ax.bar(i, d, bottom=cum[i], width=0.8, color=colors[i], alpha=0.85)
        ytxt = cum[i] + 3.0 if d >= 0 else cum[i + 1] - 3.0
        va = "bottom" if d >= 0 else "top"
        ax.text(i, ytxt, f"{d:+.2f}", ha="center", va=va, fontsize=8)
        if i + 1 < len(deltas):
            ax.plot([i + 0.4, i + 1 - 0.4], [cum[i + 1]] * 2,
                    color="0.5", ls=":", lw=1)
    ax.bar(len(deltas), cum[-1], width=0.8, color="#1565c0")
    ax.text(len(deltas), cum[-1] + 3.0, f"{cum[-1]:.2f}", ha="center",
            va="bottom", fontsize=9, fontweight="bold")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Накопленный уровень, дБ·Гц")
    ax.set_title(f"ДЗ-9, вариант {variant}: бюджет нисходящей линии, "
                 f"ясная погода → $C/N_0$ = {res['CN0_clear']:.2f} дБ·Гц")
    ax.grid(True, axis="y", alpha=0.3)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc="#2e7d32", alpha=0.85, label="прирост"),
                       Patch(fc="#c62828", alpha=0.85, label="потери"),
                       Patch(fc="#1565c0", label="итог $C/N_0$")],
              loc="upper left", fontsize=9)
    fig.tight_layout()
    p = outdir / "dz9_budget.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(str(p))

    return paths
