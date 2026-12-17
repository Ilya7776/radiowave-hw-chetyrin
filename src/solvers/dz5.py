# -*- coding: utf-8 -*-
"""ДЗ-5. Бюджет атмосферных потерь спутниковой радиолинии (30 ГГц, верт. поляризация).

Источники формул (см. excerpts/dz5_formulas.md и dz5_link_budget.md):
- e_нас над водой: Rec. ITU-R P.453-14, ф. (8), (9), EF -> common.esat;
- профили T(h), p(h): Rec. ITU-R P.835-7, Annex 1, разд. 1.1, ф. (2a), (3a), (3b)
  -> common.temp_profile, common.press_profile (тропопауза htr из варианта,
  выше неё изотермический слой);
- влага: e(h) = e0*exp(-h/Hv) (упрощение задания), e0 = W*e_нас;
- высота дождя: h0 = t0/6.5 (ф. 4.10, t0 в °C), h_R = h0 + 0.36
  (Rec. ITU-R P.839-4, раздел recommends, п. 2);
- дождь: gamma_R = a R^b (Rec. ITU-R P.838-3, 30 ГГц, верт. поляризация; a, b из варианта);
- газы: gamma(h) = gamma0*e(h)/e0 (упрощённая модель п. 3); проверка gamma0 (п. 6) -
  построчный расчёт линий водяного пара по Rec. ITU-R P.676-13 -> common.gamma_gas
  (p в P.676 - давление СУХОГО воздуха, p = p0 - e0);
- плоскослоистая атмосфера: наклонный путь = вертикальный интеграл / sin(beta).
"""
import math
import pathlib

import numpy as np

from common import (EXP_P, esat, temp_profile, press_profile, vapour_profile,
                    gamma_gas, setup_mpl)

H_TOP = 20.0    # км, верхняя граница модели атмосферы (условие ДЗ-5)
F_GHZ = 30.0    # ГГц, частота радиолинии (условие ДЗ-5)


# --------------------------------------------------------------------- решение
def solve(v):
    """v = {T0 (°C), p0 (гПа), W, Hv (км), htr (км), beta (°), gamma0 (дБ/км),
    a, b, R (мм/ч), margin (дБ)} -> dict значений для result_dz5.json."""
    T0_C, p0, W = float(v["T0"]), float(v["p0"]), float(v["W"])
    Hv, htr = float(v["Hv"]), float(v["htr"])
    beta, gamma0 = float(v["beta"]), float(v["gamma0"])
    a, b, R = float(v["a"]), float(v["b"]), float(v["R"])
    margin = float(v["margin"])
    T0 = T0_C + 273.15                       # К (в барометрической формуле - К!)
    sinb = math.sin(math.radians(beta))

    # --- п. 1. Профили 0..20 км ---------------------------------------------
    e_sat = esat(T0_C, p0)                   # P.453-14, над водой, гПа
    e0 = W * e_sat                           # парциальное давление пара у земли, гПа

    res = {"esat": e_sat, "e0": e0, "exp": EXP_P}    # показатель степени в (4.3)
    res["p_5"] = press_profile(5.0, p0, T0, htr)
    res[f"p_{int(htr)}"] = press_profile(htr, p0, T0, htr)   # p на тропопаузе: p_9/p_11/p_16
    res["p_15"] = press_profile(15.0, p0, T0, htr)
    res["T_15"] = temp_profile(15.0, T0, htr)                # К

    # --- п. 2. Нулевая изотерма, высота дождя, влагосодержание ---------------
    h0 = T0_C / 6.5                          # ф. 4.10: t0/6.5, t0 в °C
    hR = max(h0 + 0.36, 0.0)                 # P.839-4; при t0 < 0 изотерма под землёй -> h_R = 0
    S = e0 * Hv                              # S_влаг = int_0^inf e(h) dh = e0*Hv, гПа*км
    res["h0"], res["hR"], res["S"] = h0, hR, S

    # --- п. 3. Газовые потери: L_газ = int_0^20 gamma(h) dh / sin(beta) ------
    # gamma(h) = gamma0*e(h)/e0 = gamma0*exp(-h/Hv), дБ/км
    def gam(h_arr):
        e = e0 * np.exp(-np.asarray(h_arr, dtype=float) / Hv)   # e(h) по модели задания
        return gamma0 * e / e0

    hh1 = np.arange(0.0, H_TOP, 1.0)         # левые прямоугольники: точки 0, 1, ..., 19 км
    Lgas_left = float(np.sum(gam(hh1))) / sinb               # шаг 1 км
    Lgas_mid = float(np.sum(gam(hh1 + 0.5))) / sinb          # средние: 0.5, 1.5, ..., 19.5 км

    hh01 = np.arange(0.0, H_TOP * 10.0 + 1e-9, 1.0) / 10.0   # 0..20 км, шаг 0.1 км
    trap = float(np.trapezoid(gam(hh01), hh01)) if hasattr(np, "trapezoid") \
        else float(np.trapz(gam(hh01), hh01))
    Lgas_trap01 = trap / sinb

    # аналитически: int_0^20 e(h) dh = e0*Hv*(1 - exp(-20/Hv)) = e0*Hv - хвост < 0.005 %
    Lgas_an = gamma0 * Hv * (1.0 - math.exp(-H_TOP / Hv)) / sinb

    res["Lgas_an"] = Lgas_an
    res["Lgas_left"] = Lgas_left
    res["Lgas_mid"] = Lgas_mid
    res["Lgas_trap01"] = Lgas_trap01

    # --- п. 4. Дождь ----------------------------------------------------------
    gR = a * R ** b                          # P.838-3: gamma_R = a R^b, дБ/км
    Lrain = gR * hR / sinb                   # слой дождя 0..h_R, дБ
    res["gR"], res["Lrain"] = gR, Lrain

    # --- п. 5. Бюджет и минимальный угол места --------------------------------
    Ltot = Lgas_an + Lrain                   # sin(beta) умножает ВСЮ сумму
    res["Ltot"] = Ltot
    # L(бета) = (gamma0*Hv + gR*hR)/sin(beta) <= margin  ->  sin(beta_min) = (...)/margin
    ratio = (gamma0 * Hv + gR * hR) / margin
    res["beta_min"] = 90.0 if ratio >= 1.0 else math.degrees(math.asin(ratio))

    # --- п. 6. Проверка gamma0: построчный P.676-13, только водяной пар -------
    # p в P.676-13 - давление СУХОГО воздуха: p = p0 - e0
    gamma_w = gamma_gas(F_GHZ, p0 - e0, e0, T0, oxygen=False, water=True)
    res["gamma_w_30GHz"] = gamma_w
    res["gamma0_ratio"] = gamma0 / gamma_w   # во сколько раз условная gamma0 отличается
    res["rho0"] = e0 * 216.7 / T0            # плотность пара у земли, г/м^3 (ф. (4) P.676-13)
    return res


# ---------------------------------------------------------------------- графика
def make_plots(v, res, outdir=None):
    """(1) профили T(h), p(h), e(h) 0..20 км - три панели;
    (2) бюджет потерь L(бета) 5..90° с линией запаса и отметкой beta_min.

    Сохраняет figures/dz5_profiles.png и figures/dz5_link_budget.png (dpi=150),
    возвращает список путей.
    """
    plt = setup_mpl()
    root = pathlib.Path(__file__).resolve().parents[2]
    outdir = pathlib.Path(outdir) if outdir is not None else root / "figures"
    outdir.mkdir(parents=True, exist_ok=True)
    variant = int(v.get("variant", 33))

    T0_C, p0, W = float(v["T0"]), float(v["p0"]), float(v["W"])
    Hv, htr = float(v["Hv"]), float(v["htr"])
    T0 = T0_C + 273.15
    e0 = float(res["e0"])
    h0, hR = float(res["h0"]), float(res["hR"])

    h = np.arange(0.0, H_TOP * 10.0 + 1e-9, 1.0) / 10.0          # 0..20 км, шаг 0.1 км
    T = np.array([temp_profile(x, T0, htr) for x in h])
    p = np.array([press_profile(x, p0, T0, htr) for x in h])
    e = np.array([vapour_profile(x, e0, Hv) for x in h])

    # --- рис. 1: три панели профилей -----------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.9), sharey=True)

    ax = axes[0]
    ax.plot(T - 273.15, h, lw=2, color="tab:red", label="T(h) (P.835-7, ф. (2a))")
    ax.axhline(h0, color="k", ls="--", lw=1.3,
               label=rf"$h_0$ = {h0:.2f} км (T = 0 °C, ф. 4.10)")
    ax.axhline(hR, color="tab:blue", ls=":", lw=1.5,
               label=rf"$h_R$ = $h_0$ + 0.36 = {hR:.2f} км (P.839-4)")
    ax.set_xlabel("Температура T, °C")
    ax.set_ylabel("Высота h, км")
    ax.set_title("Температура")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)

    ax = axes[1]
    ax.plot(p, h, lw=2, color="tab:blue", label="p(h) (P.835-7, ф. (3a), (3b))")
    for hk, mk in ((5.0, "o"), (htr, "s"), (15.0, "^")):
        ax.plot([press_profile(hk, p0, T0, htr)], [hk], mk, ms=6, color="tab:orange",
                mec="k", zorder=5)
    ax.plot([], [], "s", ms=6, color="tab:orange", mec="k",
            label=f"отчётные высоты: 5, {htr:g}, 15 км")
    ax.set_xlabel("Давление p, гПа")
    ax.set_title("Давление")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)

    ax = axes[2]
    ax.plot(e, h, lw=2, color="tab:green",
            label=rf"e(h) = $e_0\,\exp(-h/H_в)$, $H_в$ = {Hv:g} км")
    ax.axhline(H_TOP, color="0.6", lw=0.8)
    ax.set_xlabel("Парциальное давление пара e, гПа")
    ax.set_title("Водяной пар")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)

    axes[0].set_ylim(0.0, H_TOP)
    fig.suptitle(rf"ДЗ-5, вариант {variant}: профили атмосферы 0–20 км "
                 rf"($T_0$ = {T0_C:g} °C, $p_0$ = {p0:g} гПа, W = {W:g}, "
                 rf"$e_0$ = {e0:.2f} гПа)", fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    out1 = outdir / "dz5_profiles.png"
    fig.savefig(out1, dpi=150)
    plt.close(fig)

    # --- рис. 2: бюджет потерь L(бета) ---------------------------------------
    gamma0, a, b = float(v["gamma0"]), float(v["a"]), float(v["b"])
    R, margin = float(v["R"]), float(v["margin"])
    # вертикальные потери (без 1/sin beta): газ + дождь
    zen = gamma0 * Hv * (1.0 - math.exp(-H_TOP / Hv)) + float(res["gR"]) * hR
    beta_grid = np.linspace(5.0, 90.0, 851)                      # 5..90°, шаг 0.1°
    L_beta = zen / np.sin(np.radians(beta_grid))

    bmin = float(res["beta_min"])
    beta_var, L_var = float(v["beta"]), float(res["Ltot"])

    fig2, ax = plt.subplots(figsize=(8.4, 5.5))
    ax.plot(beta_grid, L_beta, lw=2, color="tab:blue",
            label=r"$L(\beta)$ = $(L_{газ} + L_{дождь})/\sin\beta$")
    ax.axhline(margin, color="tab:red", ls="--", lw=1.5,
               label=f"запас линии margin = {margin:g} дБ")
    ax.axvline(bmin, color="k", ls=":", lw=1.3)
    ax.plot([bmin], [margin], "o", ms=9, color="tab:red", mec="k", zorder=5,
            label=rf"$\beta_{{min}}$ = {bmin:.1f}° (L($\beta_{{min}}$) = margin)")
    ax.plot([beta_var], [L_var], "s", ms=9, color="tab:green", mec="k", zorder=5,
            label=f"угол варианта: β = {beta_var:g}°, L = {L_var:.2f} дБ")
    ax.set_xlabel("Угол места β, градусы")
    ax.set_ylabel("Атмосферные потери L, дБ")
    ax.set_title(f"ДЗ-5, вариант {variant}: бюджет потерь линии 30 ГГц "
                 "(плоскослоистая модель)")
    ax.set_xlim(5.0, 90.0)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)
    fig2.tight_layout()
    out2 = outdir / "dz5_link_budget.png"
    fig2.savefig(out2, dpi=150)
    plt.close(fig2)

    return [str(out1), str(out2)]
