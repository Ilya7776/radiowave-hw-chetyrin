# -*- coding: utf-8 -*-
"""ДЗ-7. Затухание в газах: построчный расчёт по P.676-13."""
import math
import numpy as np

from common import (C, esat, temp_profile, press_profile, vapour_profile,
                    gamma_gas, Npp_o2, Npp_wv, Npp_dry_cont, Np_gas,
                    water_width)


def solve(v):
    """v: T0 (°C), p0 (гПа), W (доля влажности), fz (ГГц)."""
    T0_C, p0, W, fz = v["T0"], v["p0"], v["W"], v["fz"]
    Hv, h_trop = 2.0, 11.0
    T0 = T0_C + 273.15

    # --- п. 1. Пар у земли -------------------------------------------------
    e_sat = esat(T0_C, p0)
    e0 = W * e_sat
    rho = e0 * 216.7 / T0          # ф. (4) P.676-13: e = rho*T/216.7, e в гПа
    p_dry = p0 - e0

    res = {"esat": e_sat, "e0": e0, "rho": rho, "pdry": p_dry}

    # --- п. 2. Спектр у земли ---------------------------------------------
    def gamma_full(f, h=0.0):
        T = temp_profile(h, T0, h_trop)
        p = press_profile(h, p0, T0, h_trop)
        e = vapour_profile(h, e0, Hv)
        return gamma_gas(f, p - e, e, T)

    for f, key in [(10.0, "g10"), (22.235, "g22"), (30.0, "g30"), (60.0, "g60"),
                   (94.0, "g94"), (118.75, "g118"), (183.31, "g183")]:
        res[key] = gamma_full(f)

    res["w22"] = gamma_gas(22.235, p_dry, e0, T0, oxygen=False)
    res["o60"] = gamma_gas(60.0, p_dry, e0, T0, water=False)

    # --- п. 3. Форма линии 22,235 ГГц на высотах 0/5/10 км -----------------
    for h in (0.0, 5.0, 10.0):
        T = temp_profile(h, T0, h_trop)
        p = press_profile(h, p0, T0, h_trop)
        e = vapour_profile(h, e0, Hv)
        f0, df, _ = water_width(p - e, e, T)
        df22 = df[0]
        gw = gamma_gas(22.235, p - e, e, T, water=True, oxygen=False)
        res[f"df_{int(h)}"] = df22
        res[f"gc_{int(h)}"] = gw

    # --- п. 4. Зенитные потери (трапеции, шаг 0,1 км, 0-20 км) -------------
    hh = np.arange(0, 200.0 + 1e-9, 1.0) / 10.0   # 0..20 км, шаг 0.1

    def zenith(f):
        prof = []
        for h in hh:
            T = temp_profile(h, T0, h_trop)
            p = press_profile(h, p0, T0, h_trop)
            e = vapour_profile(h, e0, Hv)
            prof.append(gamma_gas(f, p - e, e, T))
        prof = np.array(prof)
        return float(np.trapezoid(prof, hh)) if hasattr(np, "trapezoid") else float(np.trapz(prof, hh))

    res["Az"] = zenith(fz)
    res["A22"] = zenith(22.235)

    # влажный и сухой пункты на 22,235 ГГц (p0 = 1013, Hv = 2 км)
    for name, (t0c, e0v) in {"wet": (28.0, 20.0), "dry": (10.0, 5.0)}.items():
        T0v = t0c + 273.15
        prof = []
        for h in hh:
            T = temp_profile(h, T0v, h_trop)
            p = press_profile(h, 1013.0, T0v, h_trop)
            e = vapour_profile(h, e0v, Hv)
            prof.append(gamma_gas(22.235, p - e, e, T))
        prof = np.array(prof)
        res[f"Az22_{name}"] = float(np.trapezoid(prof, hh) if hasattr(np, "trapezoid") else np.trapz(prof, hh))
    res["Az22_ratio"] = res["Az22_wet"] / res["Az22_dry"]

    # --- п. 5. Коэффициент 0,1820: сухой воздух, 10 ГГц --------------------
    f = 10.0
    npp = Npp_o2(f, p0, 0.0, T0) + Npp_dry_cont(f, p0, 0.0, T0)
    alpha = 2 * math.pi * f * 1e9 / C * npp * 1e-6          # Нп/м
    res["alpha10"] = alpha
    res["gdry10"] = 0.1820 * f * npp                        # дБ/км (та же величина)
    npp_d = Npp_dry_cont(f, p0, 0.0, T0)
    res["debye10"] = npp_d / npp

    # --- п. 6. Дисперсия у земли -------------------------------------------
    for f, key in [(50.0, "Np_50"), (60.0, "Np_60"), (70.0, "Np_70")]:
        res[key] = Np_gas(f, p_dry, e0, T0)
    # фазовая дисперсия на 60 ГГц: phi = -1.2008 * f * N' [град/км], ф. (24) P.676-13
    res["phi_60"] = -1.2008 * 60.0 * res["Np_60"]

    return res
