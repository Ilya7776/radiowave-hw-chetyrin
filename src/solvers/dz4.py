# -*- coding: utf-8 -*-
"""ДЗ-4. Геометрия трассы и рефракция.

Формулы и источники:
- Наклонная дальность (ф. 4.12): d = sqrt((R+h)^2 - (R*cos(b))^2) - R*sin(b), R = 6371 км
  (Rec. ITU-R P.676-13, разд. 2.2.1, текст после ф. (12));
- Путь в сферическом слое толщиной H - та же формула (4.12) с h = H;
  плоская модель (ф. 4.11): l = H/sin(b);
- Рефрактивность Rec. ITU-R P.453-14, ф. (2): N = 77.6*Pd/T + 72*e/T + 3.75e5*e/T^2
  (p, e в гПа, T в К, Pd = p - e);
- e_нас над водой: P.453-14, ф. (8), (9), EF (common.esat);
- Профили T(h), p(h): P.835-7, Annex 1, ф. (2a), (3a), (3b) (common.temp_profile,
  common.press_profile); влага e(h) = e0*exp(-h/2 км) (упрощение задания, H_влаг = 2 км);
- Коэффициент k = 1/(1 + R*dN/dh*1e-6), радиогоризонт d = sqrt(2*k*R*h_а).
"""
import math
import pathlib

import numpy as np
from scipy.optimize import brentq

from common import (R_EARTH, esat, temp_profile, press_profile, vapour_profile,
                    setup_mpl)

H_VAPOUR = 2.0   # км, масштаб высоты влажного пара (задание, для всех вариантов)
H_TROP = 11.0    # км, высота тропопаузы (задание, для всех вариантов)


# ------------------------------------------------------------------ геометрия
def slant_range(r_km, h_km, beta_rad):
    """Наклонная дальность d, км (ф. 4.12). Работает и с массивами углов."""
    r_km, h_km = float(r_km), float(h_km)
    beta_rad = np.asarray(beta_rad, dtype=float)
    d = np.sqrt((r_km + h_km) ** 2 - (r_km * np.cos(beta_rad)) ** 2) \
        - r_km * np.sin(beta_rad)
    return float(d) if d.ndim == 0 else d


def layer_sphere(r_km, h_layer_km, beta_deg):
    """Путь в сферическом слое толщиной h_layer_km, км (ф. 4.12 с h = H)."""
    return slant_range(r_km, h_layer_km, np.radians(beta_deg))


def layer_flat(h_layer_km, beta_deg):
    """Путь в слое по плоской модели, км (ф. 4.11): H/sin(b)."""
    beta_deg = np.asarray(beta_deg, dtype=float)
    out = h_layer_km / np.sin(np.radians(beta_deg))
    return float(out) if out.ndim == 0 else out


def beta10_flat_vs_sphere(h_layer_km, r_km=R_EARTH):
    """Угол (град), ниже которого ошибка плоской модели превышает 10 %.

    Сканируем b от 0.5° до 90° шагом 0.01° и уточняем границу бисекцией
    (scipy.optimize.brentq): ищем корень |lflat/lsph - 1| - 0.10 = 0.
    """
    def excess(b_deg):
        lsph = layer_sphere(r_km, h_layer_km, b_deg)
        lflat = layer_flat(h_layer_km, b_deg)
        return abs(lflat / lsph - 1.0) - 0.10

    lo, hi = 0.5, 90.0
    if excess(lo) <= 0.0:          # уже в допустимой зоне на границе скана
        return lo
    grid = lo + 0.01 * np.arange(int((hi - lo) / 0.01))
    ex = np.array([excess(g) for g in grid])
    below = np.nonzero(ex <= 0.0)[0]
    if below.size == 0:
        return hi
    i = below[0]
    return float(brentq(excess, grid[i - 1], grid[i], xtol=1e-10))


# --------------------------------------------------------------- рефрактивность
def refractivity(t_k, p_hpa, e_hpa):
    """Радиорефрактивность N, N-ед. (P.453-14, ф. (2)); p, e в гПа, T в К."""
    return 77.6 * (p_hpa - e_hpa) / t_k + 72.0 * e_hpa / t_k \
        + 3.75e5 * e_hpa / t_k ** 2


# --------------------------------------------------------------------- решение
def solve(v):
    """v = {hsat (км), betas [5,30,90], H (км), T0 (°C), p0 (гПа), W (доля), ha_km (км)}."""
    hsat = float(v["hsat"])
    betas = [float(b) for b in v["betas"]]
    H = float(v["H"])
    T0_C, p0, W = float(v["T0"]), float(v["p0"]), float(v["W"])
    ha_km = float(v["ha_km"])
    T0 = T0_C + 273.15
    R = R_EARTH

    res = {}

    # --- п. 1. Наклонная дальность до спутника (ф. 4.12) --------------------
    for b in betas:
        res[f"d_{int(b)}"] = float(slant_range(R, hsat, math.radians(b)))

    # --- п. 2. Путь в слое толщиной H: сфера и плоскость --------------------
    for b in (1.0, 5.0, 10.0):
        res[f"lsph_{int(b)}"] = float(layer_sphere(R, H, b))
        res[f"lflat_{int(b)}"] = float(layer_flat(H, b))
    res["beta10"] = beta10_flat_vs_sphere(H, R)

    # --- п. 3. Рефрактивность у земли и на 1 км, градиент -------------------
    e0 = W * esat(T0_C, p0)                       # пар у земли, гПа
    T_0 = temp_profile(0.0, T0, H_TROP)
    p_0 = press_profile(0.0, p0, T0, H_TROP)
    e_0 = vapour_profile(0.0, e0, H_VAPOUR)
    res["N0"] = float(refractivity(T_0, p_0, e_0))

    T_1 = temp_profile(1.0, T0, H_TROP)
    p_1 = press_profile(1.0, p0, T0, H_TROP)
    e_1 = vapour_profile(1.0, e0, H_VAPOUR)
    res["N1"] = float(refractivity(T_1, p_1, e_1))

    res["dNdh"] = float((res["N1"] - res["N0"]) / 1.0)   # N-ед./км

    # --- п. 4. Коэффициент k ------------------------------------------------
    res["k"] = float(1.0 / (1.0 + R * res["dNdh"] * 1e-6))

    # --- п. 5. Радиогоризонт ------------------------------------------------
    res["horizon_km"] = float(math.sqrt(2.0 * res["k"] * R * ha_km))
    res["horizon_geo_km"] = float(math.sqrt(2.0 * R * ha_km))

    return res


# --------------------------------------------------------------------- графика
def make_plots(v, res, outdir=None, variant=33):
    """График пути в слое vs угол места (сфера и плоскость, log Y, метка beta10).

    Возвращает список путей к сохранённым файлам (figures/dz4_*.png, dpi=150).
    """
    plt = setup_mpl()
    if outdir is None:
        outdir = pathlib.Path(__file__).resolve().parents[2] / "figures"
    outdir = pathlib.Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    H = float(v["H"])
    beta10 = float(res["beta10"])

    beta_grid = np.linspace(0.5, 90.0, 1791)          # 0.5° ... 90°, шаг 0.05°
    lsph = layer_sphere(R_EARTH, H, beta_grid)
    lflat = layer_flat(H, beta_grid)

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.semilogy(beta_grid, lsph, lw=2, color="tab:blue",
                label="Сферическая модель, ф. (4.12)")
    ax.semilogy(beta_grid, lflat, lw=2, color="tab:red", ls="--",
                label="Плоская Земля, ф. (4.11), H/sin β")
    ax.axvline(beta10, color="k", ls=":", lw=1.5,
               label=rf"$\beta_{{10}}$ = {beta10:.2f}° (ошибка плоской модели 10 %)")

    # точки сравнения 1°, 5°, 10°
    for b in (1.0, 5.0, 10.0):
        ax.plot([b], [layer_sphere(R_EARTH, H, b)], "o", color="tab:blue", ms=5)
        ax.plot([b], [layer_flat(H, b)], "s", color="tab:red", ms=5)

    ax.set_xlabel("Угол места β, градусы")
    ax.set_ylabel("Длина пути в слое, км")
    ax.set_title(f"ДЗ-4, вариант {variant}")
    ax.text(0.98, 0.95, f"Слой H = {H:g} км", transform=ax.transAxes,
            ha="right", va="top", fontsize=10,
            bbox=dict(boxstyle="round", fc="white", alpha=0.7))
    ax.set_xlim(0.5, 90.0)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="center right")

    path = outdir / "dz4_layer_path_vs_beta.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return [str(path)]
