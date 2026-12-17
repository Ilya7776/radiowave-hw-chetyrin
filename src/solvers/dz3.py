# -*- coding: utf-8 -*-
"""ДЗ-3. Лёд, снег и град: почему снег почти прозрачен.

Источники формул:
- Проницаемость чистого льда: Mätzler C. Microwave dielectric properties of ice,
  в сб. Thermal Microwave Radiation (IET, 2006), гл. 5, разд. 5.Q.2-5.Q.3,
  ф. (5.Q.1)-(5.Q.6) (лист справки ДЗ-3); расчёт при T = 268.15 К (-5 °C).
- Проницаемость воды: Rec. ITU-R P.840-9, Annex 1, разд. 2, ф. (4)-(10),
  двойная модель Дебая при 20 °C (как в ДЗ-2).
- Коэффициенты a, b закона gamma_R = a*S^b: Rec. ITU-R P.838-3, табл. 2 (k_V)
  и 4 (alpha_V) на 30 ГГц, вертикальная поляризация (п. 5 всегда на 30 ГГц).
- Рэлеевское приближение: Bohren, Huffman, разд. 5.1, с. 135-136, ф. (5.9)-(5.11).
- Плотности: лёд 917 кг/м³, вода 1000 кг/м³ (справочник физических величин).
"""
import math
import pathlib

import numpy as np

from common import C, p838_k_alpha, setup_mpl

T_ICE = 268.15      # К, -5 °C (контрольные ответы посчитаны для этой температуры)
T_WATER = 293.15    # К, 20 °C (как в ДЗ-2)
RHO_ICE = 917.0     # кг/м³, плотность льда
RHO_WATER = 1000.0  # кг/м³, плотность воды


# ------------------------------------------------------------ проницаемости
def eps_ice(f, T=T_ICE):
    """Комплексная проницаемость чистого льда, модель Мэтцлера.

    f в ГГц, T в К. Mätzler (2006), ф. (5.Q.1)-(5.Q.6):
    eps' = 3.1884 + 9.1e-4*(T-273);  eps'' = alpha/f + beta*f,
    theta = 300/T - 1; alpha = (0.00504 + 0.0062*theta)*exp(-22.1*theta);
    beta = (B1/T)*e^(b/T)/(e^(b/T)-1)^2 + B2*f^2 + d_beta,
    B1 = 0.0207, b = 335, B2 = 1.16e-11,
    d_beta = exp(-9.963 + 0.0372*(T - 273.16)).
    Запись eps = eps' - j*eps'' (потери: eps'' > 0).
    Контроль: T = 268.15 К, f = 30 ГГц -> 3.184 - j*2.49e-3.
    """
    theta = 300.0 / T - 1.0
    e_prime = 3.1884 + 9.1e-4 * (T - 273.0)
    alpha = (0.00504 + 0.0062 * theta) * math.exp(-22.1 * theta)
    d_beta = math.exp(-9.963 + 0.0372 * (T - 273.16))
    e_bT = math.exp(335.0 / T)
    beta = (0.0207 / T) * e_bT / (e_bT - 1.0) ** 2 + 1.16e-11 * f * f + d_beta
    e_dprime = alpha / f + beta * f
    return complex(e_prime, -e_dprime)


def eps_water(f, T=T_WATER):
    """Комплексная проницаемость воды: двойная модель Дебая.

    f в ГГц, T в К. Rec. ITU-R P.840-9, Annex 1, разд. 2, ф. (4)-(10):
    theta = 300/T; eps0 = 77.66 + 103.3*(theta-1); eps1 = 0.0671*eps0;
    eps2 = 3.52; fp = 20.20 - 146*(theta-1) + 316*(theta-1)^2; fs = 39.8*fp.
    Контроль: T = 293.15 К, f = 10 ГГц -> 60.80 - j*32.71.
    """
    theta = 300.0 / T
    e0 = 77.66 + 103.3 * (theta - 1.0)
    e1 = 0.0671 * e0
    e2 = 3.52
    fp = 20.20 - 146.0 * (theta - 1.0) + 316.0 * (theta - 1.0) ** 2
    fs = 39.8 * fp
    e_prime = ((e0 - e1) / (1.0 + (f / fp) ** 2)
               + (e1 - e2) / (1.0 + (f / fs) ** 2) + e2)
    e_dprime = (f * (e0 - e1) / (fp * (1.0 + (f / fp) ** 2))
                + f * (e1 - e2) / (fs * (1.0 + (f / fs) ** 2)))
    return complex(e_prime, -e_dprime)


def k_factor(eps):
    """Множитель K = (eps_hat - 1)/(eps_hat + 2) (Bohren-Huffman, ф. (5.9))."""
    return (eps - 1.0) / (eps + 2.0)


# ------------------------------------------------------------------ решение
def solve(v):
    """v: f (ГГц), D_hail (мм), S (мм/ч), h (км), beta (°), K (коэф. понижения)."""
    f = float(v["f"])
    d_hail = float(v["D_hail"])
    s_we = float(v["S"])
    h = float(v["h"])
    beta = float(v["beta"])
    k_snow = float(v["K"])

    # --- п. 1. Множитель K для воды и льда ---------------------------------
    eps_w = eps_water(f, T_WATER)
    eps_i = eps_ice(f, T_ICE)
    kw, ki = k_factor(eps_w), k_factor(eps_i)
    k2_w, k2_i = abs(kw) ** 2, abs(ki) ** 2
    imk_w, imk_i = -kw.imag, -ki.imag   # -Im K > 0 отвечает за поглощение

    # --- п. 2. Поглощение на единицу массы ---------------------------------
    abs_ratio = (imk_i / RHO_ICE) / (imk_w / RHO_WATER)

    # --- п. 3. Отражаемость снега и дождя с одинаковым водным эквивалентом --
    z_ratio = k2_i / k2_w * (RHO_WATER / RHO_ICE) ** 2

    # --- п. 4. Град: граница Рэлея |m|*x <= 0.5 -----------------------------
    lam_mm = C / (f * 1e9) * 1e3          # длина волны, мм
    m_i = abs(eps_i ** 0.5)               # |m| = |sqrt(eps льда)|
    dcrit_mm = 0.5 * lam_mm / (math.pi * m_i)
    x_hail = math.pi * d_hail / lam_mm    # D и lambda в одних единицах (мм)

    # --- п. 5. Потери в снегопаде (пример 3.1) ------------------------------
    # a, b на 30 ГГц, вертикальная поляризация: k_V и alpha_V из P.838-3
    # (el = 0, tau = 90° выделяет чисто вертикальные коэффициенты таблиц 2 и 4)
    a30, b30 = p838_k_alpha(30.0, 0.0, 90.0)
    g_r = a30 * s_we ** b30               # дождь той же интенсивности, дБ/км
    g_s = k_snow * g_r                    # снегопад, дБ/км
    path_km = h / math.sin(math.radians(beta))
    l_snow = g_s * path_km
    l_rain_same = g_r * path_km

    return {
        "K2_w": k2_w,
        "K2_i": k2_i,
        "ImK_w": imk_w,
        "ImK_i": imk_i,
        "abs_ratio": abs_ratio,
        "Z_ratio": z_ratio,
        "Z_ratio_db": 10.0 * math.log10(z_ratio),
        "Dcrit_mm": dcrit_mm,
        "x_hail": x_hail,
        "mx_hail": m_i * x_hail,          # |m|x градины: <= 0.5 -> Рэлей
        "gR": g_r,
        "gs": g_s,
        "L_snow": l_snow,
        "L_rain_same": l_rain_same,
        # справочные величины (в контрольные ключи не входят)
        "eps_i_prime": eps_i.real,
        "eps_i_dprime": -eps_i.imag,
        "eps_w_prime": eps_w.real,
        "eps_w_dprime": -eps_w.imag,
        "a30": a30,
        "b30": b30,
        "lambda_mm": lam_mm,
        "m_ice": m_i,
    }


# ------------------------------------------------------------------- график
def make_plots(v, res, outdir=None):
    """График x(D) для градин 1-50 мм на 10/20/30/40 ГГц с границей Рэлея."""
    plt = setup_mpl()
    f_var = float(v["f"])
    variant = int(v.get("variant", 33))

    m_abs = float(res.get("m_ice", abs(eps_ice(f_var, T_ICE) ** 0.5)))
    x_ray = 0.5 / m_abs                    # граница Рэлея: x = 0.5/|m|

    d = np.linspace(1.0, 50.0, 400)
    fig, ax = plt.subplots(figsize=(8.0, 5.6))
    for fq in (10.0, 20.0, 30.0, 40.0):
        lam = C / (fq * 1e9) * 1e3
        ax.plot(d, np.pi * d / lam, lw=1.8,
                label=f"{fq:g} ГГц  (λ = {lam:.2f} мм)")
    ax.axhline(x_ray, color="k", ls="--", lw=1.4,
               label=f"граница Рэлея: |m|x = 0,5  →  x = 0,5/|m| = {x_ray:.3f}")
    ax.plot([float(v["D_hail"])], [float(res["x_hail"])], "o", ms=9,
            mfc="tab:red", mec="k", zorder=5,
            label=(f"градина варианта: D = {float(v['D_hail']):g} мм, "
                   f"f = {f_var:g} ГГц, x = {float(res['x_hail']):.2f}"))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.0, 50.0)
    ax.set_xlabel("Диаметр градины D, мм")
    ax.set_ylabel("Параметр размера x = πD/λ")
    ax.set_title(f"ДЗ-3, вариант {variant}: параметр размера градин "
                 "и граница рэлеевского приближения (лёд)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()

    out = pathlib.Path(outdir) if outdir is not None \
        else pathlib.Path(__file__).resolve().parents[2] / "figures"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "dz3_hail_rayleigh.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return [str(path)]
