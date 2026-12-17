# -*- coding: utf-8 -*-
"""ДЗ-2. Капли: от проницаемости воды к удельному затуханию в дожде и облаке.

Путь расчёта (формулы - лист справки excerpts/dz2_formulas.md):
1. Проницаемость воды: двойная дебаевская модель Rec. ITU-R P.840-9
   (Annex 1, разд. 2, ф. (4)-(10)), параметры eps0, eps1, eps2, fp, fs
   через theta = 300/T; вода при 20 °C (T = 293.15 К).
2. Множитель Клаузиуса-Моссотти K = (eps_hat - 1)/(eps_hat + 2),
   ImK = -Im K > 0 (время e^{j omega t}, потери дают Im eps_hat < 0).
3. Рэлеевское сечение поглощения капли sigma_a(D) = pi^2 D^3 / lambda * ImK
   (Bohren & Huffman, разд. 5.1, ф. (5.11): Q_abs = 4x Im K, x = pi D/lambda).
4. Спектр Маршалла-Палмера N(D) = N0 exp(-Lambda D): N0 = 0.08 см^-4 =
   8000 м^-3 мм^-1, Lambda = 4.1 R^-0.21 мм^-1 (Lambda = 41 R^-0.21 см^-1 в
   оригинале, Marshall & Palmer 1948, с. 165, ф. (1)-(3)).
   Удельное затухание gamma_R = 4.343e3 * int sigma_a N dD [дБ/км]:
   D подставляется в сечение в МЕТРАХ, интегрирование по ММ,
   множитель 4.343e3 переводит 1/м в дБ/км один раз (Нп -> дБ).
5. Подгонка gamma_R = a R^b по R = 1, 2, 5, 10, 20, 50, 100 мм/ч
   МНК в логарифмах: ln gamma = ln a + b ln R.
6. Облако (все капли рэлеевские): gamma_обл = 4.343e3 * 6 pi M ImK/(lambda rho_в),
   M в кг/м^3, rho_в = 1000 кг/м^3; Kl = gamma_обл/M_г-м^3.
"""
import math
import pathlib

import numpy as np

from common import C, _p838_sum, setup_mpl

T_WATER = 293.15        # температура воды, К (20 °C)
RHO_W = 1000.0          # плотность воды, кг/м^3
N0_MP = 8000.0          # N0 Маршалла-Палмера, м^-3 мм^-1 (= 0.08 см^-4)
D_MIN, D_MAX, D_STEP = 0.01, 7.0, 0.01   # сетка диаметров, мм (условие задачи)
RAIN_RS = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0)  # мм/ч, сетка для подгонки


# ------------------------------------------- вода: двойной Дебай (P.840-9)
def water_eps(f_ghz, T=T_WATER):
    """Проницаемость воды (eps', eps'') по двойной дебаевской модели P.840-9.

    f_ghz - частота, ГГц; T - температура, К; theta = 300/T.
    Контроль: при T = 293.15 К и f = 10 ГГц -> eps' ~= 60.80, eps'' ~= 32.71.
    """
    th = 300.0 / T
    e0 = 77.66 + 103.3 * (th - 1.0)                       # статическая
    e1 = 0.0671 * e0                                      # промежуточная
    e2 = 3.52                                             # высокочастотная
    fp = 20.20 - 146.0 * (th - 1.0) + 316.0 * (th - 1.0) ** 2
    fs = 39.8 * fp                                        # ГГц
    epp = (f_ghz * (e0 - e1) / (fp * (1.0 + (f_ghz / fp) ** 2))
           + f_ghz * (e1 - e2) / (fs * (1.0 + (f_ghz / fs) ** 2)))
    ep = ((e0 - e1) / (1.0 + (f_ghz / fp) ** 2)
          + (e1 - e2) / (1.0 + (f_ghz / fs) ** 2) + e2)
    return ep, epp


def imkappa(f_ghz, T=T_WATER):
    """Множитель Клаузиуса-Моссотти K = (eps_hat-1)/(eps_hat+2) и ImK = -Im K > 0."""
    ep, epp = water_eps(f_ghz, T)
    eps = ep - 1j * epp                    # запись eps' - j eps'' (потери, e^{j wt})
    K = (eps - 1.0) / (eps + 2.0)
    return K, -K.imag


# ------------------------------------------- дождь: Рэлей + Маршалл-Палмер
def mp_lambda(R):
    """Параметр спектра Маршалла-Палмера Lambda = 4.1 R^-0.21, мм^-1 (R в мм/ч)."""
    return 4.1 * R ** (-0.21)


def rain_gamma_num(f_ghz, R, T=T_WATER):
    """gamma_R, дБ/км: численное интегрирование по D = 0.01..7 мм (шаг 0.01 мм).

    sigma_a(D) = pi^2 D^3/lambda * ImK с D в МЕТРАХ (D_мм * 1e-3);
    N(D) = 8000 exp(-Lambda D) в м^-3 мм^-1, интеграл по D в мм.
    """
    _, ImK = imkappa(f_ghz, T)
    lam = C / (f_ghz * 1e9)                              # длина волны, м
    d_mm = np.arange(D_MIN, D_MAX + 1e-9, D_STEP)
    n_d = N0_MP * np.exp(-mp_lambda(R) * d_mm)           # м^-3 мм^-1
    sigma = math.pi ** 2 * (d_mm * 1e-3) ** 3 / lam * ImK   # м^2 (D в метрах!)
    return 4.343e3 * float(np.trapezoid(sigma * n_d, d_mm))


def rain_gamma_an(f_ghz, R, T=T_WATER):
    """gamma_R, дБ/км: аналитически через int_0^inf D^3 e^{-Lambda D} dD = 6/Lambda^4.

    Единицы: D^3 в формуле сечения берётся в м^3, поэтому множитель (1e-3)^3
    от мм^3; dD - в мм, как и в численном интеграле.
    """
    _, ImK = imkappa(f_ghz, T)
    lam = C / (f_ghz * 1e9)
    return (4.343e3 * math.pi ** 2 / lam * ImK * N0_MP
            * 6.0 / mp_lambda(R) ** 4 * 1e-9)            # 1e-9 = (1e-3)^3


def mp_fit(f_ghz, T=T_WATER):
    """МНК-подгонка gamma_R = a R^b в логарифмах по сетке RAIN_RS.

    Возвращает (a, b, массив gamma_R по сетке RAIN_RS).
    """
    gam = np.array([rain_gamma_num(f_ghz, r, T) for r in RAIN_RS])
    c = np.polyfit(np.log(RAIN_RS), np.log(gam), 1)      # [b, ln a]
    return math.exp(c[1]), c[0], gam


# ------------------------------------------- облако: Рэлей через водность
def cloud_Kl(f_ghz, T=T_WATER):
    """Kl, (дБ/км)/(г/м^3): gamma_обл = Kl * M (M в г/м^3).

    Из вывода через водность: gamma_обл = 4.343e3 * 6 pi M ImK/(lambda rho_в),
    M в кг/м^3; переход к г/м^3 даёт множитель 1e-3.
    """
    _, ImK = imkappa(f_ghz, T)
    lam = C / (f_ghz * 1e9)
    return 4.343e3 * 6.0 * math.pi * ImK / (lam * RHO_W) * 1e-3


def cloud_Kl_p840(f_ghz, T=T_WATER):
    """Kl по формуле (2) Rec. ITU-R P.840-9: 0.819 f /(eps'' (1 + eta^2)) - для сверки."""
    ep, epp = water_eps(f_ghz, T)
    eta = (2.0 + ep) / epp
    return 0.819 * f_ghz / (epp * (1.0 + eta ** 2))


def p838_kh_alphah(f_ghz):
    """Коэффициенты P.838-3 для горизонтальной поляризации: kH, alphaH."""
    lf = math.log10(f_ghz)
    return 10.0 ** _p838_sum("kH", lf), _p838_sum("aH", lf)


# ----------------------------------------------------------------- решение
def solve(v):
    """v: f (ГГц, дождь), R (мм/ч), f_cloud (ГГц), M (г/м^3). Вода при 20 °C."""
    f, R = v["f"], v["R"]
    f_cloud, M = v["f_cloud"], v["M"]
    T = T_WATER

    # п. 1. Проницаемость воды, множитель Клаузиуса-Моссотти, |m|
    ep, epp = water_eps(f, T)
    K, ImK = imkappa(f, T)
    m_abs = abs(np.sqrt(ep - 1j * epp))          # |m|, m = sqrt(eps_hat)

    # п. 3. Подгонка gamma_R = a R^b по семи интенсивностям
    a_fit, b_fit, _ = mp_fit(f, T)

    res = {
        # п. 1: проницаемость и ImK
        "eps1": ep,                              # eps' воды на частоте f
        "eps2": epp,                             # eps'' воды на частоте f
        "ImK": ImK,                              # -Im K
        # п. 3:gamma_R при R = 10 и 100 мм/ч и коэффициенты подгонки
        "gamma_R_10": rain_gamma_num(f, 10.0, T),
        "gamma_R_100": rain_gamma_num(f, 100.0, T),
        "a": a_fit,
        "b": b_fit,
        # gamma_R для R варианта: численно и аналитически
        "gamma_Rvar_num": rain_gamma_num(f, R, T),
        "gamma_Rvar_an": rain_gamma_an(f, R, T),
        # п. 4: граница применимости Рэлея |m| x <= 0.5
        "m_abs": m_abs,
        "D_valid_mm": 0.5 * C / (f * 1e9) / (math.pi * m_abs) * 1e3,
        # п. 5: Kl на 10 и 30 ГГц и gamma_обл для f_cloud, M варианта
        "Kl_10": cloud_Kl(10.0, T),
        "Kl_30": cloud_Kl(30.0, T),
        "gamma_cloud": cloud_Kl(f_cloud, T) * M,
        # ---- служебные величины (для README/сравнения, тестом не проверяются)
        "Kl840_10": cloud_Kl_p840(10.0, T),      # формула (2) P.840-9, свертка
        "Kl840_30": cloud_Kl_p840(30.0, T),
        "kH_p838": p838_kh_alphah(f)[0],         # коэффициенты P.838-3 на f
        "alphaH_p838": p838_kh_alphah(f)[1],
        "gamma_R_p838": p838_kh_alphah(f)[0] * R ** p838_kh_alphah(f)[1],
    }
    return res


# ----------------------------------------------------------------- графика
def make_plots(v, res, outdir=None, variant=33):
    """График gamma_R(R) в log-log: расчёт, подгонка a R^b и точки P.838-3.

    Сохраняет figures/dz2_gamma_R.png (dpi=150), возвращает список путей.
    """
    plt = setup_mpl()
    root = pathlib.Path(__file__).resolve().parents[2]
    outdir = pathlib.Path(outdir) if outdir is not None else root / "figures"
    outdir.mkdir(parents=True, exist_ok=True)

    f = v["f"]
    rs = np.array(RAIN_RS)
    gam = np.array([rain_gamma_num(f, r) for r in rs])
    kH, alphaH = p838_kh_alphah(f)

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    rr = np.logspace(0.0, 2.0, 200)
    ax.loglog(rr, res["a"] * rr ** res["b"], "k--", lw=1.5,
              label=(f"подгонка: γ = {res['a']:.4g}·R^{res['b']:.4f}"))
    ax.loglog(rs, gam, "o", ms=7, color="tab:blue",
              label="расчёт: Рэлей + Маршалл–Палмер")
    ax.loglog(rs, kH * rs ** alphaH, "s", ms=7, color="tab:red",
              label=(f"P.838-3: k_H·R^α_H (k_H = {kH:.3g}, α_H = {alphaH:.3f})"))

    ax.set_xlabel("Интенсивность дождя R, мм/ч")
    ax.set_ylabel("Удельное затухание γ_R, дБ/км")
    ax.set_title(f"ДЗ-2, вариант {variant}")
    ax.grid(True, which="both", alpha=0.3)
    ax.text(0.03, 0.05,
            f"f = {f:g} ГГц, вода 20 °C; Рэлей ограничен: |m|x ≤ 0.5 → D ≤ {res['D_valid_mm']:.2f} мм",
            transform=ax.transAxes, fontsize=9,
            bbox=dict(boxstyle="round", fc="w", ec="0.7", alpha=0.8))
    ax.legend(loc="upper left")

    out = outdir / "dz2_gamma_R.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return [str(out)]
