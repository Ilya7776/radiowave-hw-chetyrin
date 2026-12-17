# -*- coding: utf-8 -*-
"""Общие функции для всех ДЗ: атмосфера, насыщенный пар, P.838-3, P.676-13.

Источники формул:
- Rec. ITU-R P.453-14, ф. (8), (9), EF и коэффициенты (насыщенный пар);
- Rec. ITU-R P.835-7, Annex 1, разд. 1.1, ф. (2a), (3a), (3b) (профили T, p);
- Rec. ITU-R P.838-3, разд. 1, ф. (1)-(5), табл. 1-4 (коэффициенты k, alpha);
- Rec. ITU-R P.676-13, Annex 1, разд. 1, ф. (1)-(9), табл. 1-2 (газы);
- Радиус Земли 6371 км - Rec. ITU-R P.676-13, разд. 2.2.1 (текст после ф. (12)).
"""
import math
import numpy as np

from p676_data import OXYGEN_LINES, WATER_LINES

# ---------------------------------------------------------------- константы
C = 299792458.0            # скорость света, м/с (CODATA 2018)
E_CH = 1.602176634e-19     # заряд электрона, Кл (CODATA 2018)
M_E = 9.1093837015e-31     # масса электрона, кг (CODATA 2018)
EPS0 = 8.8541878128e-12    # диэлектрическая постоянная, Ф/м (CODATA 2018)
H_PL = 6.62607015e-34      # постоянная Планка, Дж*с (CODATA 2018)
R_EARTH = 6371.0           # средний радиус Земли, км (P.676-13, разд. 2.2.1)
RE_EFF = 8500.0            # эффективный радиус Земли, км (P.618-14, разд. 2.2.1.1)

# ------------------------------------------------------------------ атмосфера
L_TROPO = 6.5              # К/км, градиент температуры (P.835-7, ф. (2a))
EXP_P = 34.1632 / L_TROPO  # модуль показателя степени в барометрической формуле (3a) = 5.256


def esat(t, p=1013.25):
    """Давление насыщенного водяного пара над водой, гПа.

    t - температура, °C; p - полное давление, гПа (для поправки EF).
    Rec. ITU-R P.453-14, ф. (8), (9) и EF, коэффициенты с. 3.
    """
    a, b, c, d = 6.1121, 18.678, 257.14, 234.5
    ef = 1.0 + 1e-4 * (7.2 + p * (0.0320 + 5.9e-6 * t * t))
    return ef * a * math.exp((b - t / d) * t / (t + c))


def temp_profile(h, T0, h_trop=11.0):
    """Температура T(h), К; h в км, T0 в К. P.835-7, ф. (2a)."""
    if h < h_trop:
        return T0 - L_TROPO * h
    return T0 - L_TROPO * h_trop


def press_profile(h, p0, T0, h_trop=11.0):
    """Давление p(h), гПа; h в км, p0 в гПа, T0 в К. P.835-7, ф. (3a), (3b)."""
    Ttr = T0 - L_TROPO * h_trop
    if h < h_trop:
        # p = p0 * (T(h)/T0)^(34.1632/6.5); показатель в ф. (3a) отрицательный
        return p0 * ((T0 - L_TROPO * h) / T0) ** EXP_P
    p_trop = p0 * (Ttr / T0) ** EXP_P
    return p_trop * math.exp(-34.1632 * (h - h_trop) / Ttr)


def vapour_profile(h, e0, Hv=2.0):
    """Парциальное давление пара e(h) = e0*exp(-h/Hv), гПа (упрощение задания)."""
    return e0 * math.exp(-h / Hv)


# ------------------------------------------------------------------- P.838-3
_P838 = {
    "kH": ([-5.33980, -0.35351, -0.23789, -0.94158],
           [-0.10008, 1.26970, 0.86036, 0.64552],
           [1.13098, 0.45400, 0.15354, 0.16817],
           -0.18961, 0.71147),
    "kV": ([-3.80595, -3.44965, -0.39902, 0.50167],
           [0.56934, -0.22911, 0.73042, 1.07319],
           [0.81061, 0.51059, 0.11899, 0.27195],
           -0.16398, 0.63297),
    "aH": ([-0.14318, 0.29591, 0.32177, -5.37610, 16.1721],
           [1.82442, 0.77564, 0.63773, -0.96230, -3.29980],
           [-0.55187, 0.19822, 0.13164, 1.47828, 3.43990],
           0.67849, -1.95537),
    "aV": ([-0.07771, 0.56727, -0.20238, -48.2991, 48.5833],
           [2.33840, 0.95545, 1.14520, 0.791669, 0.791459],
           [-0.76284, 0.54039, 0.26809, 0.116226, 0.116479],
           -0.053739, 0.83433),
}


def _p838_sum(key, lf):
    """Гауссова сумма P.838-3 для log10 k или alpha; lf = log10(f), f в ГГц."""
    a, b, c, m, c0 = _P838[key]
    s = 0.0
    for aj, bj, cj in zip(a, b, c):
        s += aj * math.exp(-((lf - bj) / cj) ** 2)
    return s + m * lf + c0


def p838_k_alpha(f, el_deg, tau_deg):
    """Коэффициенты k и alpha закона gamma_R = k R^alpha (P.838-3, ф. (1)-(5)).

    f в ГГц, el_deg - угол места, tau_deg - наклон поляризации (45 = круговая).
    """
    lf = math.log10(f)
    kH = 10 ** _p838_sum("kH", lf)
    kV = 10 ** _p838_sum("kV", lf)
    aH = _p838_sum("aH", lf)
    aV = _p838_sum("aV", lf)
    th = math.radians(el_deg)
    t2 = math.radians(2 * tau_deg)
    c2 = math.cos(th) ** 2 * math.cos(t2)
    k = 0.5 * (kH + kV + (kH - kV) * c2)
    alpha = (kH * aH + kV * aV + (kH * aH - kV * aV) * c2) / (2 * k)
    return k, alpha


# ------------------------------------------------------------------- P.676-13
def _line_params(lines, idx):
    """Разбирает строку таблицы: f0 и параметры a1..a6 (или b1..b6)."""
    return [ln[0] for ln in lines], [ln[1 + i] for i in range(6) for ln in lines]


def _shape(f, f_i, df, delta):
    """Форма линии F_i, P.676-13 ф. (5); f, f_i, df, delta в ГГц."""
    return (f / f_i) * (
        (df - delta * (f_i - f)) / ((f_i - f) ** 2 + df ** 2)
        + (df - delta * (f_i + f)) / ((f_i + f) ** 2 + df ** 2)
    )


def _shape_disp(f, f_i, df, delta):
    """Действительная часть формы линии F_i' (P.676-13 ф. (25a)); все в ГГц."""
    return (f / f_i) * (
        ((f_i - f) + delta * df) / ((f_i - f) ** 2 + df ** 2)
        - ((f_i + f) + delta * df) / ((f_i + f) ** 2 + df ** 2)
    )


def oxygen_width(p, e, T):
    """Ширина линий кислорода: пары (df_array, delta_array), ГГц (ф. (6a), (7))."""
    th = 300.0 / T
    f0 = [ln[0] for ln in OXYGEN_LINES]
    a3 = np.array([ln[3] for ln in OXYGEN_LINES])
    a4 = np.array([ln[4] for ln in OXYGEN_LINES])
    a5 = np.array([ln[5] for ln in OXYGEN_LINES])
    a6 = np.array([ln[6] for ln in OXYGEN_LINES])
    df = a3 * 1e-4 * (p * th ** (0.8 - a4) + 1.1 * e * th)
    df = np.sqrt(df ** 2 + 2.25e-6)
    delta = (a5 + a6 * th) * 1e-4 * (p + e) * th ** 0.8
    return f0, df, delta


def water_width(p, e, T):
    """Ширина линий водяного пара: (f0, df, delta), ГГц (ф. (6b))."""
    th = 300.0 / T
    f0 = [ln[0] for ln in WATER_LINES]
    b3 = np.array([ln[3] for ln in WATER_LINES])
    b4 = np.array([ln[4] for ln in WATER_LINES])
    b5 = np.array([ln[5] for ln in WATER_LINES])
    b6 = np.array([ln[6] for ln in WATER_LINES])
    df = b3 * 1e-4 * (p * th ** b4 + b5 * e * th ** b6)
    df = 0.535 * df + np.sqrt(0.217 * df ** 2 + 2.1316e-12 * np.array(f0) ** 2 / th)
    return f0, df, np.zeros_like(df)


def Npp_o2(f, p, e, T):
    """Мнимая часть рефрактивности кислорода (без непрерывной части), ppm (ф. (2a), (3))."""
    th = 300.0 / T
    f0, df, delta = oxygen_width(p, e, T)
    a1 = np.array([ln[1] for ln in OXYGEN_LINES])
    a2 = np.array([ln[2] for ln in OXYGEN_LINES])
    S = a1 * 1e-7 * p * th ** 3 * np.exp(a2 * (1 - th))
    return float(np.sum(S * np.array([_shape(f, fi, di, dii) for fi, di, dii in zip(f0, df, delta)])))


def Npp_dry_cont(f, p, e, T):
    """Непрерывная часть сухого воздуха N''_D, ppm (ф. (8), (9))."""
    th = 300.0 / T
    d = 5.6e-4 * (p + e) * th ** 0.8
    return f * p * th ** 2 * (
        6.14e-5 / (d * (1 + (f / d) ** 2))
        + 1.4e-12 * p * th ** 1.5 / (1 + 1.9e-5 * f ** 1.5)
    )


def Npp_wv(f, p, e, T):
    """Мнимая часть рефрактивности водяного пара, ppm (ф. (2b), (3))."""
    th = 300.0 / T
    f0, df, _ = water_width(p, e, T)
    b1 = np.array([ln[1] for ln in WATER_LINES])
    b2 = np.array([ln[2] for ln in WATER_LINES])
    S = b1 * 1e-1 * e * th ** 3.5 * np.exp(b2 * (1 - th))
    return float(np.sum(S * np.array([_shape(f, fi, di, 0.0) for fi, di in zip(f0, df)])))


def gamma_gas(f, p_dry, e, T, oxygen=True, water=True):
    """Удельное затухание в газах, дБ/км (P.676-13 ф. (1)).

    f в ГГц, p_dry - давление сухого воздуха, e - давление пара (гПа), T в К.
    """
    npp = 0.0
    if oxygen:
        npp += Npp_o2(f, p_dry, e, T) + Npp_dry_cont(f, p_dry, e, T)
    if water:
        npp += Npp_wv(f, p_dry, e, T)
    return 0.1820 * f * npp


def Np_gas(f, p_dry, e, T):
    """Действительная часть рефрактивности N' (дисперсия), ppm (ф. (24), (25a)-(25d))."""
    th = 300.0 / T
    f0, df, delta = oxygen_width(p_dry, e, T)
    a1 = np.array([ln[1] for ln in OXYGEN_LINES])
    a2 = np.array([ln[2] for ln in OXYGEN_LINES])
    S = a1 * 1e-7 * p_dry * th ** 3 * np.exp(a2 * (1 - th))
    o2 = float(np.sum(S * np.array([_shape_disp(f, fi, di, dii) for fi, di, dii in zip(f0, df, delta)])))
    d = 5.6e-4 * (p_dry + e) * th ** 0.8
    nd = -6.14e-5 * p_dry * th ** 2 * f ** 2 / (f ** 2 + d ** 2)
    f0w, dfw, _ = water_width(p_dry, e, T)
    b1 = np.array([ln[1] for ln in WATER_LINES])
    b2 = np.array([ln[2] for ln in WATER_LINES])
    Sw = b1 * 1e-1 * e * th ** 3.5 * np.exp(b2 * (1 - th))
    wv = float(np.sum(Sw * np.array([_shape_disp(f, fi, di, 0.0) for fi, di in zip(f0w, dfw)])))
    return o2 + nd + wv


# ------------------------------------------------------------- графика
def setup_mpl():
    """Настройка matplotlib для русских подписей."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    try:
        fm.fontManager.addfont('/usr/share/fonts/truetype/chinese/NotoSansSC-Regular.ttf')
    except Exception:
        pass
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Noto Sans SC', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    return plt
