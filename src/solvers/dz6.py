# -*- coding: utf-8 -*-
"""ДЗ-6. Доступность радиолинии: от карт осадков до запаса на замирания.

Источники формул и данных:
- Rec. ITU-R P.618-14, разд. 2.2.1.1, шаги 1-10, ф. (1)-(8): A_0.01 и A(p);
  разд. 2.2.1.3, шаги 1-5: логнормальная подгонка ln A = sigma*Q^{-1}(p/P0) + mu;
  разд. 2.2.4.1, ф. (27)-(29): коэффициент корреляции дождей rho_r(d).
- Rec. ITU-R P.838-3, разд. 1, ф. (1)-(5): k и alpha (common.p838_k_alpha).
- Rec. ITU-R P.837-7, Annex 1: R_0.01, R_0.1, R_1, P_0 (пакет itur 0.4.0,
  по умолчанию он использует версии P.837-7 и P.839-4; проверено: для Москвы
  (55.75, 37.62) получаются ровно эталонные 26.956 мм/ч, 4.880 %, hR 2.7378 км).
- Rec. ITU-R P.839-4, раздел recommends, п. 2: h_R = h_0 + 0.36 км.
- Эффективный радиус Земли R_e = 8500 км (common.RE_EFF); при beta >= 5° он в
  шаги 1-10 P.618-14 явно не входит (трасса до дождевой высоты считается через
  sin beta), поэтому в формулах ниже не используется.

Допущения:
1) Формула (8) P.618-14 валидна при 0.001 % <= p <= 5 %, поэтому ряд p для
   логнормальной подгонки (п. 5) обрезан условием p <= 5 %: точки правее 5 %
   по формуле (8) брать нельзя. Дополнительно берутся только p < P0: при
   p >= P0 дождя нет вовсе, и Q^{-1}(p/P0) теряет смысл.
2) Доступность 99.99 % при разнесённом приёме: если дожди на двух станциях
   независимы, суммарная недоступность равна p^2 (p - недоступность каждой,
   в долях): p^2 = 1 - 0.9999 = 1e-4 -> p = 0.01 = 1 %, т.е. запас A(1 %).
3) Долгота отрицательная для западного полушария (Майами, -80.19).
"""
import math
import pathlib

import numpy as np
from scipy.stats import norm

from common import RE_EFF, p838_k_alpha, setup_mpl

# --------------------------------------------------------------- города
# (широта, долгота) с точностью 0.01°, долгота к востоку от Гринвича
CITIES = {
    1: ("Москва", 55.75, 37.62),
    2: ("Сочи", 43.60, 39.73),
    3: ("Санкт-Петербург", 59.94, 30.31),
    4: ("Новосибирск", 55.03, 82.92),
    5: ("Хабаровск", 48.48, 135.07),
    6: ("Мурманск", 68.97, 33.09),
    7: ("Сингапур", 1.35, 103.82),
    8: ("Майами", 25.76, -80.19),
}

# ряд процентов времени для логнормальной подгонки (P.618-14, разд. 2.2.1.3)
P_FIT = [0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0]


def _q2float(q):
    """Числовое значение astropy-quantity в ЕДИНИЦЕ ХРАНЕНИЯ (% , мм/ч, км).

    ВАЖНО: именно q.value, а не float(q). Процент в astropy - безразмерная
    единица (1 % = 0.01), поэтому float(q) для P0 дал бы ДОЛЮ (0.0488 для
    Москвы вместо 4.88 %), а для мм/ч в astropy >= 8 вообще возбуждает
    TypeError. q.value всегда возвращает численное значение в исходной
    единице (контроль: Москва P0 = 4.8802 %, R001 = 26.956 мм/ч).
    """
    return float(q.value)


def _ref_data(lat, lon):
    """Данные карт P.837-7 / P.839-4 для точки (lat, lon), пакет itur 0.4.0.

    Возвращает словарь с R001, P0, R01, R1, hR, lat, lon (эталонный формат).
    ВНИМАНИЕ: порядок аргументов у itur - (lat, lon, p); p в ПРОЦЕНТАХ
    (0.01, 0.1, 1), возвращается astropy quantity.
    """
    import itur.models.itu837 as m837
    import itur.models.itu839 as m839

    R001 = _q2float(m837.rainfall_rate(lat, lon, 0.01))   # мм/ч, 0.01 % года
    R01 = _q2float(m837.rainfall_rate(lat, lon, 0.1))     # мм/ч, 0.1 %
    R1 = _q2float(m837.rainfall_rate(lat, lon, 1.0))      # мм/ч, 1 %
    P0 = _q2float(m837.rainfall_probability(lat, lon))    # вероятность дождя, %
    h0 = _q2float(m839.isoterm_0(lat, lon))               # высота изотермы 0 °C, км
    hR = h0 + 0.36                                        # P.839-4, п. 2
    return {"R001": R001, "P0": P0, "R01": R01, "R1": R1,
            "hR": hR, "lat": float(lat), "lon": float(lon)}


# ---------------------------------------------------------------- P.618-14
def a618_p(p, A001, el_deg, lat):
    """A(p), дБ: формула (8) P.618-14 (валидна 0.001 % <= p <= 5 %).

    p в процентах, A001 = A_0.01 в дБ, el_deg - угол места, lat - широта (°).
    Поправка c (в [4] - греческая "бета") к показателю степени:
    c = 0 при p >= 1 % или |lat| >= 36°;
    c = -0.005(|lat| - 36) при p < 1 %, |lat| < 36°, beta >= 25°;
    иначе c = -0.005(|lat| - 36) + 1.8 - 4.25 sin(beta).
    """
    sin_el = math.sin(math.radians(el_deg))
    if p >= 1.0 or abs(lat) >= 36.0:
        c = 0.0
    elif el_deg >= 25.0:
        c = -0.005 * (abs(lat) - 36.0)
    else:
        c = -0.005 * (abs(lat) - 36.0) + 1.8 - 4.25 * sin_el
    expo = 0.655 + 0.033 * math.log(p) - 0.045 * math.log(A001) \
        - (1.0 - p) * sin_el * c
    return A001 * (p / 0.01) ** (-expo)


def solve(v, ref_inputs=None):
    """v: city, f (ГГц), el (°), tau (°), hs (км).

    ref_inputs=None -> климатические данные берутся из карт P.837-7/P.839-4
    (пакет itur 0.4.0); иначе используется готовый словарь
    {R001, P0, R01, R1, hR, lat, lon} (вариант 0, карты не нужны).
    """
    city = int(v["city"])
    f = float(v["f"])
    el = float(v["el"])
    tau = float(v["tau"])
    hs = float(v["hs"])
    name, lat0, lon0 = CITIES[city]

    data = _ref_data(lat0, lon0) if ref_inputs is None else dict(ref_inputs)
    R001 = float(data["R001"])
    P0 = float(data["P0"])
    R01 = float(data["R01"])
    R1 = float(data["R1"])
    hR = float(data["hR"])
    lat = float(data.get("lat", lat0))
    lon = float(data.get("lon", lon0))

    # --- п. 2. Шаги 1-10 методики P.618-14, разд. 2.2.1.1 ------------------
    k, alpha = p838_k_alpha(f, el, tau)             # P.838-3, ф. (4)-(5)
    gammaR = k * R001 ** alpha                      # удельное затухание, дБ/км

    sin_el = math.sin(math.radians(el))
    cos_el = math.cos(math.radians(el))
    Ls = (hR - hs) / sin_el                         # наклонная трасса, км
    Lg = Ls * cos_el                                # проекция на горизонталь, км

    r001 = 1.0 / (1.0 + 0.78 * math.sqrt(Lg * gammaR / f)
                  - 0.38 * (1.0 - math.exp(-2.0 * Lg)))     # коэф. уменьшения
    zeta = math.degrees(math.atan((hR - hs) / (Lg * r001)))  # °
    if zeta > el:
        Lr = Lg * r001 / cos_el
    else:
        Lr = (hR - hs) / sin_el

    chi = 36.0 - abs(lat) if abs(lat) < 36.0 else 0.0
    nu001 = 1.0 / (1.0 + math.sqrt(sin_el) * (
        31.0 * (1.0 - math.exp(-el / (1.0 + chi)))
        * math.sqrt(Lr * gammaR) / f ** 2 - 0.45))
    Le = Lr * nu001                                 # эффективная длина, км
    A001 = gammaR * Le                              # A_0.01, дБ

    # --- п. 3. Распределение A(p), формула (8) ------------------------------
    p_row = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 5.0]
    a_row = {p: a618_p(p, A001, el, lat) for p in p_row}

    # --- п. 4. Модель главы 5: L(p) = k R_p^alpha (h_R - h_s)/sin beta ------
    # R_p - из логнормального закона P.837-7 (карты): R001, R01, R1
    L5_001 = k * R001 ** alpha * (hR - hs) / sin_el
    L5_01 = k * R01 ** alpha * (hR - hs) / sin_el
    L5_1 = k * R1 ** alpha * (hR - hs) / sin_el

    # --- п. 5. Логнормальная подгонка (P.618-14, разд. 2.2.1.3) -------------
    # ДОПУЩЕНИЕ: A(p) по формуле (8) валидна только до p = 5 %, поэтому из
    # ряда P.618 взяты точки p <= 5 %; также требуется p < P0 (иначе дождя
    # нет и Q^{-1}(p/P0) не определён). МНК по точкам (x, ln A):
    # ln A = sigma_lnA * x + mu_lnA, x = Q^{-1}(p/P0) (p и P0 в % -> доля).
    p_fit = [p for p in P_FIT if p < P0 and p <= 5.0]
    x_fit = [norm.isf(p / P0) for p in p_fit]
    lnA_fit = [math.log(a618_p(p, A001, el, lat)) for p in p_fit]
    sigma_lnA, mu_lnA = np.polyfit(np.array(x_fit), np.array(lnA_fit), 1)

    # Запас по подгонке (аналог формулы (5.10)): Z(p) = exp(mu + sigma*Q^{-1}(p/P0))
    Zfit_01 = math.exp(mu_lnA + sigma_lnA * norm.isf(0.1 / P0))
    Zfit_001 = math.exp(mu_lnA + sigma_lnA * norm.isf(0.01 / P0))

    # --- п. 6. Разнесённый приём ---------------------------------------------
    # Две независимые станции, доступность 99.99 %: суммарная недоступность
    # p^2 = 1e-4 (доля) -> p = 0.01 = 1 % на каждую станцию -> запас A(1 %).
    # Выигрыш: A001 - A(1 %). В реальности дожди коррелированы (rho_r, ф. (29)),
    # независимость завышает выигрыш.
    A_1 = a_row[1.0]
    gain_div = A001 - A_1
    rho_r_500 = 0.7 * math.exp(-500.0 / 60.0) + 0.3 * math.exp(-(500.0 / 700.0) ** 2)

    return {
        # шаги 1-10 P.618-14
        "k": k, "alpha": alpha, "gammaR": gammaR,
        "Ls": Ls, "Lg": Lg, "r001": r001, "zeta": zeta,
        "Lr": Lr, "nu001": nu001, "Le": Le, "A001": A001,
        # распределение A(p), ф. (8)
        "A_0p001": a_row[0.001], "A_0p003": a_row[0.003], "A_0p01": a_row[0.01],
        "A_0p03": a_row[0.03], "A_0p1": a_row[0.1], "A_0p3": a_row[0.3],
        "A_1": a_row[1.0], "A_3": a_row[3.0], "A_5": a_row[5.0],
        # модель главы 5
        "L5_0p01": L5_001, "L5_0p1": L5_01, "L5_1": L5_1,
        # логнормальная подгонка
        "mu_lnA": float(mu_lnA), "sigma_lnA": float(sigma_lnA),
        "Zfit_0p1": Zfit_01, "Zfit_0p01": Zfit_001,
        # разнесённый приём
        "gain_div": gain_div, "rho_r_500": rho_r_500,
        # исходные данные (для отчёта; в контрольные ключи не входят)
        "R001": R001, "P0": P0, "R01": R01, "R1": R1, "hR": hR,
        "lat": lat, "lon": lon, "city_name": name,
    }


# ------------------------------------------------------------------- график
def make_plots(v, res, outdir=None):
    """A(p) в log-log (9 точек P.618, п. 3) + точки модели главы 5 (п. 4)."""
    plt = setup_mpl()
    variant = int(v.get("variant", 33))
    name = CITIES[int(v["city"])][0]
    f = float(v["f"])

    p_arr = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 5.0]
    a_arr = [res["A_0p001"], res["A_0p003"], res["A_0p01"], res["A_0p03"],
             res["A_0p1"], res["A_0p3"], res["A_1"], res["A_3"], res["A_5"]]

    fig, ax = plt.subplots(figsize=(8.0, 5.6))
    ax.plot(p_arr, a_arr, "o-", lw=1.8, ms=6, color="tab:blue", zorder=4,
            label="A(p), метод P.618-14, ф. (8)")
    ax.plot([0.01, 0.1, 1.0], [res["L5_0p01"], res["L5_0p1"], res["L5_1"]],
            "s", ms=9, mfc="tab:red", mec="k", ls="none", zorder=5,
            label="модель гл. 5: L(p) = k·$R_p^{α}$·($h_R$−$h_s$)/sin β")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("p, % времени превышения")
    ax.set_ylabel("Затухание в дожде A, дБ")
    ax.set_title(f"ДЗ-6, вариант {variant} ({name}, {f:g} ГГц)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()

    out = pathlib.Path(outdir) if outdir is not None \
        else pathlib.Path(__file__).resolve().parents[2] / "figures"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "dz6_rain_ap.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return [str(path)]
