# -*- coding: utf-8 -*-
"""ДЗ-8. Ионосфера и навигационный сигнал.

Формулы и источники:
- Профиль слоя Чепмена Ne(h) = Nm·exp[0.5(1 - z - e^-z)], z = (h - hm)/H (условие ДЗ-8);
- Критическая частота fc = (1/2π)·sqrt(Nm·e²/(ε0·m_e)) (условие n_p = 0 в максимуме);
- Фазовый показатель преломления n_p = sqrt(1 - 80.616e-12·Ne/f²), f в МГц
  - Rec. ITU-R P.531-16, разд. 4.2.1, ф. (2);
- TEC = ∫Ne ds, 1 TECU = 1e16 эл./м² - P.531-16, разд. 4.1, ф. (1);
- Вращение Фарадея θ = 2.36e-14·B·TEC/f² (f в ГГц), XPD = -20lg(tan θ)
  - P.531-16, разд. 4.3, ф. (4), (5); L_деп = -10lg(cos²θ);
- Групповая задержка t = 1.345e-7·TEC/f² (f в Гц), Δr = c·t
  - P.531-16, разд. 4.4, ф. (6);
- Коэффициент усиления шума двухчастотной комбинации sqrt(f1⁴+f2⁴)/(f1²-f2²) (условие п. 3);
- S4 ∝ f^(-1.5), Pfluc = 27.5·S4^1.26 - P.531-16, разд. 5.1, ф. (7), (8), табл. 1;
- Накагами m = exp(5.69e^(-3.055·S4) + 0.292e^(0.344·S4)),
  P(I) = γ(m, mI)/Γ(m) - P.531-16, разд. 5.4.1, ф. (9)-(11);
- Допплеровское ускорение μ = f·v²/(c·h), G(x) = |∫₀¹ e^(jπxs²) ds|² (условие п. 7);
- Радиус Земли 6371 км - Rec. ITU-R P.676-13, разд. 2.2.1 (текст после ф. (12));
- Эффективный радиус Rэ = 8500 км - Rec. ITU-R P.618-14, разд. 2.2.1.1;
- ZHD = 1e-6·(Rd/gm)·k1·ps, gm = 9.784(1 - 0.00266cos2φ - 0.00028h)
  - Rec. ITU-R P.834-9, Приложение 1, разд. 6, ф. (24), (24a);
- PW = Π·ZWD, Π = 1e6/(ρRv(k3/Tm + k2')), Tm = 70.2 + 0.72·Ts
  - Bevis et al., GPS Meteorology, J. Appl. Meteor. 1994, разд. 2 ф. (2), табл. 1, разд. 6.
"""
import math
import pathlib

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import gammainc

from common import C, R_EARTH, RE_EFF, E_CH, M_E, EPS0, setup_mpl

F_L1_MHZ = 1575.42        # МГц, ГНСС L1
F_L2_MHZ = 1227.60        # МГц, ГНСС L2
F_L5_MHZ = 1176.45        # МГц, ГНСС L5
B_MEAN = 50e-6            # Тл, среднее магнитное поле (P.531-16, рис. 1)
TECU = 1e16               # эл./м² в 1 TECU
H_ION_KM = 2000.0         # км, ионосфера считается до высоты 2000 км
STEP_KM = 1.0             # км, шаг интегрирования


def chapman(h_km, Nm, hm, H):
    """Электронная концентрация слоя Чепмена, м⁻³ (h, hm, H в км)."""
    z = (np.asarray(h_km, dtype=float) - hm) / H
    return float(Nm) * np.exp(0.5 * (1.0 - z - np.exp(-z)))


def _variant_num(v):
    """Номер варианта по формулам исходных данных (для заголовков графиков).

    Вариант 0 задан в таблице и формулам не следует → вернётся 0.
    """
    m = lambda a, b: a % b  # noqa: E731
    for n in range(1, 400):
        if (math.isclose(float(v["Nm"]), (6.0 + m(n, 7)) * 1e11, rel_tol=1e-9)
                and math.isclose(float(v["hm"]), 280.0 + 10.0 * m(n, 6))
                and math.isclose(float(v["H"]), 60.0 + 5.0 * m(n, 5))
                and math.isclose(float(v["beta"]), 20.0 + 5.0 * m(n, 11))
                and math.isclose(float(v["S4"]), 0.3 + 0.05 * m(n, 7))
                and math.isclose(float(v["f_s"]), 1.5 + 0.5 * m(n, 5))
                and math.isclose(float(v["hsat"]), 500.0 + 50.0 * m(n, 5))
                and math.isclose(float(v["Hp"]), 16.0 + m(n, 7))
                and math.isclose(float(v["ZTD"]), 2.40 + 0.02 * m(n, 11))
                and math.isclose(float(v["ps"]), 1000.0 + 3.0 * m(n, 7))
                and math.isclose(float(v["Ts"]), 285.0 + 2.0 * m(n, 11))
                and math.isclose(float(v["lat"]), 40.0 + 2.0 * m(n, 9))
                and math.isclose(float(v["hs_g"]), 0.03 + 0.05 * m(n, 6))):
            return n
    return 0


def _G(x):
    """G(x) = |∫₀¹ e^{jπxs²} ds|² — потери когерентного накопления (п. 7)."""
    re = quad(lambda s: math.cos(math.pi * x * s * s), 0.0, 1.0,
              epsabs=1e-13, epsrel=1e-13, limit=200)[0]
    im = quad(lambda s: math.sin(math.pi * x * s * s), 0.0, 1.0,
              epsabs=1e-13, epsrel=1e-13, limit=200)[0]
    return re * re + im * im


def solve(v):
    """v: Nm (м⁻³), hm, H, beta (км, км, град), S4, f_s (ГГц), vsat (км/с),
    hsat, Hp (км), ZTD (м), ps (гПа), Ts (К), lat (град), hs_g (км)."""
    Nm = float(v["Nm"])            # м⁻³, максимум концентрации
    hm = float(v["hm"])            # км, высота максимума
    H = float(v["H"])              # км, масштабная высота
    beta = float(v["beta"])        # град, угол места
    S4 = float(v["S4"])            # индекс сцинтилляции на L1
    f_s = float(v["f_s"])          # ГГц, частота для п. 6
    vsat = float(v["vsat"])        # км/с, скорость спутника НОО
    hsat = float(v["hsat"])        # км, высота спутника НОО
    Hp = float(v["Hp"])            # км, высота платформ
    ZTD = float(v["ZTD"])          # м, полная зенитная задержка
    ps = float(v["ps"])            # гПа, давление у земли
    Ts = float(v["Ts"])            # К, температура у земли
    lat = float(v["lat"])          # град, широта станции
    hs_g = float(v["hs_g"])        # км, высота станции

    res = {}

    # --- п. 1. Слой: критическая частота и 1 - n_p на L1 --------------------
    wp2 = Nm * E_CH ** 2 / (EPS0 * M_E)                # (ω_p)², плазменная частота
    res["fc"] = math.sqrt(wp2) / (2.0 * math.pi) / 1e6  # МГц
    n_p = math.sqrt(1.0 - 80.616e-12 * Nm / F_L1_MHZ ** 2)   # ф. (2), f в МГц
    res["dn_peak_L1"] = (1.0 - n_p) * 1e6               # ppm

    # --- п. 2. TEC: вертикальное, наклонное (численно), тонкая оболочка -----
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    h = np.arange(0.0, H_ION_KM + STEP_KM / 2.0, STEP_KM)    # 0..2000 км, шаг 1 км
    res["TEC_v"] = float(trap(chapman(h, Nm, hm, H) * 1e3, h)) / TECU

    sinb = math.sin(math.radians(beta))
    s_max = 3000.0 / sinb                                     # км, запас (выше 2000 км Ne ~ 0)
    s = np.arange(0.0, s_max + STEP_KM / 2.0, STEP_KM)        # км, шаг 1 км
    h_s = np.sqrt(R_EARTH ** 2 + s * s + 2.0 * R_EARTH * s * sinb) - R_EARTH
    res["TEC_s"] = float(trap(chapman(h_s, Nm, hm, H) * 1e3, s)) / TECU

    cosb = math.cos(math.radians(beta))
    res["TEC_thin"] = res["TEC_v"] / math.sqrt(1.0 - (R_EARTH * cosb / (R_EARTH + hm)) ** 2)
    res["TEC_ratio"] = res["TEC_thin"] / res["TEC_s"]

    # --- п. 3. Групповая задержка и ошибка дальности -------------------------
    tec_el = res["TEC_s"] * TECU                              # эл./м² (наклонное)
    res["dt_L1"] = 1.345e-7 * tec_el / (F_L1_MHZ * 1e6) ** 2 * 1e9   # нс
    for name, f_mhz in (("L1", F_L1_MHZ), ("L2", F_L2_MHZ), ("L5", F_L5_MHZ)):
        res[f"dr_{name}"] = C * 1.345e-7 * tec_el / (f_mhz * 1e6) ** 2   # м
    res["kamp_L1L2"] = math.sqrt(F_L1_MHZ ** 4 + F_L2_MHZ ** 4) / (F_L1_MHZ ** 2 - F_L2_MHZ ** 2)
    res["kamp_L1L5"] = math.sqrt(F_L1_MHZ ** 4 + F_L5_MHZ ** 4) / (F_L1_MHZ ** 2 - F_L5_MHZ ** 2)

    # --- п. 4. Фарадей --------------------------------------------------------
    om = 2.36e-14 * B_MEAN * tec_el / (F_L1_MHZ / 1e3) ** 2   # рад, f в ГГц
    res["om_L1"] = math.degrees(om)
    res["xpd_L1"] = -20.0 * math.log10(math.tan(om))
    res["Ldep_L1"] = -10.0 * math.log10(math.cos(om) ** 2)
    res["f_1deg"] = math.sqrt(2.36e-14 * B_MEAN * tec_el / math.radians(1.0))   # ГГц

    # --- п. 5. Сцинтилляция на L1 ----------------------------------------------
    res["m_L1"] = math.exp(5.69 * math.exp(-3.055 * S4) + 0.292 * math.exp(0.344 * S4))
    res["Pfluc_L1"] = 27.5 * S4 ** 1.26                       # дБ
    # P(I < 0.1) — регуляризованная нижняя гамма P(m, mI), I = 10^(-10/10) = 0.1
    res["P_fade10"] = float(gammainc(res["m_L1"], res["m_L1"] * 0.1) * 100.0)   # %

    # --- п. 6. S4 на частоте f_s: S4 ∝ f^(-1.5), ν = 1.5 (P.531-16, разд. 5.1)
    res["S4_f"] = S4 * (F_L1_MHZ / (f_s * 1e3)) ** 1.5        # f_s: ГГц → МГц

    # --- п. 7. Когерентное накопление ------------------------------------------
    c_kms = C / 1e3                                           # км/с
    res["mu_max"] = F_L1_MHZ * 1e6 * vsat ** 2 / (c_kms * hsat)   # Гц/с
    res["x_1dB"] = brentq(lambda x: 10.0 * math.log10(_G(x)) + 1.0,
                          1e-3, 20.0, xtol=1e-12, rtol=8.9e-16)
    res["T_1dB"] = math.sqrt(res["x_1dB"] / res["mu_max"]) * 1e3   # мс

    # --- п. 8. Платформы в стратосфере (Rэ = 8500 км) ---------------------------
    r_pl = RE_EFF + Hp                                        # км
    res["hmin_500"] = r_pl * math.cos(500.0 / (2.0 * RE_EFF)) - RE_EFF   # км
    res["d_trop"] = 2.0 * RE_EFF * math.acos((RE_EFF + 11.0) / r_pl)     # км

    # --- п. 9. Водяной пар по ГНСС ----------------------------------------------
    gm = 9.784 * (1.0 - 0.00266 * math.cos(math.radians(2.0 * lat)) - 0.00028 * hs_g)
    res["ZHD"] = 1e-6 * (287.0 / gm) * 77.604 * ps            # м, ф. (24a) P.834-9
    zwd_mm = (ZTD - res["ZHD"]) * 1e3
    res["ZWD_mm"] = zwd_mm                                    # мм
    res["Tm"] = 70.2 + 0.72 * Ts                              # К, Bevis, разд. 6
    # Константы Bevis табл. 1 («Present study»): k1, k2 в К/мбар, k3 в К²/мбар
    k1, k2, k3 = 77.60, 70.4, 3.739e5
    k2p = (k2 - 0.622 * k1) / 100.0                           # К/Па (k2' с учётом деления на 100)
    res["Pi"] = 1e6 / (1000.0 * 461.5 * (k3 / 100.0 / res["Tm"] + k2p))
    res["IWV"] = res["Pi"] * zwd_mm                           # мм

    # Метод книги (прил. Б): Саастамойнен, Tm = 50.4 + 0.789·Ts, константы Thayer
    zhd_saast = 0.0022768 * ps / (1.0 - 0.00266 * math.cos(math.radians(2.0 * lat))
                                  - 0.00028 * hs_g)           # м
    tm_book = 50.4 + 0.789 * Ts                               # К
    pi_book = 1e6 / (1000.0 * 461.5 * (3776.0 / tm_book + 0.1652))
    res["IWV_book"] = pi_book * (ZTD - zhd_saast) * 1e3       # мм
    res["dIWV_pct"] = 100.0 * (res["IWV"] / res["IWV_book"] - 1.0)   # %

    return res


# ------------------------------------------------------------------ make_plots
def make_plots(v, res, outdir=None):
    """Графики ДЗ-8: профиль Ne(h) слоя Чепмена и Δr(f) для наклонного TEC.

    Возвращает список путей к png (figures/, dpi=150).
    """
    plt = setup_mpl()
    out = (pathlib.Path(outdir) if outdir
           else pathlib.Path(__file__).resolve().parents[2] / "figures")
    out.mkdir(parents=True, exist_ok=True)

    Nm, hm, H = float(v["Nm"]), float(v["hm"]), float(v["H"])
    nvar = _variant_num(v)
    vt = f", вариант {nvar}" if nvar else ""
    paths = []

    # --- 1. Профиль Ne(h), 0..2000 км, semilog-y ------------------------------
    h = np.arange(0.0, H_ION_KM + STEP_KM / 2.0, STEP_KM)
    Ne = chapman(h, Nm, hm, H)
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.semilogy(h, np.maximum(Ne, 1e-2), lw=2, color="tab:blue", label="слой Чепмена")
    ax.axvline(hm, color="tab:red", ls="--", lw=1.5,
               label=rf"$h_m$ = {hm:g} км; $N_m$ = {Nm:.2e} м$^{{-3}}$")
    ax.set_xlabel("Высота h, км")
    ax.set_ylabel(r"Электронная концентрация $N_e$, м$^{-3}$")
    ax.set_title(f"ДЗ-8{vt}: профиль слоя Чепмена (H = {H:g} км)")
    ax.set_xlim(0.0, H_ION_KM)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    p = out / "dz8_chapman_ne.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(str(p))

    # --- 2. Ошибка дальности Δr(f) для наклонного TEC, log-log ----------------
    tec_el = float(res["TEC_s"]) * TECU                       # эл./м²
    f_ghz = np.logspace(0.0, 1.0, 400)                        # 1..10 ГГц
    dr = C * 1.345e-7 * tec_el / (f_ghz * 1e9) ** 2           # м
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.loglog(f_ghz, dr, lw=2, color="tab:blue",
              label=r"$\Delta r = c \cdot 1{,}345\cdot10^{-7}\,\mathrm{TEC}/f^2$")
    for f_mhz, name, col in ((F_L1_MHZ, "L1", "tab:red"),
                             (F_L2_MHZ, "L2", "tab:green"),
                             (F_L5_MHZ, "L5", "tab:purple")):
        dr_n = C * 1.345e-7 * tec_el / (f_mhz * 1e6) ** 2
        ax.plot(f_mhz / 1e3, dr_n, "o", ms=6, color=col)
        ax.annotate(f"{name}: {dr_n:.2f} м", (f_mhz / 1e3, dr_n),
                    textcoords="offset points", xytext=(8, -4),
                    fontsize=9, color=col)
    ax.set_xlabel("Частота f, ГГц")
    ax.set_ylabel("Ионосферная ошибка дальности Δr, м")
    ax.set_title(f"ДЗ-8{vt}: Δr(f) при TEC = {res['TEC_s']:.1f} TECU, "
                 f"β = {float(v['beta']):g}°")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    p = out / "dz8_dr_freq.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(str(p))

    return paths
