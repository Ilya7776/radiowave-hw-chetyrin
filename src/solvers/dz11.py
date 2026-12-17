# -*- coding: utf-8 -*-
"""ДЗ-11. Оптическая линия «ГСО – Земля» на 1550 нм.

Источники формул:
- профиль Хуфнагеля-Вэлли, дисперсия Рытова, индекс мерцаний нисходящей линии:
  Carrasco-Casado A., Mata-Calvo R. Free-space optical links for space
  communication networks // Springer Handbook of Optical Networks. Cham :
  Springer, 2020. P. 1057-1103, разд. 8.2.2, ф. (8.22), (8.23), (8.25)
  (DOI 10.1007/978-3-030-16250-4_34, arXiv:2012.13166);
- радиус Фрида r0 = [0.423 k0^2 sec(zeta) * int Cn2 dh]^(-3/5):
  Rec. ITU-R P.1621-2, разд. 5.1.2, ф. (8a);
- модель Ким (ослабление в дымке/тумане по видимости): Awan M. S. et al.
  Characterization of Fog and Snow Attenuations for Free-Space Optical
  Propagation // Journal of Communications. 2009. Vol. 4, N 8. P. 533-545,
  ф. (4), (6) (с. 539);
- СКО угла наклона sigma_накл^2 = 0.182 (D/r0)^(5/3) (lambda/D)^2:
  Kaushal H., Kaddoum G. Optical Communication in Space: Challenges and
  Mitigation Techniques // IEEE Communications Surveys & Tutorials. 2017.
  Vol. 19, N 1, п. (VII) «Atmospheric seeing», ф. (23), (24) (arXiv:1705.10630);
- воздушная масса Касттена-Янга: Kasten F., Young A. T. Revised optical air
  mass tables and approximation formula // Applied Optics. 1989. Vol. 28,
  N 22, ф. (22) (в условии - запись через угол места);
- усиление апертур, уравнение связи, логнормальная модель замираний,
  разнесение станций - формулы даны в условии ДЗ-11 (dz11_optical_link.md).
- П. 9, закон распределения числа фотонов когерентного света - ПУАССОН:
  для когерентного состояния поля |alpha> P(n) = e^(-n) * n^n / n!
  (Loudon R. The Quantum Theory of Light. 3rd ed. Oxford : Oxford Univ.
  Press, 2000, гл. 2 «Photons», когерентные состояния, ISBN 978-0-19-850177-0;
  дробовой шум когерентного излучения - Goodman J. W. Statistical Optics.
  2nd ed. Wiley, 2015, разд. 9.1-9.2, ISBN 978-1-119-09496-4).
"""
import math
import pathlib

import numpy as np
from scipy.stats import norm, poisson

from common import C, H_PL, R_EARTH, setup_mpl

# ------------------------------------------------------------ константы условия
LAM = 1.55e-6                          # длина волны, м (1550 нм)
ETA = 0.55                             # КИП обеих апертур
N_REQ = 11.3                           # N_треб, фотонов на бит
P_TX_DBM = 10.0 * math.log10(2000.0)   # мощность передатчика 2 Вт, дБм
LOPT, LNAV, LJIT = -3.0, -1.5, -0.5    # L_опт, L_нав, L_дрож, дБ (со знаком минус)
LAGE, LALI = 1.5, 1.0                  # потери на старение и юстировку, дБ
H_GSO = 35786.0                        # высота ГСО, км
W_HV = 21.0                            # скорость ветра в профиле Хуфнагеля-Вэлли, м/с
H_MAX, DH = 30000.0, 1.0               # интеграл Cn2: 0-30 км с шагом 1 м
D_UP = 0.30                            # апертура восходящей линии, м (условие)
ETA_DET = 0.5                          # квантовая эффективность детектора
T_C = 1.0e-6                           # длительность такта, с
P_LT = 1.0e-3                          # вероятность ложной тревоги
AVAIL = 0.99                           # требуемая доступность при разнесении
CLOUD_DB = 12.0                        # дополнительные потери в облаке, дБ
ELL_DIV = 500.0                        # масштаб корреляции станций l, км
LAM_CLEAR_NM = 1550.0                  # длины волн для модели Ким, нм
LAM_HAZE_NM = 850.0


# ------------------------------------------------------------------- функции
def aper_gain_db(D):
    """Усиление апертуры G = eta*(pi*D/lambda)^2, дБ."""
    return 10.0 * math.log10(ETA * (math.pi * D / LAM) ** 2)


def kim_q(V):
    """Показатель q модели Ким по видимости V, км (Awan et al., ф. (6))."""
    if V > 50.0:
        return 1.6
    if V > 6.0:
        return 1.3
    if V > 1.0:
        return 0.16 * V + 0.34
    if V > 0.5:
        return V - 0.5
    return 0.0


def kim_gamma(V, lam_nm):
    """Удельное ослабление gamma = 4.343*alpha_P, дБ/км (Awan et al., ф. (4))."""
    alpha_p = (3.912 / V) * (lam_nm / 550.0) ** (-kim_q(V))
    return 4.343 * alpha_p


def cn2_terms(h, A):
    """Слагаемые профиля Хуфнагеля-Вэлли (Carrasco-Casado, ф. (8.22)) и сумма.

    h - высота, м (векторно); A - приземное значение Cn2, м^-2/3:
    0.00594*(W/27)^2*(1e-5 h)^10*exp(-h/1000) + 2.7e-16*exp(-h/1500)
    + A*exp(-h/100).
    """
    h = np.asarray(h, dtype=float)
    t1 = 0.00594 * (W_HV / 27.0) ** 2 * (1e-5 * h) ** 10 * np.exp(-h / 1000.0)
    t2 = 2.7e-16 * np.exp(-h / 1500.0)
    t3 = A * np.exp(-h / 100.0)
    return t1, t2, t3, t1 + t2 + t3


def cn2_hv(h, A):
    """Профиль Хуфнагеля-Вэлли Cn2(h), м^-2/3; h в метрах (векторно)."""
    return cn2_terms(h, A)[3]


def scint_index(sR2):
    """Индекс мерцаний sigma_I^2 (Carrasco-Casado, ф. (8.25)), точечный приёмник.

    sR2 - дисперсия Рытова sigma_R^2; sigma_R^(12/5) = (sigma_R^2)^(6/5).
    """
    x = sR2 ** (6.0 / 5.0)                               # sigma_R^(12/5)
    t1 = 0.49 * sR2 / (1.0 + 1.11 * x) ** (7.0 / 6.0)
    t2 = 0.51 * sR2 / (1.0 + 0.69 * x) ** (5.0 / 6.0)
    return math.exp(t1 + t2) - 1.0


def turbulence(A, el_deg):
    """Интегралы профиля Cn2 (0-30 км, шаг 1 м, трапеции), r0 и sigma_R^2.

    Возвращает словарь: r0_zen (зенит), sR2_zen (зенит), sR2_eps (угол el).
    """
    hh = np.arange(0, int(H_MAX) + 1, dtype=float)       # 0..30000 м, шаг 1 м
    prof = cn2_hv(hh, A)
    tr = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    i0 = float(tr(prof, hh))                             # int Cn2 dh
    i56 = float(tr(prof * hh ** (5.0 / 6.0), hh))        # int Cn2 h^(5/6) dh
    k0 = 2.0 * math.pi / LAM
    zeta = math.radians(90.0 - el_deg)
    sec = 1.0 / math.cos(zeta)
    return {
        "r0_zen": (0.423 * k0 ** 2 * i0) ** (-0.6),                  # зенит: sec = 1
        "sR2_zen": 2.25 * k0 ** (7.0 / 6.0) * i56,
        "sR2_eps": 2.25 * k0 ** (7.0 / 6.0) * sec ** (11.0 / 6.0) * i56,
    }


# ------------------------------------------------------------------- решение
def solve(v):
    """v: Dt, Dr (м), el (°), tau550, Acn (м^-2/3), Vc, Vf (км), Rb (Гбит/с),
    A1, dkm (км), Ps (дБм), nb (фотонов за такт)."""
    Dt, Dr = float(v["Dt"]), float(v["Dr"])
    el = float(v["el"])
    tau550, Acn = float(v["tau550"]), float(v["Acn"])
    Vc, Vf = float(v["Vc"]), float(v["Vf"])
    Rb = float(v["Rb"])
    A1, dkm = float(v["A1"]), float(v["dkm"])
    Ps, nb = float(v["Ps"]), float(v["nb"])
    thr = math.radians(el)

    # --- п. 1. Апертуры, энергия фотона, требуемая мощность -----------------
    Gt_dB = aper_gain_db(Dt)
    Gr_dB = aper_gain_db(Dr)
    Gt = ETA * (math.pi * Dt / LAM) ** 2
    theta_urad = math.sqrt(8.0 / Gt) * 1e6               # полуугол пучка, мкрад
    Eph = H_PL * C / LAM                                 # энергия фотона, Дж
    Preq = N_REQ * Eph * Rb * 1e9                        # Вт (Rb в Гбит/с)
    Pthr_dBm = 10.0 * math.log10(Preq / 1e-3)

    # --- п. 2. Атмосфера: масса Касттена-Янга, Рэлей, аэрозоль ---------------
    m_air = 1.0 / (math.sin(thr) + 0.50572 * (el + 6.08) ** -1.6364)
    lam_um = LAM * 1e6                                   # 1.55 мкм
    tauR = 0.008569 * lam_um ** -4 * (1.0 + 0.0113 * lam_um ** -2
                                      + 0.00013 * lam_um ** -4)
    tauA = tau550 * (1550.0 / 550.0) ** -1.3
    Latm_dB = 4.343 * m_air * (tauR + tauA)

    # --- п. 3. Модель Ким: дымка (ясно) и туман, 1550 и 850 нм ---------------
    gk_clear_1550 = kim_gamma(Vc, LAM_CLEAR_NM)
    gk_clear_850 = kim_gamma(Vc, LAM_HAZE_NM)
    q_fog = kim_q(Vf)
    gk_fog_1550 = kim_gamma(Vf, LAM_CLEAR_NM)
    gk_fog_850 = kim_gamma(Vf, LAM_HAZE_NM)

    # --- п. 4. Турбулентность: r0, дисперсия Рытова и мерцания ---------------
    turb = turbulence(Acn, el)
    r0_zen, sR2_zen = turb["r0_zen"], turb["sR2_zen"]
    sR2_eps = turb["sR2_eps"]
    sI2_zen = scint_index(sR2_zen)
    sI2_eps = scint_index(sR2_eps)

    # --- п. 5. Восходящая линия: дрожь пучка, D = 0.30 м (r0 зенита) ---------
    G_up = ETA * (math.pi * D_UP / LAM) ** 2
    theta_up_rad = math.sqrt(8.0 / G_up)                 # рад
    sig_tilt2 = 0.182 * (D_UP / r0_zen) ** (5.0 / 3.0) * (LAM / D_UP) ** 2  # рад^2
    sig_tilt = math.sqrt(sig_tilt2) * 1e6                # мкрад
    theta_up = theta_up_rad * 1e6                        # мкрад
    # средние потери наведения: множитель 1/(1 + 4 sigma_накл^2 / theta^2) в дБ
    Lnav_up = 10.0 * math.log10(1.0 / (1.0 + 4.0 * sig_tilt2 / theta_up_rad ** 2))

    # --- п. 6. Бюджет ГСО - Земля --------------------------------------------
    r = math.sqrt((R_EARTH + H_GSO) ** 2 - (R_EARTH * math.cos(thr)) ** 2) \
        - R_EARTH * math.sin(thr)                        # км
    Lsv = 20.0 * math.log10(LAM / (4.0 * math.pi * r * 1e3))   # r в метрах
    Ppr = P_TX_DBM + Gt_dB + Lsv + Gr_dB + LOPT + LNAV - Latm_dB + LJIT
    Mzap = Ppr - Pthr_dBm

    # --- п. 7. Запас на мерцания (sI2_eps для угла места) --------------------
    s2 = math.log(1.0 + sI2_eps)
    s = math.sqrt(s2)
    z_p = norm.isf(P_LT)                                 # Q^-1(0.001) = 3.0902
    Z_p = 4.343 * (s2 / 2.0 + z_p * s)
    Mreal = Mzap - LAGE - LALI
    P_out = 0.5 * math.erfc(((Mreal - CLOUD_DB) / 4.343 - s2 / 2.0)
                            / (s * math.sqrt(2.0)))

    # --- п. 8. Разнесение станций --------------------------------------------
    N_ind = 1
    while 1.0 - (1.0 - A1) ** N_ind < AVAIL:
        N_ind += 1
    A3 = 1.0 - (1.0 - A1) ** 3
    rho = math.exp(-dkm / ELL_DIV)
    A2_corr = 1.0 - (1.0 - A1) ** 2 - rho * A1 * (1.0 - A1)

    # --- п. 9. Счёт фотонов (Пуассон для когерентного света) -----------------
    P_s_W = 10.0 ** ((Ps - 30.0) / 10.0)                 # дБм -> Вт
    ns = ETA_DET * P_s_W * T_C / Eph
    # точный порог: наименьшее k с P(K >= k | H0) <= P_лт, K ~ Poisson(nb)
    k_exact = 1
    while float(poisson.sf(k_exact - 1, nb)) > P_LT:
        k_exact += 1
    Pd_exact = float(poisson.sf(k_exact - 1, ns + nb))
    k_gauss = nb + norm.isf(P_LT) * math.sqrt(nb)        # НЕ округлять
    Pd_gauss = float(norm.sf((k_gauss - nb - ns) / math.sqrt(nb + ns)))

    return {
        # п. 1
        "Gt_dB": Gt_dB, "Gr_dB": Gr_dB, "theta_urad": theta_urad,
        "Eph": Eph, "Pthr_dBm": Pthr_dBm,
        # п. 2
        "m_air": m_air, "tauR": tauR, "tauA": tauA, "Latm_dB": Latm_dB,
        # п. 3
        "gk_clear_1550": gk_clear_1550, "gk_clear_850": gk_clear_850,
        "q_fog": q_fog, "gk_fog_1550": gk_fog_1550, "gk_fog_850": gk_fog_850,
        # п. 4
        "r0_zen": r0_zen, "sR2_zen": sR2_zen, "sI2_zen": sI2_zen,
        "sR2_eps": sR2_eps, "sI2_eps": sI2_eps,
        # п. 5
        "sig_tilt": sig_tilt, "theta_up": theta_up, "Lnav_up": Lnav_up,
        # п. 6
        "r": r, "Lsv": Lsv, "Ppr": Ppr, "Mzap": Mzap,
        # п. 7
        "Z_p": Z_p, "Mreal": Mreal, "P_out": P_out,
        # п. 8
        "N_ind": N_ind, "A3": A3, "rho": rho, "A2_corr": A2_corr,
        # п. 9
        "ns": ns, "k_exact": k_exact, "Pd_exact": Pd_exact,
        "k_gauss": k_gauss, "Pd_gauss": Pd_gauss,
    }


# ------------------------------------------------------------------ make_plots
def make_plots(v, res, outdir=None, variant=33):
    """График профиля Хуфнагеля-Вэлли Cn2(h) варианта (log-y, 0-30 км).

    Сохраняет figures/dz11_cn2.png (dpi=150), возвращает список путей.
    """
    plt = setup_mpl()
    root = pathlib.Path(__file__).resolve().parents[2]
    outdir = pathlib.Path(outdir) if outdir is not None else root / "figures"
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []

    A = float(v["Acn"])
    el = float(v["el"])
    hh = np.arange(0.0, H_MAX + DH, DH)                  # 0..30000 м
    t1, t2, t3, prof = cn2_terms(hh, A)

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.semilogy(hh, prof, color="tab:blue", lw=2.0, zorder=5,
                label="$C_n^2(h)$ — профиль Хуфнагеля–Вэлли")
    ax.semilogy(hh, t1, color="tab:orange", lw=1.0, ls="--",
                label="верхний слой (максимум $\\approx$ 10 км)")
    ax.semilogy(hh, t2, color="tab:green", lw=1.0, ls="--",
                label="фон $2.7\\cdot10^{-16}e^{-h/1500}$")
    ax.semilogy(hh, t3, color="tab:red", lw=1.0, ls="--",
                label="приземный слой $A\\,e^{-h/100}$")
    ax.axvline(10000.0, color="0.55", ls=":", lw=1.0)
    ax.set_xlim(0.0, H_MAX)
    ax.set_ylim(2e-22, 1e-13)
    ax.set_xlabel("Высота $h$, м")
    ax.set_ylabel("$C_n^2$, м$^{-2/3}$")
    ax.set_title(f"ДЗ-11, вариант {variant}: профиль Хуфнагеля–Вэлли, "
                 f"$\\varepsilon$ = {el:g}°")
    info = (f"$r_0$ (зенит) = {res['r0_zen']:.3f} м\n"
            f"$\\sigma_R^2$ (зенит) = {res['sR2_zen']:.4f}\n"
            f"$\\sigma_I^2$ ($\\varepsilon$) = {res['sI2_eps']:.4f}")
    ax.text(0.98, 0.97, info, transform=ax.transAxes, ha="right", va="top",
            fontsize=9, bbox=dict(boxstyle="round", fc="white", alpha=0.85))
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(loc="upper right", fontsize=8, bbox_to_anchor=(1.0, 0.78))
    fig.tight_layout()
    p = outdir / "dz11_cn2.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(str(p))

    return paths
