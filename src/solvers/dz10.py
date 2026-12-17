# -*- coding: utf-8 -*-
"""ДЗ-10. Замирания, доплеровский дрейф, предсказатели фазы, адаптивный Калман.

Источники формул:
- закон Райса: при райсовских замираниях с фактором K (в разах) мощность
  p = r² распределена так, что P(p < x) = 1 - Q_1(sqrt(2K), sqrt(2(K+1)x)),
  где Q_1(a, b) - функция Маркума. В Python Q_1(a, b) = scipy.stats.ncx2.sf(b², 2, a²)
  (хвост нецентрального хи-квадрат с df = 2 и нецентральностью a² = 2K);
  тот же приём использован в ДЗ-9 (src/solvers/dz9.py);
- рэлеевские замирания (средняя мощность = 1): P(p < x) = 1 - exp(-x);
- логнормальные медленные замирания: уровень в дБ ~ N(0, sig_ln²), запас
  через квантиль нормального закона (scipy.stats.norm.ppf);
- уравнения фильтра Калмана (прогноз -> невязка -> коррекция, и обратный
  порядок в п. 3) - стандартная матричная форма, см. любой учебник
  (напр., R. G. Brown, P. Y. C. Hwang, "Introduction to Random Signals and
  Applied Kalman Filtering", Wiley, гл. о дискретном фильтре Калмана);
- остальное - формулы, данные в условии ДЗ-10 (доплеровское ускорение при
  зенитном пролёте, генератор фазы, наивный/Калман/ридж-предсказатели,
  адаптивный фильтр с масштабом s по среднему nu²/S).
"""
import math
import pathlib

import numpy as np
from scipy.optimize import brentq
from scipy.stats import ncx2, norm

from common import setup_mpl

# ---------------------------------------------------------------- константы
MU_E = 3.986e5          # гравитационный параметр Земли, км³/с² (условие)
R_E = 6371.0            # радиус Земли, км (условие)
C_KMS = 299792.458      # скорость света, км/с (условие)
NW = 5999               # число приращений d_t (t = 1..5999)
NP3 = 6000              # длина ряда фазы п. 3 (k = 0..5999)
DT3 = 0.01              # шаг по времени п. 3, с
W_STD = 0.05            # СКО шума приращений w_t, рад
QDRIFT = 0.2            # параметр квадратичного дрейфа (phi += 0.5*QDRIFT*t²)
FRAC = 0.6              # доля обучения / граница отложенной части
P_RIDGE = 8             # глубина авторегрессии ридж-предсказателя
LAM = 1e-3              # параметр регуляризации риджа
N4 = 500                # число точек п. 4
T_END = 10.0            # длительность ряда п. 4, с
Q_KF4 = 0.5             # q в п. 4
S_MIN, S_MAX = 1.0, 400.0   # пределы масштаба s адаптивного фильтра
N_AVG = 8               # окно усреднения nu²/S


# --------------------------------------------------- п. 3: данные и фильтры
def phase_experiment(v):
    """Генерация ряда фазы и прогнозы трёх предсказателей (п. 3).

    Возвращает (phi, y, kal_pred, ridge_pred, t_arr, holdout):
    phi - истинная фаза (NP3 точек), y - измерения (unwrap(wrap(phi + n))),
    kal_pred[k] = phî_{k+1} (Калман), ridge_pred - массив с NaN, валидный
    на примерах t = P_RIDGE..NP3-2, t_arr = 0.01·k, holdout - индексы k
    отложенной части (k = int(FRAC·NP3) .. NP3-2).
    """
    rho, sign = float(v["rho"]), float(v["sign"])
    seed = int(v["seed"])

    # Генератор: сначала 5999 нормальных чисел для w_t ПО ОДНОМУ, затем ОДНИМ
    # вызовом 6000 чисел шума n (порядок вызовов фиксирован условием).
    rng = np.random.default_rng(seed)
    w = W_STD * np.array([rng.normal() for _ in range(NW)])   # w_t ~ N(0, 0.05²)
    n = rng.normal(0.0, sign, NP3)

    # Приращения d_t = rho·d_{t-1} + w_t, d_0 = 0 (t = 1..5999).
    d = np.empty(NW)
    d_prev = 0.0
    for i in range(NW):
        d_prev = rho * d_prev + w[i]
        d[i] = d_prev

    # Истинная фаза: phi_k = sum_{j<=k} d_j + 0.5·QDRIFT·t², t = 0.01·k.
    k = np.arange(NP3)
    t_arr = DT3 * k
    phi = np.concatenate(([0.0], np.cumsum(d))) + 0.5 * QDRIFT * t_arr ** 2

    # Измерение: y = unwrap(wrap(phi + n)), wrap в [-pi, pi) через angle(exp(jx)).
    y = np.unwrap(np.angle(np.exp(1j * (phi + n))))

    # --- наивный предсказатель: phî_{k+1} = y_k -----------------------------
    holdout = np.arange(int(FRAC * NP3), NP3 - 1)      # k = 3600..5998
    err_naive = y[holdout] - phi[holdout + 1]

    # --- фильтр Калмана: коррекция по y_k, затем прогноз --------------------
    F = np.array([[1.0, DT3], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    I2 = np.eye(2)
    q = W_STD ** 2 / DT3 ** 3
    Q = q * np.array([[DT3 ** 3 / 3.0, DT3 ** 2 / 2.0],
                      [DT3 ** 2 / 2.0, DT3]])
    r = sign ** 2
    x = np.array([y[0], 0.0])
    P = np.eye(2)
    kal_pred = np.empty(NP3)
    for kk in range(NP3):
        # коррекция по измерению y_k
        nu = y[kk] - float((H @ x)[0])
        S = float((H @ P @ H.T)[0, 0]) + r
        K = (P @ H.T) / S                      # (2,1)
        x = x + (K.flatten() * nu)             # x (2,)
        P = (I2 - K @ H) @ P
        # прогноз на следующий шаг -> phî_{k+1}
        x = F @ x
        P = F @ P @ F.T + Q
        kal_pred[kk] = x[0]
    err_kal = kal_pred[holdout] - phi[holdout + 1]

    # --- ридж-регрессия: p = 8 последних приращений y ------------------------
    dy = np.diff(y)                            # dy[j-1] = Δy_j = y_j - y_{j-1}
    ts = np.arange(P_RIDGE, NP3 - 1)           # примеры t = 8..5998
    rows = ts[:, None] - np.arange(P_RIDGE, 0, -1)[None, :]   # t-8..t-1
    X = dy[rows]                               # строки [Δy_{t-7}..Δy_t]
    g = phi[ts + 1] - y[ts]                    # цель phi_{t+1} - y_t
    train = ts < int(FRAC * NP3)               # обучение по первым 60 %
    XtX = X[train].T @ X[train]
    Xtg = X[train].T @ g[train]
    what = np.linalg.solve(XtX + LAM * np.eye(P_RIDGE), Xtg)
    ridge_pred = np.full(NP3, np.nan)
    ridge_pred[ts + 1] = y[ts] + X @ what      # phî_{t+1} = y_t + ŵ·Δy_t
    err_ridge = ridge_pred[ts[~train] + 1] - phi[ts[~train] + 1]

    extras = {"err_naive": err_naive, "err_kal": err_kal, "err_ridge": err_ridge,
              "n": n}
    return phi, y, kal_pred, ridge_pred, t_arr, holdout, extras


# --------------------------------------------- п. 4: адаптивный фильтр Калман
def maneuver_experiment(v):
    """Ряд фазы с манёвром (п. 4) и оценки классического/адаптивного фильтров.

    Возвращает (t4, phi4, z4, est_kf, est_ad): оба фильтра видят ОДНИ И ТЕ ЖЕ
    измерения z4 (шум генерируется одним вызовом rng при зерне seed4).
    """
    sman = float(v["sman"])
    seed4 = int(v.get("seed4", 1007))          # вариант 0: зерно п. 4 = 1007

    t4 = np.linspace(0.0, T_END, N4)
    dt4 = T_END / (N4 - 1)
    phi4 = 0.5 * t4 + 0.3 * np.sin(2.0 * t4) \
        + 1.5 * np.exp(-((t4 - 7.0) ** 2) / 0.15)

    rng4 = np.random.default_rng(seed4)
    noise = rng4.normal(0.0, sman, N4)
    z4 = phi4 + noise

    est_kf = _kf4_run(z4, sman, dt4, adaptive=False)
    est_ad = _kf4_run(z4, sman, dt4, adaptive=True)
    return t4, phi4, z4, noise, est_kf, est_ad


def _kf4_run(z, sman, dt4, adaptive):
    """Фильтр п. 4: Q = q·s·[[Δt⁴/4, Δt³/2],[Δt³/2, Δt²]], q = 0.5, r = σ².

    Порядок шага: прогноз, невязка nu = z - H·x_pred, S = H·P·Hᵀ + r,
    коррекция. Классический: s = 1. Адаптивный: после вычисления nu и S
    s = min(400, max(1, mean по 8 последним nu²/S)); новый s действует
    СО СЛЕДУЮЩЕГО шага. Оценка фазы - состояние после коррекции.
    """
    F = np.array([[1.0, dt4], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    I2 = np.eye(2)
    Qbase = np.array([[dt4 ** 4 / 4.0, dt4 ** 3 / 2.0],
                      [dt4 ** 3 / 2.0, dt4 ** 2]])
    r = sman ** 2
    x = np.array([z[0], 0.0])
    P = np.diag([r, 1.0])
    s = 1.0
    hist = []                                  # история nu²/S
    est = np.empty(len(z))
    for kk in range(len(z)):
        # прогноз (масштаб s - текущий, т.е. с прошлого шага)
        Q = Q_KF4 * s * Qbase
        x = F @ x
        P = F @ P @ F.T + Q
        # невязка и коррекция
        nu = z[kk] - float((H @ x)[0])
        S = float((H @ P @ H.T)[0, 0]) + r
        K = (P @ H.T) / S
        x = x + (K.flatten() * nu)
        P = (I2 - K @ H) @ P
        est[kk] = x[0]
        # адаптация масштаба (вступает в силу со следующего шага)
        if adaptive:
            hist.append(nu * nu / S)
            s = min(S_MAX, max(S_MIN, float(np.mean(hist[-N_AVG:]))))
    return est


# ------------------------------------------------------------------ решение
def solve(v):
    """v: Kdb (дБ), sigln (дБ), hs (км), f0 (ГГц), Tms (мс), rho, sign (рад),
    seed (п. 3), sman (рад, п. 4), seed4 (зерно п. 4; у варианта 0 нет ->
    1007 по правилу из условия)."""
    Kdb = float(v["Kdb"])
    sigln = float(v["sigln"])
    hs = float(v["hs"])
    f0 = float(v["f0"])
    Tms = float(v["Tms"])
    sman = float(v["sman"])

    # --- п. 1. Замирания ----------------------------------------------------
    K = 10.0 ** (Kdb / 10.0)                           # фактор Райса, разы
    P_ray10 = 1.0 - math.exp(-0.1)                     # P(p < 0.1), Рэлей
    # Райс: P(p < x) = 1 - Q1(sqrt(2K), sqrt(2(K+1)x)) = ncx2.cdf(2(K+1)x, 2, 2K)
    P_rice10 = float(ncx2.cdf(2.0 * (K + 1.0) * 0.1, 2, 2.0 * K))
    # запас 99 %: P(p < 10^(-Z/10)) = 0.01 -> Z = -10·lg(x_0.01)
    Z_ray99 = -10.0 * math.log10(-math.log(0.99))      # 1 - e^{-x} = 0.01
    x_rice = brentq(lambda xx: float(ncx2.cdf(2.0 * (K + 1.0) * xx, 2, 2.0 * K))
                    - 0.01, 1e-9, 100.0, xtol=1e-15, rtol=8.9e-16)
    Z_rice99 = -10.0 * math.log10(x_rice)
    # логнормальная: уровень в дБ ~ N(0, sigln²); P(уровень < -Z) = 0.01
    Z_ln99 = -float(norm.ppf(0.01)) * sigln            # 2.3263·sigln

    # --- п. 2. Доплеровский дрейф -------------------------------------------
    vsat = math.sqrt(MU_E / (R_E + hs))                # км/с
    mu = (f0 * 1e9) / C_KMS * (R_E * vsat ** 2) / ((R_E + hs) * hs)  # Гц/с
    Tc_ms = 1000.0 / math.sqrt(mu)                     # T_c = 1/sqrt(fdot), мс
    T = Tms * 1e-3                                     # с
    df_T = mu * T                                      # Гц
    ratio_T = mu * T * T                               # Δf/δf = fdot·T²
    f1000 = f0 * 1000.0 / mu                           # ГГц (fdot = 1000 Гц/с)

    # --- п. 3. Предсказатели фазы -------------------------------------------
    _, _, _, _, _, _, ex = phase_experiment(v)
    sig_naive = float(np.sqrt(np.mean(ex["err_naive"] ** 2)))
    sig_kal = float(np.sqrt(np.mean(ex["err_kal"] ** 2)))
    sig_ridge = float(np.sqrt(np.mean(ex["err_ridge"] ** 2)))
    gain_kal = 100.0 * (1.0 - sig_kal / sig_naive)     # %, относительно наивного
    gain_ridge = 100.0 * (1.0 - sig_ridge / sig_naive)
    cos_ridge = float(np.mean(1.0 - np.cos(ex["err_ridge"])))

    # --- п. 4. Адаптивный Калман --------------------------------------------
    _, phi4, _, noise, est_kf, est_ad = maneuver_experiment(v)
    rms_raw = float(np.sqrt(np.mean(noise ** 2)))
    rms_kf = float(np.sqrt(np.mean((est_kf - phi4) ** 2)))
    rms_ad = float(np.sqrt(np.mean((est_ad - phi4) ** 2)))
    gain_ad = 100.0 * (1.0 - rms_ad / rms_kf)          # %, относительно классического

    return {
        # п. 1
        "K": K, "P_ray10": P_ray10, "P_rice10": P_rice10,
        "Z_ray99": Z_ray99, "Z_rice99": Z_rice99, "Z_ln99": Z_ln99,
        # п. 2
        "vsat": vsat, "mu": mu, "Tc_ms": Tc_ms, "df_T": df_T,
        "ratio_T": ratio_T, "f1000": f1000,
        # п. 3
        "sig_naive": sig_naive, "sig_kal": sig_kal, "sig_ridge": sig_ridge,
        "gain_kal": gain_kal, "gain_ridge": gain_ridge, "cos_ridge": cos_ridge,
        # п. 4
        "rms_raw": rms_raw, "rms_kf": rms_kf, "rms_ad": rms_ad,
        "gain_ad": gain_ad,
    }


# ---------------------------------------------------------------- make_plots
def make_plots(v, res, outdir=None, variant=33):
    """Два графика ДЗ-10: предсказатели фазы (п. 3) и адаптивный Калман (п. 4).

    Сохраняет figures/dz10_phase_pred.png и figures/dz10_adaptive_kf.png
    (dpi=150), возвращает список путей. Данные пп. 3-4 генерируются заново
    из v (те же зерна, поэтому ряды совпадают с solve).
    """
    plt = setup_mpl()
    root = pathlib.Path(__file__).resolve().parents[2]
    outdir = pathlib.Path(outdir) if outdir is not None else root / "figures"
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []

    # --- 1. Предсказатели фазы (п. 3): первые 600 точек ----------------------
    phi, y, kal_pred, ridge_pred, t_arr, holdout, _ = phase_experiment(v)
    nshow = 600
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.plot(t_arr[:nshow], y[:nshow], color="0.75", lw=0.8,
            label="измерения $y_k$")
    ax.plot(t_arr[:nshow], phi[:nshow], color="k", lw=1.6,
            label="истинная фаза $\\varphi_k$")
    ax.plot(t_arr[1:nshow + 1], kal_pred[:nshow], color="tab:blue", lw=1.2,
            label="прогноз Калмана $\\hat\\varphi_{k+1}$")
    ts_vis = np.arange(8, nshow)
    ax.plot(t_arr[ts_vis + 1], ridge_pred[ts_vis + 1], color="tab:red", lw=1.2,
            ls="--", label="прогноз ридж $\\hat\\varphi_{t+1}$")
    ax.set_xlabel("$t$, с")
    ax.set_ylabel("Фаза, рад")
    ax.set_title(f"ДЗ-10, вариант {variant}: предсказатели фазы "
                 f"(первые 600 точек; СКО на отложенной части: "
                 f"наивный {res['sig_naive']:.4f}, "
                 f"Калман {res['sig_kal']:.4f}, "
                 f"ридж {res['sig_ridge']:.4f} рад)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    p = outdir / "dz10_phase_pred.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(str(p))

    # --- 2. Адаптивный Калман (п. 4): манёвр около t = 7 с -------------------
    t4, phi4, z4, _, est_kf, est_ad = maneuver_experiment(v)
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.plot(t4, z4, ".", color="0.6", ms=3, label="измерения $z_k$")
    ax.plot(t4, phi4, color="k", lw=1.8, label="истинная фаза $\\varphi(t)$")
    ax.plot(t4, est_kf, color="tab:blue", lw=1.2,
            label=f"классический фильтр ($s=1$), СКО {res['rms_kf']:.4f} рад")
    ax.plot(t4, est_ad, color="tab:red", lw=1.2,
            label=f"адаптивный фильтр, СКО {res['rms_ad']:.4f} рад")
    ax.axvspan(6.0, 8.0, color="tab:orange", alpha=0.12,
               label="область манёвра ($t \\approx 7$ с)")
    ax.set_xlabel("$t$, с")
    ax.set_ylabel("Фаза, рад")
    ax.set_title(f"ДЗ-10, вариант {variant}: классический и адаптивный "
                 f"фильтры Калмана на манёвре "
                 f"(выигрыш {res['gain_ad']:.2f} %)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    p = outdir / "dz10_adaptive_kf.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(str(p))

    return paths
