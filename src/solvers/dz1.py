# -*- coding: utf-8 -*-
"""ДЗ-1. Три модели диэлектрической проницаемости: Дебай, Лоренц, Друде.

Конвенция задания: êps = ε' - j·ε'', поле e^{jωt}, ω = 2πf; при потерях ε'' > 0.
Формулы (лист справки excerpts/dz1_formulas.md):
- Дебай  [1, §18, ф. (66)-(67)]:  êps = 1 + 1/(1 + jωτ);  ε'' = -Im(êps);
  максимум ε'' аналитически: f_max = 1/(2πτ), ε''_max = 0.5.
- Лоренц [2, §7.5А, ф. (7.49)]:   êps = 1 + Δε·ω0²/(ω0² - ω² + jων), ω0 = 2πf0,
  ν = 2π·Δf_L. FWHM кривой ε'' должен получиться ≈ Δf_L.
- Друде  [2, ф. (7.56) при ω0 = 0]: êps = 1 - ωp²/(ω² - jων)  →
  ε' = 1 - ωp²/(ω² + ν²), ε'' = ωp²ν/(ω(ω² + ν²)) > 0; ωp² = N e²/(ε0 m_e).
Знак: у Джексона поле e^{-iωt}, поэтому в его формулах i → -j [2, ф. (7.63)].
"""
import math
import pathlib

import numpy as np

from common import C, E_CH, M_E, EPS0, setup_mpl

# Пробные частоты и слои заданы условием
_LAYERS = ("F", "D")


# ------------------------------------------------------------------ helpers
def _debye_epp(f_ghz, tau):
    """ε''(f) модели Дебая, f в ГГц, τ в с. êps = 1 + 1/(1 + jωτ)."""
    w = 2.0 * np.pi * np.asarray(f_ghz, dtype=float) * 1e9
    eps = 1.0 + 1.0 / (1.0 + 1j * w * tau)
    return -np.imag(eps)


def _lorentz_epp(f_ghz, f0, dfL, deps):
    """ε''(f) модели Лоренца, f, f0, Δf_L в ГГц.

    êps = 1 + Δε·ω0²/(ω0² - ω² + jων), ω0 = 2πf0, ν = 2πΔf_L → ε'' > 0.
    """
    w = 2.0 * np.pi * np.asarray(f_ghz, dtype=float) * 1e9
    w0 = 2.0 * math.pi * f0 * 1e9
    nu = 2.0 * math.pi * dfL * 1e9
    eps = 1.0 + deps * w0 * w0 / (w0 * w0 - w * w + 1j * w * nu)
    return -np.imag(eps)


def _drude_eps_hat(f_hz, wp2, nu):
    """êps Друде: 1 - ωp²/(ω² - jων) (ε' - jε'', ε'' > 0)."""
    w = 2.0 * math.pi * f_hz
    return 1.0 - wp2 / (w * w - 1j * w * nu)


def _n_kappa(eps_hat):
    """n - jκ = √êps: ветвь с Re > 0 и κ ≥ 0 (при ε'' > 0 Im(√) < 0 сам собой)."""
    s = complex(np.sqrt(complex(eps_hat)))
    if s.imag > 0:
        s = -s
    return s.real, -s.imag


def _variant_num(v):
    """Номер варианта по формулам исходных данных (для заголовков графиков).

    Вариант 0 задан в скобках и формулам не следует → вернётся 0.
    """
    try:
        n = (v["tau_ps"] - 5.0) / 0.2
        ni = int(round(n))
        if ni < 1 or abs(n - ni) > 1e-9:
            return 0
        m = lambda a, b: a % b  # noqa: E731
        ok = (math.isclose(55.0 + m(ni, 11), v["f0"])
              and math.isclose(0.5 + 0.25 * m(ni, 5), v["dfL"])
              and math.isclose((0.4 + 0.05 * ni) * 1e12, v["N_F"], rel_tol=1e-9)
              and math.isclose((0.5 + 0.1 * m(ni, 10)) * 1e9, v["N_D"], rel_tol=1e-9))
        return ni if ok else 0
    except Exception:
        return 0


# -------------------------------------------------------------------- solve
def solve(v):
    """v: tau_ps, f0 (ГГц), dfL (ГГц), deps, N_F, nu_F, N_D, nu_D, f_test_MHz."""
    tau = v["tau_ps"] * 1e-12          # с
    f0 = float(v["f0"])                # ГГц, центр линии Лоренца
    dfL = float(v["dfL"])              # ГГц, ширина линии (полная)
    deps = float(v["deps"])            # сила линии Δε
    layers = {"F": (float(v["N_F"]), float(v["nu_F"])),
              "D": (float(v["N_D"]), float(v["nu_D"]))}
    f_test = [float(x) for x in v["f_test_MHz"]]   # МГц

    res = {}

    # --- п. 1. Дебай --------------------------------------------------------
    # ε'' = x/(1+x²), x = ωτ → максимум при x = 1: f_max = 1/(2πτ), ε''_max = 0.5
    res["debye_fmax_an"] = 1.0 / (2.0 * math.pi * tau) / 1e9   # ГГц

    # численный поиск максимума на 0.1..100 ГГц: грубо шаг 5 МГц,
    # затем локальное уточнение ±15 МГц шагом 0.05 МГц (крупнее 0.5 МГц нельзя)
    f_coarse = np.arange(0.1, 100.0 + 1e-12, 0.005)
    i0 = int(np.argmax(_debye_epp(f_coarse, tau)))
    lo = max(0.1, f_coarse[i0] - 0.015)
    hi = min(100.0, f_coarse[i0] + 0.015)
    n_fine = int(round((hi - lo) / 5e-5)) + 1
    f_fine = np.linspace(lo, hi, n_fine)
    e_fine = _debye_epp(f_fine, tau)
    i1 = int(np.argmax(e_fine))
    res["debye_fmax_num"] = float(f_fine[i1])
    res["debye_eppmax"] = float(e_fine[i1])

    # --- п. 2. Лоренц -------------------------------------------------------
    # сетка f0 ± 10 ГГц шагом 0.1 МГц (шаг в ~10^4 раз меньше ширины линии)
    f_grid = np.linspace(f0 - 10.0, f0 + 10.0, 200001)
    e_grid = _lorentz_epp(f_grid, f0, dfL, deps)
    ip = int(np.argmax(e_grid))
    res["lor_fpeak"] = float(f_grid[ip])
    res["lor_eppmax"] = float(e_grid[ip])

    # FWHM: половина высоты, пересечения слева и справа с линейной интерполяцией
    half = 0.5 * e_grid[ip]
    il = int(np.where(e_grid[:ip] < half)[0][-1])          # последний ниже half слева
    f_l = f_grid[il] + (half - e_grid[il]) / (e_grid[il + 1] - e_grid[il]) \
        * (f_grid[il + 1] - f_grid[il])
    ir = ip + 1 + int(np.where(e_grid[ip + 1:] < half)[0][0])  # первый ниже half справа
    f_r = f_grid[ir - 1] + (half - e_grid[ir - 1]) / (e_grid[ir] - e_grid[ir - 1]) \
        * (f_grid[ir] - f_grid[ir - 1])
    res["lor_fwhm"] = float(f_r - f_l)

    # --- п. 3. Друде --------------------------------------------------------
    def fp_mhz(N):
        """Плазменная частота f_p = ω_p/2π, МГц; ω_p² = N e²/(ε0 m_e)."""
        return math.sqrt(N * E_CH ** 2 / (EPS0 * M_E)) / (2.0 * math.pi) / 1e6

    res["fp_F_MHz"] = fp_mhz(layers["F"][0])
    res["fp_D_MHz"] = fp_mhz(layers["D"][0])

    for S in _LAYERS:
        N, nu = layers[S]
        wp2 = N * E_CH ** 2 / (EPS0 * M_E)
        for fr in f_test:
            f_hz = fr * 1e6
            w = 2.0 * math.pi * f_hz
            eps_hat = _drude_eps_hat(f_hz, wp2, nu)
            eps1 = float(np.real(eps_hat))
            eps2 = float(-np.imag(eps_hat))            # положительна при потерях
            tand = eps2 / abs(eps1)
            n, kappa = _n_kappa(eps_hat)               # √êps = n - jκ
            att = 8.686 * (w / C) * kappa * 1000.0     # дБ/км (ω/c — 1/м)
            # режим по порядку условий: ω < ν → поглощение; иначе ε' < 0 → отражение
            if w < nu:
                regime = "поглощение"
            elif eps1 < 0:
                regime = "отражение"
            else:
                regime = "прозрачность"
            tag = f"{S}_{int(fr)}MHz"
            res[tag + "_eps1"] = eps1
            res[tag + "_eps2"] = eps2
            res[tag + "_tand"] = tand
            res[tag + "_n"] = n
            res[tag + "_att_dBkm"] = att
            res[tag + "_regime"] = regime

    return res


# ---------------------------------------------------------------- make_plots
def make_plots(v, res, outdir=None):
    """Три графика ДЗ-1: Дебай (ε'−1, ε''), Лоренц (ε'' с FWHM), Друде (n(f), слой F).

    Возвращает список путей к png (figures/, dpi=150).
    """
    plt = setup_mpl()
    out = pathlib.Path(outdir) if outdir else pathlib.Path("figures")
    out.mkdir(parents=True, exist_ok=True)

    tau = v["tau_ps"] * 1e-12
    f0 = float(v["f0"])
    dfL = float(v["dfL"])
    deps = float(v["deps"])
    N_F, nu_F = float(v["N_F"]), float(v["nu_F"])
    nvar = _variant_num(v)
    vt = f" (вариант {nvar})" if nvar else ""
    wp2_F = N_F * E_CH ** 2 / (EPS0 * M_E)

    paths = []

    # --- 1. Дебай: ε'−1 и ε'' от 0.1 до 100 ГГц -----------------------------
    f = np.logspace(-1.0, 2.0, 1500)                      # ГГц
    w = 2.0 * np.pi * f * 1e9
    eps = 1.0 + 1.0 / (1.0 + 1j * w * tau)
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    ax.semilogx(f, np.real(eps) - 1.0, label=r"$\varepsilon' - 1$")
    ax.semilogx(f, -np.imag(eps), label=r"$\varepsilon''$")
    ax.plot(res["debye_fmax_num"], res["debye_eppmax"], "o", ms=6, color="crimson",
            label=f"максимум: {res['debye_eppmax']:.3f} при "
                  f"{res['debye_fmax_num']:.3f} ГГц")
    ax.axvline(res["debye_fmax_an"], ls="--", lw=1, color="gray",
               label=f"аналитически {res['debye_fmax_an']:.3f} ГГц")
    ax.set_xlabel("f, ГГц")
    ax.set_ylabel(r"$\varepsilon' - 1$,$\ \ \varepsilon''$")
    ax.set_title(f"ДЗ-1{vt}: модель Дебая (τ = {v['tau_ps']:g} пс), "
                 r"$\hat\varepsilon = 1 + 1/(1 + j\omega\tau)$")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    p = out / "dz1_debye.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(str(p))

    # --- 2. Лоренц: ε'' около f0 ± 10 ГГц с отметкой FWHM -------------------
    f = np.linspace(f0 - 10.0, f0 + 10.0, 20001)
    epp = _lorentz_epp(f, f0, dfL, deps)
    half = 0.5 * res["lor_eppmax"]
    fl = res["lor_fpeak"] - 0.5 * res["lor_fwhm"]
    fr_ = res["lor_fpeak"] + 0.5 * res["lor_fwhm"]
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    ax.plot(f, epp, label=r"$\varepsilon''(f)$")
    ax.plot(res["lor_fpeak"], res["lor_eppmax"], "o", ms=6, color="crimson",
            label=f"максимум: {res['lor_eppmax']:.3e} при {res['lor_fpeak']:.4f} ГГц")
    ax.hlines(half, fl, fr_, colors="gray", ls="--",
              label=f"FWHM = {res['lor_fwhm']:.4f} ГГц (Δf_L = {dfL:g} ГГц)")
    ax.vlines([fl, fr_], 0.0, half, colors="gray", ls=":")
    ax.set_xlabel("f, ГГц")
    ax.set_ylabel(r"$\varepsilon''$")
    ax.set_title(f"ДЗ-1{vt}: модель Лоренца, $f_0$ = {f0:g} ГГц, "
                 r"$\hat\varepsilon = 1 + \Delta\varepsilon\,\omega_0^2/"
                 r"(\omega_0^2 - \omega^2 + j\omega\nu)$")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    p = out / "dz1_lorentz.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(str(p))

    # --- 3. Друде: n(f) для слоя F, 1..30 МГц -------------------------------
    f = np.logspace(0.0, np.log10(30.0), 1500)            # МГц
    w = 2.0 * np.pi * f * 1e6
    eps_hat = 1.0 - wp2_F / (w * w - 1j * w * nu_F)
    s = np.sqrt(eps_hat)
    s = np.where(s.imag > 0, -s, s)                       # n - jκ
    fp = res["fp_F_MHz"]
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    ax.semilogx(f, np.real(s), label=r"$n = \mathrm{Re}\sqrt{\hat\varepsilon}$")
    ax.axvline(fp, ls="--", lw=1, color="gray",
               label=f"плазменная частота f_p = {fp:.3f} МГц")
    ftest = [float(x) for x in v["f_test_MHz"]]
    ntest = [res[f"F_{int(x)}MHz_n"] for x in ftest]
    ax.plot(ftest, ntest, "o", ms=5, color="crimson", label="пробные частоты")
    ax.set_xlabel("f, МГц")
    ax.set_ylabel("n")
    ax.set_title(f"ДЗ-1{vt}: модель Друде, слой F "
                 f"(N = {N_F:.3g} м$^{{-3}}$, $\\nu$ = {nu_F:.3g} с$^{{-1}}$)")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    p = out / "dz1_drude.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(str(p))

    return paths
