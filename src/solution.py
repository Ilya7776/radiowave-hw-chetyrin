# -*- coding: utf-8 -*-
"""Решение ДЗ-1..ДЗ-11 по распространению радиоволн в атмосфере. Вариант 33.

Запуск:
    python src/solution.py --dz dzK --variant n             # печать результатов
    python src/solution.py --dz dzK --variant n --json results/result_dzK.json
    python src/solution.py --all --variant 33               # все ДЗ и все json сразу
"""
import argparse
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONTROL = json.loads((ROOT / "tests" / "control_answers.json").read_text(encoding="utf-8"))

from solvers import (dz1, dz2, dz3, dz4, dz5, dz6, dz7, dz8, dz9, dz10, dz11)  # noqa: E402

SOLVERS = {"dz1": dz1, "dz2": dz2, "dz3": dz3, "dz4": dz4, "dz5": dz5,
           "dz6": dz6, "dz7": dz7, "dz8": dz8, "dz9": dz9, "dz10": dz10, "dz11": dz11}

# Запас линии для ДЗ-5 из variants/variants_dz5.csv (варианты 0-30; у 33 нет в CSV,
# он подобран по тому же правилу 'чтобы решение существовало' и задокументирован в README)
_DZ5_MARGIN = {1: 5, 2: 8, 3: 10, 4: 9, 5: 12, 6: 16, 7: 19, 8: 4, 9: 7, 10: 11,
               11: 15, 12: 15, 13: 19, 14: 23, 15: 27, 16: 5, 17: 10, 18: 14,
               19: 19, 20: 20, 21: 8, 22: 11, 23: 14, 24: 3, 25: 6, 26: 9,
               27: 12, 28: 11, 29: 15, 30: 18}


def get_variant(dz, n):
    """Исходные данные варианта n задания dz (словарь)."""
    if n == 0:
        return dict(CONTROL[dz]["variant"])
    m = lambda a, b: a % b  # noqa: E731

    if dz == "dz1":
        return {"tau_ps": 5 + 0.2 * n, "f0": 55.0 + m(n, 11), "dfL": 0.5 + 0.25 * m(n, 5),
                "deps": 1e-4, "N_F": (0.4 + 0.05 * n) * 1e12, "nu_F": 1e3,
                "N_D": (0.5 + 0.1 * m(n, 10)) * 1e9, "nu_D": 1e7,
                "f_test_MHz": [1, 3, 5, 10, 30]}
    if dz == "dz2":
        return {"f": 4.0 + m(n, 9), "R": 5.0 * (1 + m(n, 8)),
                "f_cloud": 20.0 + 5.0 * m(n, 5), "M": 0.1 * (1 + m(n, 10))}
    if dz == "dz3":
        return {"f": 10.0 * (1 + m(n, 4)), "D_hail": 5.0 + 5.0 * m(n, 8),
                "S": 0.5 * (1 + m(n, 6)), "h": 1.0 + 0.25 * m(n, 5),
                "beta": 15.0 + 5.0 * m(n, 10), "K": 0.05 + 0.05 * m(n, 4)}
    if dz == "dz4":
        return {"hsat": [550.0, 20200.0, 35786.0][m(n, 3)],
                "betas": [5, 30, 90], "H": 1.0 + 0.5 * m(n, 4),
                "T0": -10.0 + 2.0 * m(n, 16), "p0": 1000.0 + 5.0 * m(n, 7),
                "W": 0.5 + 0.05 * m(n, 9), "ha_km": 10.0 * (1 + m(n, 10)) / 1000.0}
    if dz == "dz5":
        return {"T0": 5.0 + m(n, 21), "p0": 1013.0, "W": 0.4 + 0.05 * m(n, 11),
                "Hv": 1.5 + 0.25 * m(n, 3), "htr": [9.0, 11.0, 16.0][m(n, 3)],
                "beta": 20.0 + 5.0 * m(n, 11), "gamma0": 0.1, "a": 0.2291, "b": 0.9129,
                "R": 5.0 * (1 + m(n, 8)),
                "margin": float(_DZ5_MARGIN.get(n, 8.0))}  # для n>30: подобран по правилу
    if dz == "dz6":
        return {"city": 1 + m(n, 8), "f": [12.0, 20.0, 30.0, 40.0][m(n, 4)],
                "el": 20.0 + 5.0 * m(n, 7), "tau": [90.0, 0.0, 45.0][m(n, 3)],
                "hs": 0.1 * m(n, 5)}
    if dz == "dz7":
        return {"T0": 3.0 * m(n, 8), "p0": 1013.0, "W": 0.3 + 0.05 * m(n, 9),
                "fz": 15.0 + 5.0 * m(n, 10)}
    if dz == "dz8":
        return {"Nm": (6.0 + m(n, 7)) * 1e11, "hm": 280.0 + 10.0 * m(n, 6),
                "H": 60.0 + 5.0 * m(n, 5), "beta": 20.0 + 5.0 * m(n, 11),
                "S4": 0.3 + 0.05 * m(n, 7), "f_s": 1.5 + 0.5 * m(n, 5),
                "vsat": 7.6, "hsat": 500.0 + 50.0 * m(n, 5),
                "Hp": 16.0 + m(n, 7), "ZTD": 2.40 + 0.02 * m(n, 11),
                "ps": 1000.0 + 3.0 * m(n, 7), "Ts": 285.0 + 2.0 * m(n, 11),
                "lat": 40.0 + 2.0 * m(n, 9), "hs_g": 0.03 + 0.05 * m(n, 6)}
    if dz == "dz9":
        return {"f": 12.0 + 2.0 * m(n, 6), "el": 25.0 + 5.0 * m(n, 7),
                "D": 0.6 + 0.1 * m(n, 7), "hs": 600.0 + 50.0 * m(n, 5),
                "EIRP": 10.0 + m(n, 5), "B": 1.0 + 0.5 * m(n, 5),
                "F": 1.0 + 0.1 * m(n, 6), "Lf": 0.5 + 0.1 * m(n, 5),
                "Tgr": 15.0, "psi": 10.0 + 5.0 * m(n, 4), "Ar": 3.0 + m(n, 4),
                "CNreq": 6.0, "tau": 45.0 - 15.0 * m(n, 4),
                "CN0w": 30.0 + m(n, 6), "Tacc": 0.02,
                "fv": 50.0 + 10.0 * m(n, 6), "env": m(n, 3)}
    if dz == "dz10":
        return {"Kdb": 4.0 + 2.0 * m(n, 5), "sigln": 2.0 + 0.5 * m(n, 5),
                "hs": 500.0 + 50.0 * m(n, 5), "f0": 2.0 + m(n, 6),
                "Tms": 100.0 + 50.0 * m(n, 5), "rho": 0.95 - 0.1 * m(n, 4),
                "sign": 0.15 + 0.05 * m(n, 4), "seed": 100 + n,
                "sman": 0.3 + 0.05 * m(n, 5), "seed4": 1000 + 100 + n}
    if dz == "dz11":
        return {"Dt": 0.10 + 0.05 * m(n, 4), "Dr": 0.4 + 0.1 * m(n, 5),
                "el": 30.0 + 5.0 * m(n, 6), "tau550": 0.10 + 0.02 * m(n, 5),
                "Acn": 1.7e-14 * (1 + 0.2 * m(n, 5)), "Vc": 15.0 + 2.0 * m(n, 5),
                "Vf": 0.3 + 0.1 * m(n, 5), "Rb": 0.5 + 0.25 * m(n, 5),
                "A1": 0.55 + 0.03 * m(n, 5), "dkm": 200.0 + 100.0 * m(n, 4),
                "Ps": -92.0 + m(n, 5), "nb": 0.20 + 0.05 * m(n, 5)}
    raise KeyError(dz)


def solve(dz, n, ref_inputs=None):
    if dz == "dz6":
        return SOLVERS[dz].solve(get_variant(dz, n), ref_inputs)
    return SOLVERS[dz].solve(get_variant(dz, n))


def _fmt(v):
    if isinstance(v, str):
        return v
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dz", default="dz1")
    ap.add_argument("--variant", type=int, default=0)
    ap.add_argument("--json", default=None, help="записать результаты в JSON-файл (для сдачи)")
    ap.add_argument("--all", action="store_true", help="прогнать все ДЗ")
    a = ap.parse_args()

    if a.all:
        n = a.variant
        for dz in SOLVERS:
            ref = CONTROL.get(dz, {}).get("inputs") if n == 0 else None
            res = solve(dz, n, ref)
            out = ROOT / "results" / f"result_{dz}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            payload = {"dz": dz, "variant": n,
                       "values": {k: (float(v) if not isinstance(v, str) else v)
                                  for k, v in res.items()}}
            out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"--- {dz} (variant {n}) -> {out.name}")
            for key, value in res.items():
                print(f"  {key}: {_fmt(value)}")
    else:
        ref = CONTROL.get(a.dz, {}).get("inputs") if a.variant == 0 else None
        res = solve(a.dz, a.variant, ref)
        for key, value in res.items():
            print(f"{key}: {_fmt(value)}")
        if a.json:
            out = pathlib.Path(a.json)
            out.parent.mkdir(parents=True, exist_ok=True)
            payload = {"dz": a.dz, "variant": a.variant,
                       "values": {k: (float(v) if not isinstance(v, str) else v)
                                  for k, v in res.items()}}
            out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
