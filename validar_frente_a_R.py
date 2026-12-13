"""Compara la versión Python de UASEP con los resultados de R.

Uso:  python validar_frente_a_R.py <carpeta comparison_R>

Lee los CSV que genera compare_UASEP_python.R, aplica la versión Python a las
mismas series con la misma división de datos y escribe en esa carpeta:
  * python_vs_R_series.csv   : una fila por serie (precisión de R y de Python)
  * python_vs_R_configs.csv  : una fila por serie y configuración (sMAPE en T2)
  * python_vs_R_resumen.txt  : resumen legible
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import uasep  # noqa: E402
from uasep.core import calc_mase, calc_smape, split_from_arrays  # noqa: E402
from uasep.pool import CONFIG_NAMES  # noqa: E402


def _vec(s):
    return np.array([float(v) for v in str(s).split(";")]) if isinstance(s, str) and s else np.array([])


def _run_one(row):
    p = split_from_arrays(_vec(row["train1"]), _vec(row["train2"]), int(row["h"]), row["period"])
    out = uasep.run_split(p, seed=int(row["m3_index"]))
    return int(row["m3_index"]), out


def main(folder):
    folder = Path(folder)
    series = pd.read_csv(folder / "series.csv")
    configs = pd.read_csv(folder / "configs.csv")
    summary_r = pd.read_csv(folder / "summary.csv")
    fc_r = pd.read_csv(folder / "uasep_forecasts.csv")
    rows = series.to_dict("records")
    print(f"Ejecutando UASEP (Python) sobre {len(rows)} series...")
    with ProcessPoolExecutor() as ex:
        results = dict(ex.map(_run_one, rows))

    ser_out, cfg_out = [], []
    for row in rows:
        idx = int(row["m3_index"])
        out = results[idx]
        test = _vec(row["test"])
        h = int(row["h"])
        x = _vec(row["train2"])
        m = {"MONTHLY": 12, "QUARTERLY": 4}.get(row["period"], 1)
        r_fc = fc_r[fc_r.m3_index == idx].sort_values("step")["uasep"].to_numpy()
        py_fc = out["ens"].point_fc if out["ens"] is not None else np.full(h, np.nan)
        sr = summary_r[summary_r.m3_index == idx].iloc[0]
        ser_out.append({
            "m3_index": idx, "period": row["period"], "h": h,
            "sMAPE_R": calc_smape(test, r_fc), "sMAPE_Python": calc_smape(test, py_fc),
            "MASE_R": calc_mase(test, r_fc, x, m), "MASE_Python": calc_mase(test, py_fc, x, m),
            "sMAPE_entre_R_y_Python": calc_smape(r_fc, py_fc),
            "distrib_R": sr["distrib"], "distrib_Python": out["ens"].distrib if out["ens"] else None,
            "n_pool_R": sr["n_pool"], "n_pool_Python": out["ens"].n_pool if out["ens"] else None,
            "tiempo_R_s": sr["time_s"], "tiempo_Python_s": out["time_s"]})
        val = _vec(row["train2"])[-h:]
        cr = configs[configs.m3_index == idx]
        for cfg, g in cr.groupby("config"):
            g = g.sort_values("step")
            pr2 = out["ap"]["P2"][cfg - 1]
            cfg_out.append({
                "m3_index": idx, "period": row["period"], "config": cfg,
                "nombre": CONFIG_NAMES.get(cfg, str(cfg)),
                "sMAPE_T2_R": calc_smape(val, g["P2"].to_numpy()) if g["P2"].notna().all() else np.nan,
                "sMAPE_T2_Python": calc_smape(val, pr2) if np.all(np.isfinite(pr2)) else np.nan,
                "sMAPE_T2_entre_R_y_Python": calc_smape(g["P2"].to_numpy(), pr2)
                if g["P2"].notna().all() and np.all(np.isfinite(pr2)) else np.nan})

    S = pd.DataFrame(ser_out)
    C = pd.DataFrame(cfg_out)
    S.to_csv(folder / "python_vs_R_series.csv", index=False)
    C.to_csv(folder / "python_vs_R_configs.csv", index=False)

    lines = ["UASEP: comparación Python frente a R", "=" * 40, ""]
    lines.append(f"Series comparadas: {len(S)}")
    for per, g in [("TODAS", S)] + list(S.groupby("period")):
        lines.append(f"\n[{per}] n = {len(g)}")
        lines.append(f"  sMAPE medio sobre el test   R: {g.sMAPE_R.mean():7.3f}   Python: {g.sMAPE_Python.mean():7.3f}")
        lines.append(f"  MASE medio sobre el test    R: {g.MASE_R.mean():7.3f}   Python: {g.MASE_Python.mean():7.3f}")
        lines.append(f"  Diferencia entre previsiones (sMAPE R vs Python): mediana {g.sMAPE_entre_R_y_Python.median():.3f}, "
                     f"media {g.sMAPE_entre_R_y_Python.mean():.3f}, máx {g.sMAPE_entre_R_y_Python.max():.3f}")
        lines.append(f"  Misma distribución elegida: {(g.distrib_R == g.distrib_Python).mean():.0%}")
    lines.append("\nDiferencia por configuración (sMAPE entre la previsión de R y la de Python en T2):")
    agg = C.groupby(["config", "nombre"])["sMAPE_T2_entre_R_y_Python"].agg(["median", "mean", "count"])
    lines.append(agg.round(3).to_string())
    fails = C[C.sMAPE_T2_R.notna() & C.sMAPE_T2_Python.isna()].groupby("nombre").size()
    if len(fails):
        lines.append("\nConfiguraciones que funcionan en R pero fallan en Python (nº de series):")
        lines.append(fails.to_string())
    txt = "\n".join(lines)
    (folder / "python_vs_R_resumen.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "comparison_R")
