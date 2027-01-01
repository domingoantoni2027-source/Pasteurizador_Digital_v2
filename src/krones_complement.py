"""
Complemento de carga de recetas Krones para el simulador de pasteurizador.

Corrección del módulo original: faltaban los imports (Path, pandas), llamaba a funciones que no existían
(proponer_temperaturas_camaras, normalizar_tablas_krones, construir_recipes_db_desde_krones) y fijaba
diámetro, capacidad calorífica y coeficientes iguales para todas las recetas.

Ahora es autocontenido y NO duplica la física: los parámetros térmicos por envase se calculan con la función
`params_fn(volume_ml, container_type)` que entrega app.py (physical_recipe_params).

Ubicación: raíz del repo o carpeta src/ (app.py prueba ambas).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

PARAMS_GENERICOS = {
    "diameter_m": 0.066,
    "heat_capacity_jk": 2000.0,
    "avg_heat_up_coeff": 0.006,
    "avg_heat_down_coeff": 0.006,
}


def adapt_zone_setpoints(raw_sp, n_zones: int) -> list:
    """Remuestrea una lista de temperaturas al número de cámaras pedido."""
    raw = [float(x) for x in (list(raw_sp) if raw_sp is not None else [])]
    if not raw:
        base = np.linspace(29.0, 62.5, max(1, n_zones // 2 + 1))
        cool = np.linspace(55.0, 24.0, max(1, n_zones - len(base)))
        arr = np.concatenate([base, cool])[:n_zones]
        arr = np.pad(arr, (0, max(0, n_zones - len(arr))), constant_values=25.0)
        return [round(float(v), 1) for v in arr]
    arr = np.asarray(raw, dtype=float)
    if len(arr) == n_zones:
        return [round(float(v), 1) for v in arr]
    return [
        round(float(v), 1)
        for v in np.interp(np.linspace(0.0, 1.0, n_zones), np.linspace(0.0, 1.0, len(arr)), arr)
    ]


def proponer_temperaturas_camaras(
    max_zone_temps,
    n_zones: int = 11,
    ctrl_df=None,
    recipe_id=None,
    control_modes_str=None,
):
    """Devuelve (temperaturas por cámara, T mín, T máx, modos de control)."""
    temps = adapt_zone_setpoints(max_zone_temps, n_zones)
    t_min = float(min(temps)) if temps else 24.0
    t_max = float(max(temps)) if temps else 64.0
    modes = [m.strip() for m in str(control_modes_str).split("+") if m.strip()] if control_modes_str else []
    return temps, t_min, t_max, modes


def verificar_pesos_pytorch(pth_path: str) -> str:
    """Informa si existen pesos guardados de la red (PyTorch .pth o NumPy .npz)."""
    if not pth_path:
        return ""
    base = os.path.splitext(pth_path)[0]
    found = [f for f in (pth_path, base + ".npz") if os.path.exists(f)]
    if found:
        return "Pesos de red detectados: " + ", ".join(found)
    return ""


def _num(v, default):
    x = pd.to_numeric(v, errors="coerce")
    return float(x) if pd.notna(x) else float(default)


def cargar_fuente_krones_complemento(
    ruta_str: str,
    fallback_recipes_db: dict,
    n_zones: int = 11,
    params_fn: Optional[Callable[[float, str], dict]] = None,
    **_kwargs,
) -> dict:
    """
    Carga recetas desde el Excel normalizado (hojas Recetas_Maestra y MaxTempZone_Limpio).
    Las carpetas con los .txt originales de Krones aún no se interpretan (se necesita una muestra del formato):
    en ese caso se devuelven las recetas de respaldo sin cambios.
    """
    if not ruta_str:
        cand = Path("krones_recetas_pasteurizador_normalizado.xlsx")
        ruta_str = str(cand) if cand.exists() else ""
    if not ruta_str:
        return dict(fallback_recipes_db)
    p = Path(ruta_str)
    if not p.exists() or not (p.is_file() and p.suffix.lower() == ".xlsx"):
        return dict(fallback_recipes_db)

    try:
        xls = pd.ExcelFile(p)
        if "Recetas_Maestra" not in xls.sheet_names:
            return dict(fallback_recipes_db)
        df_m = pd.read_excel(xls, sheet_name="Recetas_Maestra", dtype={"Product_Code": str})
        df_mtz = pd.read_excel(xls, sheet_name="MaxTempZone_Limpio") if "MaxTempZone_Limpio" in xls.sheet_names else None
    except Exception:
        return dict(fallback_recipes_db)

    zone_cols = [f"Zone_{z}_MaxTemp_C" for z in range(1, 12) if f"Zone_{z}_MaxTemp_C" in df_m.columns]
    recetas = {}
    for idx, row in df_m.iterrows():
        rname = str(row.get("Recipe_Name", "")).strip()
        if not rname or rname.lower() == "nan":
            continue
        raw_code = str(row.get("Product_Code", "")).strip()
        if not raw_code or raw_code.lower() == "nan":
            raw_code = f"{idx + 1:03d}"
        pcode = raw_code.zfill(3) if raw_code.isdigit() else raw_code

        vol_ml = int(round(_num(row.get("Volume_ml"), 500))) or 500
        ctype = str(row.get("Container_Type", "")).strip()
        cap_bph = int(round(_num(row.get("Nominal_Speed_BPH"), 60000)))

        # Temperaturas por zona: se busca en la misma fila (por ID de receta), no por posición
        raw_z = [_num(row[c], np.nan) for c in zone_cols]
        raw_z = [v for v in raw_z if np.isfinite(v) and v >= 0]
        if not raw_z and df_mtz is not None and "Recipe_ID" in df_mtz.columns and "Recipe_ID" in df_m.columns:
            fila = df_mtz[df_mtz["Recipe_ID"] == row.get("Recipe_ID")]
            if not fila.empty:
                z = pd.to_numeric(fila.iloc[0, 1:12], errors="coerce")
                raw_z = [float(x) for x in z if pd.notna(x) and float(x) >= 0]

        modes_str = str(row.get("Control_Modes", "")) if "Control_Modes" in df_m.columns else ""
        z_sp, t_min, t_max, modes = proponer_temperaturas_camaras(raw_z, n_zones, None, None, modes_str)

        fisica = dict(PARAMS_GENERICOS)
        if params_fn is not None:
            try:
                fisica.update(params_fn(vol_ml, ctype if ctype else "Lata"))
            except Exception:
                pass

        recetas[f"{pcode} - {rname}"] = {
            "recipe_id": int(raw_code) if raw_code.isdigit() else idx + 1,
            "product_no": pcode,
            "name": rname,
            "container_type": ctype,
            "volume_ml": vol_ml,
            "setpoint_pu": _num(row.get("Target_PU"), 12.0),
            "capacity_bph": cap_bph,
            **fisica,
            "infeed_temp_c": 4.5,
            "discharge_temp_c": 29.5,
            "min_temp_pu_pickup_c": 55.0,
            "past_par_x": 60.0,
            "past_par_z": 6.946803,
            "zone_setpoints_c": z_sp,
            "ctrl_min_temp_c": t_min,
            "ctrl_max_temp_c": t_max,
            "ctrl_modes": modes,
        }
    return recetas if recetas else dict(fallback_recipes_db)
