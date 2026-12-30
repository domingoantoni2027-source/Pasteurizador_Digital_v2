"""
Pasteurizador Digital L9 - Aplicacion Consolidada (Streamlit)
Generada a partir de app_pasteurizador_digital_v2_fijo.py.
Incluye:
- Parser de Pasteur.ini e IOList.txt
- Geometria editable de 11 zonas Krones (R1w..R3w, P1..P5, R3c..R1c)
- Calibracion de inercia y regeneracion
- Simulacion de perfil termico y multi-parada / Standby
- Entrenamiento MLP por bloques (NumPy) y diagnostico de datasets CSV
- Exportacion/importacion de configuracion JSON (base64)
"""

import base64
import io
import json
import os
import re
import numpy as np
import pandas as pd
import streamlit as st

try:
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

try:
    from scipy.optimize import minimize
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

# ---------------------------------------------------------------------------
# 1. Constantes físicas y geometría base (Krones L9 / P1608241 - Pasteur.ini)
# ---------------------------------------------------------------------------
BASE_ZONES_11 = [1.55, 1.45, 1.45, 2.10, 2.20, 2.20, 2.20, 2.10, 1.45, 1.45, 1.55]
BASE_GAPS_11  = [0.20, 0.20, 0.20, 0.00, 0.00, 0.00, 0.00, 0.20, 0.20, 0.20, 0.00]
BASE_CFG_11   = ["R1w", "R2w", "R3w", "P1", "P2", "P3", "P4", "P5", "R3c", "R2c", "R1c"]
WIDTH_DEFAULT_M = 8.292
DECKS_DEFAULT = 2

FEATURE_CANDIDATES = [
    "velocidad_bph", "en_marcha", "vapor_t", "agua_caliente_m3",
    "camara_1_c", "camara_2_c", "camara_3_c", "camara_4_c",
    "camara_5_c", "camara_6_c", "camara_7_c", "camara_8_c",
    "camara_9_c", "camara_10_c", "camara_11_c", "camara_12_c", "camara_13_c",
    "temp_pre_media_c", "temp_caliente_media_c", "temp_caliente_max_c",
    "temp_enfriamiento_media_c", "temp_global_media_c",
    "up_salida_lag1", "velocidad_bph_lag1", "temp_caliente_media_lag1",
    "delta_temp_caliente_c", "gradiente_c8_c5_c", "gradiente_c11_c8_c",
]


# ---------------------------------------------------------------------------
# 2. Parsers de Pasteur.ini e IOList.txt (Krones L9)
# ---------------------------------------------------------------------------
def parsear_pasteur_ini(raw_text: str) -> dict:
    kv = {}
    zone_len, gap_len, pump_rel, zone_cfg = {}, {}, {}, {}
    for line in raw_text.splitlines():
        s = line.strip()
        if not s or s.startswith("'") or "=" not in s:
            continue
        k, v = [x.strip() for x in s.split("=", 1)]
        if m := re.match(r"ZoneLen\.ZoneArr\((\d+)\)", k):
            zone_len[int(m.group(1))] = float(v)
        elif m := re.match(r"GapLen\.ZoneArr\((\d+)\)", k):
            gap_len[int(m.group(1))] = float(v)
        elif m := re.match(r"PumpRelation\.ZoneArr\((\d+)\)", k):
            pump_rel[int(m.group(1))] = int(v)
        elif m := re.match(r"ZoneConfig\((\d+)\)", k):
            zone_cfg[int(m.group(1))] = v
        else:
            kv[k] = v

    zonas_activas = [z for z in sorted(zone_len) if zone_len[z] > 0]
    filas = []
    for z in zonas_activas:
        tipo = "Regen Cálida" if z <= 3 else ("Regen Fría" if z >= len(zonas_activas) - 2 else "Pasteurización")
        t_sp = 61.5 if 4 <= z <= 8 else (32.0 if z in (3, 9) else 25.0)
        filas.append({
            "zona": z,
            "codigo_krones": zone_cfg.get(z, f"Z{z}"),
            "tipo": tipo,
            "longitud_m": float(zone_len[z]),
            "gap_m": float(max(gap_len.get(z, 0.0), 0.0)),
            "setpoint_c": t_sp,
            "temp_inicial_c": round(t_sp - 0.5, 1),
            "par_regenerativo": int(pump_rel.get(z, z)),
            "tau_s": round(120.0 * (float(zone_len[z]) / 2.20), 1),
        })

    return {
        "meta": kv,
        "geom_df": pd.DataFrame(filas),
        "decks": int(float(kv.get("DECKS", DECKS_DEFAULT))),
        "width_m": float(kv.get("Treatment_width", WIDTH_DEFAULT_M)),
        "pu_calc_ms": float(kv.get("PUCalc_Sample_time", 1000.0)),
        "init_pu_factor": float(kv.get("Init_pu_factor", 0.7)),
        "pid_kp": float(kv.get("PID_MC_Kp", 0.6)),
        "pid_ti": float(kv.get("PID_MC_Ti", 3.5)),
    }


def parsear_iolist_txt(raw_text: str) -> pd.DataFrame:
    filas = []
    for line in raw_text.splitlines():
        parts = line.strip().split(",")
        if len(parts) >= 8:
            filas.append({
                "tipo_io": parts[0].strip(),
                "tag_plc": parts[1].strip(),
                "ref_esquema": parts[2].strip(),
                "desc_de": parts[3].strip(),
                "tag_en": parts[7].strip(),
            })
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# 3. Geometría editable (hasta 13 cámaras, 28.0 m por defecto)
# ---------------------------------------------------------------------------
def construir_geometria_editable(
    n_zonas: int = 13,
    longitud_total_m: float = 28.0,
    tau_ref_s: float = 120.0,
) -> pd.DataFrame:
    n_zonas = int(np.clip(n_zonas, 1, 13))
    base_z = np.interp(np.linspace(0, 10, n_zonas), np.arange(11), BASE_ZONES_11)
    base_g = np.interp(np.linspace(0, 10, n_zonas), np.arange(11), BASE_GAPS_11)
    base_g[-1] = 0.0

    factor = longitud_total_m / max(float(base_z.sum() + base_g.sum()), 1e-6)
    zonas_m = np.round(base_z * factor, 3)
    gaps_m = np.round(base_g * factor, 3)
    zonas_m[-1] = round(max(0.5, longitud_total_m - (zonas_m[:-1].sum() + gaps_m.sum())), 3)

    t_sp_default = np.interp(
        np.linspace(0, 1, n_zonas),
        [0.0, 0.25, 0.45, 0.65, 1.0],
        [25.0, 48.0, 61.5, 61.0, 26.0],
    )
    l_max = max(float(zonas_m.max()), 1e-6)

    filas = []
    for i in range(n_zonas):
        z_id = i + 1
        par = (n_zonas + 1 - z_id) if (z_id <= 3 or z_id >= n_zonas - 2) else z_id
        tipo = "Regen Cálida" if z_id <= 3 else ("Regen Fría" if z_id >= n_zonas - 2 else "Pasteurización")
        cod = BASE_CFG_11[int(round(np.interp(i, [0, max(n_zonas - 1, 1)], [0, 10])))] if n_zonas > 1 else "P1"
        filas.append({
            "zona": z_id,
            "codigo_krones": f"{cod}" if n_zonas == 11 else f"Z{z_id}",
            "tipo": tipo,
            "longitud_m": float(zonas_m[i]),
            "gap_m": float(gaps_m[i]),
            "setpoint_c": round(float(t_sp_default[i]), 1),
            "temp_inicial_c": round(float(t_sp_default[i] - 0.5), 1),
            "par_regenerativo": int(par),
            "tau_s": round(tau_ref_s * (float(zonas_m[i]) / l_max), 1),
        })
    return pd.DataFrame(filas)



def adaptar_geometria_a_zonas(geom_df: pd.DataFrame, target_n_zonas: int, tau_ref_s: float = 120.0) -> pd.DataFrame:
    """Adapta una geometría (por ej. 11 zonas de Pasteur.ini) a target_n_zonas (1..13) preservando valores editados."""
    target_n_zonas = int(np.clip(target_n_zonas, 1, 13))
    df = geom_df.copy().reset_index(drop=True)
    cur_n = len(df)
    if cur_n == target_n_zonas:
        df["zona"] = np.arange(1, target_n_zonas + 1)
        return df
    if cur_n > target_n_zonas:
        out = df.iloc[:target_n_zonas].copy().reset_index(drop=True)
        out["zona"] = np.arange(1, target_n_zonas + 1)
        out.loc[out.index[-1], "gap_m"] = 0.0
        return out

    # Expandir conservando las zonas existentes y agregando cámaras adicionales (ej. 12 y 13)
    base_extra = construir_geometria_editable(target_n_zonas, float(df["longitud_m"].sum() + df["gap_m"].sum()), tau_ref_s)
    filas = []
    for i in range(target_n_zonas):
        if i < cur_n:
            row = df.iloc[i].to_dict()
            row["zona"] = i + 1
            filas.append(row)
        else:
            row = base_extra.iloc[i].to_dict()
            row["zona"] = i + 1
            row["codigo_krones"] = f"Z{i + 1}"
            row["tipo"] = "Regen Fría"
            filas.append(row)
    out = pd.DataFrame(filas)
    out.loc[out.index[-1], "gap_m"] = 0.0
    return out

# ---------------------------------------------------------------------------
# 4. Gemelo Digital: Inercia Térmica + Calibración (scipy.optimize.minimize)
# ---------------------------------------------------------------------------
def paso_inercia_editable(
    T_actual: np.ndarray,
    T_sp: np.ndarray,
    geom_df: pd.DataFrame,
    dt_s: float = 1.0,
    k_reg: float = 0.15,
) -> np.ndarray:
    T_sig = T_actual.copy()
    n = len(geom_df)
    for i in range(n):
        row = geom_df.iloc[i]
        tau = max(float(row["tau_s"]), 1.0)
        par_idx = int(row["par_regenerativo"]) - 1
        acopl = (
            k_reg * (T_actual[par_idx] - T_actual[i])
            if (0 <= par_idx < n and par_idx != i)
            else 0.0
        )
        dT_dt = ((T_sp[i] - T_actual[i]) + acopl) / tau
        T_sig[i] = T_actual[i] + dT_dt * dt_s
    return T_sig


def calibrar_inercia_y_reg(
    T_obs: np.ndarray,
    T_sp_serie: np.ndarray,
    geom_df: pd.DataFrame,
    dt_s: float = 60.0,
) -> tuple[float, float, float]:
    """Calibra tau_scale y k_reg contra una serie observada de cámaras usando scipy.optimize.minimize."""
    if not HAS_SCIPY or len(T_obs) < 5:
        return 1.0, 0.15, float("nan")

    taus_base = np.maximum(geom_df["tau_s"].to_numpy(dtype=float), 1.0)
    pares = (geom_df["par_regenerativo"].to_numpy(dtype=int) - 1)
    n_zonas = T_obs.shape[1]

    def loss(params):
        tau_scale, k_reg = params
        T_sim = np.empty_like(T_obs, dtype=float)
        T_cur = T_obs[0].astype(float).copy()
        T_sim[0] = T_cur
        for t in range(1, len(T_obs)):
            T_nxt = T_cur.copy()
            for i in range(n_zonas):
                tau_i = max(taus_base[i] * tau_scale, 1.0)
                p = pares[i]
                acopl = k_reg * (T_cur[p] - T_cur[i]) if (0 <= p < n_zonas and p != i) else 0.0
                T_nxt[i] = T_cur[i] + ((T_sp_serie[t, i] - T_cur[i]) + acopl) / tau_i * dt_s
            T_cur = T_nxt
            T_sim[t] = T_cur
        return float(np.mean((T_sim - T_obs) ** 2))

    res = minimize(loss, x0=[1.0, 0.15], bounds=[(0.1, 10.0), (0.0, 0.5)], method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1]), float(np.sqrt(res.fun))


def simular_perfil_tunel(
    geom_df: pd.DataFrame,
    velocidad_m_min: float,
    duracion_parada_s: float = 0.0,
    dt_s: float = 1.0,
    k_reg: float = 0.15,
    t_ref_c: float = 60.0,
    z_c: float = 7.0,
    t_umbral_up_c: float = 50.0,
    init_pu_factor: float = 0.7,
) -> tuple[pd.DataFrame, float]:
    v_m_s = max(velocidad_m_min / 60.0, 1e-4)
    T_actual = geom_df["temp_inicial_c"].to_numpy(dtype=float)
    T_sp = geom_df["setpoint_c"].to_numpy(dtype=float)

    up_total = 0.0
    t_s = 0.0
    registros = []

    for idx, row in geom_df.iterrows():
        t_res_s = float(row["longitud_m"]) / v_m_s
        en_parada = (idx == len(geom_df) // 2) and duracion_parada_s > 0
        tiempo_zona = t_res_s + (duracion_parada_s if en_parada else 0.0)

        for _ in range(max(int(np.ceil(tiempo_zona / dt_s)), 1)):
            T_actual = paso_inercia_editable(T_actual, T_sp, geom_df, dt_s=dt_s, k_reg=k_reg)
            t_zona = float(T_actual[idx])
            if t_zona >= t_umbral_up_c:
                up_total += init_pu_factor * (dt_s / 60.0) * (10.0 ** ((t_zona - t_ref_c) / z_c))
            t_s += dt_s

        registros.append({
            "zona": int(row["zona"]),
            "codigo_krones": row.get("codigo_krones", f"Z{int(row['zona'])}"),
            "tipo": row["tipo"],
            "tiempo_acum_min": round(t_s / 60.0, 2),
            "temp_salida_zona_c": round(float(T_actual[idx]), 2),
            "up_acumulada": round(up_total, 3),
        })

        gap_m = float(row["gap_m"])
        if gap_m > 0:
            for _ in range(max(int(np.ceil((gap_m / v_m_s) / dt_s)), 1)):
                T_actual = paso_inercia_editable(T_actual, T_sp, geom_df, dt_s=dt_s, k_reg=k_reg)
                t_s += dt_s

    return pd.DataFrame(registros), up_total


# ---------------------------------------------------------------------------
# 5. Preparación de Datasets + Bloque Continuo
# ---------------------------------------------------------------------------
def preparar_dataset_entrenamiento(df_raw: pd.DataFrame, paso_esperado_min: float = 5.0) -> pd.DataFrame:
    df = df_raw.copy()
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = df.sort_values("timestamp").reset_index(drop=True)
        df["dt_minutos"] = df["timestamp"].diff().dt.total_seconds().div(60.0).fillna(paso_esperado_min)
    else:
        df["dt_minutos"] = paso_esperado_min

    if "bloque_continuo_id" not in df.columns:
        df["bloque_continuo_id"] = (df["dt_minutos"] > paso_esperado_min * 1.5).cumsum() + 1

    rename_map = {}
    for col in df.columns:
        low = col.strip().lower()
        if low.startswith("temperatura tk"):
            rename_map[col] = f"camara_{low.replace('temperatura tk', '').strip()}_c"
        elif low.startswith("camara ") and low.endswith(" c"):
            rename_map[col] = f"camara_{low.replace('camara ', '').replace(' c', '').strip()}_c"
    if rename_map:
        df = df.rename(columns=rename_map)

    if "velocidad_bph" not in df.columns and "alineador" in df.columns:
        df["velocidad_bph"] = pd.to_numeric(df["alineador"], errors="coerce")

    cam_cols = [f"camara_{i}_c" for i in range(1, 14) if f"camara_{i}_c" in df.columns]
    for c in cam_cols + ["up_salida", "velocidad_bph", "vapor_t", "agua_caliente_m3"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    pre_cols = [f"camara_{i}_c" for i in range(1, 5) if f"camara_{i}_c" in df.columns]
    hot_cols = [f"camara_{i}_c" for i in range(5, 9) if f"camara_{i}_c" in df.columns]
    cool_cols = [f"camara_{i}_c" for i in range(9, 14) if f"camara_{i}_c" in df.columns]

    if pre_cols and "temp_pre_media_c" not in df.columns:
        df["temp_pre_media_c"] = df[pre_cols].mean(axis=1)
    if hot_cols:
        if "temp_caliente_media_c" not in df.columns:
            df["temp_caliente_media_c"] = df[hot_cols].mean(axis=1)
        if "temp_caliente_max_c" not in df.columns:
            df["temp_caliente_max_c"] = df[hot_cols].max(axis=1)
    if cool_cols and "temp_enfriamiento_media_c" not in df.columns:
        df["temp_enfriamiento_media_c"] = df[cool_cols].mean(axis=1)
    if cam_cols and "temp_global_media_c" not in df.columns:
        df["temp_global_media_c"] = df[cam_cols].mean(axis=1)

    if "velocidad_bph" in df.columns and "en_marcha" not in df.columns:
        df["en_marcha"] = (df["velocidad_bph"].fillna(0) > 0).astype(int)

    grp = df.groupby("bloque_continuo_id")
    if "up_salida" in df.columns:
        if "up_salida_lag1" not in df.columns:
            df["up_salida_lag1"] = grp["up_salida"].shift(1)
        if "target_up_t_plus_5m" not in df.columns:
            df["target_up_t_plus_5m"] = grp["up_salida"].shift(-1)
    if "velocidad_bph" in df.columns and "velocidad_bph_lag1" not in df.columns:
        df["velocidad_bph_lag1"] = grp["velocidad_bph"].shift(1)
    if "temp_caliente_media_c" in df.columns:
        if "temp_caliente_media_lag1" not in df.columns:
            df["temp_caliente_media_lag1"] = grp["temp_caliente_media_c"].shift(1)
        if "delta_temp_caliente_c" not in df.columns:
            df["delta_temp_caliente_c"] = grp["temp_caliente_media_c"].diff()
    if "camara_8_c" in df.columns and "camara_5_c" in df.columns and "gradiente_c8_c5_c" not in df.columns:
        df["gradiente_c8_c5_c"] = df["camara_8_c"] - df["camara_5_c"]
    if "camara_11_c" in df.columns and "camara_8_c" in df.columns and "gradiente_c11_c8_c" not in df.columns:
        df["gradiente_c11_c8_c"] = df["camara_11_c"] - df["camara_8_c"]

    return df


# ---------------------------------------------------------------------------
# 6. Entrenamiento Neuronal (MLP con HuberLoss, split por bloque, sin fuga)
# ---------------------------------------------------------------------------
def entrenar_mlp_por_bloques(
    df: pd.DataFrame,
    target_col: str = "target_up_t_plus_5m",
    epocas: int = 250,
    lr: float = 1e-2,
    delta_huber: float = 2.0,
    hidden_dim: int = 32,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    work = df.dropna(subset=[target_col]).copy()

    cols_candidatas = [c for c in FEATURE_CANDIDATES if c in work.columns]
    cols_validas = [c for c in cols_candidatas if work[c].notna().mean() >= 0.80]
    if not cols_validas:
        raise ValueError("No hay suficientes columnas numéricas válidas para entrenar.")

    work = work.dropna(subset=cols_validas).reset_index(drop=True)
    bloques = work["bloque_continuo_id"].unique()

    if len(bloques) >= 3:
        mask_tr = work["bloque_continuo_id"].isin(bloques[:-2]).to_numpy()
        mask_va = work["bloque_continuo_id"].isin([bloques[-2]]).to_numpy()
        mask_te = work["bloque_continuo_id"].isin([bloques[-1]]).to_numpy()
    else:
        n = len(work)
        i_tr, i_va = int(n * 0.70), int(n * 0.85)
        mask_tr = np.arange(n) < i_tr
        mask_va = (np.arange(n) >= i_tr) & (np.arange(n) < i_va)
        mask_te = np.arange(n) >= i_va

    X_all = work[cols_validas].to_numpy(dtype=float)
    y_all = work[target_col].to_numpy(dtype=float)

    mu = X_all[mask_tr].mean(axis=0)
    sd = np.where(X_all[mask_tr].std(axis=0) < 1e-8, 1.0, X_all[mask_tr].std(axis=0))
    X_tr = (X_all[mask_tr] - mu) / sd
    X_va = (X_all[mask_va] - mu) / sd if mask_va.any() else X_tr
    X_te = (X_all[mask_te] - mu) / sd if mask_te.any() else X_va

    y_tr = y_all[mask_tr]
    y_va = y_all[mask_va] if mask_va.any() else y_tr
    y_te = y_all[mask_te] if mask_te.any() else y_va

    d_in = X_tr.shape[1]
    W1 = rng.normal(0, 0.2, size=(d_in, hidden_dim))
    b1 = np.zeros(hidden_dim)
    W2 = rng.normal(0, 0.2, size=(hidden_dim, 1))
    b2 = np.zeros(1)

    mW1 = np.zeros_like(W1); vW1 = np.zeros_like(W1)
    mb1 = np.zeros_like(b1); vb1 = np.zeros_like(b1)
    mW2 = np.zeros_like(W2); vW2 = np.zeros_like(W2)
    mb2 = np.zeros_like(b2); vb2 = np.zeros_like(b2)

    def forward(X):
        h = np.tanh(X @ W1 + b1)
        return (h @ W2 + b2).ravel(), h

    best_val_mae = np.inf
    best_params = (W1.copy(), b1.copy(), W2.copy(), b2.copy())
    hist_loss = []

    for step in range(1, epocas + 1):
        pred_tr, h_tr = forward(X_tr)
        err = pred_tr - y_tr
        grad_pred = np.where(np.abs(err) <= delta_huber, err, delta_huber * np.sign(err)) / max(len(y_tr), 1)

        gW2 = h_tr.T @ grad_pred[:, None]
        gb2 = np.array([grad_pred.sum()])
        dh = grad_pred[:, None] @ W2.T
        dz = dh * (1.0 - h_tr ** 2)
        gW1 = X_tr.T @ dz
        gb1 = dz.sum(axis=0)

        b1_a, b2_a, eps = 0.9, 0.999, 1e-8
        for param, g, m, v in [
            (W1, gW1, mW1, vW1), (b1, gb1, mb1, vb1),
            (W2, gW2, mW2, vW2), (b2, gb2, mb2, vb2),
        ]:
            m[:] = b1_a * m + (1 - b1_a) * g
            v[:] = b2_a * v + (1 - b2_a) * (g ** 2)
            param -= lr * (m / (1 - b1_a ** step)) / (np.sqrt(v / (1 - b2_a ** step)) + eps)

        pred_va, _ = forward(X_va)
        val_mae = float(np.mean(np.abs(pred_va - y_va)))
        hist_loss.append(val_mae)
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_params = (W1.copy(), b1.copy(), W2.copy(), b2.copy())

    W1, b1, W2, b2 = best_params
    pred_te, _ = forward(X_te)
    err_te = pred_te - y_te

    return {
        "features": cols_validas,
        "n_train": int(mask_tr.sum()),
        "n_val": int(mask_va.sum()),
        "n_test": int(mask_te.sum()),
        "mae_test": float(np.mean(np.abs(err_te))),
        "rmse_test": float(np.sqrt(np.mean(err_te ** 2))),
        "bias_test": float(np.mean(err_te)),
        "val_mae_hist": hist_loss,
        "y_test": y_te,
        "pred_test": pred_te,
    }


# ---------------------------------------------------------------------------
# 7. Gráficos (Plotly / Matplotlib) + Exportación JSON/Base64
# ---------------------------------------------------------------------------
def graficar_perfil(res_df: pd.DataFrame):
    if HAS_PLOTLY:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=res_df["zona"], y=res_df["temp_salida_zona_c"],
            mode="lines+markers", name="Temp. Salida (°C)"
        ))
        fig.add_trace(go.Scatter(
            x=res_df["zona"], y=res_df["up_acumulada"],
            mode="lines+markers", name="UP Acumulada", yaxis="y2"
        ))
        fig.update_layout(
            xaxis_title="Zona",
            yaxis=dict(title="Temperatura (°C)"),
            yaxis2=dict(title="UP Acumulada", overlaying="y", side="right"),
            height=360,
        )
        st.plotly_chart(fig, use_container_width=True)
    elif HAS_MPL:
        fig, ax1 = plt.subplots(figsize=(8, 3.5))
        ax1.plot(res_df["zona"], res_df["temp_salida_zona_c"], marker="o", label="Temp (°C)")
        ax1.set_xlabel("Zona")
        ax1.set_ylabel("Temperatura (°C)")
        ax2 = ax1.twinx()
        ax2.plot(res_df["zona"], res_df["up_acumulada"], marker="s", color="tab:orange", label="UP")
        ax2.set_ylabel("UP Acumulada")
        st.pyplot(fig)
    else:
        st.line_chart(res_df.set_index("zona")[["temp_salida_zona_c", "up_acumulada"]])


def config_a_json_b64(geom_df: pd.DataFrame, meta: dict) -> str:
    payload = {"meta": meta, "geometria": geom_df.to_dict(orient="records")}
    raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    return base64.b64encode(raw).decode("ascii")


# ---------------------------------------------------------------------------
# 8. Interfaz Streamlit Integrada
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Pasteurizador Digital v2 — Completo", layout="wide")
st.title("Pasteurizador Digital v2 — Gemelo Editable + Krones L9 + Entrenamiento")

with st.sidebar:
    st.header("1. Geometría e Inercia (1–13 Zonas)")
    n_zonas = st.number_input("Número de Cámaras / Zonas (L9 base 11, editable hasta 13)", min_value=1, max_value=13, value=11, step=1)
    longitud_total_m = st.number_input("Longitud Total del Túnel (m)", min_value=5.0, max_value=60.0, value=28.0, step=0.5)
    tau_ref_s = st.number_input("Inercia Base τ referencia (s)", min_value=10.0, max_value=600.0, value=120.0, step=10.0)
    k_reg = st.slider("Acoplamiento Regenerativo (k_reg)", min_value=0.0, max_value=0.5, value=0.15, step=0.01)

    st.divider()
    st.header("2. Simulación Física")
    velocidad_m_min = st.number_input("Velocidad de Cinta (m/min)", min_value=0.1, max_value=5.0, value=1.0, step=0.1)
    duracion_parada_s = st.number_input("Parada Simulada (s)", min_value=0.0, max_value=1800.0, value=0.0, step=30.0)
    init_pu_factor = st.number_input("Init PU Factor", min_value=0.1, max_value=2.0, value=0.7, step=0.05)

    st.divider()
    st.header("3. Archivos Krones L9 (Opcionales)")
    ini_file = st.file_uploader("Pasteur.ini", type=["ini", "txt"])
    io_file = st.file_uploader("IOList.txt", type=["txt", "csv"])

    if st.button("Restaurar Geometría Base", use_container_width=True):
        st.session_state["geom_df"] = construir_geometria_editable(n_zonas, longitud_total_m, tau_ref_s)

if ini_file is not None:
    parsed_ini = parsear_pasteur_ini(ini_file.getvalue().decode("latin-1", errors="replace"))
    st.session_state["krones_ini"] = parsed_ini
    st.sidebar.caption(f"Pasteur.ini detectado: {len(parsed_ini['geom_df'])} zonas L9")
    if st.sidebar.button("Cargar L9 (11 zonas) desde Pasteur.ini", use_container_width=True):
        st.session_state["geom_df"] = adaptar_geometria_a_zonas(parsed_ini["geom_df"], int(n_zonas), tau_ref_s)
    if int(n_zonas) != len(parsed_ini["geom_df"]) and st.sidebar.button(
        f"Adaptar Pasteur.ini a {int(n_zonas)} cámaras", use_container_width=True
    ):
        st.session_state["geom_df"] = adaptar_geometria_a_zonas(parsed_ini["geom_df"], int(n_zonas), tau_ref_s)

if "geom_df" not in st.session_state:
    st.session_state["geom_df"] = construir_geometria_editable(int(n_zonas), longitud_total_m, tau_ref_s)
elif len(st.session_state["geom_df"]) != int(n_zonas):
    st.session_state["geom_df"] = adaptar_geometria_a_zonas(st.session_state["geom_df"], int(n_zonas), tau_ref_s)

tab_gemelo, tab_io, tab_train = st.tabs([
    "Gemelo Digital Editable",
    "Mapa E/S Krones (IOList)",
    "Entrenamiento Neuronal (CSV)",
])

with tab_gemelo:
    st.subheader("Tabla Editable de Zonas, Setpoints e Inercia")
    edited_df = st.data_editor(
        st.session_state["geom_df"],
        use_container_width=True,
        hide_index=True,
        num_rows="fixed",
    )
    st.session_state["geom_df"] = edited_df

    long_real = float(edited_df["longitud_m"].sum() + edited_df["gap_m"].sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Longitud Total Configurada", f"{long_real:.2f} m", delta=f"{long_real - longitud_total_m:+.2f} m")
    c2.metric("Zonas Activas", f"{len(edited_df)}")
    c3.metric("Área (1 deck, 8.292 m)", f"{edited_df['longitud_m'].sum() * WIDTH_DEFAULT_M:.1f} m²")

    res_df, up_final = simular_perfil_tunel(
        edited_df,
        velocidad_m_min=velocidad_m_min,
        duracion_parada_s=duracion_parada_s,
        k_reg=k_reg,
        init_pu_factor=init_pu_factor,
    )
    st.subheader(f"Simulación Física — UP Final: {up_final:.2f} UP")
    graficar_perfil(res_df)
    st.dataframe(res_df, use_container_width=True, hide_index=True)

    meta_export = {
        "cwd": os.getcwd(),
        "n_zonas": int(len(edited_df)),
        "longitud_objetivo_m": float(longitud_total_m),
        "k_reg": float(k_reg),
        "init_pu_factor": float(init_pu_factor),
        "scipy_disponible": HAS_SCIPY,
        "plotly_disponible": HAS_PLOTLY,
        "matplotlib_disponible": HAS_MPL,
    }
    b64_json = config_a_json_b64(edited_df, meta_export)
    st.download_button(
        "Descargar Configuración JSON",
        data=base64.b64decode(b64_json),
        file_name="config_pasteurizador_l9.json",
        mime="application/json",
    )

with tab_io:
    if io_file is not None:
        df_io = parsear_iolist_txt(io_file.getvalue().decode("latin-1", errors="replace"))
        st.write(f"Tags cargados: {len(df_io)}")
        filtro = st.text_input("Filtrar por tag o descripción (ej. Temp, Encoder, Pump, Valve)")
        if filtro:
            mask = (
                df_io["tag_plc"].str.contains(filtro, case=False, na=False)
                | df_io["desc_de"].str.contains(filtro, case=False, na=False)
                | df_io["tag_en"].str.contains(filtro, case=False, na=False)
            )
            st.dataframe(df_io[mask], use_container_width=True, hide_index=True)
        else:
            st.dataframe(df_io, use_container_width=True, hide_index=True)
    else:
        st.info("Sube IOList.txt en la barra lateral para explorar DI/DO/AI/AO, encoders y válvulas de Krones L9.")

with tab_train:
    st.subheader("Carga de Dataset Maestro (.csv)")
    uploaded = st.file_uploader("Sube un CSV consolidado (L9 / Acheral / Multizona)", type=["csv"])
    if uploaded is not None:
        df_up = pd.read_csv(uploaded)
        df_prep = preparar_dataset_entrenamiento(df_up)
        st.write(f"Filas: {len(df_prep)} | Bloques continuos: {df_prep['bloque_continuo_id'].nunique()}")

        cam_cols = [c for c in df_prep.columns if re.match(r"^camara_\d+_c$", c)]
        if HAS_SCIPY and len(cam_cols) >= 2 and st.button("Calibrar τ y k_reg con scipy.optimize.minimize"):
            T_obs = df_prep[cam_cols].ffill().bfill().to_numpy(dtype=float)
            geom_sub = st.session_state["geom_df"].iloc[:len(cam_cols)].copy()
            T_sp_serie = np.tile(geom_sub["setpoint_c"].to_numpy(dtype=float), (len(T_obs), 1))
            dt_med = float(df_prep["dt_minutos"].median() * 60.0) if "dt_minutos" in df_prep.columns else 300.0
            tau_scale, k_cal, rmse_cal = calibrar_inercia_y_reg(T_obs, T_sp_serie, geom_sub, dt_s=dt_med)
            st.success(f"Calibrado: tau_scale={tau_scale:.3f}, k_reg={k_cal:.3f}, RMSE={rmse_cal:.3f} °C")

        target_col = "target_up_t_plus_5m" if "target_up_t_plus_5m" in df_prep.columns else "up_salida"
        epocas = st.slider("Épocas", min_value=50, max_value=800, value=250, step=50)
        if st.button("Entrenar MLP (HuberLoss, Split por Bloque)", type="primary"):
            res = entrenar_mlp_por_bloques(df_prep, target_col=target_col, epocas=epocas)
            m1, m2, m3 = st.columns(3)
            m1.metric("MAE Test (UP)", f"{res['mae_test']:.3f}")
            m2.metric("RMSE Test (UP)", f"{res['rmse_test']:.3f}")
            m3.metric("Bias Test (UP)", f"{res['bias_test']:+.3f}")
            st.line_chart(pd.DataFrame({"val_mae": res["val_mae_hist"]}))
            comp = pd.DataFrame({"y_real": res["y_test"], "y_pred": res["pred_test"]})
            st.line_chart(comp)
            st.caption(f"Features usadas ({len(res['features'])}): {', '.join(res['features'])}")
