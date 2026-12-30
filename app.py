import base64
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import minimize

BASE_DIR = Path(__file__).resolve().parent

try:
    from src.krones_complement import (
        cargar_fuente_krones_complemento,
        proponer_temperaturas_camaras,
        verificar_pesos_pytorch,
    )
except ImportError:
    def cargar_fuente_krones_complemento(ruta_str: str, fallback_recipes_db: dict, n_zones: int = 11) -> dict:
        return dict(fallback_recipes_db)

    def proponer_temperaturas_camaras(*args, **kwargs):
        return kwargs.get("default", {})

    def verificar_pesos_pytorch(*args, **kwargs) -> bool:
        return False


def _img_to_data_uri(img_path: str | Path) -> str:
    """Convierte una imagen local a data URI base64 de forma segura."""
    if not img_path:
        return ""
    p = Path(img_path)
    if not p.is_absolute() and not p.exists():
        candidate = BASE_DIR / p
        if candidate.exists():
            p = candidate
    if not p.exists() or not p.is_file():
        return ""
    try:
        mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
        encoded = base64.b64encode(p.read_bytes()).decode("utf-8")
        return f"data:{mime};base64,{encoded}"
    except Exception:
        return ""


def _resolve_bottle_image_path() -> Path | None:
    candidates = [
        BASE_DIR / "botella.png",
        Path("botella.png"),
        BASE_DIR / "src" / "botella.png",
    ]
    for c in candidates:
        if c.exists() and c.is_file():
            return c
    return None


def main() -> None:
    st.set_page_config(page_title="Pasteurizador Digital v2", layout="wide")
    st.title("Pasteurizador Digital v2 — Simulador y Cursor de Botella")

    # Datos base alineados con el contexto del tablero
    fechas = ["2026-12-03", "2026-12-04", "2026-12-05", "2026-12-06", "2026-12-07"]
    up_salida = [11.60, 11.08, 11.20, 10.90, 10.06]

    camaras = ["Cámara 5", "Cámara 8", "Cámara 7", "Cámara 6"]
    temps = [54.24, 58.51, 59.93, 60.25]

    col_left, col_right = st.columns(2)
    with col_left:
        fig_up = go.Figure(go.Scatter(x=fechas, y=up_salida, mode="lines+markers", name="UP Salida"))
        fig_up.update_layout(title="Evolución Diaria Promedio de UP de Salida", height=320)
        st.plotly_chart(fig_up, use_container_width=True)

    with col_right:
        fig_temp = go.Figure(go.Bar(x=camaras, y=temps, name="Temp Media (°C)"))
        fig_temp.update_layout(title="Temperatura Media por Cámara Caliente (°C)", height=320)
        st.plotly_chart(fig_temp, use_container_width=True)

    st.subheader("Cursor de Botella en el Túnel")
    tunnel_length = st.slider("Longitud del túnel (m)", min_value=10.0, max_value=40.0, value=25.0, step=0.5)
    bottle_pos = st.slider("Posición de la botella (m)", min_value=0.0, max_value=tunnel_length, value=min(12.8, tunnel_length), step=0.1)
    pct = max(0.0, min(100.0, (bottle_pos / tunnel_length) * 100.0))

    bottle_img_path = _resolve_bottle_image_path()
    uri = _img_to_data_uri(bottle_img_path) if bottle_img_path else ""

    if uri:
        visual_html = f"""
        <div style="position:relative; width:100%; height:110px; background:#1e242b; border-radius:8px; border:1px solid #3a4452; overflow:hidden;">
            <div style="position:absolute; left:0; right:0; bottom:18px; height:4px; background:#5c6b7d;"></div>
            <img src="{uri}" alt="Botella" style="position:absolute; bottom:22px; left:calc({pct:.2f}% - 18px); height:72px; width:auto;" />
        </div>
        """
        st.markdown(visual_html, unsafe_allow_html=True)
    else:
        st.info("No se encontró `botella.png`; se muestra indicador numérico de posición.")
        st.progress(pct / 100.0, text=f"Posición: {bottle_pos:.2f} m ({pct:.1f}%)")

    # Carga de recetas Krones (con fallback si no existe el .xlsx)
    recipes = cargar_fuente_krones_complemento(
        os.getenv("KRONES_RECETAS_PATH", ""),
        fallback_recipes_db={"DEFAULT": {"nombre": "Receta Base", "zonas": [60.0] * 11, "up_objetivo": 12.0}},
    )
    st.caption(f"Recetas cargadas: {len(recipes)} | PyTorch pesos activos: {verificar_pesos_pytorch()}")


if __name__ == "__main__":
    main()
