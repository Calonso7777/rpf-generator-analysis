# tests/integration/test_full_rpf_pipeline.py
# -*- coding: utf-8 -*-
"""
Test de INTEGRACIÓN del pipeline RPF completo.

Este test valida la interacción REAL entre los módulos:

    - scripts.event_detection
    - scripts.metrics (compute_event_features_from_freq, compute_rpf_metrics_for_events)
    - scripts.hygov_model
    - scripts.pipeline.run_all

Objetivos:
    * El pipeline completo debe ejecutarse SIN EXCEPCIONES.
    * Debe generar archivos Parquet/CSV en el directorio temporal de pytest.
    * El DataFrame final debe contener:
        - Las columnas básicas de eventos detectados.
        - Las columnas de métricas avanzadas de frecuencia.
        - Las columnas RPF (droop, tiempos, overshoot), aunque su contenido
          pueda ser NaN si la simulación no produce escalón válido.
    * Al menos UN evento debe aparecer si la señal sintética contiene una perturbación.

IMPORTANTE:
    Este no es un test unitario: valida el proceso END-TO-END.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
import pytest

from scripts.pipeline.run_all import run_pipeline


# ---------------------------------------------------------------------
# Helper: construir frecuencia sintética con un evento claro
# ---------------------------------------------------------------------
def _mk_synthetic_freq(fs: int = 10, n: int = 2000) -> pd.DataFrame:
    """
    Construye un DataFrame sintético con:
        - Base 50 Hz
        - Evento realista: rampa descendente 0 -> -0.25 Hz
          entre muestras [500:560], seguido de relajación.

    Esto garantiza detección por el detector robusto y cálculo de
    métricas posteriores.
    """
    f = np.full(n, 50.0)

    # Rampa: -0.25 Hz en 60 muestras (~6 s)
    f[500:560] -= np.linspace(0, 0.25, 60)

    # Relajación exponencial
    f[560:800] += 0.25 * np.exp(-np.linspace(0, 1, 240))

    # Armar timestamps a 10 Hz
    t0 = pd.Timestamp("2022-01-01 00:00:00", tz="UTC")
    idx = pd.date_range(start=t0, periods=n, freq=f"{int(1000/fs)}ms", tz="UTC")

    return pd.DataFrame({"start_time": idx, "frequency": f})


# ---------------------------------------------------------------------
# Test de integración
# ---------------------------------------------------------------------
def test_full_rpf_pipeline_end_to_end(tmp_path: Path):
    """
    Test END-TO-END del pipeline completo.

    Flujo validado:
        1) Crear dataset sintético.
        2) Guardarlo en Parquet dentro del directorio temporal pytest.
        3) Ejecutar run_pipeline.
        4) Verificar:
            - Se generan CSV/Parquet.
            - df final contiene columnas básicas, avanzadas y RPF.
            - Al menos un evento es detectado.
            - Las columnas RPF existen (aunque puedan ser NaN).
    """
    # 1) Dataset sintético
    df = _mk_synthetic_freq()
    input_path = tmp_path / "freq_test.parquet"
    df.to_parquet(input_path)

    # 2) Ejecutar pipeline
    out_path = run_pipeline(input_path=input_path, run_name="synthetic", results_dir=tmp_path)

    # 3) Verificar outputs
    assert out_path.exists(), "El CSV de salida no fue generado por run_pipeline."

    # El Parquet también debe existir
    out_parquet = tmp_path / "events_metrics_synthetic.parquet"
    assert out_parquet.exists(), "El archivo Parquet no fue generado."

    # 4) Cargar resultados
    df_out = pd.read_parquet(out_parquet)

    # Debe haber al menos un evento
    assert len(df_out) >= 1, "El pipeline no detectó ningún evento en la señal sintética."

    # Columnas mínimas que deben existir en cualquier ejecución RPF
    expected_basic = {"event_id", "t0", "t1", "dur_s", "max_abs_df", "max_abs_dfdt", "area_abs_df"}
    assert expected_basic <= set(df_out.columns), "Faltan columnas básicas de eventos."

    # Columnas de métricas avanzadas de frecuencia
    expected_freq_features = {
        "area_df_signed",
        "area_df_positive",
        "area_df_negative",
        "rms_df",
        "rms_dfdt",
        "peak_df_time_offset_s",
        "peak_dfdt_time_offset_s",
        "time_above_deadband",
        "time_above_stdband",
        "pct_above_deadband",
        "num_zero_crossings_df",
        "num_sign_changes_dfdt",
    }
    assert expected_freq_features <= set(df_out.columns), "Faltan columnas de métricas avanzadas."

    # Columnas RPF — pueden ser NaN, pero deben existir
    expected_rpf_cols = {
        "droop_R_est",
        "droop_delta_f_Hz",
        "droop_delta_P_MW",
        "resp_t10_s",
        "resp_t50_s",
        "resp_t90_s",
        "resp_overshoot_pu",
        "resp_t_quasi_steady_s",
    }
    assert expected_rpf_cols <= set(df_out.columns), "Faltan columnas RPF."

    # No debe lanzar ninguna excepción -> llegar aquí significa éxito
    print("\n[OK] Pipeline RPF end-to-end ejecutado correctamente.")
