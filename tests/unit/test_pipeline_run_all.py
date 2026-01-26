# tests/unit/test_pipeline_run_all.py
# -*- coding: utf-8 -*-
"""
Pruebas unitarias para scripts/pipeline/run_all.py

Objetivo:
    Verificar que el pipeline integrado:

        - Carga una serie de frecuencia preprocesada.
        - Detecta al menos un evento robusto en un caso sintético.
        - Enriquecer los eventos con métricas avanzadas de frecuencia
          (compute_event_features_from_freq).
        - Clasifica los eventos en prioridades A/B/C/D.
        - Intenta calcular (sin romper) métricas RPF (droop + tiempos de
          respuesta) usando compute_rpf_metrics_for_events, ya sea que
          las columnas resultantes contengan NaN o valores válidos.
        - Guarda correctamente un CSV/Parquet de salida.

Importante:
    El test NO exige que las columnas droop_* o resp_* tengan valores
    no nulos (pueden ser todo NaN, por ejemplo si la simulación falla
    o si el evento no es suficientemente severo). Solo se verifica que:
        - existan en el DataFrame final,
        - el pipeline no lance excepciones.

Uso:
    Desde la raíz del proyecto:

        pytest tests/unit/test_pipeline_run_all.py -q
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.pipeline.run_all import run_pipeline 


# -------------------------------------------------------------------------
# Helper para construir un DataFrame de prueba
# -------------------------------------------------------------------------

def _mk_synthetic_freq(fs: int = 10, n: int = 2000) -> pd.DataFrame:
    """
    Construye una serie de frecuencia sintética con un evento claro.

    Construcción:
        - Base 50 Hz.
        - Entre muestras 500 y 560: rampa descendente de 0 → -0.25 Hz.
        - Entre 560 y 800: relajación exponencial positiva.

    Devuelve
    --------
    df : pd.DataFrame
        Columnas:
            - 'start_time' (DatetimeIndex tz-aware UTC)
            - 'frequency'  (Hz)
    """
    f = np.full(n, 50.0)

    # Rampa negativa de ~6 s (60 muestras)
    f[500:560] -= np.linspace(0.0, 0.25, 60)
    # Relajación exponencial
    f[560:800] += 0.25 * np.exp(-np.linspace(0.0, 1.0, 240))

    t0 = pd.Timestamp("2022-01-02 00:00:00", tz="UTC")
    base = pd.date_range(
        t0,
        periods=n,
        freq=f"{int(1000 / fs)}ms",  # p.ej. 100 ms para fs=10 Hz
        tz="UTC",
    )
    return pd.DataFrame({"start_time": base, "frequency": f})


# -------------------------------------------------------------------------
# Test principal del pipeline
# -------------------------------------------------------------------------

def test_run_pipeline_crea_eventos_y_metricas(tmp_path: Path):
    """
    Test de integración "ligero" para el pipeline run_all:

        - Crea un dataset de frecuencia sintético con un evento claro.
        - Ejecuta run_pipeline(...) sobre ese archivo en un directorio temporal.
        - Verifica:
            * que se genera el CSV de salida,
            * que hay al menos un evento detectado,
            * que existen columnas de métricas avanzadas de frecuencia,
            * que existen columnas de métricas RPF (droop_*, resp_*),
              aunque puedan ser NaN.
    """
    # 1) Construir frecuencia sintética y guardarla como Parquet
    df_freq = _mk_synthetic_freq(fs=10, n=2000)

    data_dir = tmp_path / "data" / "processed"
    data_dir.mkdir(parents=True, exist_ok=True)

    input_path = data_dir / "frequency_test_day.parquet"
    df_freq.to_parquet(input_path, index=False)

    # 2) Ejecutar el pipeline en un directorio de results temporal
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    out_csv = run_pipeline(
        input_path=input_path,
        run_name="test_day",
        results_dir=results_dir,
    )

    # 3) Verificar que el archivo de salida existe
    assert out_csv.exists(), "El archivo CSV de salida no fue creado por el pipeline."

    # 4) Cargar resultados y hacer aserciones sobre estructura y columnas
    events = pd.read_csv(out_csv, parse_dates=["t0", "t1"])

    # Debe haber al menos un evento detectado
    assert len(events) >= 1, "Se esperaba al menos un evento detectado en el caso sintético."

    # Columnas básicas del detector robusto
    basic_cols = {
        "event_id",
        "t0",
        "t1",
        "dur_s",
        "max_abs_dfdt",
        "max_abs_df",
        "area_abs_df",  # salida original de detect_events_robust
    }
    assert basic_cols <= set(events.columns), (
        "Faltan columnas básicas de eventos en la salida del pipeline. "
        f"Faltan: {basic_cols - set(events.columns)}"
    )

    # Columnas avanzadas de métricas de frecuencia (compute_event_features_from_freq)
    freq_feature_cols = {
        "area_df_signed",
        "area_df_positive",
        "area_df_negative",
        "attack_time_s",
        "decay_time_s",
        "symmetry_ratio",
        "peak_df_time_offset_s",
        "peak_dfdt_time_offset_s",
        "rms_df",
        "rms_dfdt",
        "skewness_df",
        "kurtosis_df",
        "time_above_deadband",
        "time_above_stdband",
        "pct_above_deadband",
        "num_zero_crossings_df",
        "num_sign_changes_dfdt",
    }
    assert freq_feature_cols <= set(events.columns), (
        "Faltan columnas de métricas avanzadas de frecuencia. "
        f"Faltan: {freq_feature_cols - set(events.columns)}"
    )

    # Columnas de clasificación (priority + umbrales)
    cls_cols = {
        "priority",
        "deadband_used",
        "stdband_used",
        "thrA_df_used",
        "thrA_dfdt_used",
        "thrB_df_used",
        "thrB_dfdt_used",
    }
    assert cls_cols <= set(events.columns), (
        "Faltan columnas de clasificación A/B/C/D o de umbrales usados. "
        f"Faltan: {cls_cols - set(events.columns)}"
    )

    # Columnas de métricas RPF (droop + tiempos de respuesta).
    # IMPORTANTE: NO exigimos que sus valores no sean NaN; solo comprobamos
    # que existan y que el pipeline no haya roto al intentar calcularlas.
    rpf_cols = {
        "droop_R_est",
        "droop_delta_f_Hz",
        "droop_delta_P_MW",
        "droop_t_qs_s",
        "droop_f_pre",
        "droop_f_post",
        "droop_P_pre",
        "droop_P_post",
        "resp_t10_s",
        "resp_t50_s",
        "resp_t90_s",
        "resp_overshoot_pu",
        "resp_t_quasi_steady_s",
    }
    assert rpf_cols <= set(events.columns), (
        "Faltan columnas RPF (droop_* / resp_*) en la salida del pipeline. "
        f"Faltan: {rpf_cols - set(events.columns)}"
    )

