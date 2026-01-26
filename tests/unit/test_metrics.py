# test/unit/test_metrics.py
# -*- coding: utf-8 -*-
"""
Pruebas unitarias para scripts/metrics.py

Este módulo valida dos niveles de funcionalidad:

1) Funciones de bajo nivel sobre un evento artificial sencillo:
   - estimate_droop_from_event_real
   - step_response_times_real

2) Función de alto nivel compute_rpf_metrics_for_events, que enriquece
   un DataFrame de eventos con métricas avanzadas RPF, utilizando
   potencia simulada mediante HYGOV cuando no hay potencia real.

El escenario de prueba es un escalón ideal de frecuencia donde se conoce
la respuesta esperada a grandes rasgos:
    - 0-10 s  : 50.0 Hz
    - 10-40 s : 49.8 Hz
    - 40-60 s : 50.0 Hz

Con esta señal, la unidad debería:
    - Aumentar potencia mecánica ante la caída de frecuencia.
    - Presentar un comportamiento tipo respuesta al escalón
      (t_10 < t_50 < t_90).
"""

import numpy as np
import pandas as pd

from scripts.hygov_model import (
    default_ppleufu_params,
    simulate_from_frequency_df,
)
from scripts.metrics import (
    estimate_droop_from_event_real,
    step_response_times_real,
    compute_rpf_metrics_for_events,
)


def _build_artificial_step_event():
    """
    Construye el evento artificial común a ambos tests:

    Señal de frecuencia (Hz):
      - 0-10 s  : 50.0
      - 10-40 s : 49.8
      - 40-60 s : 50.0

    Devuelve
    --------
    df_event : DataFrame con columnas ['start_time', 'frequency']
    params   : HygovParameters por defecto
    dt       : paso de muestreo (s)
    """
    fs = 10          # Hz
    dt = 1.0 / fs
    T = 60.0         # duración total (s)

    # Vector de tiempos y frecuencia ideal por tramos
    t = np.arange(0, T, dt)
    f = np.full_like(t, 50.0, dtype=float)
    f[(t >= 10.0) & (t < 40.0)] = 49.8

    # Índice temporal uniforme (10 Hz)
    time_index = pd.date_range(
        "2022-01-01 00:00:00",
        periods=len(t),
        freq=f"{int(dt * 1000)}ms",
        tz="UTC",
    )

    df_event = pd.DataFrame({
        "start_time": time_index,
        "frequency": f,
    })

    params = default_ppleufu_params()
    return df_event, params, dt


def test_metrics_on_artificial_step():
    """
    Test de nivel "bajo": usa directamente las funciones
    estimate_droop_from_event_real y step_response_times_real
    sobre el evento artificial.

    Objetivos:
      - Verificar que R_est es finito y coherente en signo.
      - Verificar que Δf < 0 (escalón de caída de frecuencia).
      - Verificar que ΔP > 0 (la turbina aumenta potencia).
      - Verificar que t10 <= t50 <= t90 y t10 >= 0.
    """
    # Construcción del evento artificial y parámetros HYGOV
    df_event, params, dt = _build_artificial_step_event()

    # Simulación HYGOV a partir de la serie de frecuencia
    df_sim = simulate_from_frequency_df(
        df_event,
        params,
        P_set_pu=0.87,
    )

    # Indexado temporal (DatetimeIndex) para las funciones de métricas
    df_event_i = df_event.copy()
    df_event_i.set_index("start_time", inplace=True)
    df_sim_i = df_sim.set_index(df_event_i.index)[["P_m_MW"]]

    # Definición del instante de inicio físico del evento (t0_event = 10 s)
    t_step = 10.0
    idx_step = int(round(t_step / dt))
    t0_event = df_event_i.index[idx_step]

    # --- Cálculo de R_est y del escalón efectivo ---
    droop_info = estimate_droop_from_event_real(
        df_event=df_event_i,
        df_sim_event=df_sim_i,
        f_nom=params.f_nom,
        s_base_mva=params.s_base_mva,
        t0_event=t0_event,
        search_window_s=20.0,  # interesa hasta 30 s desde t0_event
    )

    # --- Cálculo de tiempos de respuesta y overshoot ---
    resp_info = step_response_times_real(
        df_event=df_event_i,
        df_sim_event=df_sim_i,
        t0_event=t0_event,
        search_window_s=20.0,
    )

    # ---------------------- Tests de consistencia ---------------------- #

    # Estatismo estimado debe ser numérico (no NaN)
    assert not np.isnan(droop_info["R_est"]), "R_est no debería ser NaN"

    # La frecuencia cae de 50 a 49.8 Hz -> Δf < 0
    assert droop_info["delta_f_Hz"] < 0, "Δf debe ser negativo para este escalón"

    # La turbina responde aumentando potencia mecánica -> ΔP > 0
    assert droop_info["delta_P_MW"] > 0, "ΔP debe ser positivo"

    # Tiempos t10/t50/t90 deben estar en orden creciente (si no son NaN)
    t10 = resp_info["t_levels"][0.1]
    t50 = resp_info["t_levels"][0.5]
    t90 = resp_info["t_levels"][0.9]

    assert t10 >= 0, "t10 debe ser >= 0"
    assert t10 <= t50 <= t90, "mal orden de tiempos de respuesta (t10 <= t50 <= t90)"


def test_compute_rpf_metrics_for_events_on_artificial_step():
    """
    Test de nivel "alto": valida compute_rpf_metrics_for_events sobre
    el mismo evento artificial, simulando el caso real de pipeline:

        df_freq (global) + df_events (con t0/t1/priority) -> df_out enriquecido

    Se verifica que:
      - El evento se enriquece con columnas droop_* y resp_*.
      - R_est es finito y coherente en signo.
      - Δf < 0 y ΔP > 0.
      - t10/t50/t90 se encuentran en orden creciente.
    """
    # 1) Evento artificial y parámetros del modelo
    df_freq, params, dt = _build_artificial_step_event()

    # 2) Construimos df_events con un único evento que representa el escalón:
    #    t0 = 10 s, t1 = 40 s, max_abs_df ≈ 0.2 Hz, prioridad "A".
    fs = int(round(1.0 / dt))
    t0_s = 10.0
    t1_s = 40.0

    idx_t0 = int(round(t0_s * fs))
    idx_t1 = int(round(t1_s * fs)) - 1  # último índice < 40 s

    time_index = df_freq["start_time"]
    t0 = time_index.iloc[idx_t0]
    t1 = time_index.iloc[idx_t1]

    # Excursión máxima de frecuencia respecto a 50 Hz (0.2 Hz)
    max_abs_df = float(np.abs(df_freq["frequency"] - 50.0).max())

    df_events = pd.DataFrame(
        {
            "event_id": [0],
            "t0": [t0],
            "t1": [t1],
            "max_abs_df": [max_abs_df],
            "priority": ["A"],  # prioridad alta, dentro de allowed_priorities
        }
    )

    # 3) Ejecutamos compute_rpf_metrics_for_events sin df_power:
    #    se usará HYGOV internamente para simular P_m_MW.
    df_out = compute_rpf_metrics_for_events(
        df_freq=df_freq,
        df_events=df_events,
        df_power=None,
        use_hygov_if_no_power=True,
        f_nom=params.f_nom,
        s_base_mva=params.s_base_mva,
        P_set_pu=0.87,
        search_window_s=20.0,  # coherente con el test anterior
    )

    # Debe haber exactamente una fila (un evento)
    assert len(df_out) == 1, "Debe existir exactamente un evento en df_out"

    ev = df_out.iloc[0]

    # ----------------- Comprobación de columnas añadidas ----------------- #

    expected_cols = [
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
    ]
    for c in expected_cols:
        assert c in df_out.columns, f"Falta columna RPF esperada: {c}"

    # ---------------------- Tests de consistencia RPF --------------------- #

    # Estatismo estimado debe ser numérico (no NaN)
    assert not np.isnan(ev["droop_R_est"]), "droop_R_est no debería ser NaN"

    # La frecuencia cae -> delta_f_Hz < 0
    assert ev["droop_delta_f_Hz"] < 0, "droop_delta_f_Hz debe ser negativo"

    # La turbina aumenta potencia ante la caída de frecuencia -> delta_P_MW > 0
    assert ev["droop_delta_P_MW"] > 0, "droop_delta_P_MW debe ser positivo"

    # Tiempos de respuesta deben existir y estar ordenados (si no son NaN)
    t10 = ev["resp_t10_s"]
    t50 = ev["resp_t50_s"]
    t90 = ev["resp_t90_s"]

    assert t10 >= 0, "resp_t10_s debe ser >= 0"
    assert t10 <= t50 <= t90, "mal orden de resp_t10_s <= resp_t50_s <= resp_t90_s"
