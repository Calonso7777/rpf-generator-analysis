# tests/unit/test_event_detection.py
# -*- coding: utf-8 -*-
"""
Pruebas unitarias para scripts/event_detection.py

Este módulo valida el comportamiento básico de:
    - detect_events                     (detector BASELINE por percentiles globales)
    - detect_events_robust              (detector ROBUSTO orientado a RPF)
    - compute_event_features_from_freq  (enriquecimiento de métricas por evento)
    - classify_events                   (clasificación A/B/C/D de eventos)

Uso:
    Ejecutar en la raíz del proyecto (donde exista scripts/event_detection.py) con:

        pytest -q

Se intenta asegurar que:
    - No hay falsos positivos en señal plana.
    - Se detecta un evento "típico" de rampa y relajación.
    - join_gap + refractory funcionan fusionando mini eventos cercanos.
    - La lógica de muestreo efectivo (fs efectivo) no rompe cosas.
    - El baseline devuelve un DataFrame con las columnas esperadas.
    - El motor de features por evento añade todas las columnas previstas.
    - La clasificación A/B/C/D se aplica y produce etiquetas válidas.
"""

import numpy as np
import pandas as pd

from scripts.event_detection import (
    detect_events_robust,
    detect_events,
    compute_event_features_from_freq,
    classify_events,
)


# -------------------------------------------------------------------------
# Helpers para construir datasets sintéticos
# -------------------------------------------------------------------------

def _mk_df(f, fs: int = 10) -> pd.DataFrame:
    """
    Construye un DataFrame sintético de frecuencia a partir de un array 1D.

    Parámetros
    ----------
    f : array-like
        Serie de frecuencia en Hz (valores numéricos).
    fs : int, opcional (default=10)
        Frecuencia de muestreo en Hz. Se usa para generar la grilla temporal
        de la columna 'start_time', con paso de 1/fs segundos.

    Returns
    -------
    df : pd.DataFrame
        DataFrame con las columnas:
            - 'start_time': índice temporal uniforme, tz-aware UTC
            - 'frequency' : valores de frecuencia (copiados del array f)
    """
    n = len(f)
    t0 = pd.Timestamp("2022-01-01 00:00:00", tz="UTC")

    # Frecuencia de muestreo fs -> periodo de muestreo en milisegundos
    #   fs = 10 Hz -> 100 ms entre muestras -> "100ms"
    base = pd.date_range(
        t0,
        periods=n,
        freq=f"{int(1000 / fs)}ms",
        tz="UTC",
    )
    return pd.DataFrame({"start_time": base, "frequency": f})


# -------------------------------------------------------------------------
# Tests sobre detectores de eventos
# -------------------------------------------------------------------------

def test_no_events_flatline_baseline_and_robust():
    """
    Caso base: señal completamente plana en 50 Hz.

    Construcción:
        - 1000 muestras de frecuencia constantes a 50.0 Hz.

    Esperado:
        - El detector BASELINE (detect_events) no encuentra eventos
          cuando se pide return_features=False -> lista vacía.
        - El detector ROBUSTO (detect_events_robust) devuelve un DataFrame vacío.

    Objetivo:
        Verificar que en ausencia total de perturbaciones no haya falsos
        positivos en ninguno de los dos detectores.
    """
    f = np.full(1000, 50.0)
    df = _mk_df(f, fs=10)

    # Baseline: esperamos una lista vacía
    ev_b = detect_events(df, return_features=False)

    # Robusto: esperamos un DataFrame sin filas
    ev_r = detect_events_robust(df)

    assert isinstance(ev_b, list)
    assert len(ev_b) == 0
    assert ev_r.empty


def test_single_event_ramp_then_relax_robust():
    """
    Señal con un solo evento claro: rampa negativa seguida de relajación.

    Construcción:
        - Señal base: 50 Hz (n = 2000 muestras a 10 Hz -> 200 s).
        - Entre muestras 500 y 560: rampa descendente de 0 -> -0.25 Hz
          (aprox. 6 s de duración).
        - Entre 560 y 800: relajación exponencial, añadiendo un término
          positivo que decae (vuelve hacia 50 Hz).

    Llamada:
        - detect_events_robust con min_duration_s reducido a 1.0 s para
          asegurar que el evento entre en la lógica de duración mínima.

    Esperado:
        - Se detecta exactamente 1 evento.
        - La duración del evento (dur_s) está en un rango razonable:
              6 s <= dur_s <= 200 s

      Es decir, el detector agrupa el tramo de rampa + parte de la
      relajación como un único evento físico.
    """
    fs = 10
    n = 2000
    f = np.full(n, 50.0)

    # Rampa -0.25 Hz durante 6 s (60 muestras)
    f[500:560] -= np.linspace(0, 0.25, 60)

    # Relajación exponencial: añadimos un "bulto" que decae
    f[560:800] += 0.25 * np.exp(-np.linspace(0, 1, 240))

    df = _mk_df(f, fs=fs)

    ev = detect_events_robust(df, min_duration_s=1.0)

    # Debe haber un único evento
    assert len(ev) == 1

    # Duración en un rango sensato (ni microscópica ni ridículamente grande)
    dur = ev.loc[0, "dur_s"]
    assert 6.0 <= dur <= 200.0


def test_join_gap_and_refractory_merge():
    """
    Dos mini eventos muy cercanos en el tiempo deben unirse en un único evento.

    Construcción:
        - Señal base: 50 Hz (n = 1500).
        - Dos pequeños "bajones" de -0.1 Hz:
            * Primer tramo:  indices 400:410
            * Segundo tramo: indices 412:420
          Se dejan solo 2 muestras de separación entre ambos.

    Parámetros clave:
        - min_duration_s=0.5  : para permitir eventos cortos.
        - join_gap_s=0.3      : el cierre morfológico en tiempo debe rellenar
                                pequeños huecos (unir runs cercanos).
        - refractory_s=2.0    : período refractario que ayuda a no contar
                                como eventos separados los que empiezan enseguida.

    Esperado:
        - El detector ROBUSTO fusiona ambos mini tramos en un único evento.
          Es decir, len(ev) == 1.
    """
    fs = 10
    n = 1500
    f = np.full(n, 50.0)

    # Primer mini evento
    f[400:410] -= 0.1
    # Segundo mini evento, muy cerca del primero
    f[412:420] -= 0.1

    df = _mk_df(f, fs=fs)

    ev = detect_events_robust(
        df,
        min_duration_s=0.5,
        join_gap_s=0.3,
        refractory_s=2.0,
    )

    # Deben unirse en un único evento
    assert len(ev) == 1


def test_sampling_jitter_tolerated():
    """
    Verifica que el detector ROBUSTO tolere razonablemente el muestreo
    a través de la estimación de fs efectivo (_effective_fs).

    Nota:
        En este test no se modifica la grilla de tiempos (no se introduce
        jitter explícito en start_time), pero la idea es asegurar que
        la combinación de:
            - cálculo de fs efectivo a partir de los timestamps
            - uso de fs_use en la lógica

        no rompe un caso simple en el que hay apenas una rampa moderada.

    Construcción:
        - Señal base: 50 Hz.
        - Entre muestras 300 y 360: rampa ascendente de 0 → +0.2 Hz.

    Esperado:
        - Se detecta al menos 1 evento (len(ev) >= 1).
    """
    fs = 10
    n = 1000
    f = np.full(n, 50.0)

    # Rampa ascendente de 0 -> +0.2 Hz
    f[300:360] += np.linspace(0, 0.2, 60)

    df = _mk_df(f, fs=fs)
    ev = detect_events_robust(df, min_duration_s=0.5)

    # Debe haber al menos un evento robusto
    assert len(ev) >= 1


def test_baseline_features_shape_and_timestamp_index():
    """
    Verifica que el detector BASELINE, cuando se pide return_features=True,
    devuelva un DataFrame con las columnas de features esperadas.

    Construcción:
        - Señal base: 50 Hz (n = 1200).
        - Pequeña rampa negativa de 0 → -0.15 Hz entre índices 500 y 560.

    Llamada:
        - detect_events(..., return_features=True)

    Esperado:
        - El DataFrame resultante contiene al menos las columnas:
            'event_id', 't0', 't1', 'dur_s', 'max_abs_dfdt', 'max_abs_df'

      No se valida el número exacto de eventos ni los valores concretos
      de las métricas; este test es puramente estructural (shape del output).
    """
    f = np.full(1200, 50.0)
    f[500:560] -= np.linspace(0, 0.15, 60)

    df = _mk_df(f, fs=10)
    ev_b = detect_events(df, return_features=True)

    expected_cols = {
        "event_id",
        "t0",
        "t1",
        "dur_s",
        "max_abs_dfdt",
        "max_abs_df",
    }

    assert expected_cols <= set(ev_b.columns)


# -------------------------------------------------------------------------
# Tests sobre métricas avanzadas y clasificación
# -------------------------------------------------------------------------

def test_compute_event_features_basic_shape_and_values():
    """
    Verifica que compute_event_features_from_freq:

        - Devuelva un DataFrame con las mismas filas que events_df de entrada.
        - Añada todas las columnas de métricas avanzadas previstas.
        - Genere valores finitos (no todos NaN) para un evento sintético
          claramente perturbado.

    Construcción:
        - Señal similar a la de test_single_event_ramp_then_relax_robust:
            rampa negativa + relajación.
        - Se detectan eventos con detect_events_robust.
        - Se llama a compute_event_features_from_freq sobre esos eventos.
    """
    fs = 10
    n = 2000
    f = np.full(n, 50.0)

    # Rampa -0.25 Hz durante 6 s (60 muestras)
    f[500:560] -= np.linspace(0, 0.25, 60)
    # Relajación exponencial
    f[560:800] += 0.25 * np.exp(-np.linspace(0, 1, 240))

    df = _mk_df(f, fs=fs)

    # Detectamos eventos robustos (al menos uno)
    ev = detect_events_robust(df, min_duration_s=1.0)
    assert len(ev) >= 1

    # Calculamos las métricas avanzadas
    ev_feat = compute_event_features_from_freq(df, ev, f_ref=50.0)

    # Debe conservar el número de filas
    assert len(ev_feat) == len(ev)

    # Conjunto mínimo de columnas nuevas que esperamos ver
    expected_new_cols = {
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

    assert expected_new_cols <= set(ev_feat.columns)

    # Para el primer evento, algunas métricas deben ser finitas / razonables
    first = ev_feat.iloc[0]

    # Área firmada no debería ser NaN (hay excursión neta)
    assert np.isfinite(first["area_df_signed"])

    # La RMS de Δf debe ser > 0 porque hay perturbación
    assert first["rms_df"] > 0

    # El tiempo por encima de deadband no puede ser negativo
    assert first["time_above_deadband"] >= 0.0

    # La fracción por encima de deadband está en [0, 1]
    assert 0.0 <= first["pct_above_deadband"] <= 1.0


def test_classify_events_adds_priority_and_threshold_columns():
    """
    Verifica que classify_events:

        - Añade la columna 'priority' al DataFrame de eventos.
        - Añade las columnas de umbrales usados para trazabilidad:
          'deadband_used', 'stdband_used',
          'thrA_df_used', 'thrA_dfdt_used', 'thrB_df_used', 'thrB_dfdt_used'.
        - Asigna etiquetas de prioridad dentro del conjunto {'A','B','C','D'}.

    Construcción:
        - Reutiliza un caso con al menos un evento robusto (rampa + relajación).
        - Aplica classify_events sobre el DataFrame de eventos resultante.
    """
    fs = 10
    n = 2000
    f = np.full(n, 50.0)

    # Rampa significativa para garantizar al menos un evento
    f[500:560] -= np.linspace(0, 0.3, 60)
    f[560:800] += 0.3 * np.exp(-np.linspace(0, 1, 240))

    df = _mk_df(f, fs=fs)

    ev = detect_events_robust(df, min_duration_s=1.0)
    assert len(ev) >= 1

    ev_cls = classify_events(ev)

    # Debe tener misma cantidad de filas
    assert len(ev_cls) == len(ev)

    # Columnas nuevas esperadas
    expected_cols = {
        "priority",
        "deadband_used",
        "stdband_used",
        "thrA_df_used",
        "thrA_dfdt_used",
        "thrB_df_used",
        "thrB_dfdt_used",
    }
    assert expected_cols <= set(ev_cls.columns)

    # Todas las prioridades deben estar en el conjunto permitido
    valid_labels = {"A", "B", "C", "D"}
    assert set(ev_cls["priority"].unique()).issubset(valid_labels)
