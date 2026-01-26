# scripts/metrics.py
# -*- coding: utf-8 -*-
"""
Métricas de respuesta de regulación primaria (RPF) para eventos de frecuencia.
------------------------------------------------------------------------------

Este módulo implementa funciones para estimar, a partir de un evento de
frecuencia real (p.ej. Fingrid) y de la potencia mecánica simulada por el
modelo HYGOV (o potencia real medida):

    - Estatismo efectivo (R_est).
    - Tiempos de respuesta t_10, t_50, t_90 (segundos desde el inicio físico
      del evento).
    - Overshoot relativo de la potencia mecánica.
    - Tiempo interno de "cuasi-estacionario" del evento (t_qs).

Suposiciones básicas de las funciones de bajo nivel
---------------------------------------------------
* df_event: DataFrame con índice temporal (DatetimeIndex) y columna:
      - 'frequency'  : frecuencia medida del sistema [Hz]

* df_sim_event: DataFrame con mismo índice (o al menos reindexable) y columna:
      - 'P_m_MW'     : potencia mecánica (simulada por HYGOV o real) [MW]

En ambos casos, se supone que el índice es aproximadamente uniforme
(p.ej. 10 Hz) pero se permite cierto jitter.

Idea general para las métricas RPF (funciones de bajo nivel)
------------------------------------------------------------
1) El "inicio del evento" para RPF se toma como t0_event (inicio físico,
   normalmente el t0 robusto de detección: salida de banda muerta).

2) El tiempo relativo se define como:

       t_rel = (index - t0_event)  [segundos]

3) Se define una ventana pre-evento en t_rel (por defecto [-8, -2] s) para
   calcular promedios previos de frecuencia y potencia.

4) Se busca un tramo cuasi-estacionario (t_qs) dentro de una ventana de
   búsqueda limitada (p.ej. [2, 60] s), usando |df/dt| pequeño durante
   min_flat_s segundos.

5) La ventana post-evento para promedios se define como [t_qs, t_qs + L]
   (L = post_len_s).

6) Con los promedios pre y post se calculan Δf, ΔP y R_est ≈ -Δω / ΔP_pu.

7) Los tiempos t_10, t_50, t_90 se calculan sobre la curva de potencia
   normalizada a ΔP (respecto a P_pre y P_final), y el overshoot se calcula
   como (P_peak - P_final) / ΔP.

En este archivo también se añade una función de más alto nivel:

    compute_rpf_metrics_for_events(...)

que toma:
    - un DataFrame de frecuencia global (df_freq),
    - un DataFrame de eventos (df_events) con t0/t1/etc.,
    - opcionalmente un DataFrame de potencia real df_power,
    - y los enriquece con columnas droop_* y resp_* para cada evento
      elegible (normalmente prioriddes A/B/C).
"""

from __future__ import annotations

from typing import Dict, Tuple, Iterable, Optional

import numpy as np
import pandas as pd

# Importamos HYGOV para poder simular potencia cuando no hay potencia real
from scripts.hygov_model import default_ppleufu_params, simulate_from_frequency_df


__all__ = [
    "estimate_droop_from_event_real",
    "step_response_times_real",
    "compute_rpf_metrics_for_events",
]


# -------------------------------------------------------------------------
# Helpers básicos de tiempo y promedios
# -------------------------------------------------------------------------

def _relative_time_seconds(index: pd.DatetimeIndex) -> pd.Series:
    """
    Devuelve una Serie con el tiempo relativo en segundos respecto al inicio
    del índice (t = 0 en index[0]).

    Se usa en algunos tests sintéticos; en las funciones principales se
    trabaja con t = 0 en t0_event, que puede ser distinto del primer timestamp.

    Parámetros
    ----------
    index : pd.DatetimeIndex
        Índice temporal del evento.

    Devuelve
    --------
    pd.Series
        Serie t_rel_s con el mismo índice y valores en segundos (float).
    """
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("_relative_time_seconds espera un DatetimeIndex")

    t0 = index[0]
    t_rel = (index - t0).total_seconds()
    return pd.Series(t_rel, index=index, name="t_rel_s")


def _mean_in_window(
    t_rel: pd.Series,
    y: pd.Series,
    t0: float,
    t1: float,
) -> float:
    """
    Calcula el promedio de y(t) en la ventana temporal [t0, t1] (segundos).

    t_rel y y deben compartir índice (DatetimeIndex). Se usa típicamente
    con t_rel definido respecto a t0_event.

    Parámetros
    ----------
    t_rel : pd.Series
        Serie de tiempos relativos en segundos.
    y : pd.Series
        Serie de la magnitud a promediar (frecuencia o potencia).
    t0, t1 : float
        Límites inferior y superior de la ventana (segundos).

    Devuelve
    --------
    float
        Promedio de y dentro de la ventana, o NaN si no hay muestras.
    """
    if len(t_rel) == 0 or len(y) == 0:
        return float("nan")

    # Aseguramos alineación de índices
    if not t_rel.index.equals(y.index):
        y = y.reindex(t_rel.index).interpolate()

    mask = (t_rel >= t0) & (t_rel <= t1)
    if mask.sum() == 0:
        return float("nan")
    return float(y[mask].mean())


def _infer_dt(index: pd.DatetimeIndex) -> float:
    """
    Estima el paso de muestreo dt (s) a partir de un DatetimeIndex.

    Calcula la mediana de los incrementos y la devuelve como dt.

    Parámetros
    ----------
    index : pd.DatetimeIndex

    Devuelve
    --------
    float
        Paso de muestreo estimado en segundos.

    Lanza
    -----
    ValueError si no hay suficientes muestras o si dt <= 0.
    """
    if len(index) < 2:
        raise ValueError("No se puede inferir dt con menos de 2 muestras.")

    deltas = (index[1:] - index[:-1]).total_seconds()
    dt = float(np.median(deltas))
    if dt <= 0:
        raise ValueError("dt estimado no positivo.")
    return dt


# -------------------------------------------------------------------------
# Detección de tramo cuasi-estacionario dentro de un evento real
# -------------------------------------------------------------------------

def _find_quasi_steady_time(
    freq: pd.Series,
    t_rel: pd.Series,
    dfdt_thr_hz_s: float = 0.002,
    min_span_s: float = 5.0,
    search_window_s: float = 60.0,
    start_after_s: float = 2.0,
) -> float:
    """
    Busca el primer instante t_qs (s, relativo a t0_event) donde la frecuencia
    es "cuasi estacionaria", es decir, donde |df/dt| se mantiene por debajo
    de un umbral durante al menos min_span_s segundos.

    IMPORTANTE: la búsqueda se limita explícitamente a la ventana
    [start_after_s, search_window_s]. Si en esa ventana no se encuentra
    un tramo suficientemente plano, se hace fallback al valor:

        t_qs = min(search_window_s, t_rel_max) - min_span_s

    lo que fuerza a que el post-procesado (ventanas post-evento) se mantenga
    SIEMPRE dentro del horizonte RPF de interés (por defecto, ~60 s).
    
    """
    if freq.empty:
        return float("nan")

    index = freq.index
    dt = _infer_dt(index)
    y = freq.to_numpy(dtype=float)

    # df/dt por diferencias finitas
    dfdt = np.zeros_like(y)
    if len(y) >= 3:
        dfdt[1:-1] = (y[2:] - y[:-2]) / (2.0 * dt)
        dfdt[0] = (y[1] - y[0]) / dt
        dfdt[-1] = (y[-1] - y[-2]) / dt

    # Ventana de búsqueda limitada [start_after_s, search_window_s]
    t_rel = pd.Series(t_rel, index=index)
    sel = (t_rel >= start_after_s) & (t_rel <= search_window_s)
    if sel.sum() == 0:
        # Si no hay muestras suficientes en esa ventana, usamos el final de la
        # señal o search_window_s (lo que sea menor) como fallback.
        t_end = min(float(t_rel.iloc[-1]), search_window_s)
        return max(t_end - min_span_s, start_after_s)

    t_rel_sel = t_rel[sel]
    dfdt_sel = np.abs(dfdt[sel.to_numpy()])

    flat = dfdt_sel <= dfdt_thr_hz_s
    if not flat.any():
        # No hay tramo suficientemente plano dentro de la ventana;
        # fallback: final dentro de search_window_s menos min_span_s.
        t_end = min(float(t_rel_sel.iloc[-1]), search_window_s)
        return max(t_end - min_span_s, start_after_s)

    min_span_n = int(np.ceil(min_span_s / dt))
    flat_vals = np.asarray(flat)

    # Búsqueda de la primera run de True de longitud >= min_span_n
    run_len = 0
    for k, is_flat in enumerate(flat_vals):
        if is_flat:
            run_len += 1
            if run_len >= min_span_n:
                first_idx = k - run_len + 1
                t_qs = float(t_rel_sel.iloc[first_idx])
                return max(t_qs, start_after_s)
        else:
            run_len = 0

    # Fallback defensivo (no debería llegar aquí si flat.any()):
    t_end = min(float(t_rel_sel.iloc[-1]), search_window_s)
    return max(t_end - min_span_s, start_after_s)


# -------------------------------------------------------------------------
# Estatismo efectivo para eventos reales (Fingrid + HYGOV / potencia real)
# -------------------------------------------------------------------------

def estimate_droop_from_event_real(
    df_event: pd.DataFrame,
    df_sim_event: pd.DataFrame,
    *,
    f_nom: float = 50.0,
    s_base_mva: float = 100.0,
    pre_window_s: Tuple[float, float] = (-8.0, -2.0),
    post_len_s: float = 8.0,
    dfdt_thr_hz_s: float = 0.002,
    min_flat_s: float = 5.0,
    search_window_s: float = 60.0,
    start_after_s: float = 2.0,
    t0_event: pd.Timestamp | None = None,
) -> Dict[str, float]:
    """
    Estima el estatismo R efectivo de la unidad para un evento real, usando
    la frecuencia medida (df_event) y la potencia mecánica (df_sim_event).

    Ver docstring del módulo para más detalles.
    """
    # Manejo de casos vacíos
    if df_event.empty or df_sim_event.empty:
        return {
            "R_est": float("nan"),
            "delta_f_Hz": float("nan"),
            "delta_P_MW": float("nan"),
            "t_qs_s": float("nan"),
            "f_pre": float("nan"),
            "f_post": float("nan"),
            "P_pre": float("nan"),
            "P_post": float("nan"),
        }

    # Alineación por índice (interpolación si es necesario)
    if not isinstance(df_event.index, pd.DatetimeIndex):
        raise TypeError("estimate_droop_from_event_real: df_event.index debe ser DatetimeIndex")
    if not df_event.index.equals(df_sim_event.index):
        df_sim_event = df_sim_event.reindex(df_event.index).interpolate()

    freq = df_event["frequency"].astype(float)
    Pm = df_sim_event["P_m_MW"].astype(float)

    # Definir t0_event
    if t0_event is None:
        t0_event = df_event.index[0]
    t0_event = pd.to_datetime(t0_event, utc=True)

    # Tiempo relativo en s respecto a t0_event
    t_rel_vals = (df_event.index - t0_event).total_seconds()
    t_rel = pd.Series(t_rel_vals, index=df_event.index, name="t_rel_s")

    # --- Promedios pre-evento ---
    f_pre = _mean_in_window(t_rel, freq, pre_window_s[0], pre_window_s[1])
    P_pre = _mean_in_window(t_rel, Pm, pre_window_s[0], pre_window_s[1])

    if np.isnan(f_pre) or np.isnan(P_pre):
        # Evento sin ventana previa válida
        return {
            "R_est": float("nan"),
            "delta_f_Hz": float("nan"),
            "delta_P_MW": float("nan"),
            "t_qs_s": float("nan"),
            "f_pre": f_pre,
            "f_post": float("nan"),
            "P_pre": P_pre,
            "P_post": float("nan"),
        }

    # --- Tiempo cuasi-estacionario (en coords t_rel) ---
    t_qs = _find_quasi_steady_time(
        freq=freq,
        t_rel=t_rel,
        dfdt_thr_hz_s=dfdt_thr_hz_s,
        min_span_s=min_flat_s,
        search_window_s=search_window_s,
        start_after_s=start_after_s,
    )

    # --- Promedios post-evento en [t_qs, t_qs + post_len_s] ---
    f_post = _mean_in_window(t_rel, freq, t_qs, t_qs + post_len_s)
    P_post = _mean_in_window(t_rel, Pm, t_qs, t_qs + post_len_s)

    if np.isnan(f_post) or np.isnan(P_post):
        # No hay ventana post-evento suficientemente clara
        return {
            "R_est": float("nan"),
            "delta_f_Hz": float("nan"),
            "delta_P_MW": float("nan"),
            "t_qs_s": float(t_qs),
            "f_pre": f_pre,
            "f_post": f_post,
            "P_pre": P_pre,
            "P_post": P_post,
        }

    # --- Cálculo de R_est ---
    delta_f = f_post - f_pre           # Hz
    delta_omega = delta_f / f_nom      # p.u. de velocidad
    delta_P_MW = P_post - P_pre        # MW
    delta_P_pu = delta_P_MW / s_base_mva

    if abs(delta_P_pu) < 1e-9:
        R_est = float("nan")
    else:
        R_est = -delta_omega / delta_P_pu

    return {
        "R_est": float(R_est),
        "delta_f_Hz": float(delta_f),
        "delta_P_MW": float(delta_P_MW),
        "t_qs_s": float(t_qs),
        "f_pre": float(f_pre),
        "f_post": float(f_post),
        "P_pre": float(P_pre),
        "P_post": float(P_post),
    }


# -------------------------------------------------------------------------
# Tiempos de respuesta y overshoot para eventos reales
# -------------------------------------------------------------------------

def step_response_times_real(
    df_event: pd.DataFrame,
    df_sim_event: pd.DataFrame,
    *,
    pre_window_s: Tuple[float, float] = (-8.0, -2.0),
    dfdt_thr_hz_s: float = 0.002,
    min_flat_s: float = 5.0,
    search_window_s: float = 60.0,
    start_after_s: float = 2.0,
    post_len_s: float = 8.0,
    levels: Iterable[float] = (0.1, 0.5, 0.9),
    t0_event: pd.Timestamp | None = None,
) -> Dict[str, object]:
    """
    Calcula tiempos t_10, t_50, t_90 y overshoot de la respuesta de potencia
    mecánica para un evento real.

    Ver docstring del módulo para definiciones detalladas.
    """
    if df_event.empty or df_sim_event.empty:
        return {
            "t_levels": {lev: float("nan") for lev in levels},
            "overshoot": float("nan"),
            "t_qs_s": float("nan"),
            "P_pre": float("nan"),
            "P_final": float("nan"),
        }

    # Alineación índice
    if not isinstance(df_event.index, pd.DatetimeIndex):
        raise TypeError("step_response_times_real: df_event.index debe ser DatetimeIndex")
    if not df_event.index.equals(df_sim_event.index):
        df_sim_event = df_sim_event.reindex(df_event.index).interpolate()

    freq = df_event["frequency"].astype(float)
    Pm = df_sim_event["P_m_MW"].astype(float)

    # Definir t0_event
    if t0_event is None:
        t0_event = df_event.index[0]
    t0_event = pd.to_datetime(t0_event, utc=True)

    # Tiempo relativo en s respecto a t0_event
    t_rel_vals = (df_event.index - t0_event).total_seconds()
    t_rel = pd.Series(t_rel_vals, index=df_event.index, name="t_rel_s")

    # P_pre en ventana pre_window_s (antes del inicio físico)
    P_pre = _mean_in_window(t_rel, Pm, pre_window_s[0], pre_window_s[1])

    # t_qs y P_final en [t_qs, t_qs + post_len_s]
    t_qs = _find_quasi_steady_time(
        freq=freq,
        t_rel=t_rel,
        dfdt_thr_hz_s=dfdt_thr_hz_s,
        min_span_s=min_flat_s,
        search_window_s=search_window_s,
        start_after_s=start_after_s,
    )
    P_final = _mean_in_window(t_rel, Pm, t_qs, t_qs + post_len_s)

    if np.isnan(P_pre) or np.isnan(P_final):
        return {
            "t_levels": {lev: float("nan") for lev in levels},
            "overshoot": float("nan"),
            "t_qs_s": float(t_qs),
            "P_pre": float(P_pre),
            "P_final": float(P_final),
        }

    dP = P_final - P_pre
    if abs(dP) < 1e-9:
        # Escalón efectivo prácticamente nulo; no tiene sentido medir tiempos
        return {
            "t_levels": {lev: float("nan") for lev in levels},
            "overshoot": float("nan"),
            "t_qs_s": float(t_qs),
            "P_pre": float(P_pre),
            "P_final": float(P_final),
        }

    # Normalizamos a ΔP
    P_norm = (Pm - P_pre) / dP

    # Tiempos t_10, t_50, t_90 (segundos desde t0_event)
    t_levels: Dict[float, float] = {}
    for lev in levels:
        if dP > 0:
            mask = P_norm >= lev
        else:
            mask = P_norm <= lev

        if mask.any():
            t_levels[lev] = float(t_rel[mask].iloc[0])
        else:
            t_levels[lev] = float("nan")

    # Overshoot relativo
    if dP > 0:
        P_peak = float(Pm.max())
    else:
        P_peak = float(Pm.min())

    overshoot = (P_peak - P_final) / dP

    return {
        "t_levels": t_levels,
        "overshoot": float(overshoot),
        "t_qs_s": float(t_qs),
        "P_pre": float(P_pre),
        "P_final": float(P_final),
    }


# -------------------------------------------------------------------------
# Función de alto nivel: enriquecer df_events con métricas RPF
# -------------------------------------------------------------------------

def compute_rpf_metrics_for_events(
    df_freq: pd.DataFrame,
    df_events: pd.DataFrame,
    df_power: Optional[pd.DataFrame] = None,
    *,
    use_hygov_if_no_power: bool = True,
    f_nom: float = 50.0,
    s_base_mva: Optional[float] = None,
    P_set_pu: float = 0.87,
    pre_window_s: Tuple[float, float] = (-8.0, -2.0),
    post_len_s: float = 8.0,
    dfdt_thr_hz_s: float = 0.002,
    min_flat_s: float = 5.0,
    search_window_s: float = 60.0,
    start_after_s: float = 2.0,
    levels: Iterable[float] = (0.1, 0.5, 0.9),
    min_df_for_analysis: float = 0.15,
    allowed_priorities: Iterable[str] = ("A", "B", "C"),
) -> pd.DataFrame:
    """
    Enriquecimiento de df_events con columnas de métricas RPF (droop + tiempos
    de respuesta), usando potencia real o HYGOV.

    Parámetros principales
    ----------------------
    df_freq : pd.DataFrame
        Serie global de frecuencia, típicamente salida de preprocess.py:
            - columna 'start_time' (timestamps, idealmente tz-aware)
            - columna 'frequency' (Hz)
    df_events : pd.DataFrame
        DataFrame de eventos con al menos:
            - 'event_id'
            - 't0', 't1' (timestamps)
            - 'max_abs_df' (excursión de frecuencia)
            - 'priority' (A/B/C/D)  <-- o (A/B/C))
    df_power : pd.DataFrame, opcional
        Potencia mecánica real, con:
            - índice o columna 'start_time'
            - columna 'P_m_MW'
        Si es None y use_hygov_if_no_power=True, se simula potencia mediante
        HYGOV (default_ppleufu_params + simulate_from_frequency_df).

    use_hygov_if_no_power : bool
        Si True y df_power es None, se llama a HYGOV para generar P_m_MW.
        Si False y df_power es None, no se calculan métricas RPF (se dejan NaN).

    allowed_priorities : Iterable[str]
        Solo los eventos cuya 'priority' pertenece a este conjunto serán
        candidatos a RPF (típicamente ("A","B","C")).

    min_df_for_analysis : float
        Umbral mínimo de |max_abs_df| (Hz) para considerar que un evento
        tiene suficiente severidad para analizar su RPF.

    Otros parámetros (pre_window_s, post_len_s, dfdt_thr_hz_s, etc.)
        Se pasan directamente a estimate_droop_from_event_real y
        step_response_times_real.

    Nota importante sobre la ventana temporal
    -----------------------------------------
    Para cada evento, esta función NO usa toda la serie anual como df_event,
    sino que recorta una ventana local alrededor de t0_event:

        [t0_event + pre_window_s[0] - margen, t0_event + search_window_s + post_len_s + margen]

    Esto evita tiempos de respuesta absurdos (del orden de días) y asegura que
    t_rel se mantenga en el horizonte típico RPF (~[-10, +70] s).
    """
    if df_events is None or len(df_events) == 0:
        # Nada que hacer: devolver DF vacío con columnas RPF añadidas (por coherencia)
        base_cols = list(getattr(df_events, "columns", []))
        rpf_cols = [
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
        return pd.DataFrame(columns=base_cols + rpf_cols)

    # Trabajo sobre una copia para no modificar df_events in-place
    df_out = df_events.copy()

    # Aseguramos que df_freq tenga DatetimeIndex con 'start_time' como referencia
    df_freq = df_freq.copy()
    if "start_time" not in df_freq.columns and not isinstance(df_freq.index, pd.DatetimeIndex):
        raise ValueError("compute_rpf_metrics_for_events: df_freq debe tener columna 'start_time' o índice temporal.")

    if not isinstance(df_freq.index, pd.DatetimeIndex):
        df_freq["start_time"] = pd.to_datetime(df_freq["start_time"], utc=True, errors="coerce")
        df_freq = df_freq.dropna(subset=["start_time"]).sort_values("start_time")
        df_freq = df_freq.set_index("start_time")

    if "frequency" not in df_freq.columns:
        raise ValueError("compute_rpf_metrics_for_events: df_freq debe tener columna 'frequency'.")

    # Determinar cómo obtenemos la potencia mecánica (P_m_MW)
    if df_power is not None:
        # Caso 1: potencia real proporcionada
        df_power = df_power.copy()
        if "start_time" in df_power.columns and not isinstance(df_power.index, pd.DatetimeIndex):
            df_power["start_time"] = pd.to_datetime(df_power["start_time"], utc=True, errors="coerce")
            df_power = df_power.dropna(subset=["start_time"]).sort_values("start_time")
            df_power = df_power.set_index("start_time")

        if "P_m_MW" not in df_power.columns:
            raise ValueError("compute_rpf_metrics_for_events: df_power debe tener columna 'P_m_MW'.")

        df_sim_full = df_power[["P_m_MW"]].copy()

        # s_base_mva debe venir dado en este caso
        if s_base_mva is None:
            raise ValueError(
                "compute_rpf_metrics_for_events: si se usa potencia real (df_power), "
                "debe especificarse s_base_mva explícitamente."
            )

    elif use_hygov_if_no_power:
        # Caso 2: no hay potencia real, simulamos con HYGOV
        params = default_ppleufu_params()
        if s_base_mva is None:
            # Usamos s_base_mva del modelo, típico ~S_nominal de la unidad
            s_base_mva = float(getattr(params, "s_base_mva", 100.0))

        # Llamamos a HYGOV con df_freq en el formato esperado por simulate_from_frequency_df:
        # típicamente tiene columnas ['start_time','frequency'] y un índice simple.
        df_freq_for_sim = df_freq.reset_index().rename(columns={"index": "start_time"})

        df_sim_full = simulate_from_frequency_df(
            df_freq_for_sim,
            params,
            P_set_pu=P_set_pu,
        )

        if "P_m_MW" not in df_sim_full.columns:
            raise ValueError(
                "simulate_from_frequency_df no devolvió columna 'P_m_MW'. "
                "Revise scripts.hygov_model.simulate_from_frequency_df."
            )

        # IMPORTANTE: para las funciones RPF alineamos por el índice temporal de df_freq
        # Reindexamos df_sim_full a df_freq.index (DatetimeIndex)
        if "start_time" in df_sim_full.columns and not isinstance(df_sim_full.index, pd.DatetimeIndex):
            df_sim_full["start_time"] = pd.to_datetime(df_sim_full["start_time"], utc=True, errors="coerce")
            df_sim_full = df_sim_full.dropna(subset=["start_time"]).sort_values("start_time")
            df_sim_full = df_sim_full.set_index("start_time")

        df_sim_full = df_sim_full.reindex(df_freq.index).interpolate()[["P_m_MW"]]

    else:
        # Caso 3: ni potencia real ni HYGOV -> solo inicializamos columnas a NaN
        rpf_cols = [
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
        for c in rpf_cols:
            if c not in df_out.columns:
                df_out[c] = np.nan
        return df_out

    # Aseguramos índice DatetimeIndex también para df_sim_full
    if not isinstance(df_sim_full.index, pd.DatetimeIndex):
        raise TypeError("compute_rpf_metrics_for_events: df_sim_full.index debe ser DatetimeIndex.")

    # Inicializar columnas RPF si no existen
    rpf_cols = [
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
    for c in rpf_cols:
        if c not in df_out.columns:
            df_out[c] = np.nan

    # ----------------- Selección de eventos elegibles ---------------------
    allowed_priorities = set(allowed_priorities)

    if "max_abs_df" not in df_out.columns:
        raise ValueError("compute_rpf_metrics_for_events: df_events debe tener 'max_abs_df'.")

    # Si no hay columna 'priority', analizamos solo por severidad (min_df_for_analysis)
    if "priority" in df_out.columns:
        mask_eligible = (
            df_out["priority"].isin(allowed_priorities)
            & (df_out["max_abs_df"].abs() >= float(min_df_for_analysis))
        )
    else:
        mask_eligible = (df_out["max_abs_df"].abs() >= float(min_df_for_analysis))

    if mask_eligible.sum() == 0:
        # No hay eventos elegibles; devolvemos df_out tal cual (con columnas NaN)
        return df_out

    # ----------------- Cálculo RPF por evento elegible --------------------
    # Margen adicional para la ventana temporal alrededor del evento
    pre_margin_s = 2.0   # segundos extra antes de pre_window_s[0]
    post_margin_s = 2.0  # segundos extra después de search_window_s + post_len_s

    for idx, ev in df_out[mask_eligible].iterrows():
        t0_event = pd.to_datetime(ev.get("t0", None), utc=True, errors="coerce")
        if pd.isna(t0_event):
            # Sin t0 válido no podemos calcular nada
            continue

        try:
            # Definimos una ventana local alrededor de t0_event
            # que cubra:
            #   - ventana pre-evento (pre_window_s[0], pre_window_s[1])
            #   - horizonte de búsqueda de tramo plano (search_window_s)
            #   - ventana post-evento para promedios (post_len_s)
            t_start = t0_event + pd.Timedelta(seconds=pre_window_s[0] - pre_margin_s)
            t_end = t0_event + pd.Timedelta(seconds=search_window_s + post_len_s + post_margin_s)

            # Recorte de la serie global de frecuencia y potencia a esa ventana
            mask_ev = (df_freq.index >= t_start) & (df_freq.index <= t_end)

            if mask_ev.sum() < 10:
                # Demasiado pocas muestras en la ventana local -> saltamos el evento
                continue

            df_event = df_freq.loc[mask_ev, ["frequency"]].copy()
            df_sim_event = df_sim_full.loc[mask_ev].copy()

            # --- Cálculo de estatismo efectivo ---
            droop_info = estimate_droop_from_event_real(
                df_event=df_event,
                df_sim_event=df_sim_event,
                f_nom=f_nom,
                s_base_mva=float(s_base_mva),
                pre_window_s=pre_window_s,
                post_len_s=post_len_s,
                dfdt_thr_hz_s=dfdt_thr_hz_s,
                min_flat_s=min_flat_s,
                search_window_s=search_window_s,
                start_after_s=start_after_s,
                t0_event=t0_event,
            )

            # --- Cálculo de tiempos de respuesta ---
            resp_info = step_response_times_real(
                df_event=df_event,
                df_sim_event=df_sim_event,
                pre_window_s=pre_window_s,
                dfdt_thr_hz_s=dfdt_thr_hz_s,
                min_flat_s=min_flat_s,
                search_window_s=search_window_s,
                start_after_s=start_after_s,
                post_len_s=post_len_s,
                levels=levels,
                t0_event=t0_event,
            )

            # --- Asignar métricas droop ---
            df_out.loc[idx, "droop_R_est"] = droop_info.get("R_est", np.nan)
            df_out.loc[idx, "droop_delta_f_Hz"] = droop_info.get("delta_f_Hz", np.nan)
            df_out.loc[idx, "droop_delta_P_MW"] = droop_info.get("delta_P_MW", np.nan)
            df_out.loc[idx, "droop_t_qs_s"] = droop_info.get("t_qs_s", np.nan)
            df_out.loc[idx, "droop_f_pre"] = droop_info.get("f_pre", np.nan)
            df_out.loc[idx, "droop_f_post"] = droop_info.get("f_post", np.nan)
            df_out.loc[idx, "droop_P_pre"] = droop_info.get("P_pre", np.nan)
            df_out.loc[idx, "droop_P_post"] = droop_info.get("P_post", np.nan)

            # --- Asignar tiempos de respuesta ---
            t_levels = resp_info.get("t_levels", {}) or {}
            df_out.loc[idx, "resp_t10_s"] = t_levels.get(0.1, np.nan)
            df_out.loc[idx, "resp_t50_s"] = t_levels.get(0.5, np.nan)
            df_out.loc[idx, "resp_t90_s"] = t_levels.get(0.9, np.nan)
            df_out.loc[idx, "resp_overshoot_pu"] = resp_info.get("overshoot", np.nan)
            df_out.loc[idx, "resp_t_quasi_steady_s"] = resp_info.get("t_qs_s", np.nan)

        except Exception as exc:  # pragma: no cover - robustez defensiva
            # No quiero que un fallo en un evento concreto rompa todo el pipeline.
            print(f"[WARN] compute_rpf_metrics_for_events: fallo al procesar evento {ev.get('event_id', idx)}: {exc}")
            continue

    return df_out
