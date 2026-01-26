# scripts/hygov_model.py
# -*- coding: utf-8 -*-
"""
Modelo HYGOV simplificado (tipo PSAT / OpenIPSL / ColiB) para la turbina Kaplan de estudio.

Este módulo implementará el AGENTE DE SIMULACIÓN FÍSICA:

- Lazo de droop R (estatismo clásico)
- Regulador PI de potencia (Kp, Ti)
- Servo de compuerta (primer orden + límites + rampas)
- Dinámica hidráulica Tw (water column)
- Turbina lineal Pm = Kt * Q

La entrada natural de este módulo son series de frecuencia f(t), por ejemplo:

    df_event: DataFrame con columnas:
        - 'start_time' : timestamps (idealmente tz-aware, UTC)
        - 'frequency'  : frecuencia en Hz

Funciones clave
---------------
- default_ppleufu_params():
    Devuelve parámetros nominales compatibles con los de una unidad hidráuilica bajo la denominación de referencia ppleufu.

- HygovModel:
    Implementación discreta del modelo HYGOV.

- simulate_frequency_response(freq_series, ...):
    Simula la respuesta mecánica Pm(t) a partir de una serie de frecuencia
    (pd.Series con índice temporal).

- simulate_from_frequency_df(df, ...):
    Envoltorio "amigable" para trabajar con DataFrames en formato event_detection.

Notas de diseño
---------------
1) Estructura de droop:

   Se usa una ley de referencia clásica:

       delta_omega = (f - f_nom) / f_nom
       P_ref_droop = P_set_pu - delta_omega / R

   Es decir:
   - a frecuencia nominal (delta_omega = 0) → P_ref_droop = P_set_pu.
   - si la frecuencia cae (delta_omega < 0) → P_ref_droop > P_set_pu → el
     gobernador trata de aumentar la potencia mecánica.

   El PI compara P_ref_droop contra la apertura de compuerta G (aprox Pm_pu).

2) Estado inicial en equilibrio:

   En f = f_nom y P = P_set_pu queremos que:
       G0 = P_set_pu
       Q0 = G0
       P_ref_droop0 = P_set_pu

   y que el PI + servo estén en equilibrio, de modo que NO haya respuesta antes
   del evento. Esto se consigue eligiendo:

       e0 = P_ref_droop0 - G0 = 0
       u_pi0 = G0
       u_pi0 = Kp * e0 + Ki * x_I0  ->  Ki * x_I0 = G0  ->  x_I0 = G0 / Ki

   con Ki = Kp / Ti.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd


# -------------------------------------------------------------------------
# Parámetros y estado
# -------------------------------------------------------------------------


@dataclass
class HygovParameters:
    """
    Parámetros del modelo HYGOV simplificado.

    f_nom        : frecuencia nominal del sistema (Hz).
    s_base_mva   : potencia base de la unidad en MVA (≈ potencia máxima temp).
    R            : droop (p.u.). Por ejemplo, 0.07 para 7 %.
    Kp, Ti       : parámetros del PI de potencia (P_ref_droop vs G).
    Ts           : constante de tiempo del servomotor de compuerta (s).
    G_min, G_max : límites de apertura de compuerta (p.u.).
    dG_up/down   : rampas máximas de apertura/cierre (p.u./s).
    Tw           : constante de tiempo hidráulica (s).
    Kt           : ganancia estática turbina (p.u. pot / p.u. caudal).
    H, D         : inercia y amortiguamiento de máquina (no usados en esta
                   implementación en lazo abierto, pero se dejan por coherencia).
    """

    # Base / normalización
    f_nom: float = 50.0       # Hz
    s_base_mva: float = 100.0 # MVA

    # Gobernador / Regulador de potencia
    R: float = 0.07           # Droop (p.u.)
    Kp: float = 1.0           # Ganancia proporcional PI
    Ti: float = 2.0           # Constante de integración (s)

    # Servo / compuerta
    Ts: float = 0.15          # Ctte de tiempo servo compuerta (s)
    G_min: float = 0.0        # Límite inferior apertura (p.u.)
    G_max: float = 1.05       # Límite superior apertura (p.u.)
    dG_up: float = 0.15       # Rampa máxima de apertura (p.u./s)
    dG_down: float = 0.20     # Rampa máxima de cierre (p.u./s)

    # Hidráulica
    Tw: float = 2.5           # Constante de tiempo hidráulica (s)

    # Turbina
    Kt: float = 1.0           # Ganancia estática turbina

    # Máquina (no usados en este módulo)
    H: float = 3.5            # Constante de inercia (s)
    D: float = 0.5            # Amortiguamiento (p.u.)


@dataclass
class HygovState:
    """Estado dinámico del modelo HYGOV."""
    x_I: float  # estado integral del PI
    G: float    # apertura de compuerta (p.u.)
    Q: float    # caudal relativo (p.u.)


def default_ppleufu_params() -> HygovParameters:
    """
    Parámetros "nominales" compatibles con los de unidades Kaplan.

    Estos valores son los parámetros de referencia del modelo
    HYGOV que se usa para generar potencia sintética
    a partir de series de frecuencia reales.
    """
    return HygovParameters(
        f_nom=50.0,
        s_base_mva=100.0,
        R=0.07,      # estatismo 7 %
        Kp=1.0,
        Ti=2.0,
        Ts=0.15,
        G_min=0.0,
        G_max=1.05,
        dG_up=0.15,
        dG_down=0.20,
        Tw=2.5,
        Kt=1.0,
        H=3.5,
        D=0.5,
    )


# -------------------------------------------------------------------------
# Modelo HYGOV
# -------------------------------------------------------------------------


class HygovModel:
    """
    Implementación discreta (Euler explícito) del modelo HYGOV simplificado.

    Uso típico:

        from scripts.hygov_model import default_ppleufu_params, HygovModel

        params = default_ppleufu_params()
        model = HygovModel(params, P_set_pu=0.87)
        state = model.initial_state()

        for f in freq_series_Hz:
            state, outputs = model.step(f_hz=f, dt=0.1, state=state)

    Donde:
      - P_set_pu ≈ P_nom / S_base (ej: 87 MW / 100 MVA = 0.87 p.u.)
      - outputs incluye P_m_MW, P_m_pu, G, Q, etc.
    """

    def __init__(self, params: HygovParameters, P_set_pu: float = 0.87):
        self.params = params
        self.P_set_pu = P_set_pu  # punto de operación en p.u. de potencia

    # ---------------------------- inicialización ---------------------------- #

    def initial_state(
        self,
        G0: Optional[float] = None,
        Q0: Optional[float] = None,
    ) -> HygovState:
        """
        Construye un estado inicial en equilibrio para f = f_nom y P = P_set_pu.

        En equilibrio estático:
          - delta_omega = 0  ->  P_ref_droop = P_set_pu
          - Queremos G0 = P_set_pu, Q0 = G0
          - Error e0 = P_ref_droop - G0 = 0
          - Servo en equilibrio: u_pi0 = G0
          - PI: u_pi0 = Kp * e0 + Ki * x_I0 = Ki * x_I0
                -> x_I0 = G0 / Ki
        """
        p = self.params
        Ki = p.Kp / max(p.Ti, 1e-9)

        if G0 is None:
            G0 = self.P_set_pu
        if Q0 is None:
            Q0 = G0

        x_I0 = G0 / Ki

        return HygovState(x_I=x_I0, G=G0, Q=Q0)

    # ------------------------ utilidades internas --------------------------- #

    @staticmethod
    def _saturate(value: float, vmin: float, vmax: float) -> float:
        return max(vmin, min(vmax, value))

    @staticmethod
    def _rate_limit(
        new_value: float,
        prev_value: float,
        dt: float,
        up_rate: float,
        down_rate: float,
    ) -> float:
        """
        Aplica limitador de rampa (derivada) a una señal:
            - up_rate   : máxima velocidad de subida  (p.u./s)
            - down_rate : máxima velocidad de bajada  (p.u./s)
        """
        if dt <= 0:
            return new_value

        delta = new_value - prev_value
        max_up = up_rate * dt
        max_down = down_rate * dt

        if delta > max_up:
            return prev_value + max_up
        if delta < -max_down:
            return prev_value - max_down
        return new_value

    # ---------------------------- paso de simulación ------------------------ #

    def step(
        self,
        f_hz: float,
        dt: float,
        state: HygovState,
    ) -> Tuple[HygovState, dict]:
        """
        Ejecuta un paso de integración del modelo HYGOV.

        Parámetros
        ----------
        f_hz : float
            Frecuencia instantánea del sistema (Hz).
        dt : float
            Paso de integración (s). Ej: 0.1 para datos a 10 Hz.
        state : HygovState
            Estado actual del modelo.

        Devuelve
        --------
        new_state : HygovState
            Estado actualizado.
        outputs : dict
            Señales de interés:
              - 'f_hz'
              - 'delta_omega_pu'
              - 'P_ref_droop_pu'
              - 'P_set_pu'
              - 'u_pi'
              - 'G_pu'
              - 'Q_pu'
              - 'P_m_pu'
              - 'P_m_MW'
        """
        p = self.params

        # 1) Normalización de frecuencia
        delta_omega = (f_hz - p.f_nom) / p.f_nom  # p.u. de velocidad

        # 2) Ley de droop (referencia de potencia):
        #    P_ref_droop = P_set - Δω/R
        P_ref_droop = self.P_set_pu - delta_omega / p.R

        # 3) Error de potencia (referencia vs compuerta actual)
        #    Suponemos Pm ≈ G en p.u. -> se compara P_ref_droop con G
        e = P_ref_droop - state.G

        # 4) Regulador PI
        Ki = p.Kp / max(p.Ti, 1e-9)
        x_I_new = state.x_I + e * dt   # integración explícita
        u_pi = p.Kp * e + Ki * x_I_new

        # 5) Servo de compuerta (primer orden) + rampa + saturación
        if p.Ts > 0.0:
            dG_dt = (u_pi - state.G) / p.Ts
            G_raw = state.G + dG_dt * dt
        else:
            G_raw = u_pi

        # Limitador de rampa
        G_limited = self._rate_limit(
            new_value=G_raw,
            prev_value=state.G,
            dt=dt,
            up_rate=p.dG_up,
            down_rate=p.dG_down,
        )
        # Saturación mecánica
        G_new = self._saturate(G_limited, p.G_min, p.G_max)

        # 6) Hidráulica: T_w dQ/dt + Q = G
        if p.Tw > 0.0:
            dQ_dt = (G_new - state.Q) / p.Tw
            Q_new = state.Q + dQ_dt * dt
        else:
            Q_new = G_new

        # 7) Turbina: Pm = Kt * Q
        P_m_pu = p.Kt * Q_new
        P_m_MW = P_m_pu * p.s_base_mva  # suponiendo cos φ ≈ 1

        # Estado actualizado
        new_state = HygovState(
            x_I=x_I_new,
            G=G_new,
            Q=Q_new,
        )

        # Señales de salida para logging / métricas
        outputs = {
            "f_hz": f_hz,
            "delta_omega_pu": delta_omega,
            "P_ref_droop_pu": P_ref_droop,
            "P_set_pu": self.P_set_pu,
            "u_pi": u_pi,
            "G_pu": G_new,
            "Q_pu": Q_new,
            "P_m_pu": P_m_pu,
            "P_m_MW": P_m_MW,
        }

        return new_state, outputs


# -------------------------------------------------------------------------
# Helpers para Series / DataFrames
# -------------------------------------------------------------------------


def _series_from_frequency_df(
    df: pd.DataFrame,
    time_col: str = "start_time",
    freq_col: str = "frequency",
) -> pd.Series:
    """
    Convierte un DataFrame de frecuencia (formato event_detection) en una
    pd.Series de frecuencia con índice temporal limpio.

    Pasos:
      - Elimina NaNs en tiempo/frecuencia.
      - Convierte la columna de tiempo a datetime UTC.
      - Ordena por tiempo y desduplica timestamps.
    """
    if df.empty:
        return pd.Series(dtype=float)

    out = df.dropna(subset=[time_col, freq_col]).copy()
    out[time_col] = pd.to_datetime(out[time_col], utc=True, errors="coerce")
    out = out.dropna(subset=[time_col])
    out = out.sort_values(time_col).drop_duplicates(subset=[time_col])

    freq_series = pd.Series(
        out[freq_col].astype(float).to_numpy(),
        index=out[time_col],
        name="frequency",
        dtype=float,
    )
    return freq_series


def _infer_dt_from_index(index: pd.Index) -> float:
    """
    Intenta inferir dt (en segundos) a partir del índice de una serie.

    Funciona para:
      - DatetimeIndex / TimedeltaIndex
      - Índices numéricos aproximadamente uniformes

    Si el índice no es uniforme, lanza un ValueError.
    """
    if len(index) < 2:
        raise ValueError("No se puede inferir dt con menos de 2 muestras.")

    if isinstance(index, (pd.DatetimeIndex, pd.TimedeltaIndex)):
        deltas = np.diff(index.view("int64")) / 1e9  # ns -> s
    else:
        deltas = np.diff(index.astype(float))

    dt_est = float(np.median(deltas))

    # Verificación mínima de uniformidad
    if not np.allclose(deltas, dt_est, rtol=1e-3, atol=1e-6):
        raise ValueError(
            "El índice no es uniformemente espaciado; proporciona dt explícitamente."
        )
    if dt_est <= 0:
        raise ValueError("dt estimado no positivo.")
    return dt_est


# -------------------------------------------------------------------------
# Simulación a partir de Series / DataFrames
# -------------------------------------------------------------------------


def simulate_frequency_response(
    freq_series: pd.Series,
    params: Optional[HygovParameters] = None,
    P_set_pu: float = 0.87,
    dt: Optional[float] = None,
) -> pd.DataFrame:
    """
    Simula la respuesta del modelo HYGOV a una serie de frecuencia f(t).

    Parámetros
    ----------
    freq_series : pd.Series
        Serie de frecuencia en Hz. El índice debe ser temporal o numérico
        aproximadamente uniforme.
    params : HygovParameters, opcional
        Parámetros del modelo. Si es None, se usan default_ppleufu_params().
    P_set_pu : float
        Punto de operación en p.u. de potencia (≈ 87 MW / 100 MVA).
    dt : float, opcional
        Paso de muestreo en segundos. Si es None, se intenta inferirlo
        a partir del índice (válido solo si es uniforme).

    Devuelve
    --------
    pd.DataFrame
        DataFrame con columnas:
          ['f_hz', 'delta_omega_pu', 'P_ref_droop_pu', 'P_set_pu',
           'u_pi', 'G_pu', 'Q_pu', 'P_m_pu', 'P_m_MW']
        e índice igual al de la serie de frecuencia.
    """
    if params is None:
        params = default_ppleufu_params()

    if freq_series.empty:
        return pd.DataFrame(
            columns=[
                "f_hz", "delta_omega_pu", "P_ref_droop_pu", "P_set_pu",
                "u_pi", "G_pu", "Q_pu", "P_m_pu", "P_m_MW",
            ],
            index=freq_series.index,
        )

    if dt is None:
        dt = _infer_dt_from_index(freq_series.index)

    model = HygovModel(params=params, P_set_pu=P_set_pu)
    state = model.initial_state()

    records = []

    for _, f_hz in freq_series.items():
        state, out = model.step(f_hz=f_hz, dt=dt, state=state)
        records.append(out)

    df_out = pd.DataFrame.from_records(records, index=freq_series.index)
    return df_out


def simulate_from_frequency_df(
    df: pd.DataFrame,
    params: Optional[HygovParameters] = None,
    P_set_pu: float = 0.87,
    time_col: str = "start_time",
    freq_col: str = "frequency",
    dt: Optional[float] = None,
) -> pd.DataFrame:
    """
    Envoltorio de conveniencia para trabajar directamente con el formato
    usado por event_detection.py:

        df: columnas ['start_time', 'frequency'].

    Pasos:
      1) Limpia y ordena el DataFrame.
      2) Lo convierte en una pd.Series con índice temporal.
      3) Llama a simulate_frequency_response(...).
    """
    freq_series = _series_from_frequency_df(
        df, time_col=time_col, freq_col=freq_col
    )
    return simulate_frequency_response(
        freq_series=freq_series,
        params=params,
        P_set_pu=P_set_pu,
        dt=dt,
    )
