# agents/simulation_agent.py
# -*- coding: utf-8 -*-
"""
Agente de simulación HYGOV
==========================

Rol dentro de la arquitectura multi-agente del TFG
--------------------------------------------------
Este agente encapsula TODA la lógica necesaria para generar potencia
mecánica sintética P_m_MW a partir de una serie de frecuencia ya
preprocesada, utilizando el modelo HYGOV.

Su función principal es servir como **agente de simulación** dentro del
sistema multi-agente:

- Recibe:
    * df_freq: serie temporal de frecuencia (preprocesada, típicamente 10 Hz).
- Genera:
    * df_sim_full: serie temporal de potencia mecánica HYGOV P_m_MW
      (y, opcionalmente, componentes internas del modelo).
- Puede trabajar:
    * a nivel global (todo un mes / año de frecuencia),
    * o a nivel local, recortando ventanas alrededor de eventos ya detectados.

Internamente reutiliza el mismo núcleo que otros módulos:
    - scripts.hygov_model.default_ppleufu_params
    - scripts.hygov_model.simulate_from_frequency_df

De esta forma:
    - Mantiene coherencia con run_all.py, synthesis.py y metrics.py.
    - Evita duplicar lógica de simulación en distintos puntos del proyecto.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

from scripts.hygov_model import (
    default_ppleufu_params,
    simulate_from_frequency_df,
)


__all__ = ["SimulationAgent"]


# -------------------------------------------------------------------------
# Helper interno para normalizar el DataFrame de frecuencia
# -------------------------------------------------------------------------


def _ensure_freq_df(df_freq: pd.DataFrame) -> pd.DataFrame:
    """
    Asegura que df_freq tenga:
        - columna 'start_time' como datetime tz-aware (UTC),
        - columna 'frequency' como float,
        - índice DatetimeIndex sobre 'start_time' ordenado y sin duplicados.

    Esta función NO modifica el DataFrame original; trabaja sobre una copia.

    Se admite:
        - df con índice DatetimeIndex y sin columna 'start_time'
        - df con 'start_time' como columna normal
    """
    if df_freq is None or df_freq.empty:
        raise ValueError("SimulationAgent: df_freq está vacío o es None.")

    df = df_freq.copy()

    # Si 'start_time' no es columna pero el índice ya es temporal, lo promovemos
    if "start_time" not in df.columns and isinstance(df.index, pd.DatetimeIndex):
        df = df.reset_index().rename(columns={"index": "start_time"})

    if "start_time" not in df.columns:
        raise ValueError(
            "SimulationAgent: df_freq debe tener una columna 'start_time' "
            "o un índice temporal que pueda convertirse."
        )

    # Normalizar 'start_time' a datetime tz-aware (UTC)
    df["start_time"] = pd.to_datetime(df["start_time"], utc=True, errors="coerce")

    # Se asegura la columna de frecuencia
    if "frequency" not in df.columns:
        raise ValueError("SimulationAgent: df_freq debe tener columna 'frequency'.")

    df["frequency"] = pd.to_numeric(df["frequency"], errors="coerce")

    # Se limpian NaN básicos
    df = df.dropna(subset=["start_time", "frequency"])

    # Orden y DatetimeIndex único
    df = df.sort_values("start_time").drop_duplicates(subset=["start_time"])
    df = df.set_index("start_time")

    if df.empty:
        raise ValueError("SimulationAgent: tras limpieza, df_freq quedó vacío.")

    return df


# -------------------------------------------------------------------------
# Clase principal del agente de simulación
# -------------------------------------------------------------------------


@dataclass
class SimulationAgent:
    """
    Agente responsable de generar potencia mecánica sintética mediante HYGOV.

    Parámetros
    ----------
    P_set_pu : float
        Punto de operación en potencia en p.u. para el modelo HYGOV.
        Debe ser coherente con el resto del TFG (por defecto 0.87).

    params : object | None
        Objeto de parámetros del modelo HYGOV. Si es None, se llama a
        default_ppleufu_params() en el __post_init__.

    Atributos
    ---------
    params : object
        Parámetros del modelo HYGOV (incluye típicamente s_base_mva).
    s_base_mva : float
        Potencia base extraída de params.s_base_mva si existe, o 100.0 MVA.
        Se expone por conveniencia para otros agentes (métricas RPF, etc.).
    """

    P_set_pu: float = 0.87
    params: object | None = None

    def __post_init__(self) -> None:
        # Si no se pasan parámetros de HYGOV, se usan los de ppleufu por defecto (ppleufu es un nombre de referencia para asignar valores inventados)
        if self.params is None:
            self.params = default_ppleufu_params()

        # Intentamos exponer una s_base_mva razonable (útil para métricas RPF)
        self.s_base_mva: float = float(getattr(self.params, "s_base_mva", 100.0))

    # ------------------------------------------------------------------
    # Núcleo de simulación HYGOV
    # ------------------------------------------------------------------

    def simulate_global(
        self,
        df_freq: pd.DataFrame,
        *,
        include_components: bool = False,
    ) -> pd.DataFrame:
        """
        Simula HYGOV sobre TODA la serie de frecuencia y devuelve un DataFrame
        con índice temporal (DatetimeIndex) y al menos la columna 'P_m_MW'.

        Esta función es el núcleo de la simulación global y es la que típicamente
        utilizarán otros agentes (por ejemplo el agente de métricas RPF).

        Parámetros
        ----------
        df_freq : pd.DataFrame
            Debe contener:
                - 'start_time' (o índice temporal convertible)
                - 'frequency' (Hz, ya preprocesada, p.ej. 10 Hz)

        include_components : bool
            Si True, se devuelven también columnas internas del modelo HYGOV
            (p.ej. estados intermedios, señales de compuerta, etc.)
            siempre que `simulate_from_frequency_df` las genere.

        Devuelve
        --------
        df_sim_full : pd.DataFrame
            DataFrame con índice DatetimeIndex = 'start_time', columnas:
                - 'P_m_MW' (potencia mecánica sintética)
                - opcionalmente otras columnas internas (si include_components=True).
        """
        # Se normaliza la serie de frecuencia
        df_freq_idx = _ensure_freq_df(df_freq)

        # simulate_from_frequency_df espera un DF con columnas
        # ['start_time','frequency'] (sin índice temporal).
        df_for_sim = (
            df_freq_idx.reset_index()
            .rename(columns={"start_time": "start_time", "frequency": "frequency"})
        )

        # Llamada al modelo físico HYGOV
        df_sim = simulate_from_frequency_df(
            df_for_sim[["start_time", "frequency"]],
            params=self.params,
            P_set_pu=self.P_set_pu,
        )

        # NSe normaliza la salida: índice temporal sobre 'start_time'
        if "start_time" in df_sim.columns and not isinstance(df_sim.index, pd.DatetimeIndex):
            df_sim["start_time"] = pd.to_datetime(df_sim["start_time"], utc=True, errors="coerce")
            df_sim = df_sim.dropna(subset=["start_time"]).sort_values("start_time")
            df_sim = df_sim.set_index("start_time")

        # Se alinea a la rejilla de df_freq_idx (por si hay pequeñas diferencias)
        df_sim = df_sim.reindex(df_freq_idx.index).interpolate()

        # Comprobar que 'P_m_MW' exista
        if "P_m_MW" not in df_sim.columns:
            raise ValueError(
                "SimulationAgent: simulate_from_frequency_df no devolvió 'P_m_MW'. "
                "Revise scripts.hygov_model.simulate_from_frequency_df."
            )

        if not include_components:
            # Solo devolver la potencia mecánica
            df_sim = df_sim[["P_m_MW"]]

        return df_sim

    def simulate_and_merge(
        self,
        df_freq: pd.DataFrame,
        *,
        include_components: bool = False,
    ) -> pd.DataFrame:
        """
        Simula HYGOV sobre df_freq y devuelve un único DataFrame donde
        conviven frecuencia y potencia mecánica (y, opcionalmente,
        componentes internas del modelo).

        Este método es un helper cómodo para notebooks o scripts de
        exploración.

        Parámetros
        ----------
        df_freq : pd.DataFrame
            Serie de frecuencia preprocesada.
        include_components : bool
            Si True, se incluyen columnas internas del modelo HYGOV.

        Devuelve
        --------
        df_out : pd.DataFrame
            Índice DatetimeIndex (start_time), columnas:
                - 'frequency'
                - 'P_m_MW'
                - opcionales 'hygov_*' si include_components=True.
        """
        df_freq_idx = _ensure_freq_df(df_freq)
        df_sim = self.simulate_global(df_freq_idx, include_components=include_components)

        # Se alinean explícitamente las columnas
        df_out = df_freq_idx.copy()
        df_out["P_m_MW"] = df_sim["P_m_MW"].values

        if include_components:
            for col in df_sim.columns:
                if col == "P_m_MW":
                    continue
                # Prefijo para evitar colisiones de nombres
                df_out[f"hygov_{col}"] = df_sim[col].values

        return df_out

    # ------------------------------------------------------------------
    # Utilidades orientadas a eventos
    # ------------------------------------------------------------------

    def extract_event_window(
        self,
        df_sim_full: pd.DataFrame,
        t0: pd.Timestamp,
        t1: Optional[pd.Timestamp] = None,
        *,
        margin_before_s: float = 0.0,
        margin_after_s: float = 0.0,
    ) -> pd.DataFrame:
        """
        Extrae una ventana temporal de df_sim_full alrededor de un evento.

        Donde df_sim_full es la salida de simulate_global()
        (es decir, ya contiene 'P_m_MW' y, opcionalmente, otras columnas).

        Parámetros
        ----------
        df_sim_full : pd.DataFrame
            Resultado global de la simulación HYGOV, con índice DatetimeIndex.
        t0 : pd.Timestamp
            Instante de inicio físico del evento.
        t1 : pd.Timestamp, opcional
            Instante de fin del evento. Si es None, se toma solo un margen
            hacia adelante a partir de t0.
        margin_before_s : float
            Segundos extra antes de t0 que se incluyen en la ventana.
        margin_after_s : float
            Segundos extra después de t1 (o de t0 si t1 es None).

        Devuelve
        --------
        df_event_sim : pd.DataFrame
            Subconjunto de df_sim_full en la ventana solicitada.
        """
        if not isinstance(df_sim_full.index, pd.DatetimeIndex):
            raise TypeError(
                "SimulationAgent.extract_event_window: df_sim_full.index debe ser DatetimeIndex."
            )

        t0 = pd.to_datetime(t0, utc=True, errors="coerce")
        if t1 is not None:
            t1 = pd.to_datetime(t1, utc=True, errors="coerce")

        if pd.isna(t0):
            raise ValueError("SimulationAgent.extract_event_window: t0 no es un timestamp válido.")

        # Definición de ventana temporal
        start = t0 - pd.Timedelta(seconds=float(margin_before_s))
        if t1 is None:
            end = t0 + pd.Timedelta(seconds=float(margin_after_s))
        else:
            end = t1 + pd.Timedelta(seconds=float(margin_after_s))

        mask = (df_sim_full.index >= start) & (df_sim_full.index <= end)
        df_slice = df_sim_full.loc[mask].copy()

        return df_slice

    def build_event_simulations(
        self,
        df_freq: pd.DataFrame,
        df_events: pd.DataFrame,
        *,
        t0_col: str = "t0",
        t1_col: str = "t1",
        margin_before_s: float = 10.0,
        margin_after_s: float = 70.0,
        include_components: bool = False,
        id_col: str = "event_id",
    ) -> Dict[object, pd.DataFrame]:
        """
        Simula HYGOV a nivel GLOBAL y luego extrae ventanas por evento.

        Este método está pensado como servicio del agente de simulación
        para casos donde otros módulos (o notebooks) deseen explorar la
        forma de onda de potencia mecánica asociada a cada evento.

        Importante
        ----------
        - Para eficiencia y coherencia, se simula una sola vez sobre toda
          la serie de frecuencia (simulate_global) y luego se recortan
          ventanas alrededor de cada evento.
        - Esta estrategia es la misma filosofía que se emplea en
          compute_rpf_metrics_for_events(...).

        Parámetros
        ----------
        df_freq : pd.DataFrame
            Serie global de frecuencia (preprocesada).
        df_events : pd.DataFrame
            DataFrame de eventos que contenga al menos columnas t0/t1 y
            opcionalmente event_id.
        t0_col, t1_col : str
            Nombres de las columnas de inicio y fin de evento.
        margin_before_s, margin_after_s : float
            Márgenes adicionales a incluir antes de t0 y después de t1.
        include_components : bool
            Si True, se conservan también componentes internas de HYGOV.
        id_col : str
            Columna que identifica de forma única el evento (por ejemplo
            'event_id'). Si no existe, se usará el índice de df_events.

        Devuelve
        --------
        dict_event_to_df : dict
            Diccionario:
                clave -> valor
                event_id (o índice) -> DataFrame con P_m_MW (y extras) en la
                ventana local del evento.
        """
        if df_events is None or df_events.empty:
            return {}

        if t0_col not in df_events.columns:
            raise ValueError(
                f"SimulationAgent.build_event_simulations: df_events debe tener columna '{t0_col}'."
            )

        # Simulación global una única vez
        df_sim_full = self.simulate_global(df_freq, include_components=include_components)

        # Diccionario de salida
        event_to_df: Dict[object, pd.DataFrame] = {}

        # Iteramos eventos
        for idx, ev in df_events.iterrows():
            # ID del evento (si no hay id_col, usamos el índice)
            if id_col in df_events.columns:
                ev_id = ev[id_col]
            else:
                ev_id = idx

            t0 = ev.get(t0_col, None)
            t1 = ev.get(t1_col, None)

            if pd.isna(t0):
                # Evento sin t0 fiable → se omite
                continue

            try:
                df_ev_sim = self.extract_event_window(
                    df_sim_full=df_sim_full,
                    t0=t0,
                    t1=t1,
                    margin_before_s=margin_before_s,
                    margin_after_s=margin_after_s,
                )

                if not df_ev_sim.empty:
                    event_to_df[ev_id] = df_ev_sim

            except Exception as exc:  # pragma: no cover - defensivo
                # No se quiere que un único evento rompa toda la simulación
                print(
                    f"[WARN] SimulationAgent.build_event_simulations: "
                    f"fallo al procesar evento {ev_id}: {exc}"
                )
                continue

        return event_to_df
