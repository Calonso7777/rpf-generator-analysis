# agents/metrics_agent.py 
# -*- coding: utf-8 -*-
"""
Agente de MÉTRICAS RPF (físicas + IA de regresión)
==================================================

Este módulo implementa un agente de alto nivel que combina:

1) Cálculo de métricas físicas de Regulación Primaria de Frecuencia (RPF)
   mediante la función compute_rpf_metrics_for_events de scripts.metrics.

2) Enriquecimiento del DataFrame de eventos con features avanzadas
   de tipo "IA RPF" (áreas, índices de severidad, etc.), coherentes
   con las que se usaron en el notebook 09_ia_rpf_regression.ipynb.

3) Aplicación de modelos de regresión entrenados (RandomForest +
   TransformedTargetRegressor) que se guardaron en:

       models/rpf_regression_models.joblib
       models/rpf_regression_metadata.json

El objetivo del agente es devolver, para cada evento:
    - Métricas RPF físicas (droop_R_est, resp_t90_s, overshoot, etc.)
    - Predicciones IA de esas métricas: ia_pred_*
    - (Opcional) residuales físicos vs IA: resid_*

De este modo, el agente se encadena después de:
    - Agente de detección (detection_agent.py)
    - Agente de simulación (simulation_agent.py)
y produce un DataFrame "maestro" listo para análisis y visualización.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Iterable, Any

import numpy as np
import pandas as pd
import joblib

from scripts.metrics import compute_rpf_metrics_for_events


# ---------------------------------------------------------------------------
# Utilidad: features avanzadas para IA de RPF
# ---------------------------------------------------------------------------

def add_advanced_rpf_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construye un conjunto de features derivados (IA RPF) a partir de las
    columnas de eventos enriquecidos con métricas RPF.

    Esta función NO usa todavía los modelos de regresión; solo prepara
    columnas adicionales basadas en:
        - métricas de frecuencia (áreas, RMS, etc.)
        - métricas RPF físicas (droop_*, resp_*)

    Está pensada para ser coherente con las features que se usaron en
    el notebook 09_ia_rpf_regression.ipynb y con la lista de
    'feature_cols' guardada en rpf_regression_metadata.json.

    NOTA:
        - Si alguna columna no está presente en df, se crea con NaN.
        - Se trabaja sobre una copia para no modificar df in-place.
    """
    df = df.copy()

    # Aseguramos que algunas columnas clave existan (aunque sea como NaN)
    cols_minimas = [
        "area_df_signed",
        "area_df_positive",
        "area_df_negative",
        "time_above_deadband",
        "time_above_stdband",
        "pct_above_deadband",
        "rms_df",
        "rms_dfdt",
        "max_abs_df",
        "max_abs_dfdt",
        "skewness_df",
        "kurtosis_df",
        "num_zero_crossings_df",
        "num_sign_changes_dfdt",
        "attack_time_s",
        "decay_time_s",
        "symmetry_ratio",
        "droop_R_est",
        "droop_delta_f_Hz",
        "droop_delta_P_MW",
        "droop_f_pre",
        "droop_f_post",
        "droop_P_pre",
        "droop_P_post",
        "droop_t_qs_s",
        "resp_t_quasi_steady_s",
        "resp_t10_s",
        "resp_t50_s",
        "resp_t90_s",
        "resp_overshoot_pu",
        "dur_s",
        "t0",
        "t1",
        "year",
        "month",
        "priority",
    ]
    for c in cols_minimas:
        if c not in df.columns:
            df[c] = np.nan

    # Área absoluta de Δf (suma de áreas positiva y negativa)
    if "area_abs_df" not in df.columns:
        df["area_abs_df"] = df[["area_df_positive", "area_df_negative"]].abs().sum(axis=1)

    # Índice simple de severidad (Δf y df/dt)
    if "severity_index_df_dfdt" not in df.columns:
        df["severity_index_df_dfdt"] = (
            df["max_abs_df"].abs() * df["max_abs_dfdt"].abs()
        )

    # Densidad de energía de la perturbación (área^2 / duración)
    if "df_energy_density" not in df.columns:
        df["df_energy_density"] = (
            (df["area_df_signed"] ** 2) / df["dur_s"].clip(lower=1e-6)
        )

    # Producto energía-tiempo (como proxy de "evento largo y severo")
    if "df_energy_time_product" not in df.columns:
        df["df_energy_time_product"] = df["df_energy_density"] * df["dur_s"]

    # Relación entre área firmada y área absoluta (asimetría neta)
    if "signed_over_abs_area" not in df.columns:
        df["signed_over_abs_area"] = df["area_df_signed"] / df["area_abs_df"].replace(0.0, np.nan)

    # Duración de evento / tiempo a cuasi-estacionario (medida de "rapidez")
    if "qs_over_event_duration" not in df.columns:
        df["qs_over_event_duration"] = df["resp_t_quasi_steady_s"] / df["dur_s"].replace(0.0, np.nan)

    # Fracción de tiempo sobre deadband (0..1) robusta
    if "pct_above_deadband_frac" not in df.columns:
        x = pd.to_numeric(df["pct_above_deadband"], errors="coerce")
        # Si viene como porcentaje (0..100), lo paso a 0..1. Si ya es 0..1, lo dejo.
        df["pct_above_deadband_frac"] = np.where(x > 1.0, x / 100.0, x).clip(0.0, 1.0)


    # Medida alternativa de simetría absoluta
    if "symmetry_abs" not in df.columns:
        # symmetry_ratio ya representa algo tipo |t_subida / t_bajada|
        df["symmetry_abs"] = df["symmetry_ratio"].abs()

    # Cambio relativo de potencia y frecuencia pre/post
    if "droop_P_rel_change" not in df.columns:
        df["droop_P_rel_change"] = (df["droop_P_post"] - df["droop_P_pre"]) / df["droop_P_pre"].replace(0.0, np.nan)
    if "droop_f_rel_change" not in df.columns:
        df["droop_f_rel_change"] = (df["droop_f_post"] - df["droop_f_pre"]) / df["droop_f_pre"].replace(0.0, np.nan)

    # Derivada "explícita" ΔP/Δf para el droop, que el modelo redescubre
    if "droop_dP_over_df" not in df.columns:
        df["droop_dP_over_df"] = df["droop_delta_P_MW"] / df["droop_delta_f_Hz"].replace(0.0, np.nan)

    # Magnitudes absolutas auxiliares
    if "droop_delta_P_MW_abs" not in df.columns:
        df["droop_delta_P_MW_abs"] = df["droop_delta_P_MW"].abs()
    if "droop_delta_f_Hz_abs" not in df.columns:
        df["droop_delta_f_Hz_abs"] = df["droop_delta_f_Hz"].abs()

    # Tiempo total del evento (puede coincidir o no con dur_s si hay redefiniciones)
    if "total_event_time" not in df.columns:
        # Si se quisiera, se podría usar (t1 - t0).total_seconds()
        # Aquí usamos dur_s como aproximación consistente.
        df["total_event_time"] = df["dur_s"]

    return df


# ---------------------------------------------------------------------------
# Dataclass: configuración del agente
# ---------------------------------------------------------------------------

@dataclass
class MetricsAgentConfig:
    """
    Configuración básica del agente de métricas.

    - models_dir: ruta al directorio 'models/' donde se guardaron:
          * rpf_regression_models.joblib
          * rpf_regression_metadata.json

    - use_hygov_if_no_power:
        * True  -> si no se pasa df_power, se simula P_m_MW con HYGOV
        * False -> si no hay potencia real, solo se calculan features de frecuencia,
                  dejando las métricas RPF como NaN.
    """
    models_dir: Path = Path("models")
    use_hygov_if_no_power: bool = True


# ---------------------------------------------------------------------------
# Clase principal: agente de métricas RPF
# ---------------------------------------------------------------------------

class RpfMetricsAgent:
    """
    Agente de métricas RPF (físicas + IA)

    Flujo típico de uso:

        agent = RpfMetricsAgent()

        # 1) df_freq: serie de frecuencia global (start_time, frequency)
        #    df_events: eventos detectados (t0, t1, max_abs_df, priority, ...)
        #    df_power (opcional): potencia mecánica real (start_time, P_m_MW)

        df_enriched = agent.analyze_events(
            df_freq=df_freq,
            df_events=df_events,
            df_power=df_power,
        )

    Donde df_enriched contendrá:
        - columnas originales de df_events
        - columnas droop_* y resp_* (métricas RPF físicas)
        - features IA avanzadas (áreas, índices, etc.)
        - predicciones IA: ia_pred_<target>
        - residuales IA vs física: resid_<target> (si hay valor físico disponible)
    """

    def __init__(self, config: Optional[MetricsAgentConfig] = None) -> None:
        self.config = config or MetricsAgentConfig()
        self.models_dir: Path = self.config.models_dir

        # Atributos cargados
        self._regression_models: Optional[Dict[str, Any]] = None
        self._metadata: Optional[Dict[str, Any]] = None

    # ---------------------------------------------------------------------
    # Carga de modelos y metadata
    # ---------------------------------------------------------------------

    @property
    def regression_models(self) -> Dict[str, Any]:
        """
        Devuelve el diccionario de modelos de regresión RPF cargados desde
        rpf_regression_models.joblib.

        Formatos soportados:

        a) {target: modelo_sklearn}
        b) {target: {"model": modelo_sklearn, ...}}
        c) {"models": {target: ...}, ...}
        """
        if self._regression_models is None:
            path_models = self.models_dir / "rpf_regression_models.joblib"
            if not path_models.exists():
                raise FileNotFoundError(
                    f"No se encontró {path_models}. "
                    "Antes se debe haber ejecutado 09_ia_rpf_regression.ipynb "
                    "y guardado los modelos en 'models/'."
                )
            obj = joblib.load(path_models)

            # Caso c): {"models": {target: ...}, ...}
            if isinstance(obj, dict) and "models" in obj and isinstance(obj["models"], dict):
                self._regression_models = obj["models"]
            else:
                # Casos a) o b): ya es el dict por target
                if not isinstance(obj, dict):
                    raise TypeError(
                        "rpf_regression_models.joblib debe contener "
                        "un dict {target: model} o {'models': {...}}."
                    )
                self._regression_models = obj

        return self._regression_models

    @property
    def metadata(self) -> Dict[str, Any]:
        """
        Devuelve el diccionario de metadata cargado desde
        rpf_regression_metadata.json.

        Debe contener al menos:
            - 'feature_cols': lista de nombres de features de entrada
            - 'targets': dict con info por target (physical_min, transform, etc.)
        """
        if self._metadata is None:
            path_meta = self.models_dir / "rpf_regression_metadata.json"
            if not path_meta.exists():
                raise FileNotFoundError(
                    f"No se encontró {path_meta}. "
                    "Antes se debe haber ejecutado 09_ia_rpf_regression.ipynb "
                    "y guardado la metadata en 'models/'."
                )
            # Metadata puede estar en JSON o joblib; aquí soportamos ambos.
            self._metadata = (
                joblib.load(path_meta)
                if path_meta.suffix == ".joblib"
                else self._load_json(path_meta)
            )
        return self._metadata

    @staticmethod
    def _load_json(path: Path) -> Dict[str, Any]:
        import json

        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    # ---------------------------------------------------------------------
    # Utilidad interna: recortar métricas a rangos físicos (como en el dataset IA)
    # ---------------------------------------------------------------------

    def _clip_targets_to_physical_ranges(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aplica los rangos físicos de cada target definidos en metadata['targets'].

        Cualquier valor fuera de [physical_min, physical_max] se sustituye por NaN.
        Esto replica la lógica de filtrado físico usada al construir el dataset
        de entrenamiento de IA (09_ia_rpf_regression.ipynb), evitando que
        residuales IA-física se calculen sobre métricas que ya fueron
        consideradas no válidas en la fase de entrenamiento.
        """
        df = df.copy()
        targets_meta: Dict[str, Dict[str, Any]] = self.metadata.get("targets", {})

        for target_name, meta in targets_meta.items():
            if target_name not in df.columns:
                continue

            phys_min = meta.get("physical_min", None)
            phys_max = meta.get("physical_max", None)

            if phys_min is not None:
                df.loc[df[target_name] < phys_min, target_name] = np.nan
            if phys_max is not None:
                df.loc[df[target_name] > phys_max, target_name] = np.nan

        return df

    # ---------------------------------------------------------------------
    # Pasos de alto nivel
    # ---------------------------------------------------------------------

    def analyze_events(
        self,
        df_freq: pd.DataFrame,
        df_events: pd.DataFrame,
        df_power: Optional[pd.DataFrame] = None,
        *,
        s_base_mva: Optional[float] = None,
        allowed_priorities: Iterable[str] = ("A", "B", "C"),
        min_df_for_analysis: float = 0.15,
        add_ia_predictions: bool = True,
    ) -> pd.DataFrame:
        """
        Pipeline completo de análisis RPF sobre un conjunto de eventos.

        1) Aplica compute_rpf_metrics_for_events para añadir columnas:
               droop_R_est, droop_delta_f_Hz, ..., resp_t90_s, resp_overshoot_pu...

        2) Aplica un recorte a rangos físicos (metadata['targets']) para
           descartar métricas físicas sospechosas (igual que al construir el
           dataset IA de entrenamiento).

        3) Añade features IA avanzadas (add_advanced_rpf_features).

        4) (Opcional) Aplica los modelos de regresión IA para estimar targets RPF:
               - droop_R_est
               - resp_t10_s, resp_t50_s, resp_t90_s
               - resp_overshoot_pu

           y añade columnas ia_pred_<target> y resid_<target>.

        Parámetros
        ----------
        df_freq : pd.DataFrame
            Serie global de frecuencia del período considerado.
            Debe tener al menos:
                - 'start_time'
                - 'frequency'
        df_events : pd.DataFrame
            Eventos detectados (salida de detection_agent o del pipeline).
            Debe tener al menos:
                - 'event_id'
                - 't0', 't1'
                - 'max_abs_df'
                - 'priority' (si se usa allowed_priorities)
        df_power : pd.DataFrame, opcional
            Potencia mecánica real (start_time, P_m_MW). Si es None y
            use_hygov_if_no_power=True, se simula con HYGOV.

        allowed_priorities : Iterable[str]
            Prioridades de eventos a considerar para RPF física (A/B/C).
        min_df_for_analysis : float
            Umbral mínimo de |max_abs_df| para considerar un evento
            suficientemente severo para análisis RPF físico.
        add_ia_predictions : bool
            Si True, se aplican los modelos de regresión IA y se añaden
            columnas ia_pred_* y resid_*.

        Devuelve
        --------
        df_out : pd.DataFrame
            DataFrame de eventos enriquecido con:
                - métricas RPF físicas (ya recortadas a rangos físicos)
                - features IA avanzadas
                - predicciones IA + residuales (si add_ia_predictions=True)
        """
        # 1) Métricas RPF físicas
        # Protección defensiva:
        # - Si se provee df_power (potencia real o sintética), scripts.metrics exige s_base_mva explícito.
        # - Esto evita ambigüedad en normalización y cálculo de droop / overshoot en p.u.
        if df_power is not None and s_base_mva is None:
            raise ValueError(
        "RpfMetricsAgent.analyze_events: se proporcionó df_power pero no s_base_mva. "
        "Cuando se usa potencia (real o sintética), debe indicarse la potencia base "
        "del generador (s_base_mva) para normalizar correctamente las métricas RPF."
    )
        df_rpf = compute_rpf_metrics_for_events(
            df_freq=df_freq,
            df_events=df_events,
            df_power=df_power,
            s_base_mva=s_base_mva,
            use_hygov_if_no_power=self.config.use_hygov_if_no_power,
            allowed_priorities=allowed_priorities,
            min_df_for_analysis=min_df_for_analysis,
        )

        # 2) Respetar rangos físicos del JSON (igual que en el dataset IA)
        df_rpf_clipped = self._clip_targets_to_physical_ranges(df_rpf)

        # 3) Features IA avanzadas (coherentes con 09_ia_rpf_regression.ipynb)
        df_feat = add_advanced_rpf_features(df_rpf_clipped)

        # 4) Aplicar los modelos de regresión IA (opcional)
        if add_ia_predictions:
            df_final = self._apply_regression_models(df_feat)
        else:
            df_final = df_feat

        return df_final

    # ---------------------------------------------------------------------
    # Aplicación de modelos de regresión IA
    # ---------------------------------------------------------------------

    def _apply_regression_models(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aplica los modelos de regresión IA a un DataFrame de eventos que ya
        contiene las features necesarias (build_dataset_ia_real_2022 + extras).

        Se respeta la lista de features exacta guardada en metadata['feature_cols'].

        Para cada target en metadata['targets']:
            - Si hay modelo en regression_models:
                * Se agregan columnas:
                      ia_pred_<target>
                      resid_<target> (si df[target] existe)
            - Si falta el modelo, se deja la columna ia_pred_<target> como NaN.

        Es robusto frente a dos formatos de rpf_regression_models.joblib:
            a) {target: TransformedTargetRegressor}
            b) {target: {"model": TransformedTargetRegressor, ...}}
        """
        df = df.copy()

        feature_cols: list[str] = list(self.metadata.get("feature_cols", []))
        targets_meta: Dict[str, Dict[str, Any]] = self.metadata.get("targets", {})

        # Aseguramos que todas las columnas de feature_cols existan en df
        for c in feature_cols:
            if c not in df.columns:
                df[c] = np.nan

        X = df[feature_cols].copy()
        X = X.apply(pd.to_numeric, errors="coerce")

        for target_name in targets_meta.keys():
            col_pred = f"ia_pred_{target_name}"
            col_resid = f"resid_{target_name}"

            # -------------------------------
            # 1) Obtención de la entrada bruta
            # -------------------------------
            entry = self.regression_models.get(target_name)

            if entry is None:
                # No hay nada para este target
                if col_pred not in df.columns:
                    df[col_pred] = np.nan
                if col_resid not in df.columns:
                    df[col_resid] = np.nan
                continue

            # -------------------------------
            # 2) Desempaquetado si es un dict
            # -------------------------------
            model = entry
            if isinstance(entry, dict):
                # Caso típico: {"model": <estimador>, "metrics": {...}, ...}
                for key in ("model", "estimator", "regressor"):
                    if key in entry:
                        model = entry[key]
                        break

            # Si aún no tenemos algo con .predict, no seguimos
            if not hasattr(model, "predict"):
                print(
                    f"[WARN] Entrada para target '{target_name}' no es un "
                    f"modelo sklearn válido (sin método predict). Se omite."
                )
                df[col_pred] = np.nan
                df[col_resid] = np.nan
                continue

            # -------------------------------
            # 3) Predicción IA
            # -------------------------------
            try:
                y_pred = model.predict(X)
            except Exception as exc:  # pragma: no cover
                print(f"[WARN] Error al predecir '{target_name}' con IA: {exc}")
                df[col_pred] = np.nan
                df[col_resid] = np.nan
                continue

            df[col_pred] = y_pred

            # Residual físico vs IA (si existe el valor físico)
            if target_name in df.columns:
                df[col_resid] = df[target_name] - df[col_pred]
            else:
                df[col_resid] = np.nan

        return df
