# agents/detection_agent.py
# -*- coding: utf-8 -*-
"""
Agente de detección de eventos con capa física + IA
===================================================

Este módulo envuelve la lógica de detección robusta de eventos y la capa de
clasificación IA entrenada en `notebooks/08_ia_detection.ipynb`.

Responsabilidades
-----------------
1) A partir de una serie de frecuencia preprocesada (10 Hz):
      df_freq: DataFrame con columnas ['start_time','frequency']

   - Aplica el detector robusto:
        detect_events_robust(...)
   - Enriquecer cada evento con métricas avanzadas:
        compute_event_features_from_freq(...)

2) Cargar el modelo entrenado (RandomForest o XGBoost) y el LabelEncoder:

      models/detection_*.joblib
      models/priority_label_encoder.joblib
      models/detection_feature_list.json

3) Construir la matriz de features X exactamente con las columnas y orden
   que el modelo espera (feature_list.json).

4) Predecir para cada evento:
      - 'priority_ia'           : etiqueta A/B/C/D predicha por IA
      - 'priority_ia_proba_*'   : probabilidades por clase (opcional)
      - 'priority_ia_proba_A'   : probabilidad de evento severo A

5) Devolver un DataFrame de eventos enriquecido con:

      t0, t1, dur_s, métricas físicas + métricas IA

Este agente NO reentrena nada, solo hace inferencia.

Además se provee una clase de alto nivel:

    EventDetectionAgent

que mantiene los artefactos de IA cargados en memoria y expone métodos:

    - detect_from_df(df_freq)
    - detect_from_file(path)

para uso directo desde notebooks o scripts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple, List, Dict, Any, Optional

import json
import numpy as np
import pandas as pd
import joblib

# Importamos utilidades de detección/métricas de eventos
from scripts.event_detection import (
    detect_events_robust,
    classify_events,
    compute_event_features_from_freq,
)

__all__ = [
    "load_detection_artifacts",
    "build_event_table_from_frequency",
    "apply_ia_classifier_to_events",
    "detect_events_with_ia_from_df",
    "detect_events_with_ia_from_file",
    "EventDetectionAgent",
]


# -------------------------------------------------------------------------
# Ruta por defecto a la carpeta de modelos
# -------------------------------------------------------------------------


def _default_models_dir() -> Path:
    """
    Devuelve la ruta por defecto a la carpeta 'models'.

    'agents/' debe estár al mismo nivel que 'scripts/' y 'models/':

        TFG/
          ├─ agents/
          ├─ scripts/
          ├─ models/
          └─ ...

    Si se mueve la estructura del proyecto, se puede pasar models_dir a mano.
    """
    here = Path(__file__).resolve()
    project_root = here.parent.parent  # subir de agents/ -> TFG/
    return project_root / "models"


# -------------------------------------------------------------------------
# Carga de artefactos de IA entrenados
# -------------------------------------------------------------------------


def load_detection_artifacts(
    models_dir: Optional[Path] = None,
) -> Tuple[Any, Any, List[str]]:
    """
    Carga el modelo de detección IA, el LabelEncoder y la lista de features.

    Parámetros
    ----------
    models_dir : Path | None
        Carpeta donde se encuentran los artefactos guardados por
        08_ia_detection.ipynb. Si es None, se usa la ruta por defecto
        `TFG/models/`.

    Retorna
    -------
    model : objeto sklearn Pipeline
        Modelo entrenado (RandomForest o XGBoost envuelto en Pipeline).
    label_encoder : LabelEncoder
        Codificador de prioridades (A/B/C/D).
    feature_list : list[str]
        Lista ordenada de columnas que el modelo espera como entrada X.

    Archivos esperados (nombres concretos):
        - detection_*_stratkfold.joblib
        - priority_label_encoder.joblib
        - detection_feature_list.json
    """
    if models_dir is None:
        models_dir = _default_models_dir()
    models_dir = Path(models_dir)

    # 1) Buscar el modelo. Se usa la convención de nombres del notebook:
    #    detection_rf_stratkfold.joblib o detection_xgb_stratkfold.joblib
    candidates = sorted(models_dir.glob("detection_*_stratkfold.joblib"))
    if not candidates:
        raise FileNotFoundError(
            f"No se encontró ningún modelo detection_*_stratkfold.joblib en {models_dir}"
        )
    model_path = candidates[0]  # si hubiera varios, me quedo con el primero

    # 2) LabelEncoder
    le_path = models_dir / "priority_label_encoder.joblib"
    if not le_path.exists():
        raise FileNotFoundError(
            f"No se encontró priority_label_encoder.joblib en {models_dir}"
        )

    # 3) Lista de features
    feat_path = models_dir / "detection_feature_list.json"
    if not feat_path.exists():
        raise FileNotFoundError(
            f"No se encontró detection_feature_list.json en {models_dir}"
        )

    # Carga real
    model = joblib.load(model_path)
    label_encoder = joblib.load(le_path)
    with feat_path.open("r", encoding="utf-8") as f:
        feature_list = json.load(f)

    print("[INFO] Modelo de detección IA cargado desde:", model_path)
    print("[INFO] LabelEncoder cargado desde           :", le_path)
    print("[INFO] Feature list cargada desde          :", feat_path)
    return model, label_encoder, feature_list


# -------------------------------------------------------------------------
# Construcción de eventos + features a partir de frecuencia
# -------------------------------------------------------------------------


def build_event_table_from_frequency(
    df_freq: pd.DataFrame,
) -> pd.DataFrame:
    """
    A partir de una serie de frecuencia preprocesada, construye la tabla
    completa de eventos con TODOS los features físicos/estadísticos.

    Flujo:
        1) detect_events_robust(df_freq) -> df_events_base
        2) classify_events(df_events_base) -> prioridad física A/B/C/D
        3) compute_event_features_from_freq(df_freq, df_events_classified)
           -> añade métricas avanzadas (áreas, RMS, tiempos, etc.)

    Parámetros
    ----------
    df_freq : DataFrame
        Debe tener al menos:
            - 'start_time' : datetime (idealmente tz-aware)
            - 'frequency'  : float (Hz)

    Retorna
    -------
    df_events_feat : DataFrame
        Tabla de eventos con columnas:
            - event_id, t0, t1, dur_s, max_abs_dfdt, max_abs_df, area_abs_df
            - priority (física A/B/C/D)
            - deadband_used, stdband_used, thrA_*_used, thrB_*_used
            - métricas avanzadas compute_event_features_from_freq(...)
    """
    if df_freq.empty:
        print("[WARN] build_event_table_from_frequency: df_freq vacío, no hay eventos.")
        return pd.DataFrame()

    # Aseguramos tipos básicos
    df_freq = df_freq.copy()
    df_freq["start_time"] = pd.to_datetime(
        df_freq["start_time"], utc=True, errors="coerce"
    )
    df_freq["frequency"] = pd.to_numeric(df_freq["frequency"], errors="coerce")
    df_freq = df_freq.dropna(subset=["start_time", "frequency"]).sort_values(
        "start_time"
    )

    # 1) Detección robusta
    events_df = detect_events_robust(df_freq)
    print(f"[INFO] detect_events_robust: encontrados {len(events_df)} eventos.")

    if events_df.empty:
        return events_df

    # 2) Clasificación física A/B/C/D
    events_df = classify_events(events_df)

    # 3) Métricas avanzadas por evento (frecuencia solo)
    events_df = compute_event_features_from_freq(
        df_freq=df_freq,
        events_df=events_df,
        f_ref=50.0,
        deadband_hz=0.05,
        stdband_hz=0.10,
    )

    return events_df


# -------------------------------------------------------------------------
# Inferencia IA sobre la tabla de eventos
# -------------------------------------------------------------------------


def apply_ia_classifier_to_events(
    events_df: pd.DataFrame,
    model,
    label_encoder,
    feature_list: List[str],
    *,
    add_proba_columns: bool = True,
) -> pd.DataFrame:
    """
    Aplica el modelo IA de clasificación (A/B/C/D) a una tabla de eventos.

    Parámetros
    ----------
    events_df : DataFrame
        Debe contener, como mínimo, todas las columnas que aparecen en
        feature_list (más las columnas de identificación t0, t1, etc.).

    model : sklearn Pipeline
        Modelo entrenado cargado desde models/.

    label_encoder : LabelEncoder
        Codificador de prioridades, usado para mapear índices <-> etiquetas.

    feature_list : list[str]
        Lista de columnas a usar en X, en el orden exacto que espera el modelo.

    add_proba_columns : bool
        Si True, añade columnas de probabilidad por clase:
            priority_ia_proba_A, priority_ia_proba_B, ...

    Retorna
    -------
    df_out : DataFrame
        Copia de events_df con columnas extra:
            - 'priority_ia'             : etiqueta IA A/B/C/D
            - 'priority_ia_idx'         : índice entero de la clase predicha
            - 'priority_ia_proba_*'     : probabilidad por clase (si add_proba_columns=True)
    """
    if events_df.empty:
        print("[WARN] apply_ia_classifier_to_events: events_df vacío, nada que clasificar.")
        return events_df

    df = events_df.copy()

    # Construimos la matriz X exactamente con las columnas de feature_list
    missing = [c for c in feature_list if c not in df.columns]
    if missing:
        raise ValueError(
            f"Faltan columnas requeridas por el modelo en events_df: {missing}"
        )

    X = df[feature_list].copy()
    X = X.apply(pd.to_numeric, errors="coerce")

    # Predicciones
    y_pred_idx = model.predict(X)
    y_pred = label_encoder.inverse_transform(y_pred_idx)

    df["priority_ia_idx"] = y_pred_idx
    df["priority_ia"] = y_pred

    if add_proba_columns and hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)  # shape (n_samples, n_classes)
        classes = list(label_encoder.classes_)
        for i, cls in enumerate(classes):
            df[f"priority_ia_proba_{cls}"] = proba[:, i]

        # Atajo útil: probabilidad de ser evento A (evento severo)
        if "A" in classes:
            idx_A = classes.index("A")
            df["priority_ia_proba_A"] = proba[:, idx_A]

    return df


# -------------------------------------------------------------------------
# Funciones de alto nivel: detección + IA desde DataFrame o archivo
# -------------------------------------------------------------------------


def detect_events_with_ia_from_df(
    df_freq: pd.DataFrame,
    models_dir: Optional[Path] = None,
    *,
    add_proba_columns: bool = True,
) -> pd.DataFrame:
    """
    Pipeline completo de detección desde una serie de frecuencia:

        frecuencia (df_freq) -> eventos físicos -> métricas avanzadas ->
        -> IA (A/B/C/D) -> DataFrame de eventos enriquecido.

    Parámetros
    ----------
    df_freq : DataFrame
        Serie de frecuencia preprocesada con ['start_time','frequency'].
    models_dir : Path | None
        Directorio con los artefactos IA. Si None, se usa la ruta por defecto.
    add_proba_columns : bool
        Si True, se añaden columnas de probabilidad por clase.

    Retorna
    -------
    df_events_full : DataFrame
        Tabla de eventos con:
            - Identificadores: event_id, t0, t1, dur_s
            - Métricas físicas básicas/avanzadas
            - 'priority'       : prioridad física
            - 'priority_ia'    : prioridad predicha por IA
            - 'priority_ia_*'  : probabilidades por clase (si se activan)
    """
    # 1) Tabla de eventos + features físicos
    df_events = build_event_table_from_frequency(df_freq)
    if df_events.empty:
        return df_events

    # 2) Carga del modelo IA + artefactos
    model, label_encoder, feature_list = load_detection_artifacts(models_dir=models_dir)

    # 3) Inferencia IA
    df_events_ia = apply_ia_classifier_to_events(
        events_df=df_events,
        model=model,
        label_encoder=label_encoder,
        feature_list=feature_list,
        add_proba_columns=add_proba_columns,
    )

    return df_events_ia


def detect_events_with_ia_from_file(
    path: Path | str,
    models_dir: Optional[Path] = None,
    *,
    add_proba_columns: bool = True,
) -> pd.DataFrame:
    """
    Variante conveniente que carga la serie de frecuencia desde un archivo
    y aplica el pipeline completo de detección + IA.

    El archivo de entrada debe tener columnas:
        - 'start_time'
        - 'frequency'

    Se aceptan formatos .parquet o .csv.

    Parámetros
    ----------
    path : str | Path
        Ruta al archivo de frecuencia preprocesada (p.ej. data/processed/frequency_2022_01_02.parquet).
    models_dir : Path | None
        Carpeta de modelos IA.
    add_proba_columns : bool
        Ver detect_events_with_ia_from_df.

    Retorna
    -------
    df_events_full : DataFrame
        Tabla de eventos enriquecida con prioridades físicas + IA.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de frecuencia: {path}")

    if path.suffix.lower() == ".parquet":
        df_freq = pd.read_parquet(path)
    elif path.suffix.lower() == ".csv":
        df_freq = pd.read_csv(path)
    else:
        raise ValueError("El archivo debe ser .parquet o .csv")

    # Normalizar nombres mínimos
    if "start_time" not in df_freq.columns or "frequency" not in df_freq.columns:
        raise ValueError(
            "El archivo debe contener columnas 'start_time' y 'frequency' preprocesadas."
        )

    return detect_events_with_ia_from_df(
        df_freq=df_freq,
        models_dir=models_dir,
        add_proba_columns=add_proba_columns,
    )


# -------------------------------------------------------------------------
# Clase de alto nivel: EventDetectionAgent
# -------------------------------------------------------------------------


@dataclass
class EventDetectionAgent:
    """
    Agente de alto nivel para detección + clasificación IA de eventos.

    Esta clase mantiene en memoria los artefactos de IA (modelo, label_encoder
    y feature_list) y expone métodos sencillos:

        - detect_from_df(df_freq)
        - detect_from_file(path)

    Ejemplo de uso típico en un notebook:

        from agents.detection_agent import EventDetectionAgent

        agent = EventDetectionAgent()
        df_events_ia = agent.detect_from_df(df_freq)

    Donde df_freq es la serie preprocesada con columnas:
        ['start_time', 'frequency'].
    """

    models_dir: Optional[Path] = None
    add_proba_columns: bool = True

    # Estos atributos se rellenan en __post_init__
    model: Any = field(init=False)
    label_encoder: Any = field(init=False)
    feature_list: List[str] = field(init=False)

    def __post_init__(self) -> None:
        # Normalizamos models_dir a Path
        if self.models_dir is None:
            self.models_dir = _default_models_dir()
        else:
            self.models_dir = Path(self.models_dir)

        # Cargamos artefactos IA una sola vez
        (
            self.model,
            self.label_encoder,
            self.feature_list,
        ) = load_detection_artifacts(models_dir=self.models_dir)

    # ---------------- Métodos públicos principales --------------------

    def detect_from_df(self, df_freq: pd.DataFrame) -> pd.DataFrame:
        """
        Ejecuta el pipeline completo de detección + IA a partir de un
        DataFrame de frecuencia preprocesada.

        Parámetros
        ----------
        df_freq : pd.DataFrame
            Serie de frecuencia con columnas ['start_time','frequency'].

        Retorna
        -------
        df_events_ia : pd.DataFrame
            Tabla de eventos con métricas físicas + prioridades IA.
        """
        # 1) Eventos + features físicos
        df_events = build_event_table_from_frequency(df_freq)
        if df_events.empty:
            return df_events

        # 2) IA usando artefactos ya cargados
        df_events_ia = apply_ia_classifier_to_events(
            events_df=df_events,
            model=self.model,
            label_encoder=self.label_encoder,
            feature_list=self.feature_list,
            add_proba_columns=self.add_proba_columns,
        )
        return df_events_ia

    def detect_from_file(self, path: Path | str) -> pd.DataFrame:
        """
        Versión conveniente que carga df_freq desde archivo y llama a
        detect_from_df.

        Parámetros
        ----------
        path : str | Path
            Archivo .parquet o .csv con columnas ['start_time','frequency'].

        Retorna
        -------
        df_events_ia : pd.DataFrame
            Tabla de eventos con métricas físicas + prioridades IA.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"No se encontró el archivo de frecuencia: {path}")

        if path.suffix.lower() == ".parquet":
            df_freq = pd.read_parquet(path)
        elif path.suffix.lower() == ".csv":
            df_freq = pd.read_csv(path)
        else:
            raise ValueError("El archivo debe ser .parquet o .csv")

        if "start_time" not in df_freq.columns or "frequency" not in df_freq.columns:
            raise ValueError(
                "El archivo debe contener columnas 'start_time' y 'frequency' preprocesadas."
            )

        return self.detect_from_df(df_freq)


# -------------------------------------------------------------------------
# CLI simple (opcional): uso como script
# -------------------------------------------------------------------------


def _cli() -> None:
    """
    Pequeña interfaz de línea de comandos para probar el agente:

    Ejemplo de uso desde la raíz del proyecto:

        python -m agents.detection_agent --input data/processed/frequency_2022_01_02.parquet

    Esto imprimirá un resumen básico de eventos detectados y guardará
    opcionalmente un CSV en results/events_ia_*.csv.
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Agente de detección IA (frecuencia -> eventos A/B/C/D)."
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Archivo .parquet o .csv con columnas ['start_time','frequency'] preprocesadas.",
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default=None,
        help="Directorio con los modelos IA y feature_list.json (por defecto: TFG/models).",
    )
    parser.add_argument(
        "--save-csv",
        type=str,
        default=None,
        help="Si se proporciona, se guarda un CSV con la tabla de eventos IA en esa ruta.",
    )

    args = parser.parse_args()

    models_dir = Path(args.models_dir) if args.models_dir is not None else None
    agent = EventDetectionAgent(models_dir=models_dir)

    df_events_ia = agent.detect_from_file(args.input)

    print("\nResumen de eventos detectados (IA):")
    print("Total eventos:", len(df_events_ia))
    print("Distribución priority física:")
    print(df_events_ia["priority"].value_counts(dropna=False))
    print("Distribución priority_ia (modelo):")
    print(df_events_ia["priority_ia"].value_counts(dropna=False))

    if args.save_csv:
        out_path = Path(args.save_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_events_ia.to_csv(out_path, index=False)
        print(f"[OK] Tabla de eventos IA guardada en: {out_path}")


if __name__ == "__main__":
    _cli()
