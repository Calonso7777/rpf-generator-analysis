# scripts/pipeline/run_all.py
# -*- coding: utf-8 -*-
"""
Pipeline integrado Fase 3 (detección + métricas de evento + RPF) (integración pre agentes).
-----------------------------------------------------------------

Uso desde la raíz del proyecto:

    python -m scripts.pipeline.run_all \
        --input data/processed/frequency_2022_01_02.parquet \
        --run-name 2022_01_02

Flujo (todo delegado a los módulos especializados):

    1) Carga serie de frecuencia preprocesada.
    2) Detecta eventos con el detector robusto (event_detection.detect_events_robust).
    3) Enriquecer eventos con métricas avanzadas basadas solo en frecuencia:
         - compute_event_features_from_freq(df_freq, events_df)
    4) Clasificar eventos en A/B/C/D:
         - classify_events(events_df)
    5) Calcular métricas RPF (droop + tiempos de respuesta) para eventos elegibles:
         - compute_rpf_metrics_for_events(df_freq, events_df)
       Usando potencia simulada con HYGOV por defecto.
    6) Guardar un CSV/Parquet con todos los eventos + métricas en results/.

La idea es que este módulo sea un *orquestador* ligero:
no re-implementa lógica de detección ni de métricas, solo llama
a los motores de `event_detection.py`, `metrics.py` y `hygov_model.py`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.event_detection import (
    detect_events_robust,
    classify_events,
    compute_event_features_from_freq,
)
from scripts.metrics import (
    compute_rpf_metrics_for_events,
)


# ---------------------------------------------------------------------
# Utilidades internas
# ---------------------------------------------------------------------


def _load_frequency_df(path: Path) -> pd.DataFrame:
    """
    Carga un DataFrame de frecuencia en formato estándar ['start_time', 'frequency'].

    Acepta CSV o Parquet y hace un mínimo de limpieza:
        - renombra columnas típicas a ['start_time', 'frequency'] si es necesario.
        - convierte start_time a datetime(UTC).
        - ordena y desduplica por timestamp.
        - fuerza frequency a float.
    """
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo de frecuencia: {path}")

    # Lectura según extensión
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)

    # Intento de estandarizar nombres de columnas
    if "start_time" not in df.columns:
        for cand in ["Time", "time", "timestamp", "Timestamp", "date"]:
            if cand in df.columns:
                df = df.rename(columns={cand: "start_time"})
                break

    if "frequency" not in df.columns:
        for cand in ["Value", "freq", "Freq", "Frequency", "f_Hz"]:
            if cand in df.columns:
                df = df.rename(columns={cand: "frequency"})
                break

    # Conversión de tipos y limpieza básica
    df["start_time"] = pd.to_datetime(df["start_time"], utc=True, errors="coerce")
    df = df.dropna(subset=["start_time", "frequency"]).copy()
    df = df.sort_values("start_time").drop_duplicates(subset=["start_time"]).reset_index(drop=True)
    df["frequency"] = df["frequency"].astype(float)

    return df


# ---------------------------------------------------------------------
# Función principal del pipeline
# ---------------------------------------------------------------------


def run_pipeline(input_path: Path, run_name: str, results_dir: Path = Path("results")) -> Path:
    """
    Ejecuta el pipeline integrado para un solo archivo de frecuencia procesada.

    Parámetros
    ----------
    input_path : Path
        Ruta al archivo de frecuencia preprocesada (CSV o Parquet).
    run_name : str
        Nombre corto para etiquetar los resultados
        (se usa en events_metrics_{run_name}.csv/parquet).
    results_dir : Path
        Directorio donde se guardarán los resultados.

    Devuelve
    --------
    Path
        Ruta al CSV generado con eventos + métricas.
    """
    results_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1) Cargar frecuencia
    # ------------------------------------------------------------------
    df_freq = _load_frequency_df(input_path)
    print(
        "[INFO] Frecuencia cargada:",
        f"{len(df_freq)} muestras desde {df_freq['start_time'].min()} hasta {df_freq['start_time'].max()}",
    )

    # ------------------------------------------------------------------
    # 2) Detección robusta de eventos
    # ------------------------------------------------------------------
    events_df = detect_events_robust(df_freq, fs=10.0)  # fs nominal; internamente se estima fs efectivo
    print(f"[INFO] Eventos detectados (robusto): {len(events_df)}")

    if events_df.empty:
        # No hay eventos, guardamos un CSV vacío coherente y salimos
        print("[WARN] No se detectaron eventos. No se generan métricas.")
        out_csv = results_dir / f"events_metrics_{run_name}.csv"
        out_parquet = results_dir / f"events_metrics_{run_name}.parquet"
        events_df.to_csv(out_csv, index=False)
        events_df.to_parquet(out_parquet, index=False)
        return out_csv

    # ------------------------------------------------------------------
    # 3) Métricas avanzadas basadas SOLO en frecuencia
    # ------------------------------------------------------------------
    # Aquí se usa el motor genérico de event_detection para enriquecer
    # cada evento con métricas útiles para IA (áreas, RMS, skewness, etc.).
    events_df = compute_event_features_from_freq(
        df_freq,
        events_df,
        f_ref=50.0,
        deadband_hz=0.05,
        stdband_hz=0.10,
    )

    # ------------------------------------------------------------------
    # 4) Clasificación A/B/C/D (prioridad de evento)
    # ------------------------------------------------------------------
    events_df = classify_events(events_df)

    # ------------------------------------------------------------------
    # 5) Métricas RPF completas (droop + tiempos de respuesta)
    # ------------------------------------------------------------------
    # Se usa potencia simulada con HYGOV por defecto (use_hygov_if_no_power=True).
    # allowed_priorities=("A","B","C") hace que solo se intente RPF en eventos
    # severos o significativos, manteniendo NaN en el resto.
    events_df = compute_rpf_metrics_for_events(
        df_freq=df_freq,
        df_events=events_df,
        df_power=None,              # futura extensión: pasar potencia real si existiera
        use_hygov_if_no_power=True,
        f_nom=50.0,
        s_base_mva=None,            # se toma de default_ppleufu_params() dentro de metrics.py
        P_set_pu=0.87,
        pre_window_s=(-8.0, -2.0),
        post_len_s=8.0,
        dfdt_thr_hz_s=0.002,
        min_flat_s=5.0,
        search_window_s=60.0,
        start_after_s=2.0,
        levels=(0.1, 0.5, 0.9),
        min_df_for_analysis=0.15,
        allowed_priorities=("A", "B", "C"),
    )

    # ------------------------------------------------------------------
    # 6) Guardar resultados (Parquet + CSV)
    # ------------------------------------------------------------------
    out_parquet = results_dir / f"events_metrics_{run_name}.parquet"
    out_csv = results_dir / f"events_metrics_{run_name}.csv"

    events_df.to_parquet(out_parquet, index=False)
    events_df.to_csv(out_csv, index=False)

    print("[OK] Resultados guardados en:")
    print(f"  - {out_parquet}")
    print(f"  - {out_csv}")

    return out_csv


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pipeline integrado Fase 3: detección + métricas de eventos (frecuencia + RPF)."
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Ruta al archivo de frecuencia preprocesada (Parquet/CSV), "
             "p.ej. data/processed/frequency_2022_01_02.parquet",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        required=False,
        help="Nombre corto para etiquetar los resultados "
             "(por defecto, nombre base del archivo sin prefijo 'frequency_').",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Directorio donde se guardarán los CSV/Parquet de eventos + métricas.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    input_path = Path(args.input)
    run_name = args.run_name or input_path.stem.replace("frequency_", "")
    results_dir = Path(args.results_dir)

    run_pipeline(input_path=input_path, run_name=run_name, results_dir=results_dir)


if __name__ == "__main__":
    main()

# Ejemplo de ejecución:
#   python -m scripts.pipeline.run_all \
#       --input data/processed/frequency_2022_01_02.parquet \
#       --run-name 2022_01_02
