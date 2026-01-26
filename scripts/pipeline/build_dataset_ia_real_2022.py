# scripts/pipeline/build_dataset_ia_real_2022.py
# -*- coding: utf-8 -*-
"""
Construcción de datasets IA a partir de eventos REALES (año completo)
====================================================================

Este script recorre los archivos mensuales ya preprocesados:

    data/processed/frequency_YYYY_MM.parquet

y aplica:

    - detección robusta de eventos (detect_events_robust)
    - enriquecimiento de métricas de frecuencia (compute_event_features_from_freq)
    - clasificación A/B/C/D (classify_events)
    - métricas RPF con HYGOV (compute_rpf_metrics_for_events)

Consolida dos datasets anuales en:

    data/dataset_ia/events_detection_YYYY.parquet / .csv
    data/dataset_ia/events_rpf_YYYY.parquet       / .csv

Pensado para la Fase 3 (IA sobre eventos reales).

Uso típico desde la raíz del proyecto:

    # Dataset IA real para todo 2022 (todos los meses disponibles)
    python -m scripts.pipeline.build_dataset_ia_real_2022

    # Solo algunos meses
    python -m scripts.pipeline.build_dataset_ia_real_2022 --months 1 2 3

    # Año distinto
    python -m scripts.pipeline.build_dataset_ia_real_2022 --year 2023
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from scripts.event_detection import (
    detect_events_robust,
    compute_event_features_from_freq,
    classify_events,
)
from scripts.metrics import compute_rpf_metrics_for_events


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_monthly_frequency(
    year: int,
    month: int,
    processed_dir: str | Path = "data/processed",
) -> pd.DataFrame:
    """
    Carga un archivo mensual ya procesado:

        data/processed/frequency_YYYY_MM.parquet

    Devuelve un DataFrame con columnas ['start_time', 'frequency'].

    Si no existe el archivo, lanza FileNotFoundError.
    """
    processed_dir = Path(processed_dir)
    path = processed_dir / f"frequency_{year:04d}_{month:02d}.parquet"

    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo mensual procesado: {path}")

    df = pd.read_parquet(path)

    # Aseguramos formato mínimo estándar
    if "start_time" not in df.columns or "frequency" not in df.columns:
        raise ValueError(f"{path} no contiene columnas 'start_time' y 'frequency'")

    df = df.copy()
    df["start_time"] = pd.to_datetime(df["start_time"], utc=True, errors="coerce")
    df = df.dropna(subset=["start_time", "frequency"]).sort_values("start_time")
    df["frequency"] = df["frequency"].astype(float)

    return df


def _add_metadata_columns(
    events_df: pd.DataFrame,
    year: int,
    month: int,
    source_name: str,
) -> pd.DataFrame:
    """
    Añade columnas de metadatos mínimos para trazabilidad del evento:

        - year, month
        - batch_name (ej: '2022_01')
        - source_file (ej: 'frequency_2022_01.parquet')
        - event_uid (string única por año: 'YYYY_MM_eventID')
    """
    df = events_df.copy()
    batch_name = f"{year:04d}_{month:02d}"

    df["year"] = year
    df["month"] = month
    df["batch_name"] = batch_name
    df["source_file"] = source_name

    # uid legible: combina mes + event_id local
    if "event_id" in df.columns:
        df["event_uid"] = df.apply(
            lambda r: f"{batch_name}_{int(r['event_id'])}",
            axis=1,
        )
    else:
        # fallback defensivo
        df["event_uid"] = batch_name + "_NA"

    return df


# ---------------------------------------------------------------------------
# Construcción de datasets anuales
# ---------------------------------------------------------------------------

def build_dataset_ia_real_year(
    year: int = 2022,
    months: List[int] | None = None,
    *,
    processed_dir: str | Path = "data/processed",
    dataset_dir: str | Path = "data/dataset_ia",
    f_nom: float = 50.0,
) -> None:
    """
    Orquesta la construcción de los datasets IA anuales a partir de datos reales.

    Para cada mes:
        1) Carga frequency_YYYY_MM.parquet (10 Hz ya preprocesado).
        2) Detecta eventos robustos.
        3) Enriquese con métricas de frecuencia.
        4) Clasifica A/B/C/D.
        5) Calcula métricas RPF con HYGOV (compute_rpf_metrics_for_events).
        6) Añade metadatos y acumula.

    Al final:
        - Guarda events_detection_YYYY.parquet / .csv
        - Guarda events_rpf_YYYY.parquet       / .csv
    """
    processed_dir = Path(processed_dir)
    dataset_dir = Path(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # Si no se especifican meses -> todos 1..12
    if months is None or len(months) == 0:
        months = list(range(1, 13))
    else:
        months = sorted({m for m in months if 1 <= m <= 12})

    print("\n=========================================")
    print(" Construcción dataset IA (eventos reales)")
    print("=========================================")
    print(f"Año           : {year}")
    print(f"Meses         : {months}")
    print(f"processed_dir : {processed_dir}")
    print(f"dataset_dir   : {dataset_dir}")
    print("=========================================\n")

    all_detection_rows: list[pd.DataFrame] = []
    all_rpf_rows: list[pd.DataFrame] = []

    for month in months:
        label = f"{year:04d}-{month:02d}"
        source_name = f"frequency_{year:04d}_{month:02d}.parquet"
        print(f"\n=== Mes {label} ===")

        try:
            # 1) Cargar frecuencia mensual procesada
            df_freq = _load_monthly_frequency(year, month, processed_dir=processed_dir)
            print(
                f"[INFO] {label}: frecuencia cargada, filas={len(df_freq):,}, "
                f"t0={df_freq['start_time'].min()}, t1={df_freq['start_time'].max()}"
            )

            # 2) Detección robusta de eventos (usar fs nominal 10 Hz)
            df_events = detect_events_robust(df_freq, fs=10.0)
            print(f"[INFO] {label}: eventos detectados (robusto) = {len(df_events)}")

            if df_events.empty:
                print(f"[WARN] {label}: sin eventos robustos, se continúa con siguiente mes.")
                continue

            # 3) Métricas de frecuencia (features avanzados)
            df_events_feat = compute_event_features_from_freq(
                df_freq,
                df_events,
                f_ref=f_nom,
                deadband_hz=0.05,
                stdband_hz=0.10,
            )

            # 4) Clasificación A/B/C/D
            df_events_cls = classify_events(df_events_feat)

            # Metadatos para el dataset de detección
            df_events_det = _add_metadata_columns(
                df_events_cls,
                year=year,
                month=month,
                source_name=source_name,
            )

            all_detection_rows.append(df_events_det)

            # 5) Métricas RPF con HYGOV
            #    ATENCIÓN: la firma de compute_rpf_metrics_for_events es
            #    compute_rpf_metrics_for_events(df_freq, events, *, f_nom=50.0, ...)
            #    así que el segundo argumento se pasa como posicional o como 'events=...'
            df_events_rpf = compute_rpf_metrics_for_events(
                df_freq,
                df_events_det,
                f_nom=f_nom,
            )

            # Nos quedamos solo con los eventos donde al menos R_est no es NaN
            if "droop_R_est" in df_events_rpf.columns:
                mask_valid = df_events_rpf["droop_R_est"].notna()
                df_rpf_valid = df_events_rpf[mask_valid].copy()
                print(f"[INFO] {label}: eventos con métricas RPF válidas = {mask_valid.sum()}")
            else:
                # Si por alguna razón la función todavía no añade la columna,
                # no rompemos el pipeline, solo avisamos.
                df_rpf_valid = pd.DataFrame()
                print(f"[WARN] {label}: compute_rpf_metrics_for_events no produjo columna 'droop_R_est'.")

            if not df_rpf_valid.empty:
                all_rpf_rows.append(df_rpf_valid)

        except FileNotFoundError as exc:
            print(f"[WARN] {label}: {exc}")
        except Exception as exc:
            # Errores defensivos: seguimos con el resto de meses
            print(f"[ERROR] {label}: excepción inesperada: {exc}")

    # ------------------------------------------------------------------
    # Consolidar y guardar datasets anuales
    # ------------------------------------------------------------------

    if not all_detection_rows:
        print(
            "\n[WARN] No se generaron eventos de detección para ningún mes. "
            "No se crean archivos events_detection/events_rpf."
        )
        return

    df_det_all = pd.concat(all_detection_rows, ignore_index=True)

    # Ordenamos columnas en bloques lógicos para que sea más legible
    core_cols = [
        "event_uid",
        "event_id",
        "t0",
        "t1",
        "dur_s",
        "priority",
        "max_abs_dfdt",
        "max_abs_df",
        "area_abs_df",
    ]
    meta_cols = [
        "year",
        "month",
        "batch_name",
        "source_file",
    ]
    threshold_cols = [
        "deadband_used",
        "stdband_used",
        "thrA_df_used",
        "thrA_dfdt_used",
        "thrB_df_used",
        "thrB_dfdt_used",
    ]
    freq_feat_cols = [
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
    ]

    # Mantener también cualquier otra columna que pudiera existir
    other_cols = [
        c
        for c in df_det_all.columns
        if c not in (core_cols + meta_cols + threshold_cols + freq_feat_cols)
    ]

    ordered_cols_det = core_cols + meta_cols + threshold_cols + freq_feat_cols + other_cols
    ordered_cols_det = [c for c in ordered_cols_det if c in df_det_all.columns]

    df_det_all = df_det_all[ordered_cols_det]

    # Guardar dataset de detección
    det_parquet = dataset_dir / f"events_detection_{year:04d}.parquet"
    det_csv = dataset_dir / f"events_detection_{year:04d}.csv"

    df_det_all.to_parquet(det_parquet, index=False)
    df_det_all.to_csv(det_csv, index=False)

    print("\n[OK] Dataset IA de detección guardado en:")
    print(f"  - {det_parquet}")
    print(f"  - {det_csv}")
    print(f"  Número total de eventos: {len(df_det_all):,}")

    # Dataset RPF
    if all_rpf_rows:
        df_rpf_all = pd.concat(all_rpf_rows, ignore_index=True)

        rpf_parquet = dataset_dir / f"events_rpf_{year:04d}.parquet"
        rpf_csv = dataset_dir / f"events_rpf_{year:04d}.csv"

        df_rpf_all.to_parquet(rpf_parquet, index=False)
        df_rpf_all.to_csv(rpf_csv, index=False)

        print("\n[OK] Dataset IA de métricas RPF guardado en:")
        print(f"  - {rpf_parquet}")
        print(f"  - {rpf_csv}")
        print(f"  Eventos con RPF válidas: {len(df_rpf_all):,}")
    else:
        print(
            "\n[INFO] No se obtuvieron métricas RPF válidas en ningún mes. "
            "No se crea events_rpf_*. Solo está disponible events_detection_*."
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Construye datasets IA (detección + RPF) a partir de datos reales "
            "preprocesados (frequency_YYYY_MM.parquet)."
        )
    )

    parser.add_argument(
        "--year",
        type=int,
        default=2022,
        help="Año a procesar (por defecto 2022).",
    )

    parser.add_argument(
        "--months",
        type=int,
        nargs="*",
        default=None,
        help="Meses a incluir (1..12). Si se omite, se usan todos los meses disponibles.",
    )

    parser.add_argument(
        "--processed-dir",
        type=str,
        default="data/processed",
        help="Directorio donde están los frequency_YYYY_MM.parquet.",
    )

    parser.add_argument(
        "--dataset-dir",
        type=str,
        default="data/dataset_ia",
        help="Directorio de salida para events_detection_YYYY.* y events_rpf_YYYY.*",
    )

    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    build_dataset_ia_real_year(
        year=args.year,
        months=args.months,
        processed_dir=args.processed_dir,
        dataset_dir=args.dataset_dir,
    )


if __name__ == "__main__":
    main()

# Ejecutar en la terminal
# python -m scripts.pipeline.build_dataset_ia_real_2022