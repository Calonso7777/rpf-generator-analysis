# scripts/preprocess_2022_daily_to_monthly.py
# -*- coding: utf-8 -*-
"""
Preprocesado de series de frecuencia diarias -> archivos mensuales (10 Hz)
=======================================================================

Este script orquesta el preprocesado de TODOS los días de un mes completo,
partiendo de archivos crudos diarios en `data/raw/` con nombres del tipo:

    2022-01-01.csv
    2022-01-02.csv
    ...
    2022-12-31.csv

y construye archivos MENSUALES procesados en `data/processed/`:

    frequency_2022_01.parquet / .csv
    frequency_2022_02.parquet / .csv
    ...
    frequency_2022_12.parquet / .csv

Para el trabajo pesado reutiliza `build_processed_dataset` de `scripts/preprocess.py`,
que ya hace:

    - Carga + estandarización de columnas
    - Limpieza de outliers + suavizado
    - Remuestreo a 10 Hz
    - Estadísticos básicos y detección de gaps
    - Gráficos overview + histograma (opcional)
    - Guardado en Parquet/CSV

Uso típico desde la raíz del proyecto (donde existe `scripts/`):

    # Procesar todos los meses de 2022 (1..12)
    python -m scripts.preprocess_2022_daily_to_monthly

    # Procesar solo Enero y Febrero de 2022
    python -m scripts.preprocess_2022_daily_to_monthly --months 1 2

    # Procesar meses concretos, sin generar gráficos
    python -m scripts.preprocess_2022_daily_to_monthly --months 3 4 --no-plots

    # Procesar otro año (si en el futuro hubiese más datos)
    python -m scripts.preprocess_2022_daily_to_monthly --year 2023

Requisitos:
    - Tener `scripts/preprocess.py` con `build_processed_dataset` disponible.
    - Ejecutar el módulo desde la raíz del proyecto (para que rutas relativas
      `data/raw`, `data/processed` tengan sentido).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List

from scripts.preprocess import build_processed_dataset


# ---------------------------------------------------------------------------
# Función auxiliar: procesar un mes concreto
# ---------------------------------------------------------------------------

def process_one_month(
    year: int,
    month: int,
    *,
    raw_dir: str | Path = "data/raw",
    processed_dir: str | Path = "data/processed",
    target_fs: float = 10.0,
    make_plots: bool = True,
    skip_existing: bool = True,
) -> None:
    """
    Procesa todos los días de un mes (year-month) en data/raw y genera
    un archivo mensual procesado en data/processed.

    Parámetros
    ----------
    year : int
        Año (p.ej. 2022).
    month : int
        Mes (1..12).
    raw_dir : str | Path, opcional
        Carpeta donde están los CSV crudos diarios (por defecto 'data/raw').
        Se esperan nombres tipo 'YYYY-MM-DD.csv'.
    processed_dir : str | Path, opcional
        Carpeta base de salida para los datasets procesados (por defecto 'data/processed').
    target_fs : float, opcional
        Frecuencia objetivo de remuestreo (por defecto 10 Hz).
    make_plots : bool, opcional
        Si True, se generan y guardan PNGs de overview/histograma.
    skip_existing : bool, opcional
        Si True, si ya existen los archivos parquet/csv de salida, se omite el mes.
    """
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)

    # Patrón glob para los días del mes. Ejemplo:
    #   year=2022, month=1 -> "data/raw/2022-01-*.csv"
    raw_pattern = str(raw_dir / f"{year:04d}-{month:02d}-*.csv")

    # Nombres de salida: frequency_YYYY_MM.parquet / .csv
    out_base = processed_dir / f"frequency_{year:04d}_{month:02d}"
    out_parquet = out_base.with_suffix(".parquet")
    out_csv = out_base.with_suffix(".csv")

    # Directorio de figuras específico por mes:
    #   data/processed/figs/2022_01/
    figs_dir = processed_dir / "figs" / f"{year:04d}_{month:02d}"

    # Etiqueta amigable para títulos de gráficos
    label = f"{year:04d}-{month:02d}"

    # Si se pide saltar meses ya procesados y ambos archivos existen -> skip
    if skip_existing and out_parquet.exists() and out_csv.exists():
        print(f"[SKIP] {label}: ya existen {out_parquet.name} y {out_csv.name}")
        return

    print("\n" + "=" * 72)
    print(f"=== Preprocesando mes {label} ===")
    print(f"Patrón de entrada: {raw_pattern}")
    print(f"Salida esperada  : {out_parquet} / {out_csv}")
    print("=" * 72)

    # Delegamos en build_processed_dataset todo el flujo de:
    #   carga -> limpieza -> remuestreo -> plots -> guardado
    df_proc = build_processed_dataset(
        raw_pattern=raw_pattern,
        out_parquet=out_parquet,
        out_csv=out_csv,
        target_fs=target_fs,
        make_plots=make_plots,
        figs_dir=figs_dir,
        label=label,
    )

    print(f"[OK] Mes {label} procesado. Filas: {len(df_proc):,}")
    print("=" * 72 + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    """
    Parser de argumentos de línea de comandos.

    Parámetros soportados:
        --year        Año a procesar (por defecto 2022).
        --months      Lista de meses (1..12). Si se omite, se procesan 1..12.
        --no-plots    Desactiva la generación de figuras PNG.
        --no-skip     Fuerza reprocesar aunque existan archivos de salida.
        --raw-dir     Directorio de archivos crudos (por defecto data/raw).
        --processed-dir Directorio base de salida (por defecto data/processed).
    """
    p = argparse.ArgumentParser(
        description=(
            "Preprocesa archivos diarios de frecuencia (data/raw/YYYY-MM-DD.csv) "
            "y genera datasets mensuales procesados en data/processed/frequency_YYYY_MM.*"
        )
    )

    p.add_argument(
        "--year",
        type=int,
        default=2022,
        help="Año a procesar (por defecto 2022).",
    )

    p.add_argument(
        "--months",
        type=int,
        nargs="*",
        default=None,
        help=(
            "Meses a procesar (1..12). Si se omite, se procesan todos (1..12). "
            "Ejemplo: --months 1 2 3"
        ),
    )

    p.add_argument(
        "--no-plots",
        action="store_true",
        help="No genera PNGs de overview/histograma (solo datasets).",
    )

    p.add_argument(
        "--no-skip",
        action="store_true",
        help="No saltar meses ya procesados (reprocesa aunque existan los archivos).",
    )

    p.add_argument(
        "--raw-dir",
        type=str,
        default="data/raw",
        help="Directorio de archivos crudos (por defecto 'data/raw').",
    )

    p.add_argument(
        "--processed-dir",
        type=str,
        default="data/processed",
        help="Directorio base de salida para datasets procesados (por defecto 'data/processed').",
    )

    return p.parse_args()


def main() -> None:
    """
    Punto de entrada principal cuando se ejecuta como script o módulo.

    Lógica:
        1) Parsear argumentos CLI.
        2) Determinar lista de meses a procesar.
        3) Llamar a process_one_month(...) para cada mes.
    """
    args = _parse_args()

    year: int = args.year
    make_plots: bool = not args.no_plots
    skip_existing: bool = not args.no_skip
    raw_dir = args.raw_dir
    processed_dir = args.processed_dir

    # Lista de meses a procesar:
    #   - si se pasa --months -> usar esa lista
    #   - si no se pasa      -> usar todos [1..12]
    if args.months is None or len(args.months) == 0:
        months: List[int] = list(range(1, 13))
    else:
        # Filtramos y ordenamos por si acaso
        months = sorted({m for m in args.months if 1 <= m <= 12})

    print("\n=========================================")
    print(" Preprocesado diario -> mensual (10 Hz)   ")
    print("=========================================")
    print(f"Año              : {year}")
    print(f"Meses a procesar : {months}")
    print(f"raw_dir          : {raw_dir}")
    print(f"processed_dir    : {processed_dir}")
    print(f"make_plots       : {make_plots}")
    print(f"skip_existing    : {skip_existing}")
    print("=========================================\n")

    if not months:
        print("No se especificaron meses válidos (1..12). Nada que hacer.")
        return

    for m in months:
        try:
            process_one_month(
                year=year,
                month=m,
                raw_dir=raw_dir,
                processed_dir=processed_dir,
                target_fs=10.0,
                make_plots=make_plots,
                skip_existing=skip_existing,
            )
        except RuntimeError as exc:
            # build_processed_dataset lanza RuntimeError si no encuentra datos, etc.
            print(f"[WARN] Mes {year:04d}-{m:02d}: no se pudo procesar ({exc}).")
        except Exception as exc:
            # Cualquier otro error se reporta pero no detiene el bucle sobre otros meses.
            print(f"[ERROR] Mes {year:04d}-{m:02d}: excepción inesperada: {exc}")

    print(">>> Fin del preprocesado diario -> mensual.\n")


if __name__ == "__main__":
    main()

# Ejecutar en la terminal
# python -m scripts.pipeline.preprocess_2022_daily_to_monthly
# python -m scripts.pipeline.preprocess_2022_daily_to_monthly --months 1 2 3 4 5 6 7 8 9 10 11 12, --no-plots