# scripts/synthesis.py
# -*- coding: utf-8 -*-
"""
Generación de potencia sintética mediante el modelo HYGOV a partir de una serie
de frecuencia ya preprocesada.

El script:
    1) Lee .parquet o .csv con columnas:
           ['start_time', 'frequency']
    2) Ejecuta HYGOV (scripts/hygov_model.py)
    3) Produce una nueva columna: P_hygov_MW
    4) (Opcional) agrega componentes internas del modelo: hygov_*
    5) Guarda el resultado en:
           data/synthetic/freqPot_xxx.parquet
           data/synthetic/freqPot_xxx.csv

Reglas de renombrado:
    - Se elimina el prefijo 'frequency'
    - Se reemplaza por 'freqPot'
    - Ejemplo:
            frequency_2022_01.parquet   →   freqPot_2022_01.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import pandas as pd

from scripts.hygov_model import (
    default_ppleufu_params,
    simulate_from_frequency_df,
)


# -----------------------------------------------------------------------------
# Utilidades
# -----------------------------------------------------------------------------

def _load_frequency_file(path: Path) -> pd.DataFrame:
    """Carga .parquet o .csv con columnas ['start_time','frequency']"""
    if not path.exists():
        raise FileNotFoundError(f"No se encontró: {path}")

    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError("El archivo debe ser .parquet o .csv")

    if not {"start_time", "frequency"}.issubset(df.columns):
        raise ValueError("El archivo debe contener columnas: start_time, frequency")

    df = df.copy()
    df["start_time"] = pd.to_datetime(df["start_time"], utc=True, errors="coerce")
    df = df.dropna(subset=["start_time", "frequency"]).sort_values("start_time")
    return df


def _rename_output_file(input_path: Path) -> str:
    """
    Convierte:  frequency_XXXX.ext → freqPot_XXXX
    Se devuelve solo el nombre base sin extensión.
    """
    stem = input_path.stem  # p.ej. 'frequency_2022_01'
    if stem.startswith("frequency"):
        new_stem = "freqPot" + stem[len("frequency"):]
    else:
        # fallback: prefijo genérico
        new_stem = "freqPot_" + stem
    return new_stem


def _save_outputs(df: pd.DataFrame, stem: str) -> None:
    """
    Guarda df en:
        data/synthetic/<stem>.parquet
        data/synthetic/<stem>.csv
    """
    out_dir = Path("data") / "synthetic"
    out_dir.mkdir(parents=True, exist_ok=True)

    path_parquet = out_dir / f"{stem}.parquet"
    path_csv     = out_dir / f"{stem}.csv"

    df.to_parquet(path_parquet)
    df.to_csv(path_csv, index=False)

    print(f"[OK] Guardado: {path_parquet}")
    print(f"[OK] Guardado: {path_csv}")


# -----------------------------------------------------------------------------
# Procesamiento principal
# -----------------------------------------------------------------------------

def run_synthesis(
    input_path: Path,
    include_components: bool = False,
    P_set_pu: float = 0.87,
) -> None:
    """Ejecuta HYGOV sobre dataset y guarda resultados sintéticos."""
    
    print(f"\n=== SÍNTESIS HYGOV ===")
    print(f"Archivo de entrada: {input_path}")

    # 1) Cargar serie de frecuencia
    df_freq = _load_frequency_file(input_path)

    # 2) Simular HYGOV
    params = default_ppleufu_params()
    df_sim = simulate_from_frequency_df(
        df_freq[["start_time", "frequency"]],
        params=params,
        P_set_pu=P_set_pu,
    )

    # Alineación uno a uno con df_freq
    df_sim.index = pd.to_datetime(df_sim.index, utc=True)
    df_freq = df_freq.sort_values("start_time").reset_index(drop=True)
    df_sim = df_sim.reindex(df_freq["start_time"]).reset_index(drop=True)

    # 3) Construcción del dataset sintético
    df_out = df_freq.copy()
    df_out["P_hygov_MW"] = df_sim["P_m_MW"].values

    if include_components:
        for col in df_sim.columns:
            if col != "P_m_MW":
                df_out[f"hygov_{col}"] = df_sim[col].values

    # 4) Renombrado automático
    stem = _rename_output_file(input_path)
    print(f"Nombre base de salida: {stem}")

    # 5) Guardado
    _save_outputs(df_out, stem)

    print("=== FIN SÍNTESIS ===\n")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Síntesis HYGOV para dataset preprocesado")

    p.add_argument(
        "--input", "-i", required=True,
        help="Archivo .parquet/.csv con start_time y frequency"
    )
    p.add_argument(
        "--include-components", action="store_true",
        help="Guarda también señales internas del modelo HYGOV"
    )
    p.add_argument(
        "--P-set-pu", type=float, default=0.87,
        help="P_set en p.u. (por defecto 0.87)"
    )

    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_synthesis(
        input_path=Path(args.input),
        include_components=args.include_components,
        P_set_pu=args.P_set_pu,
    )


if __name__ == "__main__":
    main()
