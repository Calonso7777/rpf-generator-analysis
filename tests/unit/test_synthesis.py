# test/unit/test_synthesis.py
# -*- coding: utf-8 -*-
"""
Pruebas unitarias para scripts/synthesis.py

Este módulo:
    - Lee correctamente un archivo de frecuencia preprocesada
    (con columnas ['start_time', 'frequency']).

    - Ejecuta el modelo HYGOV y genera una nueva columna:
    P_hygov_MW

    - Guarda los resultados en:
    data/synthetic/freqPot_xxx.parquet
    data/synthetic/freqPot_xxx.csv

Usa un entorno temporal (tmp_path) y cambia el directorio de trabajo
a ese tmp_path para NO tocar el árbol real de data/ del proyecto.
"""

from pathlib import Path
import numpy as np
import pandas as pd

from scripts.synthesis import run_synthesis


def test_synthesis_generates_outputs(tmp_path, monkeypatch):
    """
    Crea un pequeño archivo de frecuencia sintético, ejecuta run_synthesis()
    sobre él y verifica que:

      - Se crea el directorio data/synthetic/ dentro de tmp_path.
      - Se generan archivos freqPot_*.parquet y freqPot_*.csv.
      - El parquet contiene la columna P_hygov_MW.
      - Cuando include_components=True, también se guardan columnas hygov_*.
    """

    # -------------------------------------------------------------------------
    # 1) Preparar un dataset mínimo de prueba: frecuencia con un pequeño escalón
    # -------------------------------------------------------------------------
    dt = 0.1          # 10 Hz
    t = np.arange(0, 10, dt)

    freq = np.full_like(t, 50.0, dtype=float)
    freq[t >= 5.0] = 49.9  # a partir de 5 s, baja 0.1 Hz

    time_index = pd.date_range(
        start="2022-01-01 00:00:00",
        periods=len(t),
        freq="100ms",
        tz="UTC",
    )

    df_fake = pd.DataFrame({
        "start_time": time_index,
        "frequency": freq,
    })

    # Archivo de entrada temporal con el nombre esperado:
    # frequency_*.parquet -> debe transformarse a freqPot_*.parquet/.csv
    input_path = tmp_path / "frequency_testfile.parquet"
    df_fake.to_parquet(input_path)

    # -------------------------------------------------------------------------
    # 2) Cambiar el directorio de trabajo al tmp_path
    #
    #    Esto es IMPORTANTE porque scripts/synthesis.py guarda SIEMPRE en:
    #        Path("data") / "synthetic"
    #    relativo al cwd. De esta forma todo queda encapsulado en tmp_path.
    # -------------------------------------------------------------------------
    monkeypatch.chdir(tmp_path)

    # -------------------------------------------------------------------------
    # 3) Ejecutar la síntesis con include_components=True
    # -------------------------------------------------------------------------
    run_synthesis(
        input_path=input_path,
        include_components=True,  # así también se testean columnas hygov_*
        P_set_pu=0.87,
    )

    # -------------------------------------------------------------------------
    # 4) Verificar que se creó data/synthetic y los archivos de salida
    # -------------------------------------------------------------------------
    synth_dir = Path("data") / "synthetic"
    assert synth_dir.exists() and synth_dir.is_dir(), \
        "No se creó el directorio data/synthetic"

    # Listamos los archivos generados
    out_files = list(synth_dir.iterdir())
    assert len(out_files) >= 2, \
        "Se esperaban al menos .parquet y .csv en data/synthetic"

    # Filtramos parquet y csv
    parquet_files = [p for p in out_files if p.suffix.lower() == ".parquet"]
    csv_files = [p for p in out_files if p.suffix.lower() == ".csv"]

    assert len(parquet_files) >= 1, "No se generó ningún archivo .parquet"
    assert len(csv_files) >= 1, "No se generó ningún archivo .csv"

    # Tomamos el primer parquet para inspección
    out_parquet = parquet_files[0]

    # El nombre base debe comenzar con "freqPot_"
    assert out_parquet.stem.startswith("freqPot"), \
        f"Nombre de salida inesperado: {out_parquet.name}"

    # -------------------------------------------------------------------------
    # 5) Cargar el parquet y verificar columnas
    # -------------------------------------------------------------------------
    df_out = pd.read_parquet(out_parquet)

    # Debe existir la columna principal de potencia
    assert "P_hygov_MW" in df_out.columns, \
        "La salida no contiene la columna P_hygov_MW"

    # No debe haber NaNs (para este caso sintético)
    assert not df_out["P_hygov_MW"].isna().any(), \
        "Existen NaNs en P_hygov_MW"

    # Como include_components=True, deben existir columnas hygov_*
    hygov_cols = [c for c in df_out.columns if c.startswith("hygov_")]
    assert len(hygov_cols) > 0, \
        "Se esperaba al menos una columna hygov_* cuando include_components=True"
