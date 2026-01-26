# test/unit/test_preprocess.py
# -*- coding: utf-8 -*-
"""
Pruebas unitarias para scripts/preprocess.py

Ejecutar con:
    pytest -q
"""

import pandas as pd
import numpy as np
from pathlib import Path

from scripts import preprocess as pp


def test_standardize_columns_basic(tmp_path):
    """Debe detectar correctamente columnas Time/Value y devolver formato estándar."""
    df = pd.DataFrame({
        "Time": pd.date_range("2022-01-01", periods=5, freq="s"),
        "Value": [49.9, 50.0, 50.1, 50.0, 49.8],
    })
    df_std = pp.standardize_columns(df)

    # Columnas estándar
    assert list(df_std.columns) == ["start_time", "frequency"]

    # Frecuencias dentro de rango razonable (no es clipping todavía, pero chequea tipo)
    assert df_std["frequency"].between(45, 55).all()

    # Debe ser datetime-like (incluye tz-aware)
    assert pd.api.types.is_datetime64_any_dtype(df_std["start_time"])

    # Y además, según la implementación actual, debe ser tz-aware UTC
    tz = df_std["start_time"].dt.tz
    assert tz is not None
    assert str(tz) == "UTC"


def test_infer_effective_fs_returns_valid_value():
    """Debe calcular correctamente la frecuencia efectiva (Hz)."""
    times = pd.date_range("2022-01-01", periods=11, freq="100ms")
    df = pd.DataFrame({
        "start_time": times,
        "frequency": np.linspace(49.9, 50.1, len(times)),
    })
    fs = pp.infer_effective_fs(df)
    # Para 100 ms, la fs esperada es 10 Hz (con pequeña tolerancia numérica)
    assert abs(fs - 10.0) < 0.5


def test_clean_signal_clips_and_smooths():
    """Debe recortar outliers y aplicar suavizado con media móvil (post-clipping)."""
    df = pd.DataFrame({
        "start_time": pd.date_range("2022-01-01", periods=5, freq="1s"),  
        "frequency": [10, 49.9, 50.1, 60, 50.0],
    })
    df_clean = pp.clean_signal(df, clip_min=45, clip_max=55, rolling_window=3)

    # Tras el clipping: [45, 49.9, 50.1, 55, 50.0]
    # Media centrada (ventana=3) en el elemento central (índice 2) usa [49.9, 50.1, 55]
    expected_center = np.mean([49.9, 50.1, 55.0])

    assert df_clean["frequency"].between(45, 55).all()
    assert np.isclose(df_clean["frequency"].iloc[2], expected_center, atol=1e-6)


def test_resample_if_needed_uniform_grid():
    """Debe remuestrear a grilla uniforme según target_fs."""
    times = pd.date_range("2022-01-01", periods=5, freq="500ms")
    df = pd.DataFrame({
        "start_time": times,
        "frequency": np.linspace(49.9, 50.1, len(times)),
    })
    df_res = pp.resample_if_needed(df, target_fs=10.0)
    fs_eff = pp.infer_effective_fs(df_res)

    # La frecuencia efectiva debe aproximar a 10 Hz
    assert abs(fs_eff - 10.0) < 0.5
    # El remuestreo debe incrementar la cantidad de puntos
    assert len(df_res) > len(df)


def test_build_processed_dataset_end_to_end(tmp_path):
    """Prueba completa: carga CSV temporal, limpia, remuestrea y guarda."""
    # Crear CSV temporal con columnas Time/Value compatibles con standardize_columns
    csv_path = tmp_path / "freq.csv"
    df_fake = pd.DataFrame({
        "Time": pd.date_range("2022-01-01", periods=20, freq="100ms"),
        "Value": 50.0 + 0.01 * np.sin(np.linspace(0, 5, 20)),
    })
    df_fake.to_csv(csv_path, index=False)

    out_parquet = tmp_path / "out.parquet"
    out_csv = tmp_path / "out.csv"

    # make_plots=False para acelerar los tests y no generar archivos extra
    df_proc = pp.build_processed_dataset(
        raw_pattern=str(csv_path),
        out_parquet=out_parquet,
        out_csv=out_csv,
        target_fs=10.0,
        make_plots=False,
    )

    # Archivos de salida deben existir
    assert out_parquet.exists()
    assert out_csv.exists()

    # Estructura básica del DataFrame procesado
    assert {"start_time", "frequency"}.issubset(df_proc.columns)
    assert len(df_proc) >= len(df_fake)
    assert df_proc["frequency"].between(45, 55).all()

    # MEMORIA para ejecutar TEST 

    # En terminal: Activar el entorno y ubicarme en la carpeta raiz TFG (cd C:\Users\cdaze\VSCodeProjects\TFG)
    # .\.venv\Scripts\Activate.ps1  # en PowerShell C:/Users/cdaze/python_envs/envTFG/Scripts/Activate.ps1
    # .venv\Scripts\activate.bat    # en CMD

    # dependencias instaladas:
    # pip install -r requirements.txt

    # Ejecutar solo test_preprocess.py
    # pytest tests/test_preprocess.py -q    # C:\Users\cdaze\VSCodeProjects\TFG> pytest -s tests/test_preprocess.py 

    # Ejecutar todos los test primarios (Pytest detecta automáticamente la carpeta tests/ y usa pytest.ini)
    # pytest -q                             # python -m pytest -q
    
    # Configurando en panel de Testing de VSCode a pytest como framework (VSCode va a detectar automáticamente los tests en tests/)
    # Lanzar test_preprocess.py o tests individuales con los botones de “play” de VSCode
