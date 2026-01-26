# test/unit/test_hygov_model.py
# # -*- coding: utf-8 -*-
"""
Pruebas unitarias para scripts/hygov_model.py

Este módulo:
- Verifica que el modelo se carga correctamente.
- Testea que un barrido corto de frecuencia genera P_m coherente.
- Asegura que no se generen NaNs ni errores numéricos.
"""

import numpy as np
import pandas as pd

from scripts.hygov_model import (
    default_ppleufu_params,
    simulate_from_frequency_df,
)


def test_hygov_short_simulation():
    """
    Crea un evento artificial breve (50 -> 49.9 Hz), ejecuta el modelo
    y verifica que la potencia mecánica sea razonable y sin NaNs.
    """

    # --- Generamos una señal artificial de frecuencia ---
    fs = 10.0
    dt = 1.0 / fs
    t = np.arange(0, 10, dt)

    freq = np.full_like(t, 50.0)
    freq[t >= 4.0] = 49.9  # pequeño escalón

    time_index = pd.date_range(
        "2022-01-01 00:00:00",
        periods=len(t),
        freq=f"{int(dt*1000)}ms",
        tz="UTC",
    )

    df_in = pd.DataFrame({
        "start_time": time_index,
        "frequency": freq,
    })

    # --- Cargamos parámetros y corremos simulación ---
    params = default_ppleufu_params()
    df_out = simulate_from_frequency_df(df_in, params, P_set_pu=0.87)

    # --- Tests de consistencia ---

    # 1) P_m debe existir
    assert "P_m_MW" in df_out.columns, "La salida debe contener P_m_MW"

    # 2) No deben existir NaNs
    assert not df_out["P_m_MW"].isna().any(), "Existen NaNs en P_m_MW"

    # 3) Potencia debe fluctuar alrededor de ~87 MW ± algo pequeño
    P = df_out["P_m_MW"].to_numpy()
    assert P.min() > 50.0, "Potencia demasiado baja para prueba"
    assert P.max() < 120.0, "Potencia excesiva para prueba"

    # 4) La potencia debe reaccionar al escalón de frecuencia
    assert abs(P[0] - P[-1]) > 0.1, "El modelo no reaccionó al evento artificial"


def test_hygov_parameters_are_numeric():
    """
    Revisa que todos los parámetros del modelo tengan valores numéricos razonables.
    """

    params = default_ppleufu_params()

    # Verificamos unos cuantos parámetros clave
    assert params.R > 0, "Estatismo debe ser positivo"
    assert params.Kp >= 0, "Kp >= 0"
    assert params.Tw > 0, "Tw debe ser positivo"
    assert params.Kt > 0, "Kt debe ser positivo"
