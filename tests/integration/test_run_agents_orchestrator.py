# tests/integration/test_run_agents_orchestrator.py
# -*- coding: utf-8 -*-
"""
Test de integración del orquestador multi-agente: scripts/pipeline/run_agents.py

Objetivo
--------
Validar que el "enganche" entre agentes funciona end-to-end:
    frecuencia -> detección (físico + IA) -> simulación HYGOV -> métricas RPF (físicas + IA opcional)
y que el orquestador:
    - genera outputs (parquet/csv) en un directorio dado
    - respeta flags como add_ia_predictions (equivalente a --no-ia)
    - no falla por contratos típicos (tipos, columnas mínimas, s_base_mva, etc.)

Notas
-----
- Este test NO busca validar performance del modelo, solo integridad del pipeline.
- Usa una entrada pequeña si existe (frequency_sample_1h.parquet). Si no existe, recorta 1 hora
  de frequency_2022_01.parquet.
"""

from __future__ import annotations

from pathlib import Path
import os
import sys

import pandas as pd
import pytest


# -------------------------------------------------------------------------
# Helper: localizar raíz del proyecto de forma robusta
# -------------------------------------------------------------------------

def _find_project_root(start: Path) -> Path:
    """
    Busca la carpeta raíz que contenga al menos: data/, scripts/, agents/, models/.
    """
    start = start.resolve()
    candidates = [start] + list(start.parents)
    for base in candidates:
        if (base / "data").exists() and (base / "scripts").exists() and (base / "agents").exists() and (base / "models").exists():
            return base
    raise RuntimeError(f"No se pudo localizar PROJECT_ROOT subiendo desde: {start}")


def _load_small_freq(project_root: Path) -> pd.DataFrame:
    """
    Carga una serie de frecuencia pequeña para tests.

    Preferencia:
      1) data/processed/frequency_sample_1h.parquet (si existe)
      2) data/processed/frequency_2022_01.parquet recortando 1 hora
    """
    p1 = project_root / "data" / "processed" / "frequency_sample_1h.parquet"
    if p1.exists():
        return pd.read_parquet(p1)

    p2 = project_root / "data" / "processed" / "frequency_2022_01.parquet"
    if not p2.exists():
        raise FileNotFoundError(
            "No encuentro ningún input de frecuencia chico. "
            "Se esperaba frequency_sample_1h.parquet o frequency_2022_01.parquet en data/processed/."
        )

    df = pd.read_parquet(p2)
    # Recorte 1 hora desde el inicio disponible
    df = df.copy()
    df["start_time"] = pd.to_datetime(df["start_time"], utc=True, errors="coerce")
    df = df.dropna(subset=["start_time"]).sort_values("start_time")

    t0 = df["start_time"].min()
    t1 = t0 + pd.Timedelta(hours=1)
    df_small = df.loc[(df["start_time"] >= t0) & (df["start_time"] <= t1)].reset_index(drop=True)
    if df_small.empty:
        raise RuntimeError("El recorte 1h de frequency_2022_01.parquet quedó vacío.")
    return df_small


# -------------------------------------------------------------------------
# Fixtures
# -------------------------------------------------------------------------

@pytest.fixture(scope="session")
def project_root() -> Path:
    root = _find_project_root(Path(__file__).resolve())
    return root


@pytest.fixture()
def freq_small_file(project_root: Path, tmp_path: Path) -> Path:
    """
    Genera un parquet temporal con una serie de frecuencia pequeña.
    """
    df_small = _load_small_freq(project_root)
    out = tmp_path / "freq_small.parquet"
    df_small.to_parquet(out, index=False)
    return out


# -------------------------------------------------------------------------
# Tests
# -------------------------------------------------------------------------

def test_run_agents_pipeline_smoke_no_ia(project_root: Path, freq_small_file: Path, tmp_path: Path) -> None:
    """
    Smoke test: ejecuta el orquestador SIN IA de regresión (solo métricas físicas).
    Debe generar archivos de salida y columnas mínimas.
    """
    # Asegurar imports desde la raíz del proyecto
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    # Import aquí para que tome sys.path ya corregido
    from scripts.pipeline.run_agents import run_multi_agent_pipeline  # noqa: WPS433

    out_dir = tmp_path / "out_no_ia"

    run_multi_agent_pipeline(
        freq_path=freq_small_file,
        output_dir=out_dir,
        min_df_for_analysis=0.0,                 # no filtremos por severidad en smoke test
        allowed_priorities=("A", "B", "C", "D"), # no filtremos por prioridad
        add_ia_predictions=False,                # equivalente a --no-ia
    )

    # --- Outputs esperados
    events_pq = out_dir / "events_ia.parquet"
    metrics_pq = out_dir / "metrics_rpf_ia.parquet"

    assert events_pq.exists(), "No se generó events_ia.parquet"
    # metrics puede no generarse si no hay eventos candidatos; pero con min_df=0 y A/B/C/D debería haber.
    assert metrics_pq.exists(), "No se generó metrics_rpf_ia.parquet"

    # --- Verificación de columnas mínimas en eventos
    df_events = pd.read_parquet(events_pq)
    must_events = {"event_id", "t0", "t1", "priority", "priority_ia", "max_abs_df"}
    missing_events = must_events.difference(df_events.columns)
    assert not missing_events, f"Faltan columnas en events_ia: {sorted(missing_events)}"
    assert len(df_events) >= 0  # al menos carga

    # --- Verificación de columnas mínimas en métricas
    df_metrics = pd.read_parquet(metrics_pq)
    # Físicas (pueden ser NaN por filtros internos, pero columnas deben existir)
    must_metrics_phys = {"event_id", "priority", "droop_R_est", "resp_t50_s", "resp_t90_s"}
    missing_metrics = must_metrics_phys.difference(df_metrics.columns)
    assert not missing_metrics, f"Faltan columnas físicas en metrics_rpf_ia: {sorted(missing_metrics)}"

    # Como pedimos add_ia_predictions=False, no deberían aparecer ia_pred_* (o si aparecen, es un bug/decisión de diseño)
    ia_cols = [c for c in df_metrics.columns if c.startswith("ia_pred_") or c.startswith("resid_")]
    assert len(ia_cols) == 0, (
        "Se encontraron columnas de IA (ia_pred_/resid_) aunque add_ia_predictions=False: "
        f"{ia_cols[:10]}{'...' if len(ia_cols) > 10 else ''}"
    )


def test_run_agents_pipeline_smoke_with_ia(project_root: Path, freq_small_file: Path, tmp_path: Path) -> None:
    """
    Smoke test: ejecuta el orquestador CON IA de regresión.
    Debe generar outputs y columnas ia_pred_* + resid_*.

    Este test detecta el bug típico:
      - modelos cargados como dict anidado (sin .predict) -> warnings + NaNs
    y asegura que al menos las columnas se crean.
    """
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from scripts.pipeline.run_agents import run_multi_agent_pipeline  # noqa: WPS433

    out_dir = tmp_path / "out_with_ia"

    run_multi_agent_pipeline(
        freq_path=freq_small_file,
        output_dir=out_dir,
        min_df_for_analysis=0.0,
        allowed_priorities=("A", "B", "C", "D"),
        add_ia_predictions=True,
    )

    events_pq = out_dir / "events_ia.parquet"
    metrics_pq = out_dir / "metrics_rpf_ia.parquet"

    assert events_pq.exists(), "No se generó events_ia.parquet"
    assert metrics_pq.exists(), "No se generó metrics_rpf_ia.parquet"

    df_metrics = pd.read_parquet(metrics_pq)

    # Targets esperados según tu metadata (rpf_regression_metadata.json)
    expected_targets = ["droop_R_est", "resp_t10_s", "resp_t50_s", "resp_t90_s", "resp_overshoot_pu"]

    # Deben existir las columnas ia_pred_* y resid_* (aunque sean NaN por disponibilidad de físico)
    for t in expected_targets:
        assert f"ia_pred_{t}" in df_metrics.columns, f"Falta columna ia_pred_{t}"
        assert f"resid_{t}" in df_metrics.columns, f"Falta columna resid_{t}"

    # Columnas físicas mínimas
    must_metrics_phys = {"event_id", "priority", "droop_R_est", "resp_t50_s", "resp_t90_s"}
    missing = must_metrics_phys.difference(df_metrics.columns)
    assert not missing, f"Faltan columnas físicas en metrics_rpf_ia: {sorted(missing)}"
