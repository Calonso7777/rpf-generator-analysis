# scripts/pipeline/run_agents.py
# -*- coding: utf-8 -*-
"""
Orquestador del sistema multi-agente de RPF
===========================================

Este script coordina de forma secuencial a los tres agentes del TFG:

1) Agente de detección de eventos (EventDetectionAgent)
   - Entrada : serie de frecuencia preprocesada (10 Hz)
   - Salida  : tabla de eventos con métricas físicas + prioridad IA

2) Agente de simulación HYGOV (SimulationAgent)
   - Entrada : misma serie de frecuencia
   - Salida  : potencia mecánica sintética P_m_MW sobre toda la serie

3) Agente de métricas RPF (RpfMetricsAgent)
   - Entrada : df_freq, df_events, df_power (real o sintética)
   - Salida  : tabla de eventos enriquecida con:
       * métricas RPF físicas (droop_R_est, resp_t90_s, overshoot, ...)
       * features avanzadas IA
       * predicciones IA de las métricas: ia_pred_<target>
       * residuales físico - IA: resid_<target>

Mejora añadida (sin romper el pipeline):
---------------------------------------
Se incorpora una sección "Resumen automático de evaluación RPF" que:
- Resume distribución de clases en detección (priority vs priority_ia).
- Construye una matriz de confusión simple (priority vs priority_ia).
- Resume métricas físicas RPF (global y por prioridad).
- Resume errores IA vs físico (MAE/MedAE) global y por prioridad física y por prioridad IA.
- Guarda estos resúmenes como CSV bajo <output-dir>/summary/.

El objetivo es que, además de guardar parquet/csv, el orquestador “exponga”
resultados cuantitativos reproducibles, alineados con el objetivo general del TFG.

Uso típico desde la raíz del proyecto:

    python -m scripts.pipeline.run_agents \
        --freq-path data/processed/frequency_2022_01.parquet \
        --output-dir data/results/agents \
        --min-df 0.15 \
        --priorities A,B,C

Resultados (mínimos) guardados en:
    <output-dir>/events_ia.parquet
    <output-dir>/events_ia.csv
    <output-dir>/metrics_rpf_ia.parquet
    <output-dir>/metrics_rpf_ia.csv

Resúmenes guardados en:
    <output-dir>/summary/*.csv
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Dict, Any

import numpy as np
import pandas as pd

# -------------------------------------------------------------------------
# Localización robusta de la raíz del proyecto (TFG)
# -------------------------------------------------------------------------

HERE = Path(__file__).resolve()
# Estructura esperada:
#   TFG/
#     ├── agents/
#     ├── scripts/
#     ├── data/
#     └── models/
PROJECT_ROOT = HERE.parents[2]  # .../TFG
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

# (Opcional pero cómodo): fijamos cwd en la raíz del proyecto
os.chdir(PROJECT_ROOT)

from agents.detection_agent import EventDetectionAgent  # noqa: E402
from agents.simulation_agent import SimulationAgent     # noqa: E402
from agents.metrics_agent import RpfMetricsAgent, MetricsAgentConfig  # noqa: E402

# se agregaron los comentarios anteriores para ignorar warning por imports no al inicio

# -------------------------------------------------------------------------
# Utilidades auxiliares (I/O + parsing)
# -------------------------------------------------------------------------

def _load_frequency(path: Path) -> pd.DataFrame:
    """
    Carga una serie de frecuencia preprocesada desde .parquet o .csv.

    Se espera que tenga al menos las columnas:
        - 'start_time'
        - 'frequency'
    """
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de frecuencia: {path}")

    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Formato no soportado para freq-path: {path.suffix}")

    # Normalizamos tipos mínimos
    if "start_time" not in df.columns or "frequency" not in df.columns:
        raise ValueError("El archivo de frecuencia debe contener columnas 'start_time' y 'frequency'.")

    df = df.copy()
    df["start_time"] = pd.to_datetime(df["start_time"], utc=True, errors="coerce")
    df["frequency"] = pd.to_numeric(df["frequency"], errors="coerce")
    df = df.dropna(subset=["start_time", "frequency"]).sort_values("start_time")

    return df


def _parse_priorities(priorities_str: str) -> List[str]:
    """
    Convierte una cadena tipo 'A,B,C' en ['A','B','C'].
    """
    parts = [p.strip() for p in priorities_str.split(",")]
    return [p for p in parts if p]  # elimina vacíos


def _resolve_path_maybe_relative(p: str) -> Path:
    """
    Resuelve un path.
    - Si p es absoluto, lo devuelve como Path(p).
    - Si p es relativo, lo resuelve respecto de PROJECT_ROOT.
    """
    return Path(p) if os.path.isabs(p) else (PROJECT_ROOT / p).resolve()


# -------------------------------------------------------------------------
# Utilidades de resumen (prints + CSVs)
# -------------------------------------------------------------------------

def _safe_value_counts(s: pd.Series) -> pd.Series:
    """value_counts defensivo que tolera Series vacías."""
    if s is None or len(s) == 0:
        return pd.Series(dtype=int)
    return s.value_counts(dropna=False)


def _ensure_summary_dir(output_dir: Path) -> Path:
    """Crea (si no existe) el directorio output_dir/summary y lo devuelve."""
    summary_dir = output_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    return summary_dir


def _describe_numeric(
    df: pd.DataFrame,
    cols: List[str],
    group_col: Optional[str] = None
) -> pd.DataFrame:
    """
    Describe columnas numéricas con stats útiles.
    Si group_col se provee, devuelve stats por grupo.
    """
    cols = [c for c in cols if c in df.columns]
    if not cols:
        return pd.DataFrame()

    work = df.copy()
    for c in cols:
        work[c] = pd.to_numeric(work[c], errors="coerce")

    def _one_block(block: pd.DataFrame) -> pd.DataFrame:
        out: List[Dict[str, Any]] = []
        for c in cols:
            x = block[c].dropna().values
            if x.size == 0:
                out.append({
                    "metric": c,
                    "n_valid": 0,
                    "mean": np.nan,
                    "std": np.nan,
                    "p10": np.nan,
                    "p50": np.nan,
                    "p90": np.nan,
                    "min": np.nan,
                    "max": np.nan,
                })
            else:
                out.append({
                    "metric": c,
                    "n_valid": int(x.size),
                    "mean": float(np.mean(x)),
                    "std": float(np.std(x, ddof=1)) if x.size > 1 else 0.0,
                    "p10": float(np.quantile(x, 0.10)),
                    "p50": float(np.quantile(x, 0.50)),
                    "p90": float(np.quantile(x, 0.90)),
                    "min": float(np.min(x)),
                    "max": float(np.max(x)),
                })
        return pd.DataFrame(out)

    # Sin agrupación
    if group_col is None or group_col not in work.columns:
        return _one_block(work)

    # Con agrupación
    blocks = []
    for g, block in work.groupby(group_col, dropna=False):
        d = _one_block(block)
        d.insert(0, group_col, g)
        blocks.append(d)

    return pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame()


def _mae_table(
    df: pd.DataFrame,
    targets: List[str],
    group_col: Optional[str] = None
) -> pd.DataFrame:
    """
    Construye tabla de MAE y MedAE entre físico e IA usando:
      - resid_<target> si existe, o
      - (target - ia_pred_<target>) si están ambas columnas.

    Si group_col se provee, devuelve resultados por grupo.
    """
    rows: List[Dict[str, Any]] = []

    for t in targets:
        col_pred = f"ia_pred_{t}"
        col_resid = f"resid_{t}"

        # Construcción robusta del residual
        if col_resid in df.columns:
            resid = pd.to_numeric(df[col_resid], errors="coerce")
        elif (t in df.columns) and (col_pred in df.columns):
            resid = pd.to_numeric(df[t], errors="coerce") - pd.to_numeric(df[col_pred], errors="coerce")
        else:
            # No evaluable
            continue

        if group_col is None or group_col not in df.columns:
            vals = resid.dropna().abs().values
            rows.append({
                "group": "ALL",
                "target": t,
                "n_valid": int(vals.size),
                "MAE": float(np.mean(vals)) if vals.size else np.nan,
                "MedAE": float(np.median(vals)) if vals.size else np.nan,
            })
        else:
            for g, block in df.groupby(group_col, dropna=False):
                if col_resid in block.columns:
                    r = pd.to_numeric(block[col_resid], errors="coerce")
                elif (t in block.columns) and (col_pred in block.columns):
                    r = pd.to_numeric(block[t], errors="coerce") - pd.to_numeric(block[col_pred], errors="coerce")
                else:
                    r = pd.Series([np.nan] * len(block))

                vals = r.dropna().abs().values
                rows.append({
                    "group": g,
                    "target": t,
                    "n_valid": int(vals.size),
                    "MAE": float(np.mean(vals)) if vals.size else np.nan,
                    "MedAE": float(np.median(vals)) if vals.size else np.nan,
                })

    return pd.DataFrame(rows)


def _print_header(title: str) -> None:
    bar = "=" * 60
    print("\n" + bar)
    print(title)
    print(bar)


def _run_rpf_auto_summary(
    *,
    df_events_ia: pd.DataFrame,
    df_metrics: pd.DataFrame,
    output_dir: Path,
    priorities: List[str],
    min_df: float,
) -> None:
    """
    Resumen automático del pipeline RPF (detección + métricas).
    Guarda CSVs en output_dir/summary y muestra un resumen por consola.

    Diseñado para:
    - aportar resultados inmediatos al ejecutar el orquestador,
    - mantener trazabilidad (CSV “auditables”),
    - discriminar por clase (priority y priority_ia) cuando existan.
    """
    summary_dir = _ensure_summary_dir(output_dir)

    # ---------------------------------------------------------------------
    # A) Detección: distribución de clases + matriz de confusión + agreement
    # ---------------------------------------------------------------------
    _print_header("RESUMEN AUTOMÁTICO - DETECCIÓN (FÍSICO vs IA)")

    dist_rows: List[Dict[str, Any]] = []

    # Distribuciones (conteos y %)
    for col in ["priority", "priority_ia"]:
        if col in df_events_ia.columns:
            vc = _safe_value_counts(df_events_ia[col].fillna("NaN"))
            total = int(vc.sum())
            for cls, n in vc.items():
                dist_rows.append({
                    "source": col,
                    "class": str(cls),
                    "count": int(n),
                    "pct": float(n) / total if total else np.nan,
                })

    dist_df = pd.DataFrame(dist_rows)
    if not dist_df.empty:
        print("\nDistribución de clases (conteos):")
        print(dist_df.pivot_table(index="class", columns="source", values="count", aggfunc="sum").fillna(0).astype(int))

        dist_df.to_csv(summary_dir / "detection_class_distributions.csv", index=False)

    # Matriz de confusión simple (conteos)
    conf_df = None
    if ("priority" in df_events_ia.columns) and ("priority_ia" in df_events_ia.columns):
        conf_df = pd.crosstab(
            df_events_ia["priority"].fillna("NaN"),
            df_events_ia["priority_ia"].fillna("NaN"),
            rownames=["priority_fisica"],
            colnames=["priority_ia"],
            dropna=False,
        )
        print("\nMatriz de confusión (conteos) priority vs priority_ia:")
        print(conf_df)
        conf_df.to_csv(summary_dir / "detection_confusion_priority_vs_ia.csv")

        # Tasa de acuerdo / Agreement rate (exact match)
        agree_mask = df_events_ia["priority"].astype(str) == df_events_ia["priority_ia"].astype(str)
        agreement_rate = float(agree_mask.mean()) if len(agree_mask) else np.nan
        agree_df = pd.DataFrame([{
            "n_events": int(len(df_events_ia)),
            "agreement_rate": agreement_rate,
        }])
        print(f"\nTasa de acuerdo / Agreement rate (priority == priority_ia): {agreement_rate:.3f}")
        agree_df.to_csv(summary_dir / "detection_agreement_rate.csv", index=False)

    # ---------------------------------------------------------------------
    # B) KPI operativos de pipeline
    # ---------------------------------------------------------------------
    _print_header("KPIs OPERATIVOS DEL PIPELINE (DETECCIÓN + RPF)")

    n_events_total = int(len(df_events_ia))
    n_events_considered = np.nan
    if "priority" in df_events_ia.columns:
        n_events_considered = int(df_events_ia["priority"].isin(priorities).sum())

    print(f"Eventos detectados totales                     : {n_events_total}")
    if not (isinstance(n_events_considered, float) and np.isnan(n_events_considered)):
        print(f"Eventos en prioridades consideradas {priorities}: {n_events_considered}")

    print(f"Eventos métricas (df_metrics)                  : {int(len(df_metrics))}")
    print(f"Umbral |max_abs_df| usado                      : {float(min_df)}")

    kpi = {
        "n_events_total_detected": n_events_total,
        "n_events_considered_priorities": n_events_considered,
        "n_events_metrics_output": int(len(df_metrics)),
        "min_df_threshold": float(min_df),
    }
    pd.DataFrame([kpi]).to_csv(summary_dir / "pipeline_kpis.csv", index=False)

    # ---------------------------------------------------------------------
    # C) Métricas físicas: resumen global y por clase
    # ---------------------------------------------------------------------
    _print_header("RESUMEN AUTOMÁTICO - MÉTRICAS FÍSICAS RPF (GLOBAL + POR PRIORIDAD)")

    physical_targets = ["droop_R_est", "resp_t10_s", "resp_t50_s", "resp_t90_s", "resp_overshoot_pu"]

    # Global
    desc_phys_global = _describe_numeric(df_metrics, physical_targets, group_col=None)
    if desc_phys_global.empty:
        print("[WARN] No hay métricas físicas disponibles para resumir (global).")
    else:
        show_cols = [c for c in ["metric", "n_valid", "mean", "std", "p10", "p50", "p90", "min", "max"] if c in desc_phys_global.columns]
        print("\nResumen global:")
        print(desc_phys_global[show_cols].to_string(index=False))
        desc_phys_global.to_csv(summary_dir / "rpf_physical_metrics_global.csv", index=False)

    # Por prioridad física
    if "priority" in df_metrics.columns:
        desc_phys_by_prio = _describe_numeric(df_metrics, physical_targets, group_col="priority")
        if not desc_phys_by_prio.empty:
            show_cols = [c for c in ["priority", "metric", "n_valid", "mean", "std", "p10", "p50", "p90"] if c in desc_phys_by_prio.columns]
            print("\nResumen por prioridad física (priority):")
            print(desc_phys_by_prio[show_cols].to_string(index=False))
            desc_phys_by_prio.to_csv(summary_dir / "rpf_physical_metrics_by_priority.csv", index=False)

    # Por prioridad IA (si está preservada en df_metrics)
    if "priority_ia" in df_metrics.columns:
        desc_phys_by_prio_ia = _describe_numeric(df_metrics, physical_targets, group_col="priority_ia")
        if not desc_phys_by_prio_ia.empty:
            show_cols = [c for c in ["priority_ia", "metric", "n_valid", "mean", "std", "p10", "p50", "p90"] if c in desc_phys_by_prio_ia.columns]
            print("\nResumen por prioridad IA (priority_ia):")
            print(desc_phys_by_prio_ia[show_cols].to_string(index=False))
            desc_phys_by_prio_ia.to_csv(summary_dir / "rpf_physical_metrics_by_priority_ia.csv", index=False)

    # ---------------------------------------------------------------------
    # D) IA vs físico: MAE/MedAE global y por clase
    # ---------------------------------------------------------------------
    _print_header("RESUMEN AUTOMÁTICO - IA vs FÍSICO (MAE/MedAE)")

    ia_targets = ["droop_R_est", "resp_t10_s", "resp_t50_s", "resp_t90_s", "resp_overshoot_pu"]

    # Global
    mae_global = _mae_table(df_metrics, ia_targets, group_col=None)
    if mae_global.empty:
        print("[WARN] No se pudo calcular MAE/MedAE: faltan resid_* o (target + ia_pred_target).")
    else:
        print("\nErrores globales (ALL):")
        print(mae_global[["target", "n_valid", "MAE", "MedAE"]].to_string(index=False))
        mae_global.to_csv(summary_dir / "rpf_ia_errors_global.csv", index=False)

    # Por prioridad física
    if "priority" in df_metrics.columns:
        mae_by_prio = _mae_table(df_metrics, ia_targets, group_col="priority")
        if not mae_by_prio.empty:
            print("\nErrores por prioridad física (priority):")
            print(mae_by_prio[["group", "target", "n_valid", "MAE", "MedAE"]].to_string(index=False))
            mae_by_prio.to_csv(summary_dir / "rpf_ia_errors_by_priority.csv", index=False)

    # Por prioridad IA
    if "priority_ia" in df_metrics.columns:
        mae_by_prio_ia = _mae_table(df_metrics, ia_targets, group_col="priority_ia")
        if not mae_by_prio_ia.empty:
            print("\nErrores por prioridad IA (priority_ia):")
            print(mae_by_prio_ia[["group", "target", "n_valid", "MAE", "MedAE"]].to_string(index=False))
            mae_by_prio_ia.to_csv(summary_dir / "rpf_ia_errors_by_priority_ia.csv", index=False)

    print(f"\n[OK] Resúmenes guardados en: {summary_dir}")


# -------------------------------------------------------------------------
# Pipeline principal
# -------------------------------------------------------------------------

def run_multi_agent_pipeline(
    freq_path: Path,
    output_dir: Path,
    *,
    min_df_for_analysis: float = 0.15,
    allowed_priorities: Iterable[str] = ("A", "B", "C"),
    add_ia_predictions: bool = True,
) -> None:
    """
    Ejecuta la cadena completa de agentes sobre un archivo de frecuencia.

    Pasos:
    ------
    1) Carga df_freq desde freq_path.
    2) EventDetectionAgent:
        df_events = det_agent.detect_from_df(df_freq)
    3) SimulationAgent:
        df_power = sim_agent.simulate_global(df_freq)
    4) RpfMetricsAgent:
        df_metrics = metrics_agent.analyze_events(
                         df_freq=df_freq,
                         df_events=df_events_filtrados,
                         df_power=df_power,
                         s_base_mva=...,
                         ...
                     )
    5) Guarda:
        - events_ia.parquet / .csv
        - metrics_rpf_ia.parquet / .csv
        - summary/*.csv (resumen automático)
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=====================================================")
    print("  ORQUESTADOR MULTI-AGENTE RPF - TFG")
    print("=====================================================")
    print(f"[INFO] Project root : {PROJECT_ROOT}")
    print(f"[INFO] Freq. input  : {freq_path}")
    print(f"[INFO] Output dir   : {output_dir}")
    print("-----------------------------------------------------")

    # -----------------------------------------------------
    # 1) Cargar frecuencia preprocesada
    # -----------------------------------------------------
    print("[1/4] Cargando serie de frecuencia...")
    df_freq = _load_frequency(freq_path)
    print(
        f"[OK] df_freq: {df_freq.shape}, "
        f"{df_freq['start_time'].min()} -> {df_freq['start_time'].max()}"
    )

    # -----------------------------------------------------
    # 2) Detección de eventos (EventDetectionAgent)
    # -----------------------------------------------------
    print("\n[2/4] Ejecutando agente de detección (físico + IA)...")
    det_agent = EventDetectionAgent()  # usa models/ por defecto (root/models)

    df_events = det_agent.detect_from_df(df_freq)

    print(f"[OK] Eventos detectados: {len(df_events)}")
    if "priority" in df_events.columns:
        print("    Distribución priority (física):")
        print(df_events["priority"].value_counts(dropna=False))
    if "priority_ia" in df_events.columns:
        print("    Distribución priority_ia (modelo IA):")
        print(df_events["priority_ia"].value_counts(dropna=False))

    # Guardamos tabla de eventos con IA de clasificación
    events_out_parquet = output_dir / "events_ia.parquet"
    df_events.to_parquet(events_out_parquet, index=False)
    print(f"[OK] Tabla de eventos (IA clasificación) guardada en: {events_out_parquet}")

    events_out_csv = output_dir / "events_ia.csv"
    df_events.to_csv(events_out_csv, index=False)
    print(f"[OK] Tabla de eventos (IA clasificación) guardada en: {events_out_csv}")

    # -----------------------------------------------------
    # 3) Simulación HYGOV global (SimulationAgent)
    # -----------------------------------------------------
    print("\n[3/4] Ejecutando agente de simulación HYGOV sobre toda la serie...")
    sim_agent = SimulationAgent()  # usa parámetros ppleufu por defecto
    df_power = sim_agent.simulate_global(df_freq, include_components=False)

    # Guardar potencia HYGOV simulada (para que la webapp la pueda cargar)
    df_power_out = df_power.copy()
    df_power_out = df_power_out.reset_index()

    # si la simulacion devolvio start_time como indice, esto lo convierte en columna
    if "start_time" not in df_power_out.columns:
        df_power_out.rename(columns={"index": "start_time"}, inplace=True)

    # bandera para la webapp (origen de la potencia)
    df_power_out["power_source"] = "hygov"   # <- clave: "hygov" | "real"     

    power_out_parquet = output_dir / "power_hygov.parquet"
    df_power_out.to_parquet(power_out_parquet, index=False)

    power_out_csv = output_dir / "power_hygov.csv"
    df_power_out.to_csv(power_out_csv, index=False)


    print(f"[OK] df_power (simulado): {df_power.shape}")
    print("    Columnas:", list(df_power.columns))

    # -----------------------------------------------------
    # 4) Cálculo de métricas RPF (físicas + IA de regresión)
    # -----------------------------------------------------
    print("\n[4/4] Ejecutando agente de métricas RPF (físicas + IA)...")

    # Configuración: modelos IA desde PROJECT_ROOT / models
    metrics_config = MetricsAgentConfig(
        models_dir=PROJECT_ROOT / "models",
        use_hygov_if_no_power=False,  # ya le pasamos df_power explícitamente
    )
    metrics_agent = RpfMetricsAgent(config=metrics_config)

    # Filtramos eventos según prioridad y severidad para análisis RPF físico
    allowed_priorities_list = list(allowed_priorities)
    print(f"[INFO] Prioridades consideradas para RPF física: {allowed_priorities_list}")
    print(f"[INFO] Umbral mínimo |max_abs_df|: {min_df_for_analysis} Hz")

    # Nota:
    # - filtramos por prioridad física (priority) porque es el criterio operativo explicable.
    # - priority_ia se conserva para análisis comparativo / auditoría.
    mask_prio = df_events["priority"].isin(allowed_priorities_list)
    mask_sev = df_events["max_abs_df"].abs() >= float(min_df_for_analysis)
    df_events_rpf = df_events.loc[mask_prio & mask_sev].copy()

    print(f"[INFO] Eventos candidatos a análisis RPF: {len(df_events_rpf)}")

    if df_events_rpf.empty:
        print(
            "[WARN] No hay eventos que cumplan priority + severidad. "
            "No se generará metrics_rpf_ia.parquet."
        )
        return

    # Ejecutamos el agente de métricas:
    # - Pasamos s_base_mva explícito (requerido al usar df_power).
    df_metrics = metrics_agent.analyze_events(
        df_freq=df_freq,
        df_events=df_events_rpf,
        df_power=df_power,                      # potencia HYGOV
        s_base_mva=sim_agent.s_base_mva,        # potencia base necesaria para normalizar
        allowed_priorities=allowed_priorities_list,
        min_df_for_analysis=min_df_for_analysis,
        add_ia_predictions=add_ia_predictions,
    )

    print(f"[OK] df_metrics: {df_metrics.shape}")

    # Guardamos métricas
    metrics_out_parquet = output_dir / "metrics_rpf_ia.parquet"
    df_metrics.to_parquet(metrics_out_parquet, index=False)
    print(f"[OK] Tabla de métricas RPF (físicas + IA) guardada en: {metrics_out_parquet}")

    metrics_out_csv = output_dir / "metrics_rpf_ia.csv"
    df_metrics.to_csv(metrics_out_csv, index=False)
    print(f"[OK] Tabla de métricas RPF (físicas + IA) guardada en: {metrics_out_csv}")

    # -----------------------------------------------------
    # 5) Resumen automático de evaluación RPF (global + por clase)
    # -----------------------------------------------------
    # Importante:
    # - No “rompe” el pipeline: sólo lee df_events/df_metrics y escribe CSVs.
    # - Aporta resultados operativos al ejecutar el orquestador.
    _run_rpf_auto_summary(
        df_events_ia=df_events,
        df_metrics=df_metrics,
        output_dir=output_dir,
        priorities=allowed_priorities_list,
        min_df=float(min_df_for_analysis),
    )

    print("\n=====================================================")
    print("  Pipeline multi-agente completado correctamente.")
    print("=====================================================")


# -------------------------------------------------------------------------
# Entrada CLI
# -------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Orquestador del sistema multi-agente de RPF (detección + simulación + métricas IA)."
    )

    parser.add_argument(
        "--freq-path",
        type=str,
        required=True,
        help="Ruta al archivo de frecuencia preprocesada (.parquet o .csv) con ['start_time','frequency'].",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/results/agents",
        help="Directorio donde se guardarán los resultados (parquet/csv + summary).",
    )
    parser.add_argument(
        "--min-df",
        type=float,
        default=0.15,
        help="Umbral mínimo de |max_abs_df| (Hz) para considerar un evento apto para análisis RPF.",
    )
    parser.add_argument(
        "--priorities",
        type=str,
        default="A,B,C",
        help="Lista separada por comas de prioridades físicas a considerar, p.ej. 'A,B,C' o 'B,C'.",
    )
    parser.add_argument(
        "--no-ia",
        action="store_true",
        help="Si se activa, NO se aplican los modelos de regresión IA (solo métricas físicas).",
    )

    return parser


def main(argv: Optional[List[str]] = None) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    freq_path = _resolve_path_maybe_relative(args.freq_path)
    output_dir = _resolve_path_maybe_relative(args.output_dir)

    allowed_priorities = _parse_priorities(args.priorities)

    run_multi_agent_pipeline(
        freq_path=freq_path,
        output_dir=output_dir,
        min_df_for_analysis=float(args.min_df),
        allowed_priorities=allowed_priorities,
        add_ia_predictions=not args.no_ia,
    )


if __name__ == "__main__":
    main()

# Ejemplo:


# python -m scripts.pipeline.run_agents --freq-path data/processed/frequency_2022_01.parquet --output-dir data/results/agents --min-df 0.15 --priorities A,B,C
