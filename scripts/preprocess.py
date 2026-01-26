# scripts/preprocess.py
# -*- coding: utf-8 -*-
"""
Módulo de preprocesamiento para series de frecuencia (10 Hz).
- Estandariza columnas heterogéneas a ['start_time','frequency']
- Limpia outliers y suaviza
- Remuestrea a una grilla exacta (10 Hz por defecto)
- Genera reportes básicos (fs efectiva, gaps)
- Guarda salidas en Parquet/CSV
"""

from __future__ import annotations
from pathlib import Path
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# -------------------------------------------------------------------------
# Utilidades de preprocesado
# -------------------------------------------------------------------------

def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Estandariza columnas (p.ej., ['Time','Value']) a ['start_time','frequency'].
    - Convierte 'start_time' a datetime con tz UTC.
    - Convierte 'frequency' a float.
    - Ordena y elimina duplicados por timestamp.
    """
    cols_lower = {c.lower(): c for c in df.columns}
    time_col = None
    value_col = None

    # Detectar columna de tiempo (case-insensitive)
    for cand in ["time", "timestamp", "start_time", "date"]:
        if cand in cols_lower:
            time_col = cols_lower[cand]
            break

    # Detectar columna de valor (frecuencia)
    for cand in ["value", "frequency", "freq", "f_hz"]:
        if cand in cols_lower:
            value_col = cols_lower[cand]
            break

    if time_col is None or value_col is None:
        raise ValueError(f"No se hallaron columnas de tiempo/valor en {df.columns.tolist()}")

    # Renombrar a formato estándar
    out = df[[time_col, value_col]].copy()
    out.columns = ["start_time", "frequency"]

    # Conversión robusta: tz-aware UTC + numérico
    out["start_time"] = pd.to_datetime(out["start_time"], utc=True, errors="coerce")
    out["frequency"] = pd.to_numeric(out["frequency"], errors="coerce")

    # Limpiar NaN y duplicados de tiempo
    out = out.dropna(subset=["start_time", "frequency"])
    out = out.sort_values("start_time").drop_duplicates(subset=["start_time"]).reset_index(drop=True)
    return out


def load_all_raw(pattern: str) -> pd.DataFrame:
    """
    Carga todos los CSV que matcheen 'pattern', estandariza y concatena.
    Devuelve DataFrame con ['start_time','frequency'] ordenado y sin duplicados.
    """
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"[WARN] No se encontraron archivos con el patrón: {pattern}")
        return pd.DataFrame(columns=["start_time", "frequency"])

    frames: list[pd.DataFrame] = []
    for f in files:
        try:
            df = pd.read_csv(f)
            df = standardize_columns(df)
            frames.append(df)
            print(f"[OK] Cargado: {Path(f).name} -> {len(df):,} filas")
        except Exception as e:
            # Ante problemas de formato en un archivo, se omite con log
            print(f"[ERROR] Omitiendo {f}: {e}")

    if not frames:
        return pd.DataFrame(columns=["start_time", "frequency"])

    full = pd.concat(frames, ignore_index=True)
    full = full.sort_values("start_time").drop_duplicates(subset=["start_time"]).reset_index(drop=True)
    return full


def infer_effective_fs(df: pd.DataFrame) -> float:
    """
    Infere la frecuencia de muestreo efectiva [Hz] usando la mediana de los pasos temporales.
    """
    if len(df) < 2:
        return float("nan")
    dt = df["start_time"].diff().dt.total_seconds().dropna()
    med_dt = dt.median()
    if med_dt is None or med_dt <= 0:
        return float("nan")
    return 1.0 / med_dt


def basic_gap_report(df: pd.DataFrame, gap_threshold_s: float = 0.5) -> pd.DataFrame:
    """
    Reporta gaps (huecos) mayores a 'gap_threshold_s' (en segundos).
    Devuelve DataFrame con columnas: ['start_time','gap_seconds'] para el punto *posterior* al gap.
    """
    dt = df["start_time"].diff().dt.total_seconds().fillna(0)
    mask = dt > gap_threshold_s
    gaps = df.loc[mask, ["start_time"]].copy()
    gaps["gap_seconds"] = dt[mask].values
    return gaps


def clean_signal(df: pd.DataFrame,
                 clip_min: float = 45.0,
                 clip_max: float = 55.0,
                 rolling_window: int = 5) -> pd.DataFrame:
    """
    Limpieza ligera:
    - Recorta outliers a [clip_min, clip_max] Hz
    - Suaviza con media móvil centrada (ventana 'rolling_window')
    """
    out = df.copy()
    # Clipping de frecuencia a rango razonable de operación
    out["frequency"] = out["frequency"].clip(lower=clip_min, upper=clip_max)
    # Suavizado opcional
    if rolling_window and rolling_window > 1:
        out["frequency"] = out["frequency"].rolling(
            rolling_window,
            center=True,
            min_periods=1
        ).mean()
    return out


def resample_if_needed(df: pd.DataFrame, target_fs: float = 10.0) -> pd.DataFrame:
    """
    Remuestrea a una grilla uniforme con paso 1/target_fs s usando interpolación temporal.
    Mantiene columna 'start_time' (tz-aware) y 'frequency' (float).
    """
    if df.empty:
        return df

    df = df.set_index("start_time")
    # Eliminar timestamps duplicados y asegurar orden
    df = df[~df.index.duplicated(keep="first")].sort_index()

    start, end = df.index.min(), df.index.max()
    if pd.isna(start) or pd.isna(end) or start == end:
        # No tiene sentido remuestrear un único punto o datos degenerados
        return df.reset_index()

    dt = pd.to_timedelta(1 / target_fs, unit="s")
    idx = pd.date_range(start=start, end=end, freq=dt)
    out = df.reindex(idx)
    # Interpolación en el tiempo (respeta el índice datetime)
    out["frequency"] = out["frequency"].interpolate(method="time", limit_direction="both")
    out = out.reset_index().rename(columns={"index": "start_time"})
    return out


# -------------------------------------------------------------------------
# Visualizaciones rápidas
# -------------------------------------------------------------------------

def plot_overview(
    df: pd.DataFrame,
    title: str,
    save_path: Path | None = None,
    show: bool = True,
) -> None:
    """
    Grafica frecuencia vs tiempo (línea) con línea de 50 Hz de referencia.

    Parámetros
    ----------
    df : DataFrame
        Debe contener columnas 'start_time' (datetime) y 'frequency' (float).
    title : str
        Título del gráfico.
    save_path : Path | None
        Si se proporciona, guarda la figura en esa ruta (PNG).
    show : bool
        - True  -> muestra la figura (útil en notebooks).
        - False -> NO la muestra (útil en scripts batch).
    """
    if df.empty:
        print("[WARN] DataFrame vacío; se omite gráfico de overview.")
        return

    FREQ_NOMINAL = 50.0

    plt.figure(figsize=(14, 4))
    plt.plot(df["start_time"], df["frequency"], linewidth=0.8)
    plt.axhline(FREQ_NOMINAL, linestyle="--", alpha=0.6, color="gray")
    plt.title(title)
    plt.xlabel("Time (UTC)")
    plt.ylabel("Frequency (Hz)")
    plt.grid(True, alpha=0.3)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()


def plot_histogram(
    df: pd.DataFrame,
    title: str,
    bins: int = 120,
    save_path: Path | None = None,
    show: bool = True,
) -> None:
    """
    Grafica histograma de la frecuencia.

    Parámetros
    ----------
    df : DataFrame
        Debe contener columna 'frequency'.
    title : str
        Título del gráfico.
    bins : int
        Número de bins del histograma.
    save_path : Path | None
        Si se proporciona, guarda la figura en esa ruta (PNG).
    show : bool
        - True  -> muestra la figura (útil en notebooks).
        - False -> NO la muestra (útil en scripts batch).
    """
    if df.empty:
        print("[WARN] DataFrame vacío; se omite histograma.")
        return

    plt.figure(figsize=(6, 4))
    plt.hist(df["frequency"].values, bins=bins)
    plt.title(title)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Count")
    plt.grid(True, alpha=0.3)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()


# -------------------------------------------------------------------------
# Orquestador de preprocesado
# -------------------------------------------------------------------------

def build_processed_dataset(
    raw_pattern: str,
    out_parquet: str | Path,
    out_csv: str | Path,
    target_fs: float = 10.0,
    make_plots: bool = True,              # por defecto SÍ guarda gráficos
    figs_dir: str | Path = "data/processed/figs",
    label: str | None = None,             # etiqueta para títulos de gráficos
) -> pd.DataFrame:
    """
    Carga CSVs crudos (pattern), limpia, remuestrea a target_fs, guarda Parquet/CSV
    y (opcional) gráficos rápidos (guardados en PNG, sin mostrarlos).
    Devuelve el DataFrame procesado.

    Parámetros:
    - raw_pattern: patrón glob, p.ej. 'data/raw/*.csv'
    - out_parquet / out_csv: rutas de salida
    - target_fs: frecuencia objetivo (10 Hz por defecto)
    - make_plots: si True, guarda gráficos overview + histograma (raw/procesado) en figs_dir
                  (NO los muestra en pantalla).
    - figs_dir: carpeta donde guardar los PNG
    - label: texto para identificar el dataset en los títulos (p.ej. '2022-01' o 'frequency_2022_01')

    Retorno: DataFrame con columnas ['start_time','frequency'] a target_fs.
    """
    figs_dir = Path(figs_dir)

    # 1) Carga
    df_raw = load_all_raw(raw_pattern)
    print(f"Filas totales (raw): {len(df_raw):,}")
    if df_raw.empty:
        raise RuntimeError("No se cargaron datos. Verifique el patrón y los CSV en data/raw/.")

    # Etiqueta por defecto para gráficos si no se pasa explícitamente
    if label is None:
        # Usar el stem de out_csv (sin extensión), p.ej. 'frequency_2022_01'
        label = Path(out_csv).stem

    # 2) Diagnóstico inicial
    fs_eff = infer_effective_fs(df_raw)
    print(f"Frecuencia efectiva inicial (Hz): {fs_eff:.4f}")
    gaps = basic_gap_report(df_raw, gap_threshold_s=0.5)
    if not gaps.empty:
        print(f"[WARN] Gaps detectados > 0.5 s: {len(gaps)} (ver primeras filas):")
        print(gaps.head(10).to_string(index=False))
    else:
        print("Sin gaps significativos (>0.5 s).")

    # 3) Limpieza + remuestreo
    df_clean = clean_signal(df_raw, clip_min=45.0, clip_max=55.0, rolling_window=5)
    df_proc = resample_if_needed(df_clean, target_fs=target_fs)
    fs_eff_after = infer_effective_fs(df_proc)
    print(f"Frecuencia efectiva tras remuestreo (Hz): {fs_eff_after:.4f}")

    # 4) Stats (antes/después)
    def _stats(df_: pd.DataFrame) -> dict:
        s = df_["frequency"].describe()
        return {
            k: float(s.get(k, np.nan))
            for k in ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
        }

    print("\nEstadísticas RAW:", _stats(df_raw))
    print("Estadísticas PROC:", _stats(df_proc))

    # 5) Plots opcionales (solo guardan PNG, no muestran nada)
    if make_plots:
        figs_dir.mkdir(parents=True, exist_ok=True)

        # Raw: overview + histograma
        plot_overview(
            df_raw,
            title=f"Raw frequency - {label}",
            save_path=figs_dir / "raw_frequency.png",
            show=False,
        )
        plot_histogram(
            df_raw,
            title=f"Raw frequency histogram - {label}",
            bins=120,
            save_path=figs_dir / "raw_histogram.png",
            show=False,
        )

        # Procesado: overview + histograma
        plot_overview(
            df_proc,
            title=f"Processed frequency ({target_fs:.0f} Hz) - {label}",
            save_path=figs_dir / "processed_frequency.png",
            show=False,
        )
        plot_histogram(
            df_proc,
            title=f"Processed frequency histogram ({target_fs:.0f} Hz) - {label}",
            bins=120,
            save_path=figs_dir / "processed_histogram.png",
            show=False,
        )

        print(f"Gráficos guardados en: {figs_dir}")

    # 6) Persistencia
    out_parquet = Path(out_parquet)
    out_csv = Path(out_csv)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    df_proc.to_parquet(out_parquet, index=False)
    df_proc.to_csv(out_csv, index=False)
    print(f"\n[OK] Guardado dataset procesado en:\n  - {out_parquet}\n  - {out_csv}")

    # 7) Chequeos de sanidad
    assert {"start_time", "frequency"}.issubset(df_proc.columns), "Faltan columnas obligatorias."
    assert df_proc["start_time"].is_monotonic_increasing, "start_time debe estar ordenado ascendente."
    assert df_proc["frequency"].between(45, 55).all(), "frequency fuera de rango razonable tras limpieza."
    print("[OK] Chequeos básicos superados.")

    return df_proc