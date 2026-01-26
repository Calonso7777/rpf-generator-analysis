# scripts/webapp/app_rpf_dashboard.py
# -*- coding: utf-8 -*-
"""
Dashboard web (Streamlit): detección + simulación + métricas RPF (físico + IA)
========================================================================================

Qué hace esta app
-----------------
1) Permite cargar resultados ya generados por el orquestador:
      - data/results/agents/events_ia.parquet
      - data/results/agents/metrics_rpf_ia.parquet

2) Opcionalmente, permite EJECUTAR el orquestador desde la UI (run_agents.py) y luego
   cargar automáticamente los outputs.

3) Visualiza:
   - Detección de eventos: distribución por clase, acuerdo física vs IA, matriz de confusión.
   - Métricas RPF: cobertura (cuántas físicas disponibles), MAE/MedAE de IA vs física
     (global y discriminado por clase), scatter físico vs IA, residuales (hist/box),
     y un gráfico específico para droop_R_est (media global y por clase; físico vs IA).
   - Exploración por evento: ver frecuencia y potencia en una ventana alrededor del evento,
     con control del fin del eje temporal (t0 + N segundos) aplicado a ambas curvas.

Potencia: autodetección y etiquetado
------------------------------------
- Si el usuario NO especifica un archivo manualmente, la app intenta autodetectar potencia
  desde el mismo folder donde está events_ia.parquet (p.ej. power_hygov.parquet).
- En el sidebar se muestra explícitamente: “Potencia detectada: <archivo>” para indicar qué
  se autopobló.
- Selección de columna de potencia (por orden de verificación):
    1) P_real_MW  -> "(real)"
    2) P_m_MW     -> "(HYGOV agent)" por defecto, pero si existe la bandera `power_source`,
                     entonces:
                        - power_source == "real"  -> "(real)"
                        - power_source == "hygov" -> "(HYGOV agent)"
    3) P_hygov_MW -> "(HYGOV synthetic)"
  El eje Y siempre usa el nombre EXACTO de la columna seleccionada.

Requisitos
----------
- streamlit
- pandas, numpy
- plotly
- pyarrow (recomendado para parquet grandes)

Ejecución
---------
Desde la raíz del proyecto:

    streamlit run scripts/webapp/app_rpf_dashboard.py

Notas de compatibilidad (fixes)
-------------------------------

- Streamlit (2025+): `use_container_width` se depreca.
  -> Se usa `width="stretch"` en st.plotly_chart / st.dataframe.

- Persistencia de sección: en lugar de `st.tabs`, se usa un selector horizontal (st.radio)
  para evitar que al cambiar widgets (p.ej. target del Tab 2) se “salte” de vuelta a otra pestaña.
"""


from __future__ import annotations

import sys
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any

import numpy as np
import pandas as pd
import streamlit as st

import plotly.express as px
import plotly.graph_objects as go

# Intentamos usar pyarrow.dataset para leer por ventana temporal de manera eficiente
try:
    import pyarrow.dataset as ds  # type: ignore
    _HAS_PYARROW_DS = True
except Exception:
    _HAS_PYARROW_DS = False


# =============================================================================
# Project root: robusto
# =============================================================================

def set_project_root(project_name: str = "TFG", must_contain=("data", "scripts", "agents", "models")) -> Path:
    """Encuentra la raíz del repo (TFG) subiendo desde el CWD."""
    cwd = Path.cwd().resolve()

    if cwd.name == project_name and all((cwd / m).exists() for m in must_contain):
        root = cwd
    else:
        root = None
        for base in [cwd] + list(cwd.parents):
            if base.name == project_name and all((base / m).exists() for m in must_contain):
                root = base
                break
            child = base / project_name
            if child.exists() and child.is_dir() and all((child / m).exists() for m in must_contain):
                root = child
                break

        if root is None:
            for base in [cwd] + list(cwd.parents):
                if all((base / m).exists() for m in must_contain):
                    root = base
                    break

        if root is None:
            raise RuntimeError("No pude ubicar la raíz del proyecto. Ejecutá Streamlit desde dentro del repo TFG.")

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


PROJECT_ROOT = set_project_root()


# =============================================================================
# Helpers generales (fechas / marcadores)
# =============================================================================

def _ensure_datetime_utc(s: pd.Series) -> pd.Series:
    """Normaliza una serie a datetime tz-aware UTC."""
    return pd.to_datetime(s, utc=True, errors="coerce")


def _to_utc_timestamp(x) -> pd.Timestamp:
    """Convierte a pd.Timestamp tz-aware en UTC."""
    return pd.to_datetime(x, utc=True, errors="coerce")


def _to_py_datetime_utc(x) -> Optional[object]:
    """Devuelve datetime python tz-aware en UTC o None si no es válido."""
    if x is None or pd.isna(x):
        return None
    ts = _to_utc_timestamp(x)
    if ts is pd.NaT or pd.isna(ts):
        return None
    return ts.to_pydatetime()


def add_time_marker(fig: go.Figure, x_dt, label: str, *, y_top: float = 1.02) -> None:
    """
    Agrega un marcador vertical robusto SIN add_vline (evita bugs con datetimes).
    """
    if x_dt is None:
        return

    fig.add_shape(
        type="line",
        xref="x",
        yref="paper",
        x0=x_dt,
        x1=x_dt,
        y0=0.0,
        y1=1.0,
        line=dict(dash="dash"),
    )

    fig.add_annotation(
        x=x_dt,
        y=y_top,
        yref="paper",
        xref="x",
        text=label,
        showarrow=False,
        xanchor="left",
        align="left",
    )


def _format_range(tmin: Any, tmax: Any) -> str:
    """Pretty-print de rango temporal para mostrar arriba de cada sección."""
    tmin = _to_utc_timestamp(tmin)
    tmax = _to_utc_timestamp(tmax)
    if pd.isna(tmin) or pd.isna(tmax):
        return "Rango temporal: (no disponible)"
    return f"Rango temporal: `{tmin}` → `{tmax}`  (duración: {tmax - tmin})"


# =============================================================================
# I/O: cargas cacheadas
# =============================================================================

@st.cache_data(show_spinner=False)
def load_parquet(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(str(p))
    return pd.read_parquet(p)


@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(str(p))
    return pd.read_csv(p)


def load_frequency_time_slice(
    freq_path: Path,
    t0: pd.Timestamp,
    t1: pd.Timestamp,
    *,
    columns: Tuple[str, str] = ("start_time", "frequency"),
) -> pd.DataFrame:
    """
    Carga SOLO una ventana temporal [t0, t1] de un parquet grande de frecuencia.
    Si está disponible pyarrow.dataset, aplica filtros al leer (más rápido / menos RAM).
    """
    t0 = pd.to_datetime(t0, utc=True)
    t1 = pd.to_datetime(t1, utc=True)

    if _HAS_PYARROW_DS:
        import pyarrow as pa  # type: ignore

        dataset = ds.dataset(str(freq_path))

        # Detectamos el tipo real de start_time para filtrar sin errores de tz
        try:
            ts_type = dataset.schema.field("start_time").type
        except Exception:
            df_full = pd.read_parquet(freq_path, columns=list(columns))
            df_full["start_time"] = _ensure_datetime_utc(df_full["start_time"])
            mask = (df_full["start_time"] >= t0) & (df_full["start_time"] <= t1)
            df = df_full.loc[mask].copy()
            df["frequency"] = pd.to_numeric(df["frequency"], errors="coerce")
            return df.dropna(subset=["start_time", "frequency"]).sort_values("start_time")

        if pa.types.is_timestamp(ts_type) and getattr(ts_type, "tz", None):
            t0_scalar = pa.scalar(t0.to_pydatetime(), type=ts_type)
            t1_scalar = pa.scalar(t1.to_pydatetime(), type=ts_type)
        else:
            t0_naive = t0.tz_convert("UTC").tz_localize(None)
            t1_naive = t1.tz_convert("UTC").tz_localize(None)
            t0_scalar = pa.scalar(t0_naive.to_datetime64(), type=ts_type)
            t1_scalar = pa.scalar(t1_naive.to_datetime64(), type=ts_type)

        filt = (ds.field("start_time") >= t0_scalar) & (ds.field("start_time") <= t1_scalar)
        table = dataset.to_table(columns=list(columns), filter=filt)
        df = table.to_pandas()
    else:
        df_full = pd.read_parquet(freq_path, columns=list(columns))
        df_full["start_time"] = _ensure_datetime_utc(df_full["start_time"])
        mask = (df_full["start_time"] >= t0) & (df_full["start_time"] <= t1)
        df = df_full.loc[mask].copy()

    df["start_time"] = _ensure_datetime_utc(df["start_time"])
    df["frequency"] = pd.to_numeric(df["frequency"], errors="coerce")
    df = df.dropna(subset=["start_time", "frequency"]).sort_values("start_time")
    return df


def load_power_time_slice(
    power_df: pd.DataFrame,
    t0: pd.Timestamp,
    t1: pd.Timestamp,
    *,
    time_col: str = "start_time",
    power_col: str = "P_m_MW",
) -> pd.DataFrame:
    """Recorta un df de potencia a [t0, t1]."""
    t0 = pd.to_datetime(t0, utc=True)
    t1 = pd.to_datetime(t1, utc=True)

    df = power_df.copy()

    if time_col in df.columns:
        df[time_col] = _ensure_datetime_utc(df[time_col])
        df = df.dropna(subset=[time_col]).sort_values(time_col)
        mask = (df[time_col] >= t0) & (df[time_col] <= t1)
        return df.loc[mask, [time_col, power_col]].copy()

    if isinstance(df.index, pd.DatetimeIndex):
        idx = pd.to_datetime(df.index, utc=True, errors="coerce")
        df.index = idx
        out = df.loc[(df.index >= t0) & (df.index <= t1), [power_col]].copy()
        return out.reset_index().rename(columns={"index": time_col})

    raise ValueError("No es posible recortar potencia: falta columna start_time o índice DatetimeIndex.")


# =============================================================================
# Potencia: selección de columna / normalización
# =============================================================================

def pick_power_column(df: pd.DataFrame) -> Tuple[Optional[str], str]:
    """
    Orden solicitado:
      1) P_real_MW  -> (real)
      2) P_m_MW     -> por defecto (HYGOV agent), pero si existe bandera power_source:
                       - power_source==real  -> (real)
                       - power_source==hygov -> (HYGOV agent)
      3) P_hygov_MW -> (HYGOV synthetic)
    """
    if df is None or df.empty:
        return None, ""

    cols = set(df.columns)

    if "P_real_MW" in cols:
        return "P_real_MW", "(real)"

    if "P_m_MW" in cols:
        src = None
        if "power_source" in cols:
            try:
                src = str(df["power_source"].dropna().iloc[0]).strip().lower()
            except Exception:
                src = None

        if src == "real":
            return "P_m_MW", "(real)"
        if src == "hygov":
            return "P_m_MW", "(HYGOV agent)"

        return "P_m_MW", "(HYGOV agent)"

    if "P_hygov_MW" in cols:
        return "P_hygov_MW", "(HYGOV synthetic)"

    return None, ""


def normalize_power_df(df: pd.DataFrame) -> Tuple[pd.DataFrame, str, str]:
    """
    - Asegura start_time UTC
    - Elige la columna de potencia con pick_power_column
    - Convierte potencia a numérico
    - Devuelve (df_norm, power_col, origin_tag)
    """
    if df is None or df.empty:
        raise ValueError("El archivo de potencia está vacío.")

    if "start_time" not in df.columns:
        if isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index().rename(columns={"index": "start_time"})
        else:
            raise ValueError("El archivo de potencia debe tener 'start_time' o índice DatetimeIndex.")

    df = df.copy()
    df["start_time"] = pd.to_datetime(df["start_time"], utc=True, errors="coerce")

    power_col, origin_tag = pick_power_column(df)
    if power_col is None:
        raise ValueError("No se encuentra potencia. Se busca: P_real_MW, P_m_MW o P_hygov_MW.")

    df[power_col] = pd.to_numeric(df[power_col], errors="coerce")
    df = df.dropna(subset=["start_time", power_col]).sort_values("start_time")
    return df, power_col, origin_tag


# =============================================================================
# Summary: lectura de CSVs en <output_dir>/summary
# =============================================================================

def _find_summary_dir(events_path: Path) -> Path:
    return events_path.parent / "summary"


@st.cache_data(show_spinner=False)
def _load_summary_csv(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


# =============================================================================
# Resúmenes rápidos (detección)
# =============================================================================

def detection_summary(events: pd.DataFrame) -> Dict[str, object]:
    df = events.copy()
    if "priority" not in df.columns or "priority_ia" not in df.columns:
        return {"error": "Faltan columnas priority / priority_ia en events_ia."}

    df["priority"] = df["priority"].astype(str)
    df["priority_ia"] = df["priority_ia"].astype(str)

    counts_phys = df["priority"].value_counts(dropna=False)
    counts_ia = df["priority_ia"].value_counts(dropna=False)
    agree = (df["priority"] == df["priority_ia"]).mean()

    classes = sorted(set(counts_phys.index.astype(str)) | set(counts_ia.index.astype(str)))
    cm = pd.crosstab(df["priority"], df["priority_ia"], dropna=False).reindex(
        index=classes, columns=classes, fill_value=0
    )

    return {
        "counts_phys": counts_phys,
        "counts_ia": counts_ia,
        "agree_rate": float(agree),
        "confusion": cm,
        "classes": classes,
    }


def rpf_quality_table(metrics: pd.DataFrame, targets: List[str]) -> pd.DataFrame:
    """MAE/MedAE global por target (solo donde hay físico y predicción IA)."""
    rows = []
    for t in targets:
        col_y = t
        col_p = f"ia_pred_{t}"
        if col_y not in metrics.columns or col_p not in metrics.columns:
            rows.append({"target": t, "n_valid": 0, "MAE": np.nan, "MedAE": np.nan})
            continue

        m = metrics[[col_y, col_p]].dropna()
        if len(m) == 0:
            rows.append({"target": t, "n_valid": 0, "MAE": np.nan, "MedAE": np.nan})
            continue

        err = (m[col_y] - m[col_p]).abs().values
        rows.append({
            "target": t,
            "n_valid": int(len(m)),
            "MAE": float(np.mean(err)),
            "MedAE": float(np.median(err)),
        })
    return pd.DataFrame(rows)


def rpf_quality_by_class(metrics: pd.DataFrame, targets: List[str], class_col: str = "priority") -> pd.DataFrame:
    """MAE/MedAE por clase y target."""
    if class_col not in metrics.columns:
        return pd.DataFrame()

    out = []
    for cls, g in metrics.groupby(class_col):
        q = rpf_quality_table(g, targets)
        q.insert(0, "class", cls)
        out.append(q)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# =============================================================================
# Runner: ejecutar run_agents.py
# =============================================================================

@dataclass
class RunAgentsConfig:
    freq_path: Path
    output_dir: Path
    min_df: float = 0.15
    priorities: str = "A,B,C"
    no_ia: bool = False


def run_orchestrator(cfg: RunAgentsConfig) -> Tuple[int, str]:
    cmd = [
        sys.executable, "-m", "scripts.pipeline.run_agents",
        "--freq-path", str(cfg.freq_path),
        "--output-dir", str(cfg.output_dir),
        "--min-df", str(cfg.min_df),
        "--priorities", cfg.priorities,
    ]
    if cfg.no_ia:
        cmd.append("--no-ia")

    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True)
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    return proc.returncode, out


# =============================================================================
# Autodetección de potencia en el folder de events_ia.parquet
# =============================================================================

def autodetect_power_file(folder: Path) -> Optional[Path]:
    """
    Busca archivos típicos de potencia en el output_dir:
      1) power_hygov.parquet
      2) power_hygov.csv
      3) power.parquet / power.csv
      4) power_*.parquet / power_*.csv
    """
    candidates = [
        folder / "power_hygov.parquet",
        folder / "power_hygov.csv",
        folder / "power.parquet",
        folder / "power.csv",
    ]
    for p in candidates:
        if p.exists():
            return p

    for p in sorted(folder.glob("power_*.parquet")):
        if p.exists():
            return p
    for p in sorted(folder.glob("power_*.csv")):
        if p.exists():
            return p

    return None


# =============================================================================
# UI
# =============================================================================

st.set_page_config(page_title="TFG RPF • Dashboard", layout="wide")

st.title("Sistema inteligente RPF (detección + HYGOV + métricas físicas + IA)")
st.caption(
    f"Project root: `{PROJECT_ROOT}` · "
    f"pyarrow.dataset: {'OK' if _HAS_PYARROW_DS else 'NO (fallback lento en time-slice)'}"
)

# Selector “tipo tabs” pero persistente (evita volver a tab1 al cambiar widgets)
section = st.radio(
    "Sección",
    ["Detección (físico + IA)", "Métricas RPF (físico + IA)", "Explorar un evento"],
    horizontal=True,
    key="active_section",
)

# Sidebar: modo
st.sidebar.header("Modo")
mode = st.sidebar.radio(
    "Selecciona el modo de uso de la app.",
    options=[
        "Cargar resultados existentes (events_ia / metrics_rpf_ia)",
        "Ejecutar orquestador (run_agents.py) y luego visualizar",
    ],
    index=0,
)

default_out_dir = PROJECT_ROOT / "data" / "results" / "agents"
default_freq_path = PROJECT_ROOT / "data" / "processed" / "frequency_2022_01.parquet"

events_path: Optional[Path] = None
metrics_path: Optional[Path] = None

# Modo 2: ejecutar orquestador
if mode.startswith("Ejecutar"):
    st.sidebar.subheader("Ejecución del orquestador")

    freq_path_in = st.sidebar.text_input("freq-path", value=str(default_freq_path))
    out_dir_in = st.sidebar.text_input("output-dir", value=str(default_out_dir))
    min_df_in = st.sidebar.number_input("min-df (Hz)", value=0.15, min_value=0.0, step=0.01)
    prios_in = st.sidebar.text_input("priorities (A,B,C...)", value="A,B,C")
    no_ia_in = st.sidebar.checkbox("No aplicar IA de regresión (solo físicas)", value=False)

    if st.sidebar.button("▶ Ejecutar run_agents.py", type="primary"):
        cfg = RunAgentsConfig(
            freq_path=Path(freq_path_in),
            output_dir=Path(out_dir_in),
            min_df=float(min_df_in),
            priorities=prios_in,
            no_ia=no_ia_in,
        )
        with st.spinner("Ejecutando orquestador..."):
            rc, out = run_orchestrator(cfg)

        st.subheader("Salida del orquestador")
        st.code(out)

        if rc != 0:
            st.error(f"El orquestador falló (return code = {rc}). Revisar la salida.")
        else:
            st.success("Orquestador ejecutado OK. Ahora es posible visualizar los resultados.")
            events_path = cfg.output_dir / "events_ia.parquet"
            metrics_path = cfg.output_dir / "metrics_rpf_ia.parquet"

# Paths de resultados
st.sidebar.subheader("Archivos de resultados")

if events_path is None:
    events_path_in = st.sidebar.text_input("events_ia.parquet", value=str(default_out_dir / "events_ia.parquet"))
    events_path = Path(events_path_in)

if metrics_path is None:
    metrics_path_in = st.sidebar.text_input("metrics_rpf_ia.parquet", value=str(default_out_dir / "metrics_rpf_ia.parquet"))
    metrics_path = Path(metrics_path_in)

# Frecuencia (para tab3)
st.sidebar.subheader("Opcional para explorar eventos")
freq_path_for_plot_in = st.sidebar.text_input("freq parquet (para plots por evento)", value=str(default_freq_path))
freq_path_for_plot = Path(freq_path_for_plot_in)

# Potencia (auto o manual) con Session State sin warning
st.sidebar.subheader("Potencia (auto o manual)")

if "power_path" not in st.session_state:
    st.session_state["power_path"] = ""

detected_power_path: Optional[Path] = None
if st.session_state["power_path"].strip() == "":
    try:
        detected_power_path = autodetect_power_file(events_path.parent)
        if detected_power_path is not None:
            st.session_state["power_path"] = str(detected_power_path)
    except Exception:
        detected_power_path = None

power_csv_optional = st.sidebar.text_input("potencia (CSV/parquet opcional)", key="power_path")

if detected_power_path is not None and power_csv_optional.strip() != "":
    st.sidebar.success(f"Potencia detectada: {detected_power_path.name}")
elif power_csv_optional.strip() == "":
    st.sidebar.info("Potencia detectada: (ninguna)")

# Opciones de plots
st.sidebar.subheader("Gráficas")
show_confusion = st.sidebar.checkbox("Matriz de confusión (detección)", value=True)
show_rpf_quality = st.sidebar.checkbox("Calidad IA vs físico (métricas RPF)", value=True)
show_residual_plots = st.sidebar.checkbox("Residuales por target / clase", value=True)
show_scatter = st.sidebar.checkbox("Scatter físico vs IA", value=True)

# Carga de datos
try:
    with st.spinner("Cargando events_ia..."):
        df_events = load_parquet(str(events_path))
    with st.spinner("Cargando metrics_rpf_ia..."):
        df_metrics = load_parquet(str(metrics_path))
except Exception as e:
    st.error(f"No pes posible cargar resultados. Detalle: {e}")
    st.stop()

# Normalizar tiempos
for col in ["t0", "t1", "start_time"]:
    if col in df_events.columns:
        df_events[col] = _ensure_datetime_utc(df_events[col])
for col in ["t0", "t1"]:
    if col in df_metrics.columns:
        df_metrics[col] = _ensure_datetime_utc(df_metrics[col])

events_range_txt = "Rango temporal: (no disponible)"
if "t0" in df_events.columns:
    events_range_txt = _format_range(df_events["t0"].min(), df_events["t0"].max())


# =============================================================================
# SECCIÓN 1: DETECCIÓN
# =============================================================================
if section == "Detección (físico + IA)":
    st.subheader("Detección de eventos: capa física + capa IA")
    st.caption(events_range_txt)

    summ = detection_summary(df_events)
    if "error" in summ:
        st.error(summ["error"])
        st.stop()

    c1, c2, c3 = st.columns([1.0, 1.0, 1.2])

    with c1:
        st.markdown("**Distribución (prioridad física)**")
        st.dataframe(summ["counts_phys"].rename("count").to_frame(), width="stretch")

    with c2:
        st.markdown("**Distribución (prioridad IA)**")
        st.dataframe(summ["counts_ia"].rename("count").to_frame(), width="stretch")

    with c3:
        st.metric("Acuerdo física vs IA", f"{100.0 * summ['agree_rate']:.2f}%")

    classes = summ["classes"]
    df_bar = pd.DataFrame({
        "class": classes,
        "physical": [int(summ["counts_phys"].get(c, 0)) for c in classes],
        "ia": [int(summ["counts_ia"].get(c, 0)) for c in classes],
    }).melt(id_vars="class", var_name="source", value_name="count")

    fig = px.bar(df_bar, x="class", y="count", color="source", barmode="group",
                 title="Distribución de prioridades (física vs IA)")
    st.plotly_chart(fig, width="stretch")

    if show_confusion:
        cm = summ["confusion"]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm.values,
                x=cm.columns.astype(str),
                y=cm.index.astype(str),
                hovertemplate="Física=%{y}<br>IA=%{x}<br>count=%{z}<extra></extra>",
            )
        )
        fig_cm.update_layout(
            title="Matriz de confusión (prioridad física → prioridad IA)",
            xaxis_title="IA",
            yaxis_title="Física",
        )
        st.plotly_chart(fig_cm, width="stretch")


# =============================================================================
# SECCIÓN 2: MÉTRICAS RPF
# =============================================================================
elif section == "Métricas RPF (físico + IA)":
    st.subheader("Métricas RPF: capa física + capa IA (metamodelo de regresión)")
    st.caption(events_range_txt)

    # --------------------------------------------------------------
    # Resumen operativo desde <output_dir>/summary
    # --------------------------------------------------------------
    st.markdown("### Resumen operativo (global y por categoría)")

    summary_dir = _find_summary_dir(events_path)
    if not summary_dir.exists():
        st.info(f"No existe carpeta summary en: {summary_dir}")
    else:
        st.caption(f"Leyendo resúmenes desde: `{summary_dir}`")

        df_phys_global = _load_summary_csv(str(summary_dir / "rpf_physical_metrics_global.csv"))
        if not df_phys_global.empty:
            st.markdown("#### Métricas físicas RPF - Global")
            st.dataframe(df_phys_global, width="stretch")
        else:
            st.info("No se encontró `rpf_physical_metrics_global.csv`.")

        df_phys_by_prio = _load_summary_csv(str(summary_dir / "rpf_physical_metrics_by_priority.csv"))
        if not df_phys_by_prio.empty:
            st.markdown("#### Métricas físicas RPF - Por prioridad (física)")
            st.dataframe(df_phys_by_prio, width="stretch")

        df_err_global = _load_summary_csv(str(summary_dir / "rpf_ia_errors_global.csv"))
        if not df_err_global.empty:
            st.markdown("#### Errores IA vs físico - Global (MAE / MedAE)")
            st.dataframe(df_err_global, width="stretch")

        df_err_by_prio = _load_summary_csv(str(summary_dir / "rpf_ia_errors_by_priority.csv"))
        if not df_err_by_prio.empty:
            st.markdown("#### Errores IA vs físico - Por prioridad (física)")
            st.dataframe(df_err_by_prio, width="stretch")

    st.markdown("---")

    # --------------------------------------------------------------
    # Gráfico solicitado: droop_R_est mean (global + por categorías)
    # --------------------------------------------------------------
    st.markdown("### droop_R_est - Media global y por categoría (físico vs IA)")

    phys_col = "droop_R_est"
    ia_col = "ia_pred_droop_R_est"

    if phys_col not in df_metrics.columns and ia_col not in df_metrics.columns:
        st.info("No hay columnas droop_R_est ni ia_pred_droop_R_est en metrics_rpf_ia.")
    else:
        rows = []

        # Global (mean)
        if phys_col in df_metrics.columns:
            rows.append({"group": "Global", "source": "Físico", "mean": float(pd.to_numeric(df_metrics[phys_col], errors="coerce").dropna().mean())})
        if ia_col in df_metrics.columns:
            rows.append({"group": "Global", "source": "IA", "mean": float(pd.to_numeric(df_metrics[ia_col], errors="coerce").dropna().mean())})

        # Por categoría (priority)
        if "priority" in df_metrics.columns:
            for pr, g in df_metrics.groupby("priority"):
                pr = str(pr)
                if phys_col in g.columns:
                    v = pd.to_numeric(g[phys_col], errors="coerce").dropna()
                    if len(v) > 0:
                        rows.append({"group": pr, "source": "Físico", "mean": float(v.mean())})
                if ia_col in g.columns:
                    v = pd.to_numeric(g[ia_col], errors="coerce").dropna()
                    if len(v) > 0:
                        rows.append({"group": pr, "source": "IA", "mean": float(v.mean())})

        df_droop_mean = pd.DataFrame(rows)

        if df_droop_mean.empty:
            st.info("No hay datos válidos para calcular la media (droop_R_est / ia_pred_droop_R_est).")
        else:
            # Ordenamos con Global primero y luego A,B,C...
            order = ["Global"]
            if "priority" in df_metrics.columns:
                prios = sorted(df_metrics["priority"].dropna().astype(str).unique().tolist())
                order += prios

            fig_droop = px.bar(
                df_droop_mean,
                x="group",
                y="mean",
                color="source",
                barmode="group",
                category_orders={"group": order},
                title="Media de droop_R_est (Físico vs IA) - Global y por prioridad",
                labels={"group": "Categoría (priority)", "mean": "mean(droop_R_est)", "source": "Serie"},
            )
            st.plotly_chart(fig_droop, width="stretch")

    st.markdown("---")

    # --------------------------------------------------------------
    # Bloque original: calidad IA vs físico + análisis por target
    # --------------------------------------------------------------
    candidate_targets = ["droop_R_est", "resp_t10_s", "resp_t50_s", "resp_t90_s", "resp_overshoot_pu"]
    targets = [t for t in candidate_targets if (t in df_metrics.columns) or (f"ia_pred_{t}" in df_metrics.columns)]

    colA, colB, colC = st.columns([1.0, 1.0, 1.0])
    with colA:
        st.metric("Eventos en metrics_rpf_ia", int(len(df_metrics)))
    with colB:
        if "priority" in df_metrics.columns:
            cls = sorted(df_metrics["priority"].dropna().astype(str).unique().tolist())
            st.metric("Clases presentes", ", ".join(cls) if cls else "(ninguna)")
    with colC:
        if "droop_R_est" in df_metrics.columns:
            cov = pd.to_numeric(df_metrics["droop_R_est"], errors="coerce").notna().mean()
            st.metric("Cobertura droop_R_est físico", f"{100.0 * cov:.1f}%")

    if "priority" in df_metrics.columns:
        fig_pr = px.histogram(df_metrics, x="priority", title="Distribución de eventos en metrics_rpf_ia por prioridad")
        st.plotly_chart(fig_pr, width="stretch")

    if show_rpf_quality:
        st.markdown("### Calidad IA vs físico (solo donde hay físico y predicción IA)")
        q_global = rpf_quality_table(df_metrics, targets)
        st.dataframe(q_global, width="stretch")

        if "priority" in df_metrics.columns:
            st.markdown("### Calidad por clase (priority física)")
            q_by = rpf_quality_by_class(df_metrics, targets, class_col="priority")
            st.dataframe(q_by, width="stretch")

    if show_scatter or show_residual_plots:
        st.markdown("### Análisis visual por target")

        if not targets:
            st.info("No hay targets disponibles en este metrics_rpf_ia (faltan columnas físico y/o ia_pred_*).")
        else:
            target_sel = st.selectbox("Target a analizar", options=targets, index=0, key="tab2_target")
            y_col = target_sel
            p_col = f"ia_pred_{target_sel}"
            r_col = f"resid_{target_sel}"

            df_valid_xy = pd.DataFrame()
            if y_col in df_metrics.columns and p_col in df_metrics.columns:
                cols = [y_col, p_col] + (["priority"] if "priority" in df_metrics.columns else [])
                df_valid_xy = df_metrics[cols].dropna()

            if show_scatter:
                if df_valid_xy.empty:
                    st.info("No hay datos válidos (físico e IA) para este target.")
                else:
                    if "priority" in df_valid_xy.columns:
                        fig_sc = px.scatter(
                            df_valid_xy,
                            x=y_col,
                            y=p_col,
                            color="priority",
                            title=f"Físico vs IA • {target_sel} (coloreado por prioridad)",
                            labels={y_col: f"{target_sel} físico", p_col: f"{target_sel} IA"},
                        )
                    else:
                        fig_sc = px.scatter(
                            df_valid_xy,
                            x=y_col,
                            y=p_col,
                            title=f"Físico vs IA • {target_sel}",
                            labels={y_col: f"{target_sel} físico", p_col: f"{target_sel} IA"},
                        )

                    lo = float(min(df_valid_xy[y_col].min(), df_valid_xy[p_col].min()))
                    hi = float(max(df_valid_xy[y_col].max(), df_valid_xy[p_col].max()))
                    fig_sc.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="y=x"))
                    st.plotly_chart(fig_sc, width="stretch")

            if show_residual_plots:
                df_r = pd.DataFrame()
                if r_col in df_metrics.columns:
                    cols = [r_col] + (["priority"] if "priority" in df_metrics.columns else [])
                    df_r = df_metrics[cols].dropna()
                elif y_col in df_metrics.columns and p_col in df_metrics.columns:
                    tmp = df_metrics[[y_col, p_col] + (["priority"] if "priority" in df_metrics.columns else [])].dropna().copy()
                    tmp[r_col] = tmp[y_col] - tmp[p_col]
                    df_r = tmp[[r_col] + (["priority"] if "priority" in tmp.columns else [])].dropna()

                if df_r.empty:
                    st.info("No hay residuales válidos para este target.")
                else:
                    if "priority" in df_r.columns:
                        fig_hist = px.histogram(
                            df_r, x=r_col, color="priority", barmode="overlay",
                            title=f"Histograma de residuales (físico - IA) • {target_sel}",
                        )
                        fig_box = px.box(
                            df_r, x="priority", y=r_col,
                            title=f"Boxplot de residuales por clase • {target_sel}",
                        )
                        st.plotly_chart(fig_hist, width="stretch")
                        st.plotly_chart(fig_box, width="stretch")
                    else:
                        fig_hist = px.histogram(df_r, x=r_col, title=f"Histograma residuales • {target_sel}")
                        st.plotly_chart(fig_hist, width="stretch")


# =============================================================================
# SECCIÓN 3: EXPLORAR UN EVENTO
# =============================================================================
else:
    st.subheader("Explorar un evento en detalle (frecuencia + potencia + métricas)")
    st.caption(events_range_txt)

    if "event_id" not in df_events.columns:
        st.error("events_ia no tiene event_id. No puedo armar selector.")
        st.stop()

    # Filtros
    col1, col2, col3 = st.columns([1.0, 1.0, 1.0])

    with col1:
        prio_filter = st.multiselect(
            "Filtrar por prioridad física",
            options=sorted(df_events["priority"].dropna().astype(str).unique().tolist()) if "priority" in df_events.columns else [],
            default=["A", "B", "C"] if "priority" in df_events.columns else [],
        )

    with col2:
        prio_ia_filter = st.multiselect(
            "Filtrar por prioridad IA",
            options=sorted(df_events["priority_ia"].dropna().astype(str).unique().tolist()) if "priority_ia" in df_events.columns else [],
            default=[],
        )

    with col3:
        topn = st.number_input("Top-N por severidad (|max_abs_df|)", min_value=10, max_value=5000, value=200, step=10)

    df_ev_sel = df_events.copy()
    if prio_filter and "priority" in df_ev_sel.columns:
        df_ev_sel = df_ev_sel[df_ev_sel["priority"].isin(prio_filter)]
    if prio_ia_filter and "priority_ia" in df_ev_sel.columns:
        df_ev_sel = df_ev_sel[df_ev_sel["priority_ia"].isin(prio_ia_filter)]

    if "max_abs_df" in df_ev_sel.columns:
        df_ev_sel["_sev"] = pd.to_numeric(df_ev_sel["max_abs_df"], errors="coerce").abs()
        df_ev_sel = df_ev_sel.sort_values("_sev", ascending=False).head(int(topn))

    show_cols = [c for c in ["event_id", "t0", "t1", "priority", "priority_ia", "max_abs_df", "dur_s"] if c in df_ev_sel.columns]
    st.dataframe(df_ev_sel[show_cols].head(30), width="stretch")

    event_id = st.selectbox(
        "Elegir event_id",
        options=df_ev_sel["event_id"].tolist() if len(df_ev_sel) > 0 else df_events["event_id"].tolist(),
        index=0,
        key="tab3_event_id",
    )

    # Ventana: win0 = t0 - margen; win1 = t0 + N segundos (controla el eje X completo)
    m1, m2 = st.columns([1.0, 1.2])
    with m1:
        margin_before = st.number_input("Margen antes (s)", min_value=0.0, max_value=600.0, value=10.0, step=5.0)
    with m2:
        win_after_t0 = st.number_input(
            "Fin del eje (segundos desde t0)",
            min_value=5.0,
            max_value=3600.0,
            value=120.0,
            step=5.0,
            help="Define el fin de la ventana como t0 + N segundos. Afecta frecuencia y potencia.",
        )

    ev = df_events[df_events["event_id"] == event_id].head(1)
    if ev.empty:
        st.warning("No se halló el evento seleccionado en events_ia.")
        st.stop()

    ev_row = ev.iloc[0]
    t0 = _to_utc_timestamp(ev_row["t0"]) if "t0" in ev_row else pd.NaT
    t1 = _to_utc_timestamp(ev_row["t1"]) if "t1" in ev_row else pd.NaT

    if pd.isna(t0):
        st.error("El evento no tiene t0 válido.")
        st.stop()

    if pd.isna(t1):
        t1 = t0 + pd.Timedelta(seconds=10)

    win0 = t0 - pd.Timedelta(seconds=float(margin_before))
    win1 = t0 + pd.Timedelta(seconds=float(win_after_t0))

    st.markdown(f"**Ventana:** `{win0}` → `{win1}`")

    # Métricas del evento (si está en metrics)
    if "event_id" in df_metrics.columns and (df_metrics["event_id"] == event_id).any():
        st.markdown("#### Métricas RPF del evento (si existe en metrics_rpf_ia)")
        rowm = df_metrics[df_metrics["event_id"] == event_id].head(1)
        st.dataframe(rowm, width="stretch")
    else:
        st.info("Este event_id no está en metrics_rpf_ia (puede no cumplir filtros de severidad/prioridad).")

    # Frecuencia
    if not freq_path_for_plot.exists():
        st.warning("No existe freq parquet para plotear. Revisar el path en la sidebar.")
        st.stop()

    with st.spinner("Cargando y graficando frecuencia (por ventana temporal)..."):
        df_fwin = load_frequency_time_slice(freq_path_for_plot, win0, win1)

    fig_ts = go.Figure()
    fig_ts.add_trace(go.Scatter(
        x=df_fwin["start_time"],
        y=df_fwin["frequency"],
        mode="lines",
        name="frequency (Hz)",
    ))

    # Marcadores t0/t1
    add_time_marker(fig_ts, _to_py_datetime_utc(t0), "t0")
    add_time_marker(fig_ts, _to_py_datetime_utc(t1), "t1")

    # FIX: forzar el rango del eje X para ocupar TODA la ventana seleccionada
    fig_ts.update_xaxes(range=[_to_py_datetime_utc(win0), _to_py_datetime_utc(win1)])

    fig_ts.update_layout(
        title="Frecuencia alrededor del evento",
        xaxis_title="Tiempo",
        yaxis_title="Hz",
        height=420,
    )
    st.plotly_chart(fig_ts, width="stretch")

    # Tip solo acá (Tab 3)
    st.caption(
        "Tip: si existe `power_hygov.parquet` en el folder de `events_ia.parquet`, "
        "se autodetecta y se carga automáticamente."
    )

    # Potencia
    if power_csv_optional.strip():
        p_path = Path(power_csv_optional)
        if not p_path.is_absolute():
            p_path = (PROJECT_ROOT / p_path).resolve()

        try:
            if p_path.suffix.lower() == ".parquet":
                df_p_raw = pd.read_parquet(p_path)
            else:
                df_p_raw = pd.read_csv(p_path)

            df_p, p_col, origin_tag = normalize_power_df(df_p_raw)
            df_pwin = load_power_time_slice(df_p, win0, win1, time_col="start_time", power_col=p_col)

            fig_p = px.line(
                df_pwin,
                x="start_time",
                y=p_col,
                title=f"Potencia alrededor del evento {origin_tag}".strip(),
                labels={p_col: p_col, "start_time": "Tiempo"},
            )

            # Pedido: potencia roja
            fig_p.update_traces(line_color="red")

            # Marcadores t0/t1 (robustos)
            t0_dt = _to_py_datetime_utc(t0)
            t1_dt = _to_py_datetime_utc(t1)
            fig_p.add_shape(type="line", x0=t0_dt, x1=t0_dt, y0=0, y1=1, xref="x", yref="paper", line=dict(dash="dash"))
            fig_p.add_shape(type="line", x0=t1_dt, x1=t1_dt, y0=0, y1=1, xref="x", yref="paper", line=dict(dash="dash"))

            # FIX: forzar rango del eje X también en potencia
            fig_p.update_xaxes(range=[_to_py_datetime_utc(win0), _to_py_datetime_utc(win1)])

            st.plotly_chart(fig_p, width="stretch")

        except Exception as e:
            st.warning(f"No es posible cargar/plotear potencia opcional. Detalle: {e}")
    else:
        st.info(
            "Si desea visualizar potencia debe cargar un CSV/parquet con start_time y potencia "
            "(P_real_MW, P_m_MW o P_hygov_MW)."
        )
