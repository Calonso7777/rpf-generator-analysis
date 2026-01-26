# scripts/event_detection.py
# -*- coding: utf-8 -*-
"""
Detección de eventos de frecuencia (baseline y robusta) para RPF.
----------------------------------------------------------------
Este módulo implementa dos detectores complementarios:

1) Baseline por percentiles globales (rápido, simple, útil como diagnóstico):
   - Usa umbrales por percentiles altos sobre |df/dt| y |Δf| (respecto a la mediana).
   - Une runs cercanos y filtra por duración mínima.
   - Opcionalmente devuelve un DataFrame con features por evento.

2) Robusto (operativo para RPF):
   - Z-score robusto local (MAD) sobre df/dt y Δf (ventana deslizante).
   - Histéresis (abre/cierra) para evitar parpadeos.
   - Cierre morfológico 1D para unir huecos cortos sin "engordar" de más.
   - Período refractario para no "doble-contar" el mismo evento.
   - OR físicos adicionales (sobre cada muestra):
       a) |df/dt| >= threshold_dfdt_hz_s     (pendientes reales, criterio de dinámica)
       b) |Δf|   >= stdband_hz               (excursión mediana de frecuencia, clase B)
       c) |Δf|   >= deadband_hz              (cruce de deadband del generador, clase C)
   - Devuelve un DataFrame de ventanas con features:
       t0, t1, dur_s, max_abs_dfdt, max_abs_df, area_abs_df.

Además:
   - classify_events(...): clasifica cada evento en A/B/C/D usando umbrales fijos,
     y anexa al DataFrame los umbrales usados para trazabilidad.

   - compute_event_features_from_freq(...): enriquece los eventos con un conjunto
     amplio de métricas basadas SOLO en la serie de frecuencia (áreas, RMS, tiempos,
     persistencia fuera de bandas, etc.). Pensado como base para IA supervisada.

Requisitos de entrada:
    DataFrame con columnas: ['start_time', 'frequency']
    - start_time: timestamps (idealmente tz-aware UTC)
    - frequency: Hz (float)

Uso típico:
    df_events = detect_events_robust(df_freq)
    df_events = classify_events(df_events)
    df_events = compute_event_features_from_freq(df_freq, df_events)
"""

from __future__ import annotations

from typing import List, Tuple, Dict, Optional, Iterable, Any
import numpy as np
import pandas as pd


__all__ = [
    "_ensure_sorted",       # Limpieza y ordenamiento de la serie temporal
    "_derive_dfdt",         # Cálculo de df/dt usando esquema centrado
    "_effective_fs",        # Estimación robusta de la frecuencia de muestreo
    "detect_events",        # Detector baseline por percentiles globales
    "detect_events_robust", # Detector robusto orientado a RPF
    "tag_events",           # Etiquetado de cada muestra con su event_id
    "classify_events",      # Clasificación A/B/C/D y umbrales asociados
    "compute_event_features_from_freq",  # Métricas avanzadas basadas en frecuencia
]


# -------------------------------------------------------------------------
# Utilidades comunes
# -------------------------------------------------------------------------

def _ensure_sorted(df: pd.DataFrame) -> pd.DataFrame:
    """
    Limpia y ordena un DataFrame de frecuencia:
      - Elimina filas sin start_time o frequency.
      - Convierte start_time a datetime (UTC si es posible).
      - Ordena por start_time y desduplica timestamps.
    """
    out = df.dropna(subset=["start_time", "frequency"]).copy()
    out["start_time"] = pd.to_datetime(out["start_time"], utc=True, errors="coerce")
    out = out.dropna(subset=["start_time"])
    out = out.sort_values("start_time").drop_duplicates(subset=["start_time"]).reset_index(drop=True)
    return out


def _derive_dfdt(df: pd.DataFrame, fs: float) -> pd.Series:
    """
    Derivada simple de la frecuencia (Hz/s):
      - Derivada centrada en el interior; adelante/atrás en extremos.
      - Asume muestreo aproximadamente uniforme a fs (p.ej., 10 Hz).
    """
    f = df["frequency"].astype(float).to_numpy()
    n = len(f)
    dfdt = np.zeros(n, dtype=float)

    if n >= 3:
        # Derivada centrada para puntos interiores
        dfdt[1:-1] = (f[2:] - f[:-2]) * (fs / 2.0)
        # Extremos con diferencia hacia adelante / atrás
        dfdt[0] = (f[1] - f[0]) * fs
        dfdt[-1] = (f[-1] - f[-2]) * fs
    elif n == 2:
        # Caso trivial de dos muestras
        dfdt[:] = (f[1] - f[0]) * fs

    return pd.Series(dfdt, index=df.index, name="dfdt", dtype=float)


def _effective_fs(df: pd.DataFrame, default_fs: float) -> float:
    """
    Estima la frecuencia de muestreo a partir de 'start_time' (mediana de Δt).
    Si no es fiable (muy pocos puntos, timestamps repetidos, etc.), devuelve default_fs.
    """
    ts = pd.to_datetime(df["start_time"], utc=True, errors="coerce")
    ts = ts.dropna()
    if len(ts) < 3:
        return float(default_fs)

    dt = ts.diff().dropna().dt.total_seconds().to_numpy()
    if dt.size == 0:
        return float(default_fs)

    med = np.median(dt)
    if not np.isfinite(med) or med <= 0.0:
        return float(default_fs)

    return float(1.0 / med)


# -------------------------------------------------------------------------
# Detector baseline por percentiles globales
# -------------------------------------------------------------------------

def _threshold_mask(series: pd.Series, high_percentile: float, min_sigma: float = 3.5) -> pd.Series:
    """
    Máscara booleana para excedencia de umbral robusto en una serie:

      - Umbral principal: percentil alto sobre |serie|.
      - Fallback robusto: umbral basado en sigma robusta:
            sigma ≈ 1.4826 * MAD(serie)
        y umbral_mad = mediana + min_sigma * sigma

    Se toma el máximo entre el umbral por percentil y el umbral por MAD,
    para evitar umbrales excesivamente bajos.
    """
    vals = series.dropna().astype(float)
    if len(vals) == 0:
        # Si no hay datos válidos, devolvemos todo False
        return pd.Series(False, index=series.index)

    # Umbral por percentil sobre el valor absoluto
    thr_pct = np.percentile(np.abs(vals), high_percentile)

    # Fallback robusto (MAD)
    med = vals.median()
    mad = (vals - med).abs().median()

    # Sigma robusta; si MAD=0, usamos std o un epsilon
    sigma = 1.4826 * mad if mad > 0 else float(vals.std(ddof=1) if vals.std(ddof=1) > 0 else 1e-6)
    thr_mad = med + min_sigma * sigma

    # Tomamos el máximo entre el percentil y el basado en MAD
    thr = max(thr_pct, thr_mad if np.isfinite(thr_mad) else thr_pct)

    # Máscara booleana de excedencia
    return (series.abs() >= thr).reindex(series.index, fill_value=False)


def _merge_boolean_runs(mask: pd.Series, join_gap: int) -> pd.Series:
    """
    Une runs verdaderas separadas por gaps <= join_gap (en número de muestras)
    mediante una dilatación 1D simple.
    """
    if mask.sum() == 0 or join_gap <= 0:
        return mask

    idx = mask.index
    m = mask.values.astype(bool)

    # Dilatación discreta a ambos lados hasta join_gap
    dil = m.copy()
    for g in range(1, join_gap + 1):
        # Desplazar a la izquierda
        dil |= np.concatenate((m[g:], np.zeros(g, dtype=bool)))
        # Desplazar a la derecha
        dil |= np.concatenate((np.zeros(g, dtype=bool), m[:-g]))

    return pd.Series(dil, index=idx)


def _mask_to_windows(mask: pd.Series, fs: float, min_duration_s: float) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    """
    Convierte una máscara booleana a ventanas (t_ini, t_fin), filtrando por
    duración mínima en segundos.

    Supone que mask.index es temporal y devuelve Timestamps.
    """
    events: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
    if mask.sum() == 0:
        return events

    m = mask.values.astype(bool)
    idx = mask.index

    # Diferenciamos para hallar flancos de subida/bajada (0->1 y 1->0)
    diff = np.diff(m.astype(int), prepend=0, append=0)
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0] - 1  # inclusivo en el final

    # Longitud mínima en muestras
    min_len = int(np.ceil(min_duration_s * fs))

    for s, e in zip(starts, ends):
        if e >= s and (e - s + 1) >= min_len:
            t0 = idx[s]
            t1 = idx[e]
            events.append((t0, t1))

    return events


def detect_events(
    df: pd.DataFrame,
    fs: float = 10.0,
    pctl_dfdt: float = 99.5,
    pctl_df: float = 99.5,
    min_duration_s: float = 1.0,
    join_gap_s: float = 0.5,
    return_features: bool = False,
) -> List[Tuple[pd.Timestamp, pd.Timestamp]] | pd.DataFrame:
    """
    Detector BASELINE (diagnóstico rápido):

      - Calcula df/dt (Hz/s) asumiendo muestreo ~uniforme a fs.
      - Calcula desviación de frecuencia respecto a la mediana global.
      - Marca como "activas" las muestras donde se exceden umbrales robustos
        (por percentil alto) en |df/dt| o |Δf|.
      - Une runs cercanos y filtra tramos demasiado cortos.

    Si return_features=False:
        devuelve una lista de ventanas (t0, t1).

    Si return_features=True:
        devuelve un DataFrame con features por evento:
            ['event_id', 't0', 't1', 'dur_s',
             'max_abs_dfdt', 'max_abs_df'].
    """
    if df.empty:
        # Si no hay datos, devuelvo lista vacía o DF vacío consistente
        return [] if not return_features else pd.DataFrame(
            columns=["event_id", "t0", "t1", "dur_s", "max_abs_dfdt", "max_abs_df"]
        )

    # Ordena y limpia datos de entrada
    df = _ensure_sorted(df)

    # Derivada de la frecuencia
    df["dfdt"] = _derive_dfdt(df, fs=fs)

    # Máscara de excedencia en df/dt (pendiente)
    mask_dfdt = _threshold_mask(df["dfdt"], high_percentile=pctl_dfdt)

    # Máscara de excedencia en desviación de frecuencia respecto a la mediana
    f_med = df["frequency"].median()
    mask_df = _threshold_mask(df["frequency"] - f_med, high_percentile=pctl_df)

    # OR de criterios y alinear índice con tiempo
    mask = (mask_dfdt | mask_df).astype(bool)
    mask.index = pd.to_datetime(df["start_time"], utc=True)

    # Unión de huecos cortos en muestras
    join_gap = max(int(round(join_gap_s * fs)), 0)
    if join_gap > 0:
        mask = _merge_boolean_runs(mask, join_gap=join_gap)

    # Conversión de máscara a ventanas temporales
    events = _mask_to_windows(mask, fs=fs, min_duration_s=min_duration_s)

    if not return_features:
        return events

    # Construcción de features por evento
    rows: List[Dict[str, object]] = []
    st = pd.to_datetime(df["start_time"], utc=True)

    for i, (t0, t1) in enumerate(events):
        seg = df[(st >= t0) & (st <= t1)]
        rows.append({
            "event_id": i,
            "t0": pd.Timestamp(t0),
            "t1": pd.Timestamp(t1),
            "dur_s": (pd.Timestamp(t1) - pd.Timestamp(t0)).total_seconds(),
            "max_abs_dfdt": float(seg["dfdt"].abs().max()) if not seg.empty else 0.0,
            "max_abs_df": float((seg["frequency"].astype(float) - f_med).abs().max()) if not seg.empty else 0.0,
        })

    return pd.DataFrame(rows)


# -------------------------------------------------------------------------
# Detector ROBUSTO (MAD + histéresis + cierre + refractario + OR físicos)
# -------------------------------------------------------------------------

def _rolling_mad(series: pd.Series, win: int) -> pd.Series:
    """
    Calcula z-score robusto local para una serie temporal:

        z = |x - mediana(win)| / (1.4826 * MAD(win))

    usando ventanas deslizantes de longitud win (centradas).
    """
    # Trabajo sobre una copia asegurando tipo float
    s = pd.Series(series.values.astype(float), index=series.index)

    # Mediana local
    med = s.rolling(win, center=True, min_periods=max(3, win // 3)).median()
    # MAD local
    mad = (s - med).abs().rolling(win, center=True, min_periods=max(3, win // 3)).median()

    # Sigma robusta
    sigma = 1.4826 * mad

    # Si hay ceros o NaNs en sigma, los reemplazo por el mínimo sigma positivo
    if (sigma <= 0).any():
        pos = sigma[(sigma > 0) & sigma.notna()]
        repl = pos.min() if not pos.empty else 1e-6
        sigma = sigma.replace(0.0, np.nan).fillna(repl)

    z = (s - med).abs() / sigma
    return z.astype(float)


def _hysteresis_mask(score_hi: pd.Series, score_lo: pd.Series) -> pd.Series:
    """
    Histéresis (abre/cierra) con dos umbrales normalizados:

      - abre cuando score_hi >= 1
      - cierra cuando score_lo < 1

    Esto evita parpadeos cuando la señal oscila cerca del umbral.
    """
    hi = (score_hi >= 1.0).values
    lo = (score_lo >= 1.0).values

    m = np.zeros_like(hi, dtype=bool)
    on = False

    for i in range(len(hi)):
        if not on and hi[i]:
            # Flanco de subida: abro
            on = True
        elif on and not lo[i]:
            # Flanco de bajada: cierro cuando el score bajo cae por debajo de 1
            on = False
        m[i] = on

    return pd.Series(m, index=score_hi.index)


def _boolean_close(mask: pd.Series, join_gap: int) -> pd.Series:
    """
    Cierre morfológico 1D: dilatación + erosión.

    Une huecos cortos manteniendo bordes razonables:
      - Primero dilata para cerrar agujeros pequeños.
      - Luego erosiona para no "engordar" demasiado los segmentos.
    """
    if mask.sum() == 0 or join_gap <= 0:
        return mask

    m = mask.values.astype(bool)

    # Dilatación
    dil = m.copy()
    for g in range(1, join_gap + 1):
        dil |= np.concatenate((m[g:], np.zeros(g, dtype=bool)))
        dil |= np.concatenate((np.zeros(g, dtype=bool), m[:-g]))

    # Erosión (para revertir engorde excesivo)
    ero = dil.copy()
    for g in range(1, join_gap + 1):
        left = np.concatenate((np.zeros(g, dtype=bool), ~dil[:-g]))
        right = np.concatenate((~dil[g:], np.zeros(g, dtype=bool)))
        kill = left | right
        ero[kill] = False

    return pd.Series(ero, index=mask.index)


def _windows_from_mask(mask: pd.Series, min_samples: int, refractory: int) -> List[Tuple[int, int]]:
    """
    Convierte una máscara booleana (indexada por entero) en ventanas (i0, i1),
    aplicando:
      - duración mínima (min_samples),
      - período refractario (refractory) para evitar eventos superpuestos.
    """
    m = mask.values.astype(bool)

    # Buscar flancos de subida y bajada (0->1, 1->0)
    diff = np.diff(m.astype(int), prepend=0, append=0)
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0] - 1

    out: List[Tuple[int, int]] = []
    i = 0

    while i < len(starts):
        s, e = starts[i], ends[i]

        # Verificamos duración mínima
        if (e - s + 1) >= min_samples:
            out.append((s, e))
            # Saltar eventos cuyos inicios caen dentro del período refractario
            if refractory > 0:
                while i + 1 < len(starts) and starts[i + 1] <= e + refractory:
                    i += 1
        i += 1

    return out


def detect_events_robust(
    df: pd.DataFrame,              # DataFrame de entrada con al menos ['start_time', 'frequency'] (serie de frecuencia en Hz)
    fs: float = 10.0,              # Frecuencia de muestreo nominal (Hz) usada si no se puede estimar bien a partir de los timestamps
    win_s: float = 10.0,           # Tamaño de la ventana deslizante (seg) para calcular los z-scores robustos (MAD) de df/dt y Δf
    z_hi_dfdt: float = 3.5,        # Umbral alto de z-score para df/dt (pendiente) usado como "abrir" en la histéresis
    z_lo_dfdt: float = 2.0,        # Umbral bajo de z-score para df/dt (pendiente) usado como "cerrar" en la histéresis
    z_hi_df: float = 3.5,          # Umbral alto de z-score para Δf (desviación de frecuencia) usado como "abrir" en la histéresis
    z_lo_df: float = 2.0,          # Umbral bajo de z-score para Δf (desviación de frecuencia) usado como "cerrar" en la histéresis
    min_duration_s: float = 15.0,  # Duración mínima (seg) para aceptar un evento; descarta perturbaciones ultracortas
    join_gap_s: float = 0.6,       # Tamaño máximo del hueco (seg) entre tramos activos para unirlos en un mismo evento
    refractory_s: float = 2.0,     # Período refractario (seg) tras un evento para no contar otro que empiece demasiado cerca
    nominal_hz: Optional[float] = 50.0,  # Frecuencia nominal del sistema (Hz); si es None se usa la mediana de la serie como referencia
    threshold_dfdt_hz_s: float = 0.035,  # Umbral físico absoluto de |df/dt| (Hz/s) por encima del cual se considera pendiente "real"
    deadband_hz: float = 0.05,     # Ancho de la deadband (Hz): |Δf| por encima de este valor indica que salió de la banda muerta
    stdband_hz: float = 0.10,      # "Banda estándar" (Hz): excursión mediana de frecuencia, banda dentro de la cual se considera normal la excursión
) -> pd.DataFrame:

    """
    Detector robusto de eventos de frecuencia (orientado a operación RPF).

    Combina criterios estadísticos (z-score robusto) y físicos (umbral en
    |df/dt| y bandas sobre |Δf|), más un posprocesado morfológico y
    período refractario para obtener ventanas de evento estables.

    Devuelve un DataFrame con columnas:
        ['event_id','t0','t1','dur_s','max_abs_dfdt','max_abs_df','area_abs_df']
    """
    if df.empty:
        return pd.DataFrame(columns=[
            "event_id", "t0", "t1", "dur_s", "max_abs_dfdt", "max_abs_df", "area_abs_df"
        ])

    # Orden y limpieza
    df = _ensure_sorted(df)
    ts = pd.to_datetime(df["start_time"], utc=True)

    # Cálculo de fs efectivo (tolerando jitter en timestamps)
    fs_eff = _effective_fs(df, default_fs=fs)
    # Si difiere mucho del fs nominal, usamos el estimado
    fs_use = fs_eff if abs(fs_eff - fs) / max(fs, 1e-9) > 0.10 else fs

    # df/dt y desviación respecto a f_ref (nominal o mediana)
    df["dfdt"] = _derive_dfdt(df, fs=fs_use)
    f_ref = float(nominal_hz) if nominal_hz is not None else float(df["frequency"].median())
    dev = df["frequency"].astype(float) - f_ref
    dev_abs = dev.abs().to_numpy()

    # MAD local (z-scores robustos)
    win = max(5, int(round(win_s * fs_use)))
    z_dfdt = _rolling_mad(df["dfdt"], win=win)
    z_df = _rolling_mad(dev, win=win)

    # Histéresis por canal (df/dt y Δf)
    m_dfdt = _hysteresis_mask(z_dfdt / float(z_hi_dfdt), z_dfdt / float(z_lo_dfdt))
    m_df = _hysteresis_mask(z_df / float(z_hi_df), z_df / float(z_lo_df))

    # OR físicos: umbral absoluto en df/dt y bandas de frecuencia
    m_phys_dfdt = (df["dfdt"].abs() >= float(threshold_dfdt_hz_s))
    m_phys_dfdt.index = m_df.index  # alineamos índices
    m_absB = (dev_abs >= float(stdband_hz))   # excursión mediana en |Δf|
    m_absC = (dev_abs >= float(deadband_hz))  # sale de la deadband del generador

    # Fusión general de criterios en una sola máscara booleana
    mask = (m_dfdt | m_df | m_phys_dfdt | m_absB | m_absC)

    # Cierre morfológico para cerrar huecos cortos
    join_gap = max(0, int(round(join_gap_s * fs_use)))
    mask = _boolean_close(mask, join_gap=join_gap)

    # Ventanas aplicando duración mínima y período refractario
    min_len = int(np.ceil(min_duration_s * fs_use))
    refractory = max(0, int(round(refractory_s * fs_use)))
    idx_windows = _windows_from_mask(mask, min_samples=min_len, refractory=refractory)

    # ---- AJUSTE DE INICIO AL CRUCE DE DEADBAND (snap) ----
    # Cruces "salida de deadband": pasa de |Δf| <= deadband a |Δf| >= deadband
    open_band = (dev_abs >= float(deadband_hz))  # fuera de deadband
    crossings = np.flatnonzero(open_band[1:] & ~open_band[:-1]) + 1
    crossings_set = set(crossings.tolist())

    adjusted_windows: List[Tuple[int, int]] = []
    for s, e in idx_windows:
        # buscamos primer cruce dentro de [s, e]
        s_adj = None
        for k in range(max(s, 1), e + 1):
            if k in crossings_set:
                s_adj = k
                break
        # si NO hay cruce dentro de la ventana, DESCARTA el evento
        if s_adj is None:
            continue
        adjusted_windows.append((s_adj, e))

    # Features por evento (robustos)
    events: List[Dict[str, object]] = []
    for i, (s, e) in enumerate(adjusted_windows):
        if e < s:
            continue
        t0, t1 = ts.iloc[s], ts.iloc[e]
        seg = df.iloc[s:e + 1]
        if seg.empty:
            continue

        max_abs_dfdt = float(seg["dfdt"].abs().max())
        max_abs_df = float((seg["frequency"].astype(float) - f_ref).abs().max())
        # Área de |Δf| en el tiempo (medida de "energía" de la excursión)
        area_abs_df = float(np.trapezoid(
            (seg["frequency"].astype(float) - f_ref).abs().to_numpy(),
            dx=1.0 / fs_use
        ))

        events.append({
            "event_id": i,
            "t0": t0,
            "t1": t1,
            "dur_s": (t1 - t0).total_seconds(),
            "max_abs_dfdt": max_abs_dfdt,
            "max_abs_df": max_abs_df,
            "area_abs_df": area_abs_df,
        })

    return pd.DataFrame(events, columns=[
        "event_id", "t0", "t1", "dur_s", "max_abs_dfdt", "max_abs_df", "area_abs_df"
    ])


# -------------------------------------------------------------------------
# Métricas avanzadas de evento basadas SOLO en frecuencia
# -------------------------------------------------------------------------

def compute_event_features_from_freq(
    df_freq: pd.DataFrame,
    events_df: pd.DataFrame,
    *,
    f_ref: float = 50.0,
    deadband_hz: float = 0.05,
    stdband_hz: float = 0.10,
) -> pd.DataFrame:
    """
    Enriquecimiento de métricas de evento basadas SOLO en frecuencia.

    Pensado como "motor oficial" de features de frecuencia a nivel de evento,
    reutilizable desde el pipeline y desde futuros agentes (p. ej. IA supervisada).

    Añade columnas al DataFrame de eventos:

        - area_df_signed        : ∫ Δf(t) dt (área firmada)
        - area_df_positive      : ∫ max(Δf(t), 0) dt
        - area_df_negative      : ∫ max(-Δf(t), 0) dt
        - attack_time_s         : tiempo hasta el pico de |df/dt| (ataque)
        - decay_time_s          : dur_s - attack_time_s (relajación)
        - symmetry_ratio        : attack_time_s / decay_time_s
        - peak_df_time_offset_s : tiempo hasta el pico de |Δf|
        - peak_dfdt_time_offset_s: tiempo hasta el pico de |df/dt|
        - rms_df                : RMS de Δf en el evento
        - rms_dfdt              : RMS de df/dt en el evento
        - skewness_df           : asimetría de Δf
        - kurtosis_df           : curtosis de Δf
        - time_above_deadband   : tiempo con |Δf| > deadband_hz
        - time_above_stdband    : tiempo con |Δf| > stdband_hz
        - pct_above_deadband    : fracción de muestras con |Δf| > deadband_hz
        - num_zero_crossings_df : número de cruces de cero de Δf
        - num_sign_changes_dfdt : cambios de signo de df/dt

    Parámetros
    ----------
    df_freq : DataFrame
        Serie de frecuencia completa, con columnas ['start_time', 'frequency'].
    events_df : DataFrame
        DataFrame de eventos (típicamente salida de detect_events_robust y/o
        classify_events), con al menos columnas ['event_id', 't0', 't1', 'dur_s'].
    f_ref : float
        Frecuencia de referencia para definir Δf = f - f_ref. Por defecto 50 Hz.
    deadband_hz : float
        Ancho de deadband (banda muerta). Se usa para medir persistencia fuera de ella.
    stdband_hz : float
        "Banda estándar" de excursión normal. Se usa para medir tiempo por encima
        de excursiones medianas.

    Devuelve
    --------
    DataFrame
        Una copia de events_df con las nuevas columnas añadidas.
    """
    if events_df is None or len(events_df) == 0:
        return events_df

    # Copia para no modificar el original
    df_events = events_df.copy()

    # Asegurar timeseries limpia y ordenada
    df_freq = df_freq.copy()
    df_freq["start_time"] = pd.to_datetime(df_freq["start_time"], utc=True, errors="coerce")
    df_freq = df_freq.dropna(subset=["start_time", "frequency"]).sort_values("start_time")
    df_freq["frequency"] = df_freq["frequency"].astype(float)

    # Estimar fs efectivo y df/dt global
    fs_eff = _effective_fs(df_freq, default_fs=10.0)
    dt = 1.0 / fs_eff if fs_eff > 0 else 0.1
    df_freq["dfdt"] = _derive_dfdt(df_freq, fs=fs_eff if fs_eff > 0 else 10.0)

    # Desvío respecto a f_ref
    df_freq["dev"] = df_freq["frequency"] - float(f_ref)

    # Pre-cálculo auxiliar: index temporal
    df_freq = df_freq.set_index("start_time")

    # Contenedores de nuevas columnas
    new_cols: Dict[str, List[Any]] = {
        "area_df_signed": [],
        "area_df_positive": [],
        "area_df_negative": [],
        "attack_time_s": [],
        "decay_time_s": [],
        "symmetry_ratio": [],
        "peak_df_time_offset_s": [],
        "peak_dfdt_time_offset_s": [],
        "rms_df": [],
        "rms_dfdt": [],
        "skewness_df": [],
        "kurtosis_df": [],
        "time_above_deadband": [],
        "time_above_stdband": [],
        "pct_above_deadband": [],
        "num_zero_crossings_df": [],
        "num_sign_changes_dfdt": [],
    }

    for _, ev in df_events.iterrows():
        t0 = pd.Timestamp(ev["t0"])
        t1 = pd.Timestamp(ev["t1"])

        # Segmento de frecuencia que corresponde al evento
        seg = df_freq.loc[t0:t1]
        if seg.empty:
            # Si por alguna razón no hay datos, rellenar con NaN
            for k in new_cols:
                new_cols[k].append(np.nan)
            continue

        dev = seg["dev"].to_numpy()
        dfdt_seg = seg["dfdt"].to_numpy()
        n = len(seg)

        # Área firmada y separada (usar numpy.trapezoid para evitar deprecación de trapz)
        area_df_signed = float(np.trapezoid(dev, dx=dt))
        area_df_positive = float(np.trapezoid(np.clip(dev, 0, None), dx=dt))
        area_df_negative = float(np.trapezoid(np.clip(-dev, 0, None), dx=dt))

        # RMS
        rms_df = float(np.sqrt(np.mean(dev**2))) if n > 0 else np.nan
        rms_dfdt = float(np.sqrt(np.mean(dfdt_seg**2))) if n > 0 else np.nan

        # Skewness / kurtosis (usar pandas para robustez)
        dev_s = pd.Series(dev)
        skewness_df = float(dev_s.skew()) if n > 2 else np.nan
        kurtosis_df = float(dev_s.kurtosis()) if n > 3 else np.nan

        # Tiempos relativos de picos
        idx_peak_df = int(np.argmax(np.abs(dev)))
        idx_peak_dfdt = int(np.argmax(np.abs(dfdt_seg)))
        times = seg.index.to_pydatetime()
        t_peak_df = (times[idx_peak_df] - t0.to_pydatetime()).total_seconds()
        t_peak_dfdt = (times[idx_peak_dfdt] - t0.to_pydatetime()).total_seconds()

        # Persistencia fuera de bandas
        abs_dev = np.abs(dev)
        mask_dead = abs_dev > float(deadband_hz)
        mask_std = abs_dev > float(stdband_hz)
        time_above_deadband = float(mask_dead.sum() * dt)
        time_above_stdband = float(mask_std.sum() * dt)
        pct_above_deadband = float(mask_dead.mean()) if n > 0 else np.nan

        # Tiempos de ataque/relajación (aproximados)
        attack_time_s = max(t_peak_dfdt, 0.0)
        decay_time_s = max(ev["dur_s"] - attack_time_s, 0.0)
        symmetry_ratio = (attack_time_s / decay_time_s) if decay_time_s > 0 else np.nan

        # Conteos de oscilación
        # Cruces de cero de dev
        signs = np.sign(dev)
        nonzero = signs != 0
        signs_nz = signs[nonzero]
        if len(signs_nz) > 1:
            num_zero_crossings_df = int(np.sum(signs_nz[1:] * signs_nz[:-1] < 0))
        else:
            num_zero_crossings_df = 0

        # Cambios de signo en df/dt
        signs_dfdt = np.sign(dfdt_seg)
        nonzero_dfdt = signs_dfdt != 0
        signs_dfdt_nz = signs_dfdt[nonzero_dfdt]
        if len(signs_dfdt_nz) > 1:
            num_sign_changes_dfdt = int(np.sum(signs_dfdt_nz[1:] * signs_dfdt_nz[:-1] < 0))
        else:
            num_sign_changes_dfdt = 0

        # Registrar en los contenedores
        new_cols["area_df_signed"].append(area_df_signed)
        new_cols["area_df_positive"].append(area_df_positive)
        new_cols["area_df_negative"].append(area_df_negative)
        new_cols["attack_time_s"].append(attack_time_s)
        new_cols["decay_time_s"].append(decay_time_s)
        new_cols["symmetry_ratio"].append(symmetry_ratio)
        new_cols["peak_df_time_offset_s"].append(t_peak_df)
        new_cols["peak_dfdt_time_offset_s"].append(t_peak_dfdt)
        new_cols["rms_df"].append(rms_df)
        new_cols["rms_dfdt"].append(rms_dfdt)
        new_cols["skewness_df"].append(skewness_df)
        new_cols["kurtosis_df"].append(kurtosis_df)
        new_cols["time_above_deadband"].append(time_above_deadband)
        new_cols["time_above_stdband"].append(time_above_stdband)
        new_cols["pct_above_deadband"].append(pct_above_deadband)
        new_cols["num_zero_crossings_df"].append(num_zero_crossings_df)
        new_cols["num_sign_changes_dfdt"].append(num_sign_changes_dfdt)

    # Añadir columnas nuevas al DataFrame de eventos
    for k, v in new_cols.items():
        df_events[k] = v

    return df_events


# -------------------------------------------------------------------------
# Etiquetado de muestras por evento
# -------------------------------------------------------------------------

def tag_events(df: pd.DataFrame, events: Iterable[Tuple[pd.Timestamp, pd.Timestamp]]) -> pd.Series:
    """
    Devuelve una Serie 'event_id' alineada con df.index:

      - -1 si la muestra no cae en ninguna ventana.
      - 0..N-1 para cada ventana detectada (índice del evento).

    Útil para etiquetar cada muestra con el id del evento al que pertenece.
    """
    df = _ensure_sorted(df)
    if df.empty:
        return pd.Series([], dtype=int, name="event_id")

    events = list(events)
    if len(events) == 0:
        return pd.Series(np.full(len(df), -1, dtype=int), index=df.index, name="event_id")

    event_id = np.full(len(df), -1, dtype=int)
    st = pd.to_datetime(df["start_time"], utc=True)

    # Para cada evento, marco las muestras que caen dentro de [t0, t1]
    for i, (t0, t1) in enumerate(events):
        t0 = pd.Timestamp(t0)
        t1 = pd.Timestamp(t1)
        m = (st >= t0) & (st <= t1)
        event_id[m.to_numpy()] = i

    return pd.Series(event_id, index=df.index, name="event_id")


# -------------------------------------------------------------------------
# Clasificación A/B/C/D de eventos (UMBRALIZACIÓN CONSISTENTE)
# -------------------------------------------------------------------------

def classify_events(
    events_df: pd.DataFrame,
    *,
    deadband_hz: float = 0.05,   # D por fuera de: cruce de deadband (banda muerta dentro de la cual no se requiere RPF)
    stdband_hz: float = 0.10,    # C por fuera de: excursión mediana por amplitud (banda normal dentro de la cual se considera variación normal)
    thr_A_df: float = 0.30,      # A cond 1: gran excursión de frecuencia
    thr_B_df: float = 0.15,      # B cond 1: mediana excursión de frecuencia
    thr_A_dfdt: float = 0.035,   # A cond 2: gran pendiente
    thr_B_dfdt: float = 0.010    # B cond 2: mediana pendiente (umbral inferior)
) -> pd.DataFrame:
    """
    Clasifica eventos en prioridades A/B/C/D usando umbrales fijos.

    Nomenclatura:
      - max_abs_df   : máximo |Δf| del evento (excursión de frecuencia)
      - max_abs_dfdt : máximo |df/dt| del evento (pendiente de frecuencia)

    Reglas:

      - 'A' si:
            max_abs_df   > thr_A_df    y
            max_abs_dfdt > thr_A_dfdt
        (gran excursión Y gran pendiente en el evento)

      - 'B' si:
            max_abs_df   > thr_B_df  y
            max_abs_dfdt > thr_B_dfdt
        (evento "fuerte" en ambas dimensiones, pero sin exigir umbrales de A)

      - 'C' si:
            max_abs_df   > stdband_hz
        y NO cumple criterios de A ni B
        (excursión mediana pero dinámica suave)

      - 'D' si:
            max_abs_df   > deadband_hz
        y NO cumple criterios de A ni B ni C
        (cruza deadband, hasta la "banda estándar")

      - Eventos con max_abs_df < deadband_hz también se etiquetan como 'D'
        (microfluctuaciones claramente por debajo de deadband).

    Devuelve una **copia** del DataFrame con:
      - Columna 'priority' (A/B/C/D)
      - Columnas auxiliares con los umbrales usados para trazabilidad:
        'deadband_used', 'stdband_used',
        'thrA_df_used', 'thrA_dfdt_used', 'thrB_df_used', 'thrB_dfdt_used'
    """
    if events_df is None or len(events_df) == 0:
        # Devuelve DF vacío con columnas esperadas si no hay datos
        cols = list(getattr(events_df, "columns", []))
        out = pd.DataFrame(columns=cols + [
            "priority",
            "deadband_used", "stdband_used",
            "thrA_df_used", "thrA_dfdt_used", "thrB_df_used", "thrB_dfdt_used"
        ])
        return out

    # Trabajo sobre una copia para no modificar el original
    df = events_df.copy()

    # Aseguro presencia de las columnas necesarias para la clasificación
    for col in ("max_abs_df", "max_abs_dfdt"):
        if col not in df.columns:
            raise ValueError(f"classify_events: falta la columna requerida '{col}' en events_df.")

    # Normalizo a float por seguridad
    df["max_abs_df"] = df["max_abs_df"].astype(float)
    df["max_abs_dfdt"] = df["max_abs_dfdt"].astype(float)

    # Reglas de prioridad (A > B > C > D)
    def _cls(row: pd.Series) -> str:
        # Valores absolutos de excursión y pendiente (features del evento)
        df_abs = row["max_abs_df"]
        dfdt_abs = row["max_abs_dfdt"]

        # A: gran excursión Y gran pendiente (evento severo en ambas métricas)
        if (df_abs > thr_A_df) and (dfdt_abs > thr_A_dfdt):
            return "A"

        # B: excursión mediana + pendiente moderada (evento significativo)
        if (df_abs > thr_B_df) and (dfdt_abs > thr_B_dfdt):
            return "B"

        # C: excursión mediana por amplitud, pero pendiente baja
        #    (por orden, sabemos que no cumple A ni B)
        if df_abs > stdband_hz:
            return "C"

        # D: eventos que solo cruzan deadband o ni siquiera eso
        #    (microfluctuaciones o perturbaciones leves)
        if df_abs > deadband_hz:
            return "D"

        # Si está por debajo de deadband, también lo considero D (ruido)
        return "D"

    # Aplico la función de clasificación fila a fila
    df["priority"] = df.apply(_cls, axis=1)

    # Anexo umbrales usados (trazabilidad)
    df["deadband_used"] = float(deadband_hz)
    df["stdband_used"] = float(stdband_hz)
    df["thrA_df_used"] = float(thr_A_df)
    df["thrA_dfdt_used"] = float(thr_A_dfdt)
    df["thrB_df_used"] = float(thr_B_df)
    df["thrB_dfdt_used"] = float(thr_B_dfdt)

    return df
