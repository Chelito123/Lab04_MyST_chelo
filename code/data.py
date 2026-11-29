"""Carga y limpieza del CSV horario de BTCUSDT y definición de los folds walk-forward."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

EWMA_LAMBDA = 0.94
FAMILIES = {
    "momentum": ["ret_1h", "ret_24h", "ret_168h", "dist_sma168", "rsi_14"],
    "volatility": ["log_rv_24", "log_rv_168", "log_gk_24", "vol_ratio"],
    "volume": ["vlm_z"],
    "calendar": ["hour_sin", "hour_cos"],
    "belief": ["kf_z", "kf_logsd"],
}
FEATURES = [c for cols in FAMILIES.values() for c in cols]

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "Binance_BTCUSDT_1h.csv"

_INICIO = "2017-08-17"
FOLDS = {
    1: {"train": (_INICIO, "2021-12-31 23:00"), "val": ("2022-01-01", "2022-12-31 23:00"),
        "test": ("2023-01-01", "2023-12-31 23:00")},
    2: {"train": (_INICIO, "2022-12-31 23:00"), "val": ("2023-01-01", "2023-12-31 23:00"),
        "test": ("2024-01-01", "2024-12-31 23:00")},
    3: {"train": (_INICIO, "2023-12-31 23:00"), "val": ("2024-01-01", "2024-12-31 23:00"),
        "test": ("2025-01-01", "2025-12-31 23:00")},
    4: {"train": (_INICIO, "2024-12-31 23:00"), "val": ("2025-01-01", "2025-12-31 23:00"),
        "test": ("2026-01-01", "2026-04-26 23:00")},
}


def load_ohlcv(path=CSV_PATH):
    """Lee el CSV, redondea marcas a la hora, quita duplicados y calcula gap_h.

    Aborta con ValueError si una marca duplicada trae OHLC distinto (el volumen no cuenta).
    `floored` cuenta las barras únicas (tras quitar duplicados) cuya marca traía minutos o segundos.
    """
    raw = pd.read_csv(path, skiprows=1)
    ts = pd.to_datetime(raw["Date"], format="mixed")
    floored = ts.dt.floor("h")
    df = pd.DataFrame({"ts": floored, "open": raw["Open"], "high": raw["High"], "low": raw["Low"],
                       "close": raw["Close"], "volume": raw["Volume BTC"],
                       "volume_usdt": raw["Volume USDT"]})
    dup = df.duplicated("ts", keep="first")
    conflicto = df.duplicated(["ts", "open", "high", "low", "close"]) != dup
    if conflicto.any():
        raise ValueError("barras duplicadas con OHLC distinto: "
                         f"{list(df.loc[dup & ~df.duplicated(['ts', 'open', 'high', 'low', 'close']), 'ts'].head(3))}")
    df = df[~dup].sort_values("ts").set_index("ts")
    df["gap_h"] = (df.index.to_series().diff() / pd.Timedelta(hours=1)).fillna(1).astype(int)
    span = int((df.index[-1] - df.index[0]) / pd.Timedelta(hours=1)) + 1
    df.attrs["cleaning"] = {"raw_rows": len(raw), "duplicates_dropped": int(dup.sum()),
                            "floored": int((ts != floored)[~dup].sum()), "rows": len(df),
                            "missing_hours": span - len(df)}
    return df


def segment(df, fold, part):
    """Devuelve el tramo (train/val/test) del fold, extremos inclusivos."""
    inicio, fin = FOLDS[fold][part]
    return df.loc[inicio:fin]


def _filter(r, obs_var, q):
    """Filtro de nivel local en floats de Python; devuelve (mu, P, -log-verosimilitud)."""
    n = len(r)
    mu_out, p_out = [0.0] * n, [0.0] * n
    mu, p, nll = 0.0, 1e-4, 0.0
    for t in range(n):
        p += q
        y, rv = r[t], obs_var[t]
        if y == y:  # observación disponible (no NaN)
            s = p + rv
            v = y - mu
            nll += math.log(s) + v * v / s
            k = p / s
            mu += k * v
            p *= 1 - k
        mu_out[t], p_out[t] = mu, p
    return np.array(mu_out), np.array(p_out), nll


def kalman_drift(r, obs_var, q):
    """Deriva local por Kalman: devuelve (mu_t, P_t) posteriores con información hasta t."""
    mu, p, _ = _filter(r.tolist(), obs_var.tolist(), q)
    return mu, p


def fit_kalman_q(r, obs_var):
    """Estima q por máxima verosimilitud (error de predicción), log10 q en [-14, -6]."""
    r, obs_var = r.tolist(), obs_var.tolist()
    res = minimize_scalar(lambda e: _filter(r, obs_var, 10.0 ** e)[2], bounds=(-14, -6),
                          method="bounded")
    return 10.0 ** res.x


def _returns_sigma(df):
    """Retorno log por hora, sigma EWMA y varianza de observación sigma_{t-1}^2 (causales)."""
    # dividir entre sqrt(gap_h) pone cada retorno en escala por hora cuando faltan barras
    r = np.log(df["close"]).diff() / np.sqrt(df["gap_h"])
    sigma = np.sqrt((r ** 2).ewm(alpha=1 - EWMA_LAMBDA, adjust=False).mean())
    # primer valor sin sigma previo: constante finita causal (varianza horaria típica de BTC)
    obs_var = (sigma ** 2).shift(1).fillna(1e-4)
    return r, sigma, obs_var


@np.errstate(divide="ignore", invalid="ignore")
def make_features(df, q):
    """Variables causales (FEATURES + sigma) con el mismo índice que df; q = ruido de deriva."""
    # shortcut: ventanas en barras; en un hueco abarcan más horas de reloj, se reporta el % afectado; reindexar si es relevante
    close = df["close"]
    r, sigma, obs_var = _returns_sigma(df)
    f = pd.DataFrame(index=df.index)
    f["ret_1h"] = r
    for k in (24, 168):
        f[f"ret_{k}h"] = np.log(close / close.shift(k))
    f["dist_sma168"] = np.log(close / close.rolling(168).mean())
    up, down = r.clip(lower=0), (-r).clip(lower=0)
    rs = up.ewm(alpha=1 / 14, adjust=False).mean() / down.ewm(alpha=1 / 14, adjust=False).mean()
    f["rsi_14"] = 100 - 100 / (1 + rs)
    for k in (24, 168):
        f[f"log_rv_{k}"] = np.log(r.rolling(k).std())
    gk = 0.5 * np.log(df["high"] / df["low"]) ** 2 - (2 * np.log(2) - 1) * np.log(close / df["open"]) ** 2
    f["log_gk_24"] = 0.5 * np.log(gk.rolling(24).mean())
    f["vol_ratio"] = f["log_rv_24"] - f["log_rv_168"]
    lv = np.log1p(df["volume"])
    f["vlm_z"] = (lv - lv.rolling(168).mean()) / lv.rolling(168).std()
    f["hour_sin"] = np.sin(2 * np.pi * df.index.hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * df.index.hour / 24)
    mu, p = kalman_drift(r.to_numpy(), obs_var.to_numpy(), q)
    f["kf_z"] = mu / np.sqrt(p)
    f["kf_logsd"] = np.log(np.sqrt(p))
    f["sigma"] = sigma
    return f[FEATURES + ["sigma"]].replace([np.inf, -np.inf], np.nan)


def forward_target(close, h=24):
    """Retorno log a h barras hacia adelante; solo para el análisis exploratorio (no es variable)."""
    return np.log(close.shift(-h) / close)


def fit_normalizer(feats):
    """Media y desviación por variable (filas mean/std), calculadas solo con las filas dadas."""
    return pd.DataFrame({"mean": feats.mean(), "std": feats.std()}).T


def normalize(feats, stats):
    """Z-score con estadísticas congeladas, recortado a [-5, 5]."""
    return ((feats - stats.loc["mean"]) / stats.loc["std"]).clip(-5, 5)


def build_fold(df, fold):
    """Prepara un fold: q de Kalman y estadísticas solo del train; train/val/test normalizados."""
    r, _, obs_var = _returns_sigma(df)
    tr = segment(df, fold, "train").index
    q = fit_kalman_q(r.loc[tr].to_numpy(), obs_var.loc[tr].to_numpy())
    feats = make_features(df, q)
    raw = feats.loc[tr[0]:segment(df, fold, "test").index[-1]]
    bad = raw[FEATURES].isna().any(axis=1).to_numpy()
    warm = int(np.argmin(bad))  # filas de calentamiento: solo un bloque inicial puede ser NaN
    if bad[warm:].any():
        raise ValueError("NaN/inf en FEATURES después del calentamiento (p. ej. barras planas)")
    clean = raw.iloc[warm:]
    stats = fit_normalizer(clean.loc[clean.index.isin(tr), FEATURES])
    out = {"raw": raw, "stats": stats, "q": q}
    for part in ("train", "val", "test"):
        idx = clean.index.intersection(segment(df, fold, part).index)
        frame = df.loc[idx, ["open", "high", "low", "close", "gap_h"]].copy()
        frame["sigma"] = clean.loc[idx, "sigma"]
        out[part] = frame.join(normalize(clean.loc[idx, FEATURES], stats))
    return out
