"""Evaluación: corrida de políticas, líneas base, benchmarks y métricas (anualización con 365 días)."""
from pathlib import Path

import numpy as np
import pandas as pd

from env import CAPITAL, COST, BTCTradingEnv

SPX_CACHE = Path(__file__).resolve().parents[1] / "data" / "spx_daily.csv"
TRADE_COLS = ["decision_time", "entry_time", "exit_time", "side", "entry_price", "exit_price", "reason",
              "duration_h", "qty_btc", "notional_usdt", "gross_pnl", "cost_in", "cost_out", "costs",
              "net_pnl", "equity_before", "equity_after", "mae", "ambiguous"]


def run_policy(frame, policy, env_kwargs, env_cls=BTCTradingEnv):
    """Corre un episodio completo con `policy(obs)`; devuelve (bitácora, capital horario)."""
    e = env_cls(frame, **env_kwargs)
    obs, _ = e.reset(seed=0)
    done = False
    while not done:
        obs, _, term, trunc, _ = e.step(int(policy(obs)))
        done = term or trunc
    ts, eq = zip(*e.equity_path)
    return pd.DataFrame(e.trades, columns=TRADE_COLS), pd.Series(eq, index=pd.Index(ts), dtype=float)


def make_random(seed, n_actions=4):
    """Política aleatoria uniforme en {0..n_actions-1} (4 acciones en BTCTradingEnv, 3 en BarControlEnv)."""
    rng = np.random.default_rng(seed)
    return lambda obs: int(rng.integers(n_actions))


def always_long(obs):
    """Línea base: siempre pide largo (1); en posición mantiene, es decir, compra y mantiene en el entorno."""
    return 1


def always_flat(obs):
    """Línea base: siempre esperar."""
    return 0


def buy_and_hold(close, open_, cost=COST):
    """Capital horario de comprar al primer open y mantener; el costo de salida se aplica al último valor."""
    eq = CAPITAL * (1 - cost) / open_.iloc[0] * close
    eq.iloc[-1] *= 1 - cost
    return eq


def load_spx(start, end):
    """Cierre diario del S&P 500 (^GSPC, índice sin zona como los frames) entre start y end; cache en data/spx_daily.csv."""
    if not SPX_CACHE.exists():
        import yfinance as yf
        raw = yf.download("^GSPC", start="2017-01-01", end="2026-05-01", auto_adjust=False, progress=False)
        close = raw["Close"].squeeze().dropna().rename("close")
        if close.empty:
            raise RuntimeError("yfinance no devolvió datos de ^GSPC; no se escribe el cache")
        close.index = pd.to_datetime(close.index).rename("date")
        close.to_csv(SPX_CACHE)
    s = pd.read_csv(SPX_CACHE, index_col=0, parse_dates=True)["close"]
    return s.loc[pd.Timestamp(start) - pd.Timedelta(days=7):end]    # margen para el ffill en fines de semana


def _align(bench, index):
    """Benchmark diario con ffill sobre `index` (días de calendario); falla si no cubre el primer día."""
    b = daily(bench)
    b = b.reindex(b.index.union(index)).ffill().reindex(index)
    if b.isna().any():
        raise ValueError("el benchmark no cubre el periodo de la estrategia; cargar con más margen previo")
    return b


def spx_equity(close, start, end, cost=COST):
    """Capital del S&P 500 sobre los días de calendario start..end, desde el último cierre previo al inicio."""
    b = _align(close, pd.date_range(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize(), freq="D"))
    eq = CAPITAL * (1 - cost) * b / b.iloc[0]
    eq.iloc[-1] *= 1 - cost
    return eq


def daily(equity):
    """Último valor por día de calendario, relleno hacia adelante en días sin dato."""
    return equity.resample("D").last().ffill()


def _anchor(d):
    """Antepone CAPITAL el día de calendario previo al primero: capital antes de operar y de pagar costos."""
    return pd.concat([pd.Series(CAPITAL, [d.index[0] - pd.Timedelta(days=1)]), d])


def _ann_return(d):
    """Rendimiento anualizado con días de calendario sobre una serie diaria."""
    days = (d.index[-1] - d.index[0]).days
    return (d.iloc[-1] / d.iloc[0]) ** (365 / days) - 1


def _alpha(d, bench):
    """ann_return de la estrategia menos el del benchmark (ambos anclados en CAPITAL) sobre los mismos días."""
    if abs(bench.iloc[0] / (CAPITAL * (1 - COST)) - 1) > 0.05:
        raise ValueError("el benchmark debe ser una curva de capital que inicia en CAPITAL*(1-COST), no precios crudos")
    b = _align(bench, d.index[1:])
    return _ann_return(d) - _ann_return(_anchor(b))


def _ratio(num, den):
    """Cociente que da NaN si el denominador es 0 o NaN."""
    return num / den if den and np.isfinite(den) else np.nan


def metrics(equity, trades, benchmarks):
    """Métricas de la estrategia sobre capital diario anclado en CAPITAL y bitácora; `alpha_<nombre>` por benchmark."""
    d = _anchor(daily(equity))
    r = d.pct_change().dropna()
    days = (d.index[-1] - d.index[0]).days
    ann = _ann_return(d)
    max_dd = float((d / d.cummax() - 1).min())
    downside = np.sqrt(np.mean(np.minimum(r, 0) ** 2))
    n = len(trades)
    out = {
        "total_return": d.iloc[-1] / d.iloc[0] - 1, "ann_return": ann, "ann_vol": r.std() * np.sqrt(365),
        "sharpe": _ratio(r.mean(), r.std()) * np.sqrt(365),
        "sortino": _ratio(r.mean(), downside) * np.sqrt(365),
        "max_dd": max_dd, "calmar": _ratio(ann, abs(max_dd)),
        "hit_rate": (trades["net_pnl"] > 0).mean() if n else np.nan,
        "avg_duration_h": trades["duration_h"].mean() if n else np.nan,
        "turnover": ((trades["notional_usdt"] + trades["qty_btc"] * trades["exit_price"]).sum()
                     / d.mean() / (days / 365)) if n else 0.0,
        "n_trades": n}
    out.update({f"alpha_{k}": _alpha(d, b) for k, b in benchmarks.items()})
    return out


def aggregate(df, by):
    """Media y desviación estándar de las columnas numéricas agrupadas por `by`."""
    return df.groupby(by).agg(["mean", "std"])
