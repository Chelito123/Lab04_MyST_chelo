"""Análisis de las secciones 3.9 y 3.10: peores operaciones, drawdown, correlación, capacidad, deriva y costo de equilibrio."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, norm

import data
from data import FEATURES
from env import CAPITAL


def _close_state(w, close, H):
    """Estado físico en la última época de decisión antes de un cierre del agente (razón 'cierre'); NaN en las demás."""
    cols = {"state_close_time": pd.NaT, "state_close_position": np.nan, "state_close_float_pnl": np.nan, "state_close_time_frac": np.nan}
    out = pd.DataFrame(cols, index=w.index).astype({"state_close_time": "datetime64[ns]"})
    for i, t in w[w["reason"] == "cierre"].iterrows():
        pos = close.index.get_loc(t["exit_time"]) - 1      # el cierre se ejecuta al open de la barra siguiente a la decisión
        if pos < 0:
            continue
        entry_pos = close.index.get_loc(t["entry_time"])
        side = 1.0 if t["side"] == "long" else -1.0
        epoch = close.index[pos]
        out.loc[i, "state_close_time"] = epoch
        out.loc[i, "state_close_position"] = side
        out.loc[i, "state_close_float_pnl"] = float(np.clip(10 * side * np.log(close.iloc[pos] / t["entry_price"]), -5, 5))
        out.loc[i, "state_close_time_frac"] = (pos - entry_pos + 1) / H      # barras, como el entorno
    return out


def worst_trades(logs, raw, n, close, H):
    """Las n peores operaciones por P&L neto (sin repetir la misma entrada de un fold entre semillas), con las variables
    crudas en `decision_time`, el estado físico al abrir (posición, P&L flotante y tiempo valen 0) y, si las cerró el
    agente, el estado en la última época antes del cierre (`state_close_*`, con P&L flotante x10 recortado a ±5 como en el entorno)."""
    logs = logs.reset_index(drop=True)      # las bitácoras por semilla concatenadas repiten índices: el join multiplicaría filas
    peak = logs.groupby("seed")["equity_after"].transform(lambda e: e.cummax().shift(fill_value=CAPITAL).clip(lower=CAPITAL))
    logs = logs.assign(state_position=0.0, state_float_pnl=0.0, state_time_frac=0.0,
                       state_drawdown=logs["equity_before"] / peak - 1)
    w = logs.sort_values("net_pnl").drop_duplicates(["fold", "entry_time"]).head(n)
    state = raw.reindex(w["decision_time"])[FEATURES]
    state.index = w.index
    return w.join(state).join(_close_state(w, close, H))


def max_drawdown_window(equity):
    """(pico, fondo) del mayor drawdown de una serie de capital."""
    trough = (equity / equity.cummax()).idxmin()
    return equity[:trough].idxmax(), trough


def btc_correlation(equity, close):
    """Correlación de los rendimientos del capital con los de BTC (horaria y diaria) y beta diaria a BTC."""
    eq = equity.reindex(close.index.union(equity.index)).ffill().reindex(close.index)
    hourly = eq.pct_change().corr(close.pct_change())
    d = pd.concat([eq, close], axis=1).resample("D").last().pct_change()
    return {"hourly": float(hourly), "daily": float(d.iloc[:, 0].corr(d.iloc[:, 1])),
            "beta_daily": float(d.iloc[:, 0].cov(d.iloc[:, 1]) / d.iloc[:, 1].var())}


def exposure(trades, hours):
    """% del tiempo (horas del segmento) en largo, en corto y plano, según la duración de las operaciones."""
    long = trades.loc[trades["side"] == "long", "duration_h"].sum() / hours * 100
    short = trades.loc[trades["side"] == "short", "duration_h"].sum() / hours * 100
    return {"pct_long": float(long), "pct_short": float(short), "pct_flat": float(100 - long - short)}


def capacity(df_test, notionals=(1e6, 1e7, 1e8), funds=50):
    """Participación (nocional / volumen horario mediano en USDT de la prueba) e impacto sigma_h*sqrt(participación), Y = 1 (declarado).

    `viable` = participación <= 1 (cabe en una hora de volumen); `impact_frac` es fracción del precio (0.001 = 10 pb).
    """
    med = df_test["volume_usdt"].median()
    sigma_h = np.log(df_test["close"]).diff().std()
    rows = []
    for n in notionals:
        p = n / med
        rows.append({"notional_usdt": n, "participation": p, "impact_frac": sigma_h * np.sqrt(p), "viable": bool(p <= 1),
                     "funds": funds, "participation_funds": p * funds, "impact_funds_frac": sigma_h * np.sqrt(p * funds),
                     "viable_funds": bool(p * funds <= 1)})
    return pd.DataFrame(rows)


def feature_drift(train, test):
    """Estadístico KS de cada variable entre train y prueba, de mayor a menor."""
    rows = [{"feature": c, **dict(zip(("ks", "p_value"), ks_2samp(train[c].dropna(), test[c].dropna())))} for c in FEATURES]
    return pd.DataFrame(rows).sort_values("ks", ascending=False, ignore_index=True)


def break_even_cost(trades):
    """Costo por lado que anula el P&L bruto: suma(bruto) / suma(nocional de entrada + valor de salida); NaN si pierde aun sin costos."""
    gross = trades["gross_pnl"].sum()
    traded = (trades["notional_usdt"] + trades["qty_btc"] * trades["exit_price"]).sum()
    return float(gross / traded) if gross > 0 and traded > 0 else float("nan")


def window_return(equity, start, end):
    """Rendimiento de una serie de capital entre start y end (independiente del nivel inicial de la ventana)."""
    seg = equity.loc[start:end]
    return float(seg.iloc[-1] / seg.iloc[0] - 1)


def mirror_ohlcv(test, p0):
    """Tramo de prueba con los retornos log negados: precio' = p0^2 / precio; high' sale del low y low' del high."""
    m = test.copy()
    m["open"], m["close"] = p0 ** 2 / test["open"], p0 ** 2 / test["close"]
    m["high"], m["low"] = p0 ** 2 / test["low"], p0 ** 2 / test["high"]
    return m


def mirrored_test_frame(df, fold, fd):
    """Frame de entorno de la prueba espejo: variables causales recalculadas con q del fold y normalizadas con el train."""
    test = data.segment(df, fold, "test")
    before = df.loc[:data.segment(df, fold, "val").index[-1]]
    combined = pd.concat([before, mirror_ohlcv(test, before["close"].iloc[-1])])
    feats = data.make_features(combined, fd["q"]).loc[fd["test"].index]
    frame = combined.loc[fd["test"].index, ["open", "high", "low", "close", "gap_h"]].copy()
    frame["sigma"] = feats["sigma"]
    return frame.join(data.normalize(feats[FEATURES], fd["stats"]))


def sharpe_se(r):
    """(Sharpe anualizado, su error estándar) de rendimientos diarios, con la aproximación de Lo (2002) y 365 días."""
    sr = r.mean() / r.std()
    return float(sr * np.sqrt(365)), float(np.sqrt((1 + 0.5 * sr ** 2) / len(r)) * np.sqrt(365))


def block_bootstrap_ci(diff, block=7, n_boot=2000, seed=0, alpha=0.05):
    """(media anualizada, límite inferior, límite superior) de una serie diaria por bootstrap de bloques móviles de `block` días."""
    x = diff.to_numpy()
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(len(x) / block))
    starts = rng.integers(0, len(x) - block + 1, size=(n_boot, n_blocks))
    means = np.array([np.concatenate([x[s:s + block] for s in row])[:len(x)].mean() for row in starts]) * 365
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(x.mean() * 365), float(lo), float(hi)


EULER_GAMMA = 0.5772156649


def expected_max_sharpe(n, var):
    """E[max] de n Sharpes iid N(0, var) bajo la nula (Bailey y López de Prado 2014)."""
    return float(np.sqrt(var) * ((1 - EULER_GAMMA) * norm.ppf(1 - 1 / n) + EULER_GAMMA * norm.ppf(1 - 1 / (n * np.e))))


def psr(sr_ann, sr0_ann, n_days, skew=0.0, kurt=3.0):
    """Probabilistic Sharpe Ratio de `sr_ann` contra `sr0_ann` (ambos anualizados, 365 días) con n_days observaciones diarias."""
    sr, sr0 = sr_ann / np.sqrt(365), sr0_ann / np.sqrt(365)
    return float(norm.cdf((sr - sr0) * np.sqrt(n_days - 1) / np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)))


def reentry_cost(bh_return, always_long_return):
    """Lo que el gestor pierde por cerrar a la fuerza: comprar y mantener menos siempre largo a través del gestor."""
    return bh_return - always_long_return


def _val_days(fold):
    """Longitud real en días de la validación del fold, según data.FOLDS."""
    ini, fin = (pd.Timestamp(t) for t in data.FOLDS[fold]["val"])
    return int((fin - ini) / pd.Timedelta(days=1)) + 1


def selection_audit(art):
    """Auditoría del sesgo de selección por fold y algoritmo (DSR); `art` es la carpeta de artefactos. Devuelve DataFrame."""
    ms = pd.read_csv(art / "metrics_summary.csv")
    ms = ms[ms["fold"].isin(list(map(str, data.FOLDS)))].assign(fold=lambda d: d["fold"].astype(int)).set_index(["fold", "strategy"])["sharpe"]
    rows = []
    for k in data.FOLDS:
        path = art / f"validation_results_fold_{k}.csv"
        if not path.exists():
            continue
        v = pd.read_csv(path)
        v["sh0"] = v["sharpe"].fillna(0.0).where(v["n_trades"] >= 20, 0.0)      # regla D20
        T, var0 = _val_days(k), 365 / (_val_days(k) - 1)
        for algo, g in v.groupby("algo"):
            med = g.groupby("config")["sh0"].median()
            sel = g.loc[g["selected"], "config"].iloc[0]
            n_cfg, n_all = len(med), len(v)
            e_cfg, e_all = expected_max_sharpe(n_cfg, var0), expected_max_sharpe(n_all, var0)
            rows.append({"fold": k, "algo": algo, "config_seleccionada": sel, "val_days": T,
                         "val_sharpe_seleccionada": med[sel], "n_pruebas_configs": n_cfg, "n_pruebas_corridas": n_all,
                         "emax_null_configs": e_cfg, "emax_null_corridas": e_all, "psr_vs_0": psr(med[sel], 0.0, T),
                         "dsr_vs_emax_configs": psr(med[sel], e_cfg, T), "dsr_vs_emax_corridas": psr(med[sel], e_all, T),
                         "test_sharpe": ms.get((k, algo), np.nan),
                         "test_sharpe_fuente": "metrics_summary.csv: media de Sharpe por semilla",
                         "sd_sharpe_entre_semillas": g.groupby("config")["sh0"].std().mean(),
                         "sd_sharpe_entre_configs": med.std(), "skew_kurt": "supuesto normal (0, 3): sin retornos diarios guardados"})
    out = pd.DataFrame(rows)
    mean = out.groupby("algo", as_index=False).mean(numeric_only=True).assign(fold="mean", config_seleccionada="")
    mean["test_sharpe_fuente"] = "promedio de folds (la fila mean de metrics_summary difiere si algún fold falta)"
    return pd.concat([out, mean], ignore_index=True)


def structural_cost(art):
    """Costo estructural del gestor en prueba por fold y algoritmo: B&H vs siempre largo vs agente, operaciones, costos y pb."""
    ms = pd.read_csv(art / "metrics_summary.csv")
    ret = ms[ms["fold"].isin(list(map(str, data.FOLDS)))].assign(fold=lambda d: d["fold"].astype(int)).set_index(["fold", "strategy"])
    rows = []
    for k in data.FOLDS:
        path = art / f"trade_log_fold_{k}.csv"
        if not path.exists():
            continue
        t = pd.read_csv(path)
        bh, al = ret.loc[(k, "btc_bh"), "total_return"], ret.loc[(k, "always_long"), "total_return"]
        for algo, g in t.groupby("algo"):
            seeds, notional = g["seed"].nunique(), g["notional_usdt"].sum()
            rows.append({"fold": k, "algo": algo, "bh_return": bh, "always_long_return": al,
                         "costo_reentrada_siempre_largo": reentry_cost(bh, al), "agent_return": ret.loc[(k, algo), "total_return"],
                         "n_trades_always_long": ret.loc[(k, "always_long"), "n_trades"], "n_trades_agent": len(g) / seeds,
                         "costs_usdt": g["costs"].sum() / seeds, "costs_pct_capital": g["costs"].sum() / seeds / CAPITAL * 100,
                         "gross_bp_per_trade": g["gross_pnl"].sum() / notional * 1e4, "cost_bp_per_trade": g["costs"].sum() / notional * 1e4})
    out = pd.DataFrame(rows)
    mean = out.groupby("algo", as_index=False).mean(numeric_only=True).assign(fold="mean")
    return pd.concat([out, mean], ignore_index=True)


def write_cost_audits(art):
    """Escribe selection_audit.csv y structural_cost.csv en `art`; se salta limpio si faltan insumos. Uso: python -c "..." o main.stage_cost_audits."""
    needed = ["sharpe_significance.csv", "metrics_summary.csv"]
    if not all((art / f).exists() for f in needed) or not any(art.glob("validation_results_fold_*.csv")):
        return False
    selection_audit(art).to_csv(art / "selection_audit.csv", index=False)
    structural_cost(art).to_csv(art / "structural_cost.csv", index=False)
    return True
