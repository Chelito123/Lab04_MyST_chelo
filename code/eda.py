"""EDA: autocorrelación, raíz unitaria (ADF/KPSS), regímenes alcista/bajista y análisis de variables."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats
from sklearn.feature_selection import mutual_info_regression

from adfvalues import mackinnonp
from data import FEATURES

MI_ROWS = 20_000
ADF_MAXLAG_HOURLY = 24
REGIME_THRESHOLD = 0.50
_KPSS_STAT = [0.347, 0.463, 0.574, 0.739]
_KPSS_P = [0.10, 0.05, 0.025, 0.01]
_NOTE = "ADF/KPSS sobre la serie diaria (ultimo valor del dia); MI sobre submuestra fija de 20,000 filas"


def acf(x, nlags):
    """Autocorrelación muestral de 0 a nlags (el rezago 0 vale 1)."""
    x = np.asarray(x, float)
    x = x - x.mean()
    c = np.array([x[:len(x) - k] @ x[k:] for k in range(nlags + 1)])
    return c / c[0]


def ljung_box(x, lags):
    """Estadístico Q de Ljung-Box y su p-valor (chi-cuadrada con `lags` g.l.)."""
    n = len(x)
    r = acf(x, lags)[1:]
    q = n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, lags + 1)))
    return float(q), float(stats.chi2.sf(q, lags))


def _ols(y, x):
    """Devuelve (coeficientes, suma de cuadrados de residuales, errores estándar)."""
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    ssr = float(resid @ resid)
    dof = len(y) - x.shape[1]
    cov = ssr / dof * np.linalg.pinv(x.T @ x)
    return beta, ssr, np.sqrt(np.diag(cov))


def _adf_design(x, lag):
    """Arma la regresión ADF (con constante) con `lag` diferencias rezagadas."""
    dx = np.diff(x)
    cols = [x[lag:-1]] + [dx[lag - k:-k] for k in range(1, lag + 1)]
    cols.append(np.ones(len(dx) - lag))
    return dx[lag:], np.column_stack(cols)


def adf(x, maxlag=None):
    """ADF con constante, rezagos por AIC hasta `maxlag` (Schwert si None): (estadístico, p MacKinnon)."""
    x = np.asarray(x, dtype=float)
    if maxlag is None:
        maxlag = min(len(x) // 2 - 2, int(np.ceil(12.0 * (len(x) / 100.0) ** 0.25)))
    n_common = len(x) - 1 - maxlag
    best_aic, best_lag = np.inf, 0
    for lag in range(maxlag + 1):
        y, design = _adf_design(x, lag)
        _, ssr, _ = _ols(y[-n_common:], design[-n_common:])
        aic = n_common * np.log(ssr / n_common) + 2 * design.shape[1]
        if aic < best_aic:
            best_aic, best_lag = aic, lag
    y, design = _adf_design(x, best_lag)
    beta, _, se = _ols(y, design)
    stat = float(beta[0] / se[0])
    return stat, float(mackinnonp(stat, regression="c", N=1))


def kpss(x):
    """KPSS de nivel (H0: estacionaria), rezagos int(12(n/100)^0.25); p interpolado en [0.01, 0.10]."""
    e = np.asarray(x, float)
    e = e - e.mean()
    n = len(e)
    nl = int(12 * (n / 100) ** 0.25)
    s2 = e @ e / n + 2 * sum((1 - k / (nl + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, nl + 1))
    stat = float(np.sum(np.cumsum(e) ** 2) / (n ** 2 * s2))
    return stat, float(np.interp(stat, _KPSS_STAT, _KPSS_P))


def _leg_stats(close, i, j, kind):
    """Fila de régimen para el tramo [i, j] del cierre diario."""
    seg = close.iloc[i:j + 1]
    r = np.log(seg).diff().dropna()
    return {"start": seg.index[0], "end": seg.index[-1], "kind": kind,
            "total_return": seg.iloc[-1] / seg.iloc[0] - 1,
            "ann_vol": float(r.std() * np.sqrt(365)) if len(r) > 1 else np.nan,
            "max_dd": float((seg / seg.cummax() - 1).min())}


def regimes(close_daily, threshold=0.20):
    """Tramos alcistas/bajistas: cambian al caer `threshold` desde el máximo o subir desde el mínimo."""
    c = close_daily.to_numpy()
    hi = lo = 0
    kind, start, legs = None, 0, []
    for t in range(1, len(c)):
        if c[t] > c[hi]:
            hi = t
        if c[t] < c[lo]:
            lo = t
        if kind is None:
            if c[t] >= c[lo] * (1 + threshold):
                kind, hi = "bull", t
            elif c[t] <= c[hi] * (1 - threshold):
                kind, lo = "bear", t
        elif kind == "bull" and c[t] <= c[hi] * (1 - threshold):
            legs.append((start, hi, "bull"))
            start, kind, lo = hi, "bear", t
        elif kind == "bear" and c[t] >= c[lo] * (1 + threshold):
            legs.append((start, lo, "bear"))
            start, kind, hi = lo, "bull", t
    legs.append((start, len(c) - 1, kind or "bull"))
    return pd.DataFrame([_leg_stats(close_daily, i, j, k) for i, j, k in legs])


def feature_analysis(feats, target):
    """Tabla por variable: MI, Pearson, Spearman, acf1 y ADF/KPSS (serie diaria, ver `note`)."""
    data = pd.concat([feats[FEATURES], target.rename("y")], axis=1).dropna()
    if len(data) > MI_ROWS:
        data = data.sample(MI_ROWS, random_state=0)
    mi = mutual_info_regression(data[FEATURES], data["y"], random_state=0)
    rows = []
    for col, m in zip(FEATURES, mi):
        both = pd.concat([feats[col], target.rename("y")], axis=1).dropna()
        x = feats[col].dropna()
        a, k = (f(x.resample("D").last().dropna().to_numpy()) for f in (adf, kpss))
        rows.append({"feature": col, "mi": m, "pearson": both[col].corr(both["y"]),
                     "spearman": both[col].corr(both["y"], method="spearman"),
                     "acf1": acf(x.to_numpy(), 1)[1], "adf_stat": a[0], "adf_p": a[1],
                     "kpss_stat": k[0], "kpss_p": k[1], "note": _NOTE})
    return pd.DataFrame(rows)


def _table(ax, cells, labels):
    """Dibuja una tabla de texto en ejes sin marco."""
    ax.axis("off")
    t = ax.table(cellText=cells, colLabels=labels, loc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(11)
    t.scale(1, 1.6)


def _page_prices(pdf, close_d, reg, n20):
    """Página 1: log-precio con regímenes sombreados y tabla de regímenes."""
    fig, (ax, tab) = plt.subplots(2, 1, figsize=(11, 8.5), gridspec_kw={"height_ratios": [3, 2]})
    ax.plot(close_d.index, np.log(close_d), color="k", lw=0.8, label="log precio")
    colors = {"bull": "tab:green", "bear": "tab:red"}
    for _, g in reg.iterrows():
        ax.axvspan(g["start"], g["end"], color=colors[g["kind"]], alpha=0.2)
    for kind, label in (("bull", "alcista"), ("bear", "bajista")):
        ax.fill_between([], [], [], color=colors[kind], alpha=0.2, label=label)
    ax.set(title=f"BTCUSDT: log precio y regímenes (regla 50%: {len(reg)} tramos; regla 20%: {n20} tramos)", xlabel="fecha", ylabel="log(precio)")
    ax.legend(fontsize=11)
    cells = [[str(r.start.date()), str(r.end.date()), r.kind, f"{r.total_return:.1%}",
              f"{r.ann_vol:.1%}", f"{r.max_dd:.1%}"] for r in reg.itertuples()]
    _table(tab, cells, ["inicio", "fin", "tipo", "retorno", "vol anual", "max DD"])
    pdf.savefig(fig)
    plt.close(fig)


def _page_distribution(pdf, r):
    """Página 2: histograma de r contra normal y QQ; curtosis."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5))
    a.hist(r, bins=200, density=True, label="retornos horarios")
    g = np.linspace(r.min(), r.max(), 400)
    a.plot(g, stats.norm.pdf(g, r.mean(), r.std()), "r", label="normal")
    a.set(yscale="log", ylim=(1e-3, None), title=f"Histograma de r (curtosis exceso {stats.kurtosis(r):.1f})",
          xlabel="retorno log horario", ylabel="densidad")
    a.legend(fontsize=11)
    stats.probplot(r, dist="norm", plot=b)
    b.set(title="QQ-plot de r contra normal", xlabel="cuantiles teóricos", ylabel="cuantiles muestrales")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def _page_acf(pdf, r):
    """Página 3: ACF de r, |r| y r^2 hasta 200 rezagos con Ljung-Box."""
    fig, axs = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    band = 1.96 / np.sqrt(len(r))
    for ax, (name, x) in zip(axs, {"r": r, "|r|": r.abs(), "r^2": r ** 2}.items()):
        q, p = ljung_box(x.to_numpy(), 200)
        ax.bar(range(1, 201), acf(x.to_numpy(), 200)[1:], label=f"ACF (Ljung-Box Q={q:.0f}, p={p:.3g})")
        ax.axhline(band, color="r", ls="--", lw=0.8, label="banda 95%")
        ax.axhline(-band, color="r", ls="--", lw=0.8)
        ax.set(ylabel="autocorrelación", title=f"ACF de {name}")
        ax.legend(fontsize=11)
    axs[-1].set_xlabel("rezago (horas)")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def _page_unit_root(pdf, close, r):
    """Página 4: tabla ADF/KPSS de log precio, r y |r|."""
    cells = []
    for name, x in {"log precio": np.log(close), "r": r, "|r|": r.abs()}.items():
        a, k = adf(x.to_numpy(), None if name == "log precio" else ADF_MAXLAG_HOURLY), kpss(x.to_numpy())
        cells.append([name, f"{a[0]:.3f}", f"{a[1]:.4f}", f"{k[0]:.3f}", f"{k[1]:.3f}"])
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.set_title("Raíz unitaria (ADF: H0 raíz unitaria, maxlag=24 en r y |r|; KPSS: H0 estacionaria)")
    _table(ax, cells, ["serie", "ADF", "ADF p", "KPSS", "KPSS p"])
    pdf.savefig(fig)
    plt.close(fig)


def _page_hour(pdf, r):
    """Página 5: |r| medio por hora del día (UTC)."""
    m = r.abs().groupby(r.index.hour).mean()
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(m.index, m.values, label="|r| medio")
    ax.set(title="|r| medio por hora del día (UTC)", xlabel="hora", ylabel="|r| medio")
    ax.legend(fontsize=11)
    pdf.savefig(fig)
    plt.close(fig)


def _page_yearly_vol(pdf, r):
    """Página 6: volatilidad anualizada por año."""
    v = r.groupby(r.index.year).std() * np.sqrt(24 * 365)
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(v.index.astype(str), v.values, label="vol anualizada")
    ax.set(title="Volatilidad anualizada por año", xlabel="año", ylabel="desv. est. anualizada")
    ax.legend(fontsize=11)
    pdf.savefig(fig)
    plt.close(fig)


def build_eda_pdf(df_train, path):
    """Escribe el PDF de EDA (6 páginas) con el train y regresa la tabla de regímenes."""
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11})
    close_d = df_train["close"].resample("D").last().dropna()
    r = np.log(df_train["close"]).diff().dropna()
    reg = regimes(close_d, REGIME_THRESHOLD)
    n20 = len(regimes(close_d))
    with PdfPages(path) as pdf:
        _page_prices(pdf, close_d, reg, n20)
        _page_distribution(pdf, r)
        _page_acf(pdf, r)
        _page_unit_root(pdf, df_train["close"], r)
        _page_hour(pdf, r)
        _page_yearly_vol(pdf, r)
    return reg
