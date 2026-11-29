"""Figuras del pipeline: título, ejes y leyenda, letra grande (legible en diapositivas 16:9)."""
import functools
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

STYLE = {"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "legend.fontsize": 13,
         "xtick.labelsize": 13, "ytick.labelsize": 13, "lines.linewidth": 2.5}
FIGSIZE = (9, 5.4)    # 16:9 aproximado y pequeño: al entrar en la mitad de una diapositiva la letra sigue legible


def _styled(f):
    """Aplica STYLE solo durante la figura (otros módulos, p. ej. eda, cambian rcParams)."""
    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        with plt.rc_context(STYLE):
            return f(*args, **kwargs)
    return wrapper


def _save(fig, path):
    """Guarda la figura (con la leyenda fuera de los ejes incluida) y la cierra."""
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _concise_dates(ax):
    """Fechas cortas en el eje x (evita que se encimen)."""
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))


def _legend_below(ax, ncol=3):
    """Leyenda centrada debajo de los ejes, para no tapar las curvas."""
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=ncol, frameon=False)


@_styled
def training_curves(monitors, notes, path):
    """Recompensa por episodio (media móvil de 20) vs pasos, una línea por semilla; `notes` = (paso, texto, semilla o None).

    La línea vertical de una semilla usa el color de su curva; la de semilla None (fin de exploración) va en negro grueso.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE)
    colors = {}
    for seed, mon in monitors.items():
        m = pd.read_csv(mon, skiprows=1)
        line, = ax.plot(m["l"].cumsum(), m["r"].rolling(20, min_periods=1).mean(), label=f"semilla {seed}")
        colors[seed] = line.get_color()
    for step, text, seed in notes:
        if seed is None:
            ax.axvline(step, color="k", ls="--", lw=3.0, label=text)
        else:
            ax.axvline(step, color=colors[seed], ls=":", lw=2.5, label=text)
    ax.set(title=textwrap.fill("Curva de entrenamiento (media móvil de 20 episodios)", 40),
           xlabel="pasos de entrenamiento (decisiones)", ylabel="recompensa por episodio")
    _legend_below(ax, 2)
    _save(fig, path)


@_styled
def equity_curves(curves, path, title):
    """Curvas de capital; las series cuyo nombre contiene 'semilla' van delgadas con una sola entrada de leyenda."""
    fig, ax = plt.subplots(figsize=FIGSIZE)
    palette = iter(plt.get_cmap("tab10").colors)
    seeds_color, seeds_labeled = "tab:blue", False
    for name, s in curves.items():
        if "semilla" in name:
            label = None if seeds_labeled else name.split(" semilla")[0] + " (cada semilla)"
            ax.plot(s.index, s.values, lw=1.2, alpha=0.45, color=seeds_color, label=label)
            seeds_labeled = True
        else:
            ax.plot(s.index, s.values, lw=3.0, color=next(palette), label=name)
    ax.set(title=textwrap.fill(title, 55), xlabel="fecha (UTC)", ylabel="capital (USDT)")
    _concise_dates(ax)
    _legend_below(ax, 2)
    _save(fig, path)


@_styled
def drawdown_episode(close, trades, equity, start, end, path, title):
    """Panel superior: precio entre start y end con entradas (triángulos) y salidas (x) de las operaciones que se traslapan
    con la ventana; panel inferior: capital de la misma estrategia en la ventana."""
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9, 6.6), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    c = close.loc[start:end]
    ax.plot(c.index, c.values, color="k", lw=2.0, label="cierre BTCUSDT")
    t = trades[(trades["entry_time"] <= end) & (trades["exit_time"] >= start)]
    for side, marker in (("long", "^"), ("short", "v")):
        s = t[t["side"] == side]
        if len(s):
            ax.scatter(s["entry_time"], s["entry_price"], marker=marker, s=70, color="tab:blue", zorder=3, label=f"entrada {side}")
    if len(t):
        ax.scatter(t["exit_time"], t["exit_price"], marker="x", s=70, color="tab:red", zorder=3, label="salida")
    ax.set(title=textwrap.fill(title, 50), ylabel="precio (USDT)")
    ax.legend(loc="best")
    e = equity.loc[start:end]
    ax2.plot(e.index, e.values, color="tab:green", lw=3.0, label="capital de la estrategia")
    ax2.set(xlabel="fecha (UTC)", ylabel="capital (USDT)")
    ax2.legend(loc="best")
    _concise_dates(ax2)
    _save(fig, path)


@_styled
def bars(df, x, y, err, path, title, xlabel, ylabel):
    """Barras de df[y] por df[x] con barras de error df[err]; xlabel/ylabel son los rótulos de los ejes (y de la leyenda)."""
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.bar(df[x], df[y], yerr=df[err], capsize=6, label=ylabel)
    ax.axhline(0, color="k", lw=1.0)
    ax.set(title=textwrap.fill(title, 50), xlabel=xlabel, ylabel=textwrap.fill(ylabel, 30))
    ax.set_xticks(range(len(df)), [textwrap.fill(str(v), 12) for v in df[x]])
    _legend_below(ax, 1)
    _save(fig, path)
