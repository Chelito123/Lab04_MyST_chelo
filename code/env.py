"""Entorno semi-Markov: una transición dura hasta la siguiente época de decisión (espera, revisión o cierre)."""
import math
from typing import NamedTuple

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from data import FEATURES
from reward import contribution, trade_pnl

COST = 0.00125
CAPITAL = 10_000.0
WINDOW = 720
HOUR = pd.Timedelta(hours=1)


class Exit(NamedTuple):
    """Cierre de una operación: barra, precio, razón, MAE (fracción) y ambigüedad intrabarra."""
    j: int
    price: float
    reason: str
    mae: float
    ambiguous: bool


def _extreme(side: int, ohlc: np.ndarray, a: int, end: int, prior: float | None) -> float | None:
    """Peor precio (mínimo de lows en largo, máximo de highs en corto) de las barras a..end-1 junto con `prior`."""
    vals = [] if prior is None else [prior]
    if end > a:
        vals.append(ohlc[a:end, 2].min() if side == 1 else ohlc[a:end, 1].max())
    return _extreme_of(side, vals) if vals else None


def _extreme_of(side: int, vals: list) -> float:
    return (min if side == 1 else max)(vals)


def _mae(side: int, entry: float, ohlc: np.ndarray, a: int, j: int, price: float, with_bar_j: bool,
         prior: float | None = None) -> float:
    """Máxima excursión adversa (fracción de la entrada) hasta el cierre; `prior` cubre las barras anteriores a `a`."""
    worst = _extreme(side, ohlc, a, j + 1 if with_bar_j else j, prior)
    worst = _extreme_of(side, [price] if worst is None else [worst, price])
    return max(0.0, 1 - worst / entry) if side == 1 else max(0.0, worst / entry - 1)


def simulate_trade(ohlc: np.ndarray, i: int, side: int, H: int, sl: float, tp: float,
                   tp_first: bool = False, until: int | None = None, start: int | None = None,
                   worst: float | None = None) -> Exit | None:
    """Simula una operación abierta al open de la barra i hasta la barra `until` (por defecto el horizonte);
    sale por stop, objetivo u horizonte, o devuelve None si hasta `until` no hubo salida. Incremental: inspecciona
    desde `start` con `worst` = peor precio de las barras i..start-1 (resultado idéntico al de i)."""
    start = i if start is None else start
    last = i + H - 1 if until is None else min(until, i + H - 1)
    entry = ohlc[i, 0]
    stop = entry * (1 - side * sl)
    target = entry * (1 + side * tp)
    for j in range(start, last + 1):
        o, h, l, c = ohlc[j]
        if j > i and side * (o - stop) <= 0:
            return Exit(j, float(o), "stop", float(_mae(side, entry, ohlc, start, j, o, False, worst)), False)
        if j > i and side * (o - target) >= 0:
            return Exit(j, float(o), "take_profit", float(_mae(side, entry, ohlc, start, j, o, False, worst)), False)
        hit_stop = l <= stop if side == 1 else h >= stop
        hit_tp = h >= target if side == 1 else l <= target
        if hit_stop and (not hit_tp or not tp_first):
            return Exit(j, float(stop), "stop", float(_mae(side, entry, ohlc, start, j, stop, False, worst)), bool(hit_tp))
        if hit_tp:
            # MAE incluye la barra j: supuesto intrabarra conservador (el mínimo/máximo pudo ocurrir antes del toque)
            return Exit(j, float(target), "take_profit", float(_mae(side, entry, ohlc, start, j, target, True, worst)), bool(hit_stop))
    if last < i + H - 1:
        return None
    j = i + H - 1
    price = ohlc[j, 3]
    return Exit(j, float(price), "horizon", float(_mae(side, entry, ohlc, start, j, price, True, worst)), False)


class _FrameEnv(gym.Env):
    """Base común: arreglos del frame, ventana del episodio, observación y trayectoria de capital."""

    def __init__(self, frame, features, mode, window, cost, extra_dims):
        self.ohlc = frame[["open", "high", "low", "close"]].to_numpy(float)
        self.gap = frame["gap_h"].to_numpy(int)
        self.sigma = frame["sigma"].to_numpy(float)
        self.x = np.clip(frame[list(features)].to_numpy(np.float32), -5, 5)
        self.ts = frame.index
        if mode not in ("train", "eval"):
            raise ValueError(f"mode debe ser 'train' o 'eval', no {mode!r}")
        self.mode, self.window, self.cost = mode, window, cost
        self.obs_delay = 0
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(-5.0, 5.0, (self.x.shape[1] + 1 + extra_dims,), np.float32)

    def reset(self, seed=None, options=None):
        """Inicia el episodio: ventana aleatoria (train) o todo el frame (eval); capital inicial."""
        super().reset(seed=seed)
        n = len(self.ohlc)
        if self.mode == "train" and self.window is not None:
            w = min(self.window, n)
            start = int(self.np_random.integers(0, n - w + 1))
            self.end = start + w
        else:
            start, self.end = 0, n
        self.t = self.start = start
        self.equity = self.peak = CAPITAL
        self.trades, self.equity_path = [], [(self.ts[start], CAPITAL)]
        return self._obs(), {}

    def _obs(self):
        """Fila t - obs_delay (acotada al inicio del episodio; causal) + drawdown (+ extras de la subclase)."""
        row = max(self.t - self.obs_delay, self.start)
        dd = np.float32(max(self.equity / self.peak - 1.0, -1.0))
        return np.concatenate([self.x[row], [dd], self._extra()]).astype(np.float32)

    def _extra(self):
        return np.empty(0, np.float32)


class BTCTradingEnv(_FrameEnv):
    """Semi-Markov con 4 acciones (0 plano/mantener, 1 largo, 2 corto, 3 cerrar) y revisión cada k_review barras."""

    def __init__(self, frame, features=FEATURES, H=24, k_sl=1.0, k_tp=1.5, lam=0.0, k_review=6, mode="train",
                 window=WINDOW, tp_first=False, obs_delay=0, cost=COST):
        super().__init__(frame, features, mode, window, cost, 3)
        self.action_space = spaces.Discrete(4)
        if k_review < 1:
            raise ValueError("k_review debe ser >= 1")
        self.H, self.k_sl, self.k_tp, self.lam, self.k_review = H, k_sl, k_tp, lam, k_review
        self.tp_first, self.obs_delay = tp_first, obs_delay
        self._bad = np.concatenate([[0], np.cumsum(self.gap > 2)])    # huecos de más de 1 h faltante, acumulados

    def reset(self, seed=None, options=None):
        """Reinicia en plano."""
        self.pos, self.open = 0, None
        return super().reset(seed=seed, options=options)

    def _extra(self):
        """Estado físico: posición, P&L flotante (log x10, recortado a ±5) y tiempo en posición / H."""
        if self.pos == 0:
            return np.zeros(3, np.float32)
        o = self.open
        unreal = np.clip(10 * self.pos * math.log(self.ohlc[self.t, 3] / o["entry"]), -5, 5)
        return np.array([self.pos, unreal, (self.t - o["i"] + 1) / self.H], np.float32)

    def _can_open(self, t):
        """Se puede abrir si las H barras siguientes existen en el segmento y ninguna sigue a un hueco > 1 h."""
        return t + self.H < self.end and self._bad[t + self.H + 1] - self._bad[t + 1] == 0

    def step(self, action):
        """Una época de decisión: espera, abre, mantiene o cierra; devuelve (obs, c_n, terminated, truncated, info)."""
        t0, reward, tau = self.t, 0.0, None
        if self.pos == 0:
            invalid = action == 3 or (action != 0 and not self._can_open(t0))
            if action in (1, 2) and not invalid:
                self._open(t0, 1 if action == 1 else -1)
                reward = self._advance()
            else:
                tau, self.t = int(self.gap[t0 + 1]), t0 + 1
                self.equity_path.append((self.ts[self.t], self.equity))
        else:
            invalid = action in (1, 2)
            reward = self._close_next_open() if action == 3 else self._advance()
        if tau is None:
            tau = int((self.ts[self.t] - self.ts[t0]) // HOUR)
        self.peak = max(self.peak, self.equity)
        info = {"tau": tau, "invalid": bool(invalid), "equity": self.equity}
        truncated = bool(self.pos == 0 and self.t + self.H >= self.end)
        return self._obs(), reward, bool(self.equity <= 0), truncated, info

    def _open(self, t, side):
        """Fija la operación: entrada al open de t+1, stop y objetivo con la sigma (posiblemente retrasada) de t."""
        i, e0 = t + 1, self.equity
        s = self.sigma[max(t - self.obs_delay, self.start)] * math.sqrt(self.H)
        entry = self.ohlc[i, 0]
        self.pos = side
        self.open = {"i": i, "decision": t, "entry": entry, "e0": e0, "qty": e0 / entry, "cost_in": self.cost * e0,
                     "sl": self.k_sl * s, "tp": self.k_tp * s, "worst": None,
                     "stop": entry * (1 - side * self.k_sl * s), "target": entry * (1 + side * self.k_tp * s)}

    def _mark(self, k):
        """Capital marcado a mercado al close de la barra k dentro de la posición."""
        o = self.open
        self.equity_path.append((self.ts[k], o["e0"] - o["cost_in"] + self.pos * o["qty"] * (self.ohlc[k, 3] - o["entry"])))

    def _advance(self):
        """Avanza hasta k_review barras; si hay stop/objetivo/horizonte cierra y devuelve la contribución, si no 0."""
        o = self.open
        until = min(self.t + self.k_review, o["i"] + self.H - 1)
        first = self.t + 1
        ex = simulate_trade(self.ohlc, o["i"], self.pos, self.H, o["sl"], o["tp"], self.tp_first, until, first, o["worst"])
        for k in range(first, until + 1 if ex is None else ex.j):
            self._mark(k)
        if ex is None:
            o["worst"] = _extreme(self.pos, self.ohlc, first, until + 1, o["worst"])
            self.t = until
            return 0.0
        return self._finish(ex)

    def _close_next_open(self):
        """Cierre pedido por el agente: sale al open de la barra siguiente (costo de salida incluido)."""
        o, j = self.open, self.t + 1
        price = self.ohlc[j, 0]
        mae = _mae(self.pos, o["entry"], self.ohlc, j, j, price, False, o["worst"])
        # si el open ya cruzó un nivel, el stop/objetivo se activó antes que la orden de cierre
        reason = "stop" if self.pos * (price - o["stop"]) <= 0 else "take_profit" if self.pos * (price - o["target"]) >= 0 else "cierre"
        return self._finish(Exit(j, float(price), reason, float(mae), False))

    def _finish(self, ex):
        """Contabiliza el cierre: bitácora, capital, trayectoria y contribución terminal."""
        o, side, i = self.open, self.pos, self.open["i"]
        p = trade_pnl(o["e0"], side, o["entry"], ex.price, self.cost)
        self.equity = o["e0"] + p["net"]
        self.equity_path.append((self.ts[ex.j], self.equity))
        self.trades.append({
            "decision_time": self.ts[o["decision"]], "entry_time": self.ts[i], "exit_time": self.ts[ex.j],
            "side": "long" if side == 1 else "short", "entry_price": o["entry"], "exit_price": ex.price,
            "reason": ex.reason, "duration_h": (self.ts[ex.j] - self.ts[i]) // HOUR + (ex.reason != "cierre"),
            "qty_btc": p["qty"], "notional_usdt": p["notional"], "gross_pnl": p["gross"], "cost_in": p["cost_in"],
            "cost_out": p["cost_out"], "costs": p["costs"], "net_pnl": p["net"], "equity_before": o["e0"],
            "equity_after": self.equity, "mae": ex.mae, "ambiguous": ex.ambiguous})
        self.t, self.pos, self.open = ex.j, 0, None
        return contribution(o["e0"], max(self.equity, 1e-9), ex.mae, self.lam)    # piso 1e-9: evita log(<=0) si el capital se agota


class BarControlEnv(_FrameEnv):
    """Control barra por barra: la acción es la posición objetivo; recompensa por paso 100*log(E_t+1/E_t)."""

    def __init__(self, frame, features=FEATURES, mode="train", window=WINDOW, cost=COST):
        super().__init__(frame, features, mode, window, cost, 1)

    def reset(self, seed=None, options=None):
        """Reinicia en plano."""
        self.pos, self.open = 0, None
        return super().reset(seed=seed, options=options)

    def _extra(self):
        return np.array([self.pos], np.float32)

    def step(self, action):
        """Fija la posición {0 plano, 1 largo, -1 corto}, cobra el costo del cambio y avanza una barra."""
        t, new = self.t, (0, 1, -1)[action]
        e_pre, c = self.equity, self.cost
        if new != self.pos:
            self._close_open(t, e_pre)
            if new != 0:
                eb = e_pre * (1 - c) if self.pos != 0 else e_pre
                self.open = {"t": t, "side": new, "eb": eb, "cost_in": c * e_pre}
        r = self.ohlc[t + 1, 3] / self.ohlc[t, 3] - 1
        self.equity = max(e_pre * (1 - c * abs(new - self.pos)) * (1 + new * r), 0.0)
        self.pos, self.t = new, t + 1
        terminated, truncated = bool(self.equity <= 0), bool(self.t + 1 >= self.end)
        if (terminated or truncated) and self.pos != 0:                 # cierra la posición al final del episodio
            self._close_open(self.t, self.equity)
            self.equity *= 1 - c    # el costo de salida del cierre forzado entra en la última recompensa
            self.pos = 0
        self.peak = max(self.peak, self.equity)
        self.equity_path.append((self.ts[self.t], self.equity))
        reward = 100 * math.log(max(self.equity, 1e-9) / e_pre)         # piso 1e-9: evita log(<=0) si el capital se agota
        # shortcut: el retorno a través de un hueco de datos se trata como un solo paso (tau sí cuenta las horas de reloj); modelar hora a hora si el control se evalúa donde hay huecos largos
        info = {"tau": int(self.gap[t + 1]), "invalid": False, "equity": self.equity}
        return self._obs(), reward, terminated, truncated, info

    def _close_open(self, t, e_pre):
        """Si hay posición abierta, la registra en la bitácora con cierre al close de la barra t."""
        o = self.open
        if o is None:
            return
        e_after, ci, co = e_pre * (1 - self.cost), o["cost_in"], self.cost * e_pre
        entry = self.ohlc[o["t"], 3]    # rellena al close[t] como S18 §8 (BTCTradingEnv rellena al open[t+1]); el corto se rebalancea cada barra, así que qty_btc es el tamaño de entrada
        self.trades.append({
            "decision_time": self.ts[o["t"]], "entry_time": self.ts[o["t"]], "exit_time": self.ts[t],
            "side": "long" if o["side"] == 1 else "short", "entry_price": entry,
            "exit_price": self.ohlc[t, 3], "reason": "close", "duration_h": (self.ts[t] - self.ts[o["t"]]) // HOUR,
            "qty_btc": (o["eb"] - ci) / entry, "notional_usdt": o["eb"],
            "gross_pnl": e_pre - (o["eb"] - ci), "cost_in": ci, "cost_out": co, "costs": ci + co,
            "net_pnl": e_after - o["eb"], "equity_before": o["eb"], "equity_after": e_after,
            "mae": float("nan"), "ambiguous": False})
        self.open = None
