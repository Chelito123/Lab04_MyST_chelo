"""Contabilidad de una operación y contribución a la recompensa."""
import math


def trade_pnl(equity: float, side: int, entry: float, exit: float, cost: float) -> dict:
    """P&L bruto, costos (por lado) y neto de una operación con todo el capital."""
    qty = equity / entry
    gross = side * qty * (exit - entry)
    cost_in = cost * equity
    cost_out = cost * qty * exit
    return {"qty": qty, "notional": equity, "gross": gross, "cost_in": cost_in,
            "cost_out": cost_out, "costs": cost_in + cost_out, "net": gross - cost_in - cost_out}


def contribution(e_open: float, e_close: float, mae: float, lam: float) -> float:
    """Recompensa de la operación: 100 * (log-retorno del capital - lam * MAE)."""
    return 100 * (math.log(e_close / e_open) - lam * mae)
