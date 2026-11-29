"""Pipeline completo del Laboratorio 04: `python main.py` (completo) o `python main.py --quick` (humo)."""
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))

import numpy as np
import pandas as pd
from stable_baselines3.common.env_checker import check_env

import analysis
import data
import plots
import train
from data import FAMILIES, FEATURES
from eda import build_eda_pdf, feature_analysis, regimes
from env import CAPITAL, COST, WINDOW, BarControlEnv, BTCTradingEnv
from evaluate import (TRADE_COLS, always_flat, always_long, buy_and_hold, daily, load_spx, make_random, metrics,
                      run_policy, spx_equity)

ART = ROOT / "artifacts"
ALGOS = ("dqn", "ppo")
_T0 = time.time()


def _log(msg):
    """Línea de progreso con el tiempo transcurrido."""
    print(f"[{time.time() - _T0:7.0f} s] {msg}", flush=True)


def _load(algo, path):
    """Carga un modelo SB3 desde una ruta relativa a la raíz (o absoluta)."""
    return train._ALGO[algo].load(ROOT / path, device="cpu")


def _kw(cfg):
    """Argumentos del entorno de la configuración, en modo evaluación."""
    return {**{k: cfg[k] for k in ("H", "k_sl", "k_tp", "lam", "k_review")}, "mode": "eval"}


def _extend(eq, frame):
    """Extiende el capital plano hasta la última marca del segmento (la operación final trunca H barras antes)."""
    end = frame.index[-1]
    return eq if eq.index[-1] >= end else pd.concat([eq, pd.Series([eq.iloc[-1]], index=[end])])


def _run(frame, policy, kw, benchmarks=None, env_cls=BTCTradingEnv):
    """Corre una política en el frame con los kwargs del entorno; devuelve (bitácora, capital extendido, métricas)."""
    trades, eq = run_policy(frame, policy, kw, env_cls)
    eq = _extend(eq, frame)
    return trades, eq, metrics(eq, trades, benchmarks or {})


def _baselines(frame, cfg, benchmarks=None):
    """Aleatoria (media de 10 semillas), siempre largo y siempre plano; devuelve (métricas por nombre, capital final aleatorio medio)."""
    kw = _kw(cfg)
    rnd = [_run(frame, make_random(s), kw, benchmarks) for s in range(10)]
    rows = {"random": pd.DataFrame([r[2] for r in rnd]).mean().to_dict(),
            "always_long": _run(frame, always_long, kw, benchmarks)[2],
            "always_flat": _run(frame, always_flat, kw, benchmarks)[2]}
    return rows, float(np.mean([r[1].iloc[-1] for r in rnd]))


def _gap_crossing_pct(frame, H):
    """% de operaciones de siempre-largo (horizonte H) que cruzan una hora faltante (hueco de 1 h)."""
    trades, _ = run_policy(frame, always_long, {"H": H, "k_sl": 1.0, "k_tp": 1.5, "lam": 0.0, "mode": "eval"})
    if trades.empty:
        return np.nan
    cum = np.concatenate([[0], np.cumsum(frame["gap_h"].to_numpy() == 2)])
    i, j = frame.index.get_indexer(trades["entry_time"]), frame.index.get_indexer(trades["exit_time"])
    return float(np.mean(cum[j + 1] - cum[i + 1] > 0) * 100)


def _can_open_pct(frame, H):
    """(% de barras donde el entorno permite abrir, el mismo % sin contar las últimas H barras del segmento)."""
    e = BTCTradingEnv(frame, H=H, mode="eval")
    e.reset(seed=0)
    ok = np.array([e._can_open(t) for t in range(len(frame))])
    return float(ok.mean() * 100), float(ok[:len(ok) - H].mean() * 100)


def stage_data(folds_data):
    """Calidad de datos por fold y segmento; el % de siempre-largo que cruza huecos se calcula solo en train/val (el de prueba, tras congelar)."""
    rows = []
    for k, fd in folds_data.items():
        for part in ("train", "val", "test"):
            f = fd[part]
            span = int((f.index[-1] - f.index[0]) / pd.Timedelta(hours=1)) + 1
            row = {"fold": k, "segment": part, "bars": len(f), "missing_hours": span - len(f)}
            for H in (24, 72):
                row[f"pct_bars_open_allowed_H{H}"], row[f"pct_open_allowed_excl_segment_end_H{H}"] = _can_open_pct(f, H)
                row[f"always_long_cross_gap_pct_H{H}"] = _gap_crossing_pct(f, H) if part != "test" else np.nan
            rows.append(row)
    pd.DataFrame(rows).to_csv(ART / "data_quality.csv", index=False)


def _fill_test_gap_stat(folds_data):
    """Completa en data_quality.csv el % de siempre-largo que cruza huecos en prueba (después de congelar la selección)."""
    q = pd.read_csv(ART / "data_quality.csv")
    for k, fd in folds_data.items():
        for H in (24, 72):
            q.loc[(q["fold"] == k) & (q["segment"] == "test"), f"always_long_cross_gap_pct_H{H}"] = _gap_crossing_pct(fd["test"], H)
    q.to_csv(ART / "data_quality.csv", index=False)


def stage_normalizers(folds_data):
    """Guarda las estadísticas del normalizador por fold (solo train) y la q de Kalman de cada fold."""
    for k, fd in folds_data.items():
        fd["stats"].to_csv(ART / f"normalizer_fold_{k}.csv")
    pd.DataFrame({"fold": list(folds_data), "q": [fd["q"] for fd in folds_data.values()]}).to_csv(ART / "kalman_q.csv", index=False)


def stage_run_metadata():
    """Une los metadata.json de todas las corridas en run_metadata.csv (versiones, semilla, pasos, git)."""
    rows = []
    for p in sorted((ART / "runs").glob("fold*/**/metadata.json")):
        m = json.loads(p.read_text())
        rows.append({k: m.get(k) for k in ("fold", "algo", "config", "features_tag", "env_kind", "seed", "num_timesteps", "seconds")}
                    | {f"v_{lib}": v for lib, v in m.get("versions", {}).items()} | {"git": m.get("git")})
    pd.DataFrame(rows).to_csv(ART / "run_metadata.csv", index=False)


def stage_eda(df, folds_data):
    """PDF de EDA con el train del último fold y análisis de variables (target solo sobre el train) por fold."""
    last = max(folds_data)
    reg = build_eda_pdf(data.segment(df, last, "train"), ART / "btcusdt_eda.pdf")
    reg.to_csv(ART / "regimes_train.csv", index=False)
    for k, fd in folds_data.items():
        tr = fd["train"]
        feats = fd["raw"].loc[tr.index]
        feature_analysis(feats, data.forward_target(tr["close"])).to_csv(ART / f"feature_analysis_fold_{k}.csv", index=False)


def stage_baselines(folds_data, cfg):
    """check_env, líneas base en train y validación y verificación del agente aleatorio; escribe baselines.csv."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_env(BTCTradingEnv(folds_data[min(folds_data)]["train"], mode="train"), warn=True)
    rows = []
    for k, fd in folds_data.items():
        for part in ("train", "val"):
            res, final = _baselines(fd[part], cfg)
            if part == "train" and final >= CAPITAL:
                raise SystemExit("simulador con error: el agente aleatorio gana")
            rows += [{"fold": k, "segment": part, "strategy": s, **m} for s, m in res.items()]
    pd.DataFrame(rows).to_csv(ART / "baselines.csv", index=False)


def _job(k, fd, algo, cfg, seed, steps, features=FEATURES, env_kind="trade", window=WINDOW, physical_off=False):
    """Trabajo de entrenamiento con la estructura de carpetas fold/algo/config/features/entorno/semilla."""
    kind = env_kind + ("" if window == WINDOW else "_ventana_todo") + ("_sin_estado_fisico" if physical_off else "")
    out = ART / "runs" / f"fold{k}" / algo / train.config_id(cfg) / train._features_tag(features) / kind / f"seed{seed}"
    return {"fold": k, "algo": algo, "cfg": cfg, "seed": seed, "steps": steps, "features": features,
            "env_kind": env_kind, "window": window, "physical_off": physical_off,
            "frames": {"train": fd["train"], "val": fd["val"]}, "out_dir": str(out)}


def stage_grid(folds_data, configs, seeds, steps):
    """DQN y PPO en toda la rejilla fold x config x semilla; cada algoritmo elige su config por fold. Escribe validation_results_fold_k.csv con la elegida marcada."""
    jobs = [_job(k, fd, algo, cfg, seed, steps) for k, fd in folds_data.items()
            for algo in ALGOS for cfg in configs for seed in seeds]
    _log(f"rejilla: {len(jobs)} corridas")
    results = train.run_many(jobs)
    chosen = {(k, a): train.select_config(results[(results["fold"] == k) & (results["algo"] == a)])
              for k in folds_data for a in ALGOS}
    results["selected"] = [chosen[(r.fold, r.algo)] == r.config for r in results.itertuples()]
    for k in folds_data:
        results[results["fold"] == k].to_csv(ART / f"validation_results_fold_{k}.csv", index=False)
    return results


OLD_3_ACTIONS = ROOT / "data" / "reference" / "validation_fold1_sin_cierre.csv"
OLD_STEPS = 130_000  # pasos de las corridas del diseño de 3 acciones


def stage_decision_space(results, steps):
    """Fold 1, validación: diseño de 3 acciones (data/reference) vs 4 acciones con k_review 1 y 6 -> decision_space_comparison.csv."""
    cols = ["design", "config", "seed", "steps", "sharpe", "total_return", "n_trades", "max_dd"]
    new = results[(results["fold"] == 1) & (results["algo"] == "dqn")].copy()
    new["design"] = "4_acciones_k" + new["config"].str.rsplit("_k", n=1).str[1]
    new["config"] = new["config"].str.rsplit("_k", n=1).str[0]
    old = pd.read_csv(OLD_3_ACTIONS).query("algo == 'dqn'").assign(design="3_acciones")
    old = old[old["config"].isin(new["config"])]
    pd.concat([old.assign(steps=OLD_STEPS)[cols], new.assign(steps=steps)[cols]]).sort_values(
        ["config", "design", "seed"]).to_csv(ART / "decision_space_comparison.csv", index=False)


def freeze(results, configs):
    """Congela la selección en selected_configs.json (config, parámetros y modelos por semilla); a partir de aquí no se elige más."""
    by_id = {train.config_id(c): c for c in configs}
    sel = {}
    for (k, algo), g in results[results["selected"]].groupby(["fold", "algo"]):
        cid = g["config"].iloc[0]
        runs = {int(r.seed): {"model_path": r.model_path, "monitor_path": r.monitor_path,
                              "best_step": None if pd.isna(r.best_step) else int(r.best_step)} for r in g.itertuples()}
        sel.setdefault(str(k), {})[algo] = {"config": cid, "cfg": by_id[cid], "runs": runs}
    path = ART / "selected_configs.json"
    path.write_text(json.dumps(sel, indent=2))
    return path


def _policy(model):
    """Política determinista de un modelo SB3."""
    return lambda o: int(model.predict(o, deterministic=True)[0])


def _mean_curve(curves):
    """Media entre series de capital sobre la unión de sus marcas (relleno hacia adelante)."""
    return pd.concat(curves, axis=1).ffill().mean(axis=1)


def _bh_trade(eq):
    """Bitácora de una sola operación (comprar al inicio, vender al final) para las métricas del benchmark."""
    t = pd.DataFrame(columns=TRADE_COLS)
    t.loc[0] = np.nan
    t.loc[0, ["notional_usdt", "qty_btc", "exit_price", "net_pnl", "duration_h"]] = [
        CAPITAL, 1.0, eq.iloc[-1], eq.iloc[-1] - CAPITAL, (eq.index[-1] - eq.index[0]) / pd.Timedelta(hours=1)]
    return t


def _test_fold(k, sel, fd):
    """Evalúa en prueba (una vez) las políticas congeladas del fold; devuelve (bitácora, curvas, filas de métricas)."""
    test = fd["test"]
    btc = buy_and_hold(test["close"], test["open"])
    spx = spx_equity(load_spx(test.index[0], test.index[-1]), test.index[0], test.index[-1])
    bench = {"btc": btc, "spx": spx}
    rows = {"btc_bh": metrics(btc, _bh_trade(btc), bench), "spx_bh": metrics(spx, _bh_trade(spx), bench)}
    curves, logs = {}, []
    for algo in ALGOS:
        s = sel[algo]
        per_seed = {}
        for seed, run in s["runs"].items():
            model = _load(algo, run["model_path"])
            trades, eq, m = _run(test, _policy(model), _kw(s["cfg"]), bench)
            per_seed[seed] = eq
            rows[f"{algo}_seed{seed}"] = m
            logs.append(trades.assign(fold=k, algo=algo, seed=seed))
        seeds_df = pd.DataFrame([rows[f"{algo}_seed{sd}"] for sd in per_seed])
        rows[algo], rows[f"{algo}_seed_std"] = seeds_df.mean().to_dict(), seeds_df.std().to_dict()
        curves.update({f"{algo.upper()} semilla {sd}": e for sd, e in per_seed.items()})
        curves[f"{algo.upper()} media"] = _mean_curve(list(per_seed.values()))
    base, _ = _baselines(test, sel["dqn"]["cfg"], bench)
    rows.update(base)
    curves["BTC comprar y mantener"], curves["S&P 500 comprar y mantener"] = btc, spx
    return pd.concat(logs), curves, rows


def stage_test(sel_path, folds_data):
    """Única evaluación en prueba: lee solo selected_configs.json; escribe bitácoras, curvas y métricas; devuelve {fold: (bitácora, curvas, filas de métricas)}."""
    selected = json.loads(sel_path.read_text())
    all_rows, outputs = [], {}
    for k, fd in folds_data.items():
        sel = selected[str(k)]
        logs, curves, rows = _test_fold(k, sel, fd)
        logs.to_csv(ART / f"trade_log_fold_{k}.csv", index=False)
        shown = {n: c for n, c in curves.items() if not n.startswith("PPO semilla")}
        plots.equity_curves(shown, ART / f"equity_curves_test_fold_{k}.png", f"Capital en prueba, fold {k} (costo 0.125% por lado)")
        outputs[k] = (logs, curves, rows)
        _training_curves(k, sel["dqn"])
        all_rows += [{"fold": k, "strategy": s, **m} for s, m in rows.items()]
    base = pd.DataFrame(all_rows)
    cols = base.columns.difference(["fold", "strategy"], sort=False)
    across = base[~base["strategy"].str.contains(r"_seed\d+$")]
    folds_stats = across.groupby("strategy", sort=False)[list(cols)].agg(["mean", "std"])
    extra = [folds_stats.xs(stat, axis=1, level=1).assign(fold=stat).reset_index() for stat in ("mean", "std")]
    summary = pd.concat([base, *extra], ignore_index=True)
    summary.to_csv(ART / "metrics_summary.csv", index=False)
    _sharpe_bars(summary)
    _fill_test_gap_stat(folds_data)
    return outputs


def _eval_val(model_path, frame, kw, env_cls):
    """Evalúa en validación un modelo DQN guardado; devuelve (bitácora, capital, métricas)."""
    return _run(frame, _policy(_load("dqn", model_path)), kw, env_cls=env_cls)


def _control_train_stats(frame, cfg):
    """Estadísticas del train que explican el control: mediana |r| horario vs costo ida y vuelta, y % de ganadoras con MAE > 0."""
    trades, _ = run_policy(frame, always_long, _kw(cfg))
    win = trades[trades["net_pnl"] > 0]
    r = np.log(frame["close"]).diff().abs()
    return pd.DataFrame([{"median_abs_r_hourly": r.median(), "round_trip_cost": 2 * COST,
                          "ratio_cost_to_median_r": 2 * COST / r.median(), "n_always_long_trades": len(trades),
                          "pct_winners_with_mae": float((win["mae"] > 0).mean() * 100)}])


_READABLE = {"terminal_720h": "terminal, episodio 720 h", "terminal_todo_train": "terminal, episodio = todo el train",
             "control_barra": "control barra por barra", "ninguno": "entorno completo", "estado_fisico": "sin estado físico", "stops_tp": "sin stop/take-profit", "cierre": "sin acción de cerrar", "lambda": "λ invertido",
             "btc_bh": "BTC comprar y mantener", "spx_bh": "S&P 500 comprar y mantener", "dqn": "DQN", "ppo": "PPO",
             "random": "aleatoria", "always_long": "siempre largo", "always_flat": "siempre plano",
             **{f: f"sin {f}" for f in FAMILIES}}


def _mean_std_bars(df, x, path, title, xlabel):
    """Barras del Sharpe medio por `x` (con nombres legibles) y desviación entre semillas/folds."""
    g = df.groupby(x, sort=False)["sharpe"].agg(["mean", "std"]).fillna(0.0).reset_index()
    g[x] = g[x].map(lambda v: _READABLE.get(v, v))
    plots.bars(g.rename(columns={"mean": "sharpe", "std": "err"}), x, "sharpe", "err", path, title, xlabel,
               "Sharpe en validación (media ± desv. entre semillas/folds)")


def stage_episode_control(sel_path, folds_data, seeds, steps):
    """Fold 1, validación: episodio 720 h vs todo el train, y control barra por barra vs enfoque terminal; control_experiment.csv."""
    cfg = json.loads(sel_path.read_text())["1"]["dqn"]["cfg"]
    fd = folds_data[1]
    variants = {"terminal_720h": {}, "terminal_todo_train": {"window": None}, "control_barra": {"env_kind": "bar"}}
    jobs = [(v, _job(1, fd, "dqn", cfg, s, steps, **kw)) for v, kw in variants.items() for s in seeds]
    results = train.run_many([j for _, j in jobs])
    rows = []
    for (v, j), r in zip(jobs, results.to_dict("records")):
        bar = j["env_kind"] == "bar"
        trades, _, m = _eval_val(r["model_path"], fd["val"], {"mode": "eval"} if bar else _kw(cfg),
                                 BarControlEnv if bar else BTCTradingEnv)
        rows.append({"variant": v, "seed": j["seed"], "sharpe": m["sharpe"], "total_return": m["total_return"],
                     "n_trades": m["n_trades"], "turnover": m["turnover"], "costs_paid": trades["costs"].sum()})
    out = pd.DataFrame(rows)
    out.to_csv(ART / "control_experiment.csv", index=False)
    _control_train_stats(fd["train"], cfg).to_csv(ART / "control_train_stats.csv", index=False)
    _mean_std_bars(out, "variant", ART / "control_experiment.png", "Validación fold 1: episodio y control (Sharpe)", "variante")


ABLATION_COMPONENTS = [*FAMILIES, "estado_fisico", "stops_tp", "cierre", "lambda"]


def _ablated(cfg, component):
    """(cfg, variables, estado físico apagado) del entorno sin el componente indicado."""
    features, physical_off = FEATURES, False
    if component in FAMILIES:
        features = [f for f in FEATURES if f not in FAMILIES[component]]
    elif component == "estado_fisico":
        physical_off = True
    elif component == "stops_tp":
        cfg = {**cfg, "k_sl": 1e9, "k_tp": 1e9}      # stop y take-profit inalcanzables: solo horizonte y cierre
    elif component == "cierre":
        cfg = {**cfg, "k_review": cfg["H"]}          # sin revisiones intermedias = diseño de 3 acciones
    elif component == "lambda":
        cfg = {**cfg, "lam": 0.5 if cfg["lam"] == 0.0 else 0.0}
    return cfg, features, physical_off


def stage_ablation(sel_path, folds_data, results, seeds, steps, components):
    """Validación, DQN con la config elegida por fold: quita un componente del entorno a la vez; ablation.csv con referencia 'ninguno'."""
    selected = json.loads(sel_path.read_text())
    jobs = []
    for k, fd in folds_data.items():
        for comp in components:
            cfg, features, off = _ablated(selected[str(k)]["dqn"]["cfg"], comp)
            jobs += [(comp, _job(k, fd, "dqn", cfg, s, steps, features=features, physical_off=off)) for s in seeds]
    res = train.run_many([j for _, j in jobs])
    keep = ["sharpe", "total_return", "n_trades", "max_dd"]
    rows = [{"fold": j["fold"], "component_removed": comp, "seed": j["seed"], **{c: r[c] for c in keep}}
            for (comp, j), r in zip(jobs, res.to_dict("records"))]
    ref = results[(results["algo"] == "dqn") & results["selected"]]
    rows += [{"fold": r["fold"], "component_removed": "ninguno", "seed": r["seed"], **{c: r[c] for c in keep}}
             for r in ref.to_dict("records")]
    out = pd.DataFrame(rows)
    out.to_csv(ART / "ablation.csv", index=False)
    _mean_std_bars(out, "component_removed", ART / "ablation.png",
                   "Ablación del entorno en validación: Sharpe sin cada componente", "componente quitado")


EXTRA_BP = (5, 10, 25)


class NoPeekEnv(BTCTradingEnv):
    """Sensibilidad 'sin conocer huecos': abrir solo exige que existan H barras más adelante (no mira gap_h futuro).

    Si aparece un hueco largo dentro de la operación, esta continúa en la siguiente barra disponible y los niveles
    se resuelven con la regla existente de cruce de hueco al open.
    """

    def _can_open(self, t):
        return t + self.H < self.end


class BlockCountingEnv(BTCTradingEnv):
    """Mismo entorno que BTCTradingEnv; registra las épocas donde el agente pidió abrir y la regla de huecos se lo impidió."""

    blocked = []    # shortcut: lista de clase, se vacía antes de cada corrida; correr de forma secuencial

    def step(self, action):
        if self.pos == 0 and action in (1, 2) and not self._can_open(self.t):
            self.blocked.append(self.t)
        return super().step(action)


def _blocked_episodes(ts):
    """Tramos de barras consecutivas bloqueadas (episodios), no barras."""
    return int(len(ts) and 1 + np.sum(np.diff(sorted(ts)) != 1))


def _scenarios():
    """Escenarios de sensibilidad: kwargs extra del entorno (y `env_cls`) sobre la config congelada."""
    return {"base": {"env_cls": BlockCountingEnv}, "tp_primero": {"tp_first": True}, "retraso_1_barra": {"obs_delay": 1},
            **{f"costo_+{bp}pb": {"cost": COST + bp / 1e4} for bp in EXTRA_BP},
            "sin_conocer_huecos": {"env_cls": NoPeekEnv}}


def _scenario_stats(frame, model, cfg, name, extra):
    """Corre un escenario con el modelo congelado; devuelve (bitácora, métricas resumidas, barras bloqueadas por huecos)."""
    extra = dict(extra)
    env_cls = extra.pop("env_cls", BTCTradingEnv)
    BlockCountingEnv.blocked.clear()
    trades, _, m = _run(frame, _policy(model), {**_kw(cfg), **extra}, env_cls=env_cls)
    stats = {"total_return": m["total_return"], "sharpe": m["sharpe"], "n_trades": m["n_trades"],
             "ambiguous_pct": float(trades["ambiguous"].mean() * 100) if len(trades) else np.nan}
    return trades, stats, list(BlockCountingEnv.blocked)


def stage_sensitivity(sel_path, folds_data):
    """Evaluación pura con los modelos congelados (sin reentrenar ni elegir): en prueba tp primero, retraso, costos extra, costo de
    equilibrio y 'sin_conocer_huecos'; en validación solo 'base_val' y 'sin_conocer_huecos_val'. Escribe sensitivity.csv y gap_knowledge.csv."""
    selected = json.loads(sel_path.read_text())
    rows, gaps = [], []
    for k, fd in folds_data.items():
        for algo in ALGOS:
            s = selected[str(k)][algo]
            models = {seed: _load(algo, run["model_path"]) for seed, run in s["runs"].items()}
            for segment, suffix, names in (("test", "", list(_scenarios())), ("val", "_val", ["base", "sin_conocer_huecos"])):
                per, base_trades = {n: [] for n in names}, []
                for seed, model in models.items():
                    for n in names:
                        trades, stats, blocked = _scenario_stats(fd[segment], model, s["cfg"], n, _scenarios()[n])
                        per[n].append(stats)
                        if n == "base":
                            base_trades.append(trades)
                            gaps.append({"fold": k, "segment": segment, "algo": algo, "seed": seed,
                                         "blocked_bars": len(blocked), "blocked_episodes": _blocked_episodes(blocked)})
                rows += [{"fold": k, "algo": algo, "scenario": n + suffix, **pd.DataFrame(v).mean().to_dict()} for n, v in per.items()]
                if segment == "test":
                    be = analysis.break_even_cost(pd.concat(base_trades))
                    rows.append({"fold": k, "algo": algo, "scenario": "costo_de_equilibrio", "break_even_cost": be,
                                 "note": "pierde aun sin costos" if np.isnan(be) else ""})
    pd.DataFrame(rows).to_csv(ART / "sensitivity.csv", index=False)
    pd.DataFrame(gaps).to_csv(ART / "gap_knowledge.csv", index=False)


def stage_significance(test_out):
    """Sharpe de prueba con error estándar de Lo (2002) e IC al 95%, y bootstrap por bloques de la diferencia de rendimientos
    diarios (agente menos BTC y menos S&P 500, media anualizada) -> sharpe_significance.csv."""
    names = {"dqn": "DQN media", "ppo": "PPO media", "btc_bh": "BTC comprar y mantener", "spx_bh": "S&P 500 comprar y mantener"}
    rows = []
    for k, (_, curves, _) in test_out.items():
        r = {s: daily(curves[n]).pct_change().dropna() for s, n in names.items()}
        for s, x in r.items():
            sr, se = analysis.sharpe_se(x)
            row = {"fold": k, "strategy": s, "n_days": len(x), "sharpe": sr, "se_lo2002": se,
                   "ci_low": sr - 1.96 * se, "ci_high": sr + 1.96 * se}
            row["zero_inside_sharpe_ci"] = bool(row["ci_low"] <= 0 <= row["ci_high"])
            for bench in ("btc_bh", "spx_bh") if s in ("dqn", "ppo") else ():
                mean, lo, hi = analysis.block_bootstrap_ci((x - r[bench]).dropna())
                row.update({f"diff_vs_{bench}_mean_ann": mean, f"diff_vs_{bench}_ci_low": lo, f"diff_vs_{bench}_ci_high": hi,
                            f"diff_vs_{bench}_zero_inside": bool(lo <= 0 <= hi)})
            rows.append(row)
    pd.DataFrame(rows).to_csv(ART / "sharpe_significance.csv", index=False)


def stage_cost_audits():
    """Auditoría del sesgo de selección (DSR) y costo estructural del gestor, desde artefactos ya escritos."""
    if not analysis.write_cost_audits(ART):
        _log("auditorías de costo omitidas: faltan artefactos")


def stage_regime_stress(sel_path, folds_data, df):
    """Prueba espejo (retornos negados): DQN congelado vs prueba real y vs comprar y mantener en la ruta espejo -> regime_stress.csv."""
    selected = json.loads(sel_path.read_text())
    rows = []
    for k, fd in folds_data.items():
        s = selected[str(k)]["dqn"]
        models = [_load("dqn", r["model_path"]) for r in s["runs"].values()]
        for scenario, frame in (("real", fd["test"]), ("espejo", analysis.mirrored_test_frame(df, k, fd))):
            ms = [_run(frame, _policy(mo), _kw(s["cfg"]))[2] for mo in models]
            bh_eq = buy_and_hold(frame["close"], frame["open"])
            bh = metrics(bh_eq, _bh_trade(bh_eq), {})
            rows += [{"fold": k, "scenario": scenario, "strategy": n, **{c: v[c] for c in ("total_return", "sharpe", "n_trades")}}
                     for n, v in (("dqn", pd.DataFrame(ms).mean().to_dict()), ("btc_bh", bh))]
    pd.DataFrame(rows).to_csv(ART / "regime_stress.csv", index=False)


def _regime_rows(k, test, curves):
    """Rendimiento de BTC y de las medias DQN/PPO en cada tramo alcista/bajista del cierre diario de prueba."""
    legs = regimes(test["close"].resample("D").last().dropna())
    names = {"btc": "BTC comprar y mantener", "dqn": "DQN media", "ppo": "PPO media"}
    for col, n in names.items():
        legs[f"{col}_return"] = [analysis.window_return(curves[n], r.start, r.end + pd.Timedelta(hours=23))
                                 for r in legs.itertuples()]
    return legs.assign(fold=k)


def _exposure_rows(k, logs, curves, test, sel):
    """Correlación, beta diaria y exposición (% largo/corto/plano) por semilla y de la media, DQN y PPO; una semilla sin operaciones cuenta como plana."""
    hours = (test.index[-1] - test.index[0]) / pd.Timedelta(hours=1) + 1
    rows = []
    for algo in ALGOS:
        per = [{"fold": k, "strategy": f"{algo.upper()} semilla {s}",
                **analysis.btc_correlation(curves[f"{algo.upper()} semilla {s}"], test["close"]),
                **analysis.exposure(logs[(logs["algo"] == algo) & (logs["seed"] == s)], hours)} for s in sorted(sel[algo]["runs"])]
        mean = pd.DataFrame(per).drop(columns=["fold", "strategy"]).mean().to_dict()
        rows += per + [{"fold": k, "strategy": f"{algo.upper()} media", **mean,
                        **analysis.btc_correlation(curves[f"{algo.upper()} media"], test["close"])}]
    return rows


def stage_analysis(test_out, folds_data, df, sel_path):
    """Sección 3.9 y regímenes sobre la prueba ya evaluada: peores operaciones, drawdown, correlación, capacidad, deriva, razones de salida."""
    selected = json.loads(sel_path.read_text())
    worst, corr, cap, drift, reg, reasons = [], [], [], [], [], []
    for k, (logs, curves, _) in test_out.items():
        fd, sel = folds_data[k], selected[str(k)]
        worst.append(analysis.worst_trades(logs[logs["algo"] == "dqn"], fd["raw"], 3, fd["test"]["close"], sel["dqn"]["cfg"]["H"]))
        corr += _exposure_rows(k, logs, curves, fd["test"], sel)
        cap.append(analysis.capacity(data.segment(df, k, "test")).assign(fold=k))
        drift.append(analysis.feature_drift(fd["train"], fd["test"]).assign(fold=k))
        reg.append(_regime_rows(k, fd["test"], curves))
        r = logs.groupby("algo")["reason"].value_counts().rename("n").reset_index().assign(fold=k)
        reasons.append(r.assign(share=r["n"] / r.groupby("algo")["n"].transform("sum")))
    pd.concat(worst, ignore_index=True).nsmallest(3, "net_pnl").to_csv(ART / "worst_trades.csv", index=False)
    pd.DataFrame(corr).to_csv(ART / "correlation.csv", index=False)
    pd.concat(cap).to_csv(ART / "capacity.csv", index=False)
    pd.concat(drift).to_csv(ART / "feature_drift.csv", index=False)
    pd.concat(reg).to_csv(ART / "regime_performance.csv", index=False)
    pd.concat(reasons).to_csv(ART / "exit_reasons.csv", index=False)
    _drawdown_figure(test_out, folds_data, selected)


def _drawdown_figure(test_out, folds_data, selected):
    """Mayor drawdown entre folds de la semilla DQN con Sharpe mediano de cada fold: su propio capital y sus propias operaciones."""
    best = None
    for k, (logs, curves, rows) in test_out.items():
        seeds = sorted(selected[str(k)]["dqn"]["runs"], key=lambda s: np.nan_to_num(rows[f"dqn_seed{s}"]["sharpe"]))
        seed = seeds[len(seeds) // 2]
        if best is None or rows[f"dqn_seed{seed}"]["max_dd"] < best[0]:
            best = (rows[f"dqn_seed{seed}"]["max_dd"], k, seed)
    _, k, seed = best
    logs, curves, _ = test_out[k]
    start, end = analysis.max_drawdown_window(curves[f"DQN semilla {seed}"])
    own = logs[(logs["algo"] == "dqn") & (logs["seed"] == seed)]
    plots.drawdown_episode(folds_data[k]["test"]["close"], own, curves[f"DQN semilla {seed}"], start, end,
                           ART / "drawdown_episode.png",
                           f"Mayor drawdown en prueba: DQN, semilla {seed} (Sharpe mediano), fold {k}")


def _training_curves(k, sel_dqn):
    """Curvas de entrenamiento de las semillas DQN elegidas con fin de exploración ε y mejor checkpoint."""
    runs = sel_dqn["runs"]
    steps = json.loads((ROOT / next(iter(runs.values()))["model_path"]).parent.joinpath("metadata.json").read_text())["steps"]
    notes = [(train.ALGO_KWARGS["dqn"]["exploration_fraction"] * steps, "fin de exploración ε", None)]
    notes += [(r["best_step"], f"mejor checkpoint (semilla {s})", s) for s, r in runs.items() if r["best_step"] is not None]
    plots.training_curves({s: ROOT / r["monitor_path"] for s, r in runs.items()}, notes, ART / f"training_curves_fold_{k}.png")


def _sharpe_bars(summary):
    """Sharpe en prueba por estrategia (media ± desviación entre folds)."""
    s = summary[~summary["strategy"].str.contains("_seed")]
    m, sd = s[s["fold"] == "mean"], s[s["fold"] == "std"].set_index("strategy")
    df = m.assign(sharpe=m["sharpe"].fillna(0.0), err=m["strategy"].map(sd["sharpe"]).fillna(0.0))
    df["strategy"] = df["strategy"].map(lambda v: _READABLE.get(v, v))
    plots.bars(df, "strategy", "sharpe", "err", ART / "sharpe_test.png",
               "Sharpe en prueba por estrategia (always_flat: indefinido, se muestra 0)", "estrategia",
               "Sharpe en prueba (media ± desv. entre folds)")


def run(quick):
    """Corre el pipeline completo (o el de humo: fold 1, 1 config, semilla 0, 2,000 pasos)."""
    global ART
    ART = ROOT / "artifacts" / ("quick" if quick else "")
    ART.mkdir(parents=True, exist_ok=True)
    quick_configs = [{**train.CONFIGS[0], "k_review": kr} for kr in (1, 6)]
    configs, seeds, steps = (quick_configs, (0,), 2_000) if quick else (train.CONFIGS, train.SEEDS, train.STEPS_FULL)
    df = data.load_ohlcv()
    _log(f"limpieza: {df.attrs['cleaning']}")
    folds_data = {k: data.build_fold(df, k) for k in ((1,) if quick else data.FOLDS)}
    _log("folds construidos")
    stage_normalizers(folds_data)
    stage_data(folds_data)
    _log("data_quality.csv")
    stage_eda(df, folds_data)
    _log("EDA y feature_analysis")
    stage_baselines(folds_data, train.CONFIGS[0])
    _log("check_env y líneas base")
    results = stage_grid(folds_data, configs, seeds, steps)
    stage_decision_space(results, steps)
    _log("rejilla entrenada")
    sel_path = freeze(results, configs)
    _log("selección congelada")
    stage_episode_control(sel_path, folds_data, seeds, steps)
    _log("episodio y control")
    stage_ablation(sel_path, folds_data, results, seeds, steps, ["momentum", *ABLATION_COMPONENTS[5:]] if quick else ABLATION_COMPONENTS)
    _log("ablación")
    test_out = stage_test(sel_path, folds_data)
    _log("prueba evaluada")
    stage_sensitivity(sel_path, folds_data)
    stage_regime_stress(sel_path, folds_data, df)
    stage_run_metadata()
    stage_analysis(test_out, folds_data, df, sel_path)
    stage_significance(test_out)
    stage_cost_audits()
    _log("sensibilidad y análisis; fin")


if __name__ == "__main__":
    run("--quick" in sys.argv)
