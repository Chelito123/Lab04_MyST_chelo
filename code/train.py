"""Entrenamiento DQN/PPO semi-Markov: buffers con descuento gamma^tau, corrida de un trabajo y selección de config."""
import hashlib
import itertools
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch as th
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.buffers import ReplayBuffer, RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor

from data import CSV_PATH, FAMILIES, FEATURES, ROOT
from env import WINDOW, BarControlEnv, BTCTradingEnv
from evaluate import metrics, run_policy

GAMMA = 0.9986
SEEDS = (0, 1, 2)
MIN_TRADES_SELECT = 20  # con menos operaciones en validación el Sharpe es ruido: no debe ganar la selección
STEPS_FULL = 130_000  # pasos de entrenamiento por corrida; ya no hay presupuesto de tiempo (la calibración dio ~2.6 ms/paso)
CONFIGS = [{"H": h, "k_sl": sl, "k_tp": tp, "lam": lam, "k_review": kr}
           for h, (sl, tp), lam, kr in itertools.product((24, 72), ((1.0, 1.5), (2.0, 3.0)), (0.0, 0.5), (1, 6))]
_NET = {"net_arch": [64, 64]}


class SemiMarkovReplayBuffer(ReplayBuffer):
    """Replay buffer que devuelve el descuento gamma_h**tau de cada transición (tau real de la operación)."""

    def __init__(self, *args, gamma_h=GAMMA, **kwargs):
        super().__init__(*args, **kwargs)
        # shortcut: un solo entorno; con varios hay que guardar el índice de entorno que SB3 elige al muestrear
        assert self.n_envs == 1, "SemiMarkovReplayBuffer requiere n_envs == 1"
        self.gamma_h = gamma_h
        self.taus = np.ones((self.buffer_size, self.n_envs), dtype=np.float32)

    def add(self, obs, next_obs, action, reward, done, infos):
        """Guarda tau de la transición antes de agregarla."""
        self.taus[self.pos] = [i["tau"] for i in infos]
        super().add(obs, next_obs, action, reward, done, infos)

    def _get_samples(self, batch_inds, env=None):
        """Muestras de SB3 con `discounts` = gamma_h**tau."""
        samples = super()._get_samples(batch_inds, env)
        return samples._replace(discounts=self.to_torch(self.gamma_h ** self.taus[batch_inds, 0]).reshape(-1, 1))


class SemiMarkovRolloutBuffer(RolloutBuffer):
    """Rollout buffer cuyo GAE descuenta con gamma_h**tau en lugar de gamma."""

    def __init__(self, *args, gamma_h=GAMMA, **kwargs):
        self.gamma_h = gamma_h
        super().__init__(*args, **kwargs)

    def reset(self):
        """Reinicia el buffer y las duraciones."""
        super().reset()
        self.taus = np.ones((self.buffer_size, self.n_envs), dtype=np.float32)
        self.pending_tau = np.full(self.n_envs, np.nan, dtype=np.float32)

    def add(self, *args, **kwargs):
        """Guarda la tau pendiente (la fija TauCallback) junto con la transición; falla si no se fijó."""
        assert np.isfinite(self.pending_tau).all(), "falta TauCallback: pending_tau sin fijar"
        self.taus[self.pos] = self.pending_tau
        self.pending_tau = np.full(self.n_envs, np.nan, dtype=np.float32)
        super().add(*args, **kwargs)

    def compute_returns_and_advantage(self, last_values, dones):
        """GAE de SB3 con g = gamma_h**tau del paso tanto en delta como en el arrastre."""
        last_values = last_values.clone().cpu().numpy().flatten()
        last_gae_lam = 0
        for step in reversed(range(self.buffer_size)):
            if step == self.buffer_size - 1:
                next_non_terminal = 1.0 - dones.astype(np.float32)
                next_values = last_values
            else:
                next_non_terminal = 1.0 - self.episode_starts[step + 1]
                next_values = self.values[step + 1]
            g = self.gamma_h ** self.taus[step]
            delta = self.rewards[step] + g * next_values * next_non_terminal - self.values[step]
            last_gae_lam = delta + g * self.gae_lambda * next_non_terminal * last_gae_lam
            self.advantages[step] = last_gae_lam
        self.returns = self.advantages + self.values


class TauCallback(BaseCallback):
    """Pasa la tau de cada paso al rollout buffer (SB3 llama on_step antes de rollout_buffer.add)."""

    def _on_step(self):
        tau = np.array([i["tau"] for i in self.locals["infos"]])
        self.model.rollout_buffer.pending_tau = tau
        # shortcut: un solo entorno; PPO descuenta el valor de arranque por truncamiento con self.gamma,
        # así que lo dejamos en gamma_h**tau del paso; con varios entornos habría que parchear esa línea de SB3
        self.model.gamma = float(self.model.rollout_buffer.gamma_h ** tau[0])
        return True


def zero_physical(obs):
    """Ablación del estado físico: copia de la observación con las últimas 4 entradas (drawdown, posición, P&L flotante, tiempo) en 0."""
    obs = obs.copy()
    obs[-4:] = 0.0
    return obs


class PhysicalOff(gym.ObservationWrapper):
    """Entorno con el estado físico anulado (ver `zero_physical`)."""

    def observation(self, obs):
        return zero_physical(obs)


class _BestStep(BaseCallback):
    """Registra el paso en que EvalCallback guardó un nuevo mejor modelo."""

    best_step = None

    def _on_step(self):
        self.best_step = self.parent.num_timesteps
        return True


ALGO_KWARGS = {
    "dqn": dict(learning_rate=1e-4, buffer_size=50_000, learning_starts=1_000, batch_size=64, train_freq=4,
                target_update_interval=1_000, exploration_fraction=0.3, exploration_final_eps=0.05,
                gamma=GAMMA, policy_kwargs=_NET, replay_buffer_class=SemiMarkovReplayBuffer),
    "ppo": dict(learning_rate=3e-4, n_steps=1024, batch_size=64, n_epochs=10, gae_lambda=0.95, ent_coef=0.01,
                gamma=GAMMA, policy_kwargs=_NET, rollout_buffer_class=SemiMarkovRolloutBuffer),
}
_ALGO = {"dqn": DQN, "ppo": PPO}


def config_id(cfg):
    """Identificador legible de una configuración, p. ej. H24_sl1.0_tp1.5_lam0.0_k1."""
    return f"H{cfg['H']}_sl{cfg['k_sl']}_tp{cfg['k_tp']}_lam{cfg['lam']}_k{cfg['k_review']}"


def _features_tag(features):
    """'all' si están todas las familias; '-<familia>' si falta una."""
    missing = [f for f, cols in FAMILIES.items() if not set(cols) <= set(features)]
    return f"-{missing[0]}" if missing else "all"


def _git_head():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent)
    except OSError:
        return "sin git"
    return out.stdout.strip() if out.returncode == 0 else "sin git"


def run_metadata(job):
    """Versiones de librerías, semilla, configuración, pasos y commit de una corrida."""
    libs = ("torch", "stable-baselines3", "gymnasium", "numpy", "pandas")
    return {"versions": {"python": sys.version.split()[0], **{p: version(p) for p in libs}},
            "seed": job["seed"], "config": config_id(job["cfg"]), "algo": job["algo"], "fold": job["fold"],
            "steps": job["steps"], "env_kind": job["env_kind"], "features_tag": _features_tag(job.get("features", FEATURES)),
            "window": job.get("window", WINDOW), "git": _git_head()}


def _env_parts(job, features):
    """Clase de entorno y kwargs compartidos (sin modo) según env_kind."""
    if job["env_kind"] == "bar":
        return BarControlEnv, {"features": features}
    return BTCTradingEnv, {"features": features, **{k: job["cfg"][k] for k in ("H", "k_sl", "k_tp", "lam", "k_review")}}


def _rel(path):
    """Ruta relativa a la raíz del repo (con /) para que result.json sirva en cualquier clon; fuera de la raíz queda absoluta."""
    p = Path(path).resolve()
    return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.as_posix()


def _jsonable(d):
    """Tipos planos de JSON: escalares numpy a Python y NaN a None."""
    d = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in d.items()}
    return {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in d.items()}


@cache
def _code_version():
    """Hash corto de los datos y del código que afectan el resultado; invalida cachés viejos."""
    return _hash_files((CSV_PATH, *(Path(__file__).parent / f"{m}.py" for m in ("data", "env", "reward", "evaluate", "train"))))


def _hash_files(paths):
    """Hash corto del contenido de los archivos, ignorando diferencias CRLF/LF (un clon con otros fines de línea reutiliza el caché)."""
    h = hashlib.sha256()
    for path in paths:
        h.update(Path(path).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def _signature(job):
    """Campos que identifican una corrida; sirven para validar el caché de result.json."""
    return {"fold": job["fold"], "algo": job["algo"], "config": config_id(job["cfg"]), "seed": job["seed"],
            "steps": job["steps"], "env_kind": job["env_kind"],
            "features_tag": _features_tag(job.get("features", FEATURES)), "window": job.get("window", WINDOW),
            "physical_off": bool(job.get("physical_off", False)), "version": _code_version()}


def train_one(job):
    """Entrena un modelo, lo evalúa en validación y escribe metadata.json y result.json (cacheado)."""
    out_dir = Path(job["out_dir"])
    cached = out_dir / "result.json"
    signature = _signature(job)
    if cached.exists():
        old = json.loads(cached.read_text())
        if old.pop("signature", None) == signature:
            return old
        print(f"caché de {out_dir} no coincide con el trabajo; se reentrena")
    th.set_num_threads(1)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    features = job.get("features", FEATURES)
    env_cls, kw = _env_parts(job, features)
    monitor = str(out_dir / "monitor")
    wrap = PhysicalOff if job.get("physical_off") else (lambda e: e)
    env = Monitor(wrap(env_cls(job["frames"]["train"], mode="train", window=job.get("window", WINDOW), **kw)), filename=monitor)
    eval_env = Monitor(wrap(env_cls(job["frames"]["val"], mode="eval", **kw)))
    best = _BestStep()
    evalcb = EvalCallback(eval_env, callback_on_new_best=best, eval_freq=max(job["steps"] // 10, 1), n_eval_episodes=1,
                          deterministic=True, best_model_save_path=str(out_dir), verbose=0)
    callbacks = [evalcb] + ([TauCallback()] if job["algo"] == "ppo" else [])
    model = _ALGO[job["algo"]]("MlpPolicy", env, seed=job["seed"], device="cpu", verbose=0, **ALGO_KWARGS[job["algo"]])
    model.learn(job["steps"], callback=callbacks)
    env.close()
    eval_env.close()
    model_path = out_dir / "best_model.zip"
    if not model_path.exists():
        model_path = out_dir / "final_model.zip"
        model.save(model_path)
    best_model = _ALGO[job["algo"]].load(model_path, device="cpu")
    see = zero_physical if job.get("physical_off") else (lambda o: o)
    trades, equity = run_policy(job["frames"]["val"], lambda o: best_model.predict(see(o), deterministic=True)[0],
                                {"mode": "eval", **kw}, env_cls)
    seconds = time.time() - t0
    result = {"fold": job["fold"], "algo": job["algo"], "config": config_id(job["cfg"]), "seed": job["seed"],
              "env_kind": job["env_kind"], "features_tag": _features_tag(features),
              **_jsonable(metrics(equity, trades, {})), "best_step": best.best_step,
              "model_path": _rel(model_path), "monitor_path": _rel(monitor + ".monitor.csv"), "seconds": seconds}
    (out_dir / "metadata.json").write_text(json.dumps({**run_metadata(job), "num_timesteps": model.num_timesteps, "seconds": seconds}, indent=2))
    cached.write_text(json.dumps({**result, "signature": signature}, indent=2, allow_nan=False))
    return result


def run_many(jobs, workers=7):
    """Corre los trabajos en paralelo (procesos) y devuelve un DataFrame con un resultado por trabajo."""
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return pd.DataFrame(list(ex.map(train_one, jobs)))


def select_config(results):
    """Config con mayor mediana de Sharpe entre semillas; empate: mediana de max_dd mayor (menos negativa).

    Espera los resultados de un solo (fold, algo); el llamador filtra antes. Un Sharpe indefinido (sin
    operaciones o varianza cero) o con menos de MIN_TRADES_SELECT operaciones cuenta como 0.0: estar plano
    es rendimiento en exceso cero.
    """
    assert len(results[["fold", "algo"]].drop_duplicates()) == 1, "select_config espera un solo (fold, algo)"
    valid = results["n_trades"] >= MIN_TRADES_SELECT
    med = results.assign(sharpe=results["sharpe"].where(valid).fillna(0.0)).groupby("config")[["sharpe", "max_dd"]].median()
    return med.sort_values(["sharpe", "max_dd"], ascending=False).index[0]
