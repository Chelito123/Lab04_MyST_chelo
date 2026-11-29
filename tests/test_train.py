import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import pytest
import torch as th
from gymnasium.spaces import Box, Discrete

import data
import train
from conftest import frame_from


def test_replay_buffer_discounts_by_tau():
    b = train.SemiMarkovReplayBuffer(10, Box(-5, 5, (2,)), Discrete(3), gamma_h=0.9)
    for tau in (1, 24):
        b.add(np.zeros(2), np.zeros(2), np.array([0]), np.array([1.0]), np.array([False]), [{"tau": tau}])
    s = b._get_samples(np.array([0, 1]))
    np.testing.assert_allclose(s.discounts.numpy().ravel(), [0.9, 0.9 ** 24], rtol=1e-6)


def test_rollout_gae_uses_tau():
    b = train.SemiMarkovRolloutBuffer(2, Box(-5, 5, (2,)), Discrete(3), gamma_h=0.5, gae_lambda=1.0)
    for tau in (2, 1):
        b.pending_tau = np.array([tau])
        b.add(np.zeros((1, 2)), np.array([[0]]), np.array([1.0]), np.array([False]), th.zeros(1), th.zeros(1))
    b.compute_returns_and_advantage(th.zeros(1), np.array([False]))
    np.testing.assert_allclose(b.advantages.ravel(), [1.25, 1.0])


def _job(frame, tmp_path, **kw):
    return {"fold": 0, "algo": "dqn", "cfg": train.CONFIGS[0], "seed": 0, "steps": 1200,
            "frames": {"train": frame, "val": frame}, "features": data.FEATURES, "env_kind": "trade",
            "out_dir": tmp_path, **kw}


def test_train_one_smoke(tmp_path, ohlc_frame):
    out = train.train_one(_job(frame_from(ohlc_frame), tmp_path))  # 1,200 pasos > learning_starts: DQN.train corre
    assert Path(out["model_path"]).exists() and "sharpe" in out
    meta = json.loads((tmp_path / "metadata.json").read_text())
    assert meta["versions"]["stable-baselines3"] == "2.9.2" and meta["num_timesteps"] >= 1200
    assert meta["features_tag"] == "all" and meta["window"] == 720


def test_train_one_cache_checks_signature(tmp_path, ohlc_frame):
    f = frame_from(ohlc_frame)
    job = _job(f, tmp_path, steps=300)
    first = train.train_one(job)
    assert train.train_one(job) == first  # mismo trabajo: devuelve el caché
    other = train.train_one({**job, "cfg": train.CONFIGS[7], "seed": 1})
    assert other["config"] == train.config_id(train.CONFIGS[7]) and other["seed"] == 1  # distinto: reentrena
    assert json.loads((tmp_path / "result.json").read_text())["signature"]["seed"] == 1


def test_ppo_rollout_taus_match_env(tmp_path, ohlc_frame):
    class Rec(gym.Wrapper):
        taus = []

        def step(self, a):
            out = super().step(a)
            Rec.taus.append(out[4]["tau"])
            return out

    env = Rec(train.BTCTradingEnv(frame_from(ohlc_frame), mode="train"))
    m = train.PPO("MlpPolicy", env, seed=0, device="cpu", **{**train.ALGO_KWARGS["ppo"], "n_steps": 64, "batch_size": 32})
    m.learn(64, callback=train.TauCallback())
    np.testing.assert_array_equal(m.rollout_buffer.taus.ravel(), Rec.taus[:64])
    assert max(Rec.taus[:64]) > 1


def test_rollout_add_requires_tau():
    b = train.SemiMarkovRolloutBuffer(2, Box(-5, 5, (2,)), Discrete(3))
    with pytest.raises(AssertionError):
        b.add(np.zeros((1, 2)), np.array([[0]]), np.array([1.0]), np.array([False]), th.zeros(1), th.zeros(1))


def test_configs_and_select_config():
    assert len(train.CONFIGS) == 16 and train.config_id(train.CONFIGS[0]) == "H24_sl1.0_tp1.5_lam0.0_k1"
    rows = [{"fold": 1, "algo": "dqn", "config": c, "seed": s, "sharpe": v, "max_dd": d, "n_trades": 50}
            for c, vs, d in (("a", (1.0, 2.0, 0.0), -0.3), ("b", (1.0, 1.0, 1.0), -0.1), ("c", (0.5, 3.0, 0.0), -0.2))
            for s, v in enumerate(vs)]
    assert train.select_config(pd.DataFrame(rows)) == "b"  # a y b empatan en mediana 1.0; b tiene menos caída


def test_select_config_nan_sharpe_counts_as_zero():
    nan = float("nan")
    rows = [{"fold": 1, "algo": "dqn", "config": c, "seed": s, "sharpe": v, "max_dd": 0.0, "n_trades": 50}
            for c, vs in (("flat", (nan, nan, 0.4)), ("real", (0.1, 0.1, 0.1)))
            for s, v in enumerate(vs)]
    assert train.select_config(pd.DataFrame(rows)) == "real"  # mediana de flat = 0.0, no 0.4


def test_select_config_rejects_mixed_slices():
    rows = [{"fold": f, "algo": "dqn", "config": "a", "seed": 0, "sharpe": 1.0, "max_dd": 0.0, "n_trades": 50} for f in (1, 2)]
    with pytest.raises(AssertionError):
        train.select_config(pd.DataFrame(rows))


def test_select_config_ignores_runs_with_few_trades():
    rows = [{"fold": 1, "algo": "dqn", "config": c, "seed": s, "sharpe": sh, "max_dd": 0.0, "n_trades": n}
            for c, sh, n in (("lucky", 2.9, 1), ("steady", 0.3, 30)) for s in range(3)]
    assert train.select_config(pd.DataFrame(rows)) == "steady"


def test_cache_invalidated_by_code_version(tmp_path, ohlc_frame, monkeypatch):
    job = _job(frame_from(ohlc_frame), tmp_path, steps=300)
    first = train.train_one(job)
    monkeypatch.setattr(train, "_code_version", lambda: "otra")
    assert train.train_one(job)["seconds"] != first["seconds"]  # reentrenó
    assert json.loads((tmp_path / "result.json").read_text())["signature"]["version"] == "otra"


def test_hash_ignores_line_endings(tmp_path):
    (tmp_path / "a.py").write_bytes(b"x = 1\r\ny = 2\r\n")
    (tmp_path / "b.py").write_bytes(b"x = 1\ny = 2\n")
    assert train._hash_files([tmp_path / "a.py"]) == train._hash_files([tmp_path / "b.py"])


def test_result_json_paths_resolve_from_another_root(tmp_path, monkeypatch, ohlc_frame):
    import shutil
    root_a, root_b = tmp_path / "a", tmp_path / "b"
    monkeypatch.setattr(train, "ROOT", root_a)
    job = _job(frame_from(ohlc_frame), root_a / "runs" / "r0", steps=300)
    first = train.train_one(job)
    assert not Path(first["model_path"]).is_absolute()
    shutil.copytree(root_a, root_b)
    assert (root_b / first["model_path"]).exists() and (root_b / first["monitor_path"]).exists()
    monkeypatch.setattr(train, "ROOT", root_b)
    assert train.train_one({**job, "out_dir": root_b / "runs" / "r0"}) == first  # caché: no reentrena


def test_physical_off_zeros_last_four_entries(ohlc_frame):
    env = train.PhysicalOff(train.BTCTradingEnv(frame_from(ohlc_frame), mode="eval"))
    obs, _ = env.reset(seed=0)
    assert obs.shape == (18,) and (obs[-4:] == 0).all() and np.abs(obs[:-4]).sum() > 0
