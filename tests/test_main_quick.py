import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = ["btcusdt_eda.pdf", "feature_analysis_fold_1.csv", "training_curves_fold_1.png",
            "validation_results_fold_1.csv", "equity_curves_test_fold_1.png", "trade_log_fold_1.csv",
            "metrics_summary.csv", "selected_configs.json", "data_quality.csv", "baselines.csv",
            "control_experiment.csv", "control_train_stats.csv", "control_experiment.png", "ablation.csv", "ablation.png",
            "sensitivity.csv", "worst_trades.csv", "correlation.csv", "capacity.csv", "feature_drift.csv",
            "regime_performance.csv", "drawdown_episode.png",
            "run_metadata.csv", "normalizer_fold_1.csv", "kalman_q.csv", "regime_stress.csv",
            "decision_space_comparison.csv", "exit_reasons.csv",
            "gap_knowledge.csv", "sharpe_significance.csv"]


@pytest.mark.slow
def test_main_quick_writes_artifacts():
    subprocess.run([sys.executable, "main.py", "--quick"], check=True, cwd=ROOT)
    missing = [f for f in EXPECTED if not (ROOT / "artifacts" / "quick" / f).exists()]
    assert not missing
    art = ROOT / "artifacts" / "quick"
    assert {"reason", "costs", "net_pnl"} <= set(pd.read_csv(art / "trade_log_fold_1.csv").columns)
    summary = pd.read_csv(art / "metrics_summary.csv")
    assert {"alpha_btc", "alpha_spx"} <= set(summary.columns) and {"mean", "std"} <= set(summary["fold"].astype(str))
    assert "dqn_seed_std" in set(summary["strategy"])
    assert (art / "selected_configs.json").stat().st_mtime < (art / "trade_log_fold_1.csv").stat().st_mtime
    leaks = [p.name for p in art.rglob("*") if p.suffix in (".csv", ".json") and "runs" not in p.relative_to(art).parts
             and (str(ROOT) in p.read_text(errors="ignore") or ROOT.as_posix() in p.read_text(errors="ignore"))]
    assert not leaks, leaks
