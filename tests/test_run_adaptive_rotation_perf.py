"""Numerical parity, root-cause regression, and backtest tests for run_adaptive_rotation_strategy."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.strategies import run_adaptive_rotation_strategy as runner_mod
from src.strategies.run_adaptive_rotation_strategy import (
    _compute_portfolio_equity,
    _compute_series_metrics,
    _extract_latest_daily_prices,
    _extract_monitoring_series,
    _generate_performance_report,
    run_backtest,
)


def _reference_equity_curve(weights_df: pd.DataFrame, price_df: pd.DataFrame) -> np.ndarray:
    """Exact reference O(W * P * T) implementation from master for parity checks."""
    meta_cols = {"date", "cash", "regime"}
    asset_cols = [c for c in weights_df.columns if c not in meta_cols]
    dates = pd.to_datetime(weights_df["date"]).values
    portfolio_values = [1.0]
    for i in range(len(dates) - 1):
        d0, d1 = pd.Timestamp(dates[i]), pd.Timestamp(dates[i + 1])
        row = weights_df.iloc[i]
        period_return = 0.0
        for sym in asset_cols:
            w = row[sym]
            if w > 0 and sym in price_df.columns:
                p0_s = price_df[sym].loc[:d0].dropna()
                p1_s = price_df[sym].loc[:d1].dropna()
                if len(p0_s) > 0 and len(p1_s) > 0:
                    period_return += w * (p1_s.iloc[-1] / p0_s.iloc[-1] - 1)
        portfolio_values.append(portfolio_values[-1] * (1 + period_return))
    return np.asarray(portfolio_values, dtype=np.float64)


def test_compute_portfolio_equity_and_metrics_exact_parity(tmp_path):
    rng = np.random.default_rng(42)
    daily_dates = pd.bdate_range("2020-01-02", periods=500)
    n_assets = 25
    prices = {}
    for i in range(n_assets):
        sym = f"A{i:02d}"
        vals = 100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, len(daily_dates))))
        if i == 3:
            vals[50:60] = np.nan  # interior NaNs
        if i == 7:
            vals[120] = np.nan  # NaN right on a rebalance boundary
        prices[sym] = pd.Series(vals, index=daily_dates)

    # Write shuffled CSVs to verify unsorted CSV handling matches sorted reference
    data_dir = tmp_path / "daily"
    data_dir.mkdir()
    for i in range(n_assets):
        sym = f"A{i:02d}"
        df_csv = pd.DataFrame({"date": daily_dates, "close": prices[sym].to_numpy()})
        df_csv.sample(frac=1.0, random_state=i + 1).to_csv(data_dir / f"{sym}_daily.csv", index=False)

    # Also write SPY and QQQ benchmarks
    for bench in ("SPY", "QQQ"):
        bvals = 100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(daily_dates))))
        pd.DataFrame({"date": daily_dates, "close": bvals}).to_csv(data_dir / f"{bench}_daily.csv", index=False)

    # Weekly rebalance dates (Fridays)
    rebal_dates = pd.date_range("2020-01-10", "2021-11-26", freq="W-FRI")
    n_w = len(rebal_dates)
    w_data = {"date": rebal_dates, "cash": np.full(n_w, 0.2), "regime": ["bull"] * n_w}
    for i in range(n_assets):
        # Sparse active weights summing to <= 0.8
        active = (np.arange(n_w) + i) % 5 == 0
        w_data[f"A{i:02d}"] = np.where(active, 0.2, 0.0)
    # Include one asset whose CSV does not exist
    w_data["MISSING_SYM"] = np.full(n_w, 0.1)
    weights_df = pd.DataFrame(w_data)

    # Compare against sorted price_df reference (excluding missing sym)
    price_df_sorted = pd.DataFrame({s: prices[s].sort_index() for s in prices})
    ref_eq = _reference_equity_curve(weights_df, price_df_sorted)

    # Load via _generate_performance_report (which loads the shuffled CSVs + sorts them)
    out_dir = tmp_path / "out"
    report = _generate_performance_report(weights_df, "2020-01-10", "2021-11-26", str(data_dir), out_dir)
    got_eq = report["equity"]["portfolio"].to_numpy(dtype=np.float64)

    max_abs_diff = float(np.max(np.abs(got_eq - ref_eq)))
    assert max_abs_diff < 1e-14
    assert "SPY" in report["benchmarks"] and "QQQ" in report["benchmarks"]
    assert np.isfinite(report["strategy"]["sharpe"])
    assert np.isfinite(report["strategy"]["max_dd"])
    assert np.isfinite(report["strategy"]["calmar"])


def test_performance_report_edge_cases_no_crash(tmp_path):
    data_dir = tmp_path / "daily"
    data_dir.mkdir()
    out_dir = tmp_path / "out"

    # 1. Empty weights_df
    empty_res = _generate_performance_report(pd.DataFrame(columns=["date", "cash", "regime"]), "2024-01-01", "2024-01-31", str(data_dir), out_dir)
    assert empty_res == {}

    # 2. Single-row weights_df (years == 0, zero returns -> no ZeroDivisionError)
    one_row = pd.DataFrame({"date": [pd.Timestamp("2024-01-05")], "cash": [1.0], "regime": ["neutral"], "AAPL": [0.0]})
    one_res = _generate_performance_report(one_row, "2024-01-05", "2024-01-05", str(data_dir), out_dir)
    assert one_res["strategy"]["ann_ret"] == 0.0
    assert one_res["strategy"]["win_rate"] == 0.0
    assert one_res["strategy"]["sharpe"] == 0.0

    # 3. Benchmark starts AFTER backtest start -> no IndexError
    bench_dates = pd.bdate_range("2024-06-03", periods=30)
    pd.DataFrame({"date": bench_dates, "close": np.linspace(100.0, 120.0, len(bench_dates))}).to_csv(
        data_dir / "SPY_daily.csv", index=False
    )
    dates = pd.DatetimeIndex(["2024-01-05", "2024-06-07", "2024-07-12"])
    w_late_bench = pd.DataFrame({"date": dates, "cash": [0.0, 0.0, 0.0], "regime": ["bull"] * 3, "MISSING": [1.0, 1.0, 1.0]})
    late_res = _generate_performance_report(w_late_bench, "2024-01-05", "2024-07-12", str(data_dir), out_dir)
    assert "SPY" in late_res["benchmarks"]
    assert np.isfinite(late_res["benchmarks"]["SPY"]["ann_ret"])

    # 4. Total wipeout (equity drops to <= 0) produces real -1.0 ann_ret, never complex
    dd_idx = pd.DatetimeIndex(["2023-01-06", "2024-01-05"])
    m_wipe = _compute_series_metrics(np.array([1.0, -0.2]), dd_idx)
    assert m_wipe["ann_ret"] == -1.0
    assert isinstance(m_wipe["ann_ret"], float)


def test_extract_latest_daily_prices_and_monitoring_series():
    dates = pd.bdate_range("2024-01-02", periods=15)
    daily_data = {
        "^GSPC": pd.DataFrame({"close": np.linspace(4700.0, 4800.0, 15)}, index=dates),
        "AAPL": pd.DataFrame({"close": np.linspace(180.0, 195.0, 15)}, index=dates),
        "BADNAN": pd.DataFrame({"close": [100.0] * 4 + [np.nan]}, index=dates[:5]),
    }
    prep = SimpleNamespace(daily_data=daily_data)

    latest = _extract_latest_daily_prices(prep, ["AAPL", "BADNAN", "MISSING"], dates[4])
    assert set(latest.keys()) == {"AAPL"}
    assert latest["AAPL"] == pytest.approx(daily_data["AAPL"]["close"].iloc[4])

    mon = _extract_monitoring_series(prep, ["^GSPC", "MISSING"], dates[6])
    assert set(mon.keys()) == {"^GSPC"}
    pd.testing.assert_series_equal(mon["^GSPC"], daily_data["^GSPC"]["close"].iloc[:7], check_freq=False)


def test_run_backtest_skips_weekly_slicing_on_non_weekly_days_and_handles_missing_gspc(tmp_path):
    # Synthetic 3-week daily dataset WITHOUT ^GSPC (tests fallback anchor)
    daily_dates = pd.bdate_range("2024-01-02", "2024-01-24")
    weekly_dates = pd.date_range("2024-01-05", "2024-01-26", freq="W-FRI")

    daily_data = {
        "QQQ": pd.DataFrame(
            {"open": 400.0, "high": 405.0, "low": 398.0, "close": np.linspace(400.0, 420.0, len(daily_dates)), "volume": 1e6},
            index=daily_dates,
        ),
        "AAPL": pd.DataFrame(
            {"open": 180.0, "high": 185.0, "low": 178.0, "close": np.linspace(180.0, 195.0, len(daily_dates)), "volume": 1e6},
            index=daily_dates,
        ),
    }
    weekly_data = {
        k: pd.DataFrame(
            {"open": v["open"], "high": v["high"], "low": v["low"], "close": v["close"], "volume": v["volume"]},
            index=weekly_dates,
        )
        for k, v in daily_data.items()
    }

    # Mock config, preprocessor, engine, and risk manager
    cfg = SimpleNamespace(
        paths=SimpleNamespace(
            data_root=str(tmp_path),
            weights_dir=str(tmp_path / "weights"),
            audit_dir=str(tmp_path / "audit"),
        ),
        fast_risk_off=SimpleNamespace(behavior=SimpleNamespace(duration_days=10, cash_floor=0.5)),
        cooldown=SimpleNamespace(after_stop_days=5),
    )

    fake_prep = MagicMock()
    fake_prep.daily_data = daily_data
    fake_prep.weekly_data = weekly_data
    fake_prep.common_dates = weekly_dates
    fake_prep.load_and_prepare = MagicMock()
    fake_prep.get_data_as_of.side_effect = lambda d, **kw: {
        k: df.iloc[: int(np.searchsorted(df.index.asi8, np.datetime64(d.to_datetime64(), df.index.unit).astype(np.int64), side="right"))]
        for k, df in weekly_data.items()
    }

    fake_weights = SimpleNamespace(
        weights={"AAPL": 0.6},
        cash_weight=0.4,
        regime_state="bull",
        get_invested_weight=lambda: 0.6,
    )
    fake_audit = MagicMock()
    fake_audit.to_json.side_effect = lambda path: open(path, "w", encoding="utf-8").close()

    fake_engine = MagicMock()
    fake_engine.get_config.return_value = cfg
    fake_engine.run.return_value = (fake_weights, fake_audit)
    fake_engine.risk_manager.check_stops.return_value = SimpleNamespace(triggered_stops=[], updated_positions={})
    fake_engine.export_weights_to_dataframe.return_value = pd.DataFrame(
        {
            "date": weekly_dates,
            "cash": [0.4] * len(weekly_dates),
            "regime": ["bull"] * len(weekly_dates),
            "AAPL": [0.6] * len(weekly_dates),
        }
    )

    with (
        patch("src.strategies.adaptive_rotation.config_loader.load_config", return_value=cfg),
        patch.object(runner_mod, "DataPreprocessor", return_value=fake_prep),
        patch.object(runner_mod, "AdaptiveRotationEngine", return_value=fake_engine),
        patch(
            "src.strategies.adaptive_rotation.market_regime.check_fast_risk_off_trigger",
            return_value=(False, {"price_shock": False, "volatility_shock": False}),
        ),
    ):
        # Reverse date range returns [] cleanly
        res_rev = run_backtest("dummy.yaml", "2024-02-01", "2024-01-01", data_dir=str(tmp_path), daily_fast_track=True)
        assert res_rev == []

        results = run_backtest(
            "dummy.yaml",
            start_date="2024-01-02",
            end_date="2024-01-24",
            data_dir=str(tmp_path),
            freq="W-FRI",
            daily_fast_track=True,
        )

    assert len(results) >= 3
    # Critical: get_data_as_of must ONLY be called on weekly rebalance days, NOT on every daily bar!
    assert fake_prep.get_data_as_of.call_count == len(results)
    assert fake_prep.get_data_as_of.call_count < len(daily_dates)
    assert list((tmp_path / "weights").glob("backtest_*.csv"))
    assert list((tmp_path / "weights").glob("ars_portfolio_weights_*.csv"))
    assert not list((tmp_path / "weights").glob(".tmp_*"))
    assert not list((tmp_path / "audit").glob(".tmp_*"))
